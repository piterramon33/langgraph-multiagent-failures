"""How much does the fallback worker cost in quality? Repeat `happy` and `recover` and compare.

In `recover`, worker-2 fails and the fallback worker writes its section (with the two passed
sections as context). In `happy`, worker-2 writes it. Both runs end with one judge call that
scores all three sections, so the score of worker-2's section is compared like for like:
written by worker-2, or by the fallback. Sections 1 and 3 are written by the same workers in
both scenarios, so their spread is the judge's own noise.

Every run uses the same plan (planned once, then reused), so the subtasks are the same across
runs. Each run is appended to a JSONL file as it finishes, and a restart skips finished runs,
so an interrupted run loses nothing. A budget cap stops before a run that would start over it.

    python scripts/eval_fallback.py --llm stub --runs 2 --out tmp.jsonl   # plumbing only
    python scripts/eval_fallback.py --llm claude --runs 10                # paid: asks nothing
    python scripts/eval_fallback.py --summary                             # table from the file
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.llm import make_llm  # noqa: E402
from pipeline.scenarios import DEFAULT_TASK, SCENARIOS, run_scenario  # noqa: E402
from pipeline.state import Plan  # noqa: E402

SCENARIO_KEYS = ["happy", "recover"]


class FixedPlan:
    """Wraps a backend so that every run gets the same plan; everything else is delegated."""

    def __init__(self, llm, plan: Plan):
        self._llm, self._plan = llm, plan

    def plan(self, task: str) -> Plan:
        return self._plan

    def __getattr__(self, name):
        return getattr(self._llm, name)

    def __setattr__(self, name, value):
        if name in ("_llm", "_plan"):
            object.__setattr__(self, name, value)
        else:  # run_scenario sets llm.meter: it must land on the real backend
            setattr(self._llm, name, value)


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run_once(key: str, i: int, llm) -> dict:
    t0 = time.perf_counter()
    try:
        out = run_scenario(SCENARIOS[key], llm, quiet=True)
    except Exception as e:  # a real network failure the graph didn't absorb: record, don't stop
        return {"type": "run", "scenario": key, "i": i, "error": f"{type(e).__name__}: {e}",
                "elapsed": time.perf_counter() - t0}
    state = out.state or {}
    verdict = state.get("verdict", {})
    by_id = {r["subtask_id"]: r for r in state.get("results", [])}
    sections = [{"slot": n, "subtask": st.id, "worker": by_id.get(st.id, {}).get("worker"),
                 "status": by_id.get(st.id, {}).get("status"), "score": verdict.get("scores", {}).get(st.id)}
                for n, st in enumerate(state.get("subtasks", []), start=1)]
    return {"type": "run", "scenario": key, "i": i, "decision": out.decision,
            "rounds": verdict.get("round"), "sections": sections, "calls": out.calls,
            "cost": round(sum(u.cost for u in out.usage.values()), 4),
            "elapsed": round(out.elapsed, 2)}


def summary(records: list[dict]) -> str:
    runs = [r for r in records if r["type"] == "run"]
    plan = next((r for r in records if r["type"] == "plan"), None)
    lines = []
    if plan:
        lines.append("plan: " + ", ".join(f"{n}. {s['id']}" for n, s in enumerate(plan["subtasks"], 1)))
    for key in SCENARIO_KEYS:
        mine = [r for r in runs if r["scenario"] == key]
        ok = [r for r in mine if "error" not in r]
        if not mine:
            continue
        lines.append(f"\n{key}: {len(ok)} runs ({len(mine) - len(ok)} excluded: real errors)")
        if not ok:
            continue
        lines.append(f"  decisions: {dict(Counter(r['decision'] for r in ok))}; "
                     f"judge rounds: {dict(Counter(r['rounds'] for r in ok))}")
        for slot in (1, 2, 3):
            secs = [s for r in ok for s in r["sections"] if s["slot"] == slot and s["score"] is not None]
            for writer in sorted({s["worker"] for s in secs}):
                mine_w = [s for s in secs if s["worker"] == writer]
                # A failed section gets 0 from the judge's rules, not a quality score: count it apart.
                scores = [s["score"] for s in mine_w if s["status"] == "ok"]
                failed = len(mine_w) - len(scores)
                note = f"  + {failed} failed (no text)" if failed else ""
                if not scores:
                    lines.append(f"  section {slot} by {writer:<15} no scored text{note}")
                    continue
                lines.append(f"  section {slot} by {writer:<15} mean {statistics.mean(scores):.1f}, "
                             f"min {min(scores)}, max {max(scores)}, n {len(scores)}  {sorted(scores)}{note}")
        costs, times = [r["cost"] for r in ok], [r["elapsed"] for r in ok]
        lines.append(f"  cost per run: mean ${statistics.mean(costs):.3f} (total ${sum(costs):.2f}); "
                     f"time per run: mean {statistics.mean(times):.0f}s")
    total = sum(r.get("cost", 0) for r in runs)
    lines.append(f"\ntotal spent on runs: ${total:.2f} (planner call not included)")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llm", default="stub", choices=["stub", "claude"])
    p.add_argument("--runs", type=int, default=10, help="runs per scenario")
    p.add_argument("--budget", type=float, default=4.0, help="stop before starting a run past this ($)")
    p.add_argument("--out", default=str(ROOT / "docs" / "eval" / "fallback.jsonl"))
    p.add_argument("--latency", type=float, default=0.05, help="stub latency")
    p.add_argument("--connect-timeout", type=float, default=30.0,
                   help="seconds to open a connection to the API (the SDK default is 5)")
    p.add_argument("--summary", action="store_true", help="only print the table from --out")
    args = p.parse_args()
    out = Path(args.out)
    records = load(out)
    if args.summary:
        print(summary(records))
        return 0

    llm = make_llm(args.llm, latency=args.latency)
    if args.llm == "claude":
        # On a slow network the SDK's 5 s connect limit fails planner and judge calls, and a
        # failed judge falls back to rule checks with no scores. Worker calls are unaffected:
        # their deadline replaces the whole timeout. This only gives connections more time.
        from anthropic import Timeout
        llm.client = llm.client.with_options(timeout=Timeout(600.0, connect=args.connect_timeout))
    plan_rec = next((r for r in records if r["type"] == "plan"), None)
    if plan_rec is None:  # plan once, keep it in the file so a restart reuses it
        for attempt in range(1, 5):  # a network blip here would otherwise end the script
            try:
                plan = llm.plan(DEFAULT_TASK)
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"planner failed ({type(e).__name__}: {e}); retrying in {5 * attempt}s", flush=True)
                time.sleep(5 * attempt)
        plan_rec = {"type": "plan", "llm": llm.name, "subtasks": [s.model_dump() for s in plan.subtasks]}
        append(out, plan_rec)
        records.append(plan_rec)
    fixed = FixedPlan(llm, Plan(subtasks=plan_rec["subtasks"]))

    done = {(r["scenario"], r["i"]) for r in records if r["type"] == "run"}
    spent = sum(r.get("cost", 0) for r in records if r["type"] == "run")
    for i in range(1, args.runs + 1):  # interleaved, so a stopped run leaves both sides comparable
        for key in SCENARIO_KEYS:
            if (key, i) in done:
                continue
            if spent >= args.budget:
                print(f"budget reached: ${spent:.2f} >= ${args.budget:.2f}; stopping")
                print(summary(load(out)))
                return 0
            rec = run_once(key, i, fixed)
            append(out, rec)
            spent += rec.get("cost", 0)
            status = rec.get("error") or (f"{rec['decision']}, scores "
                                          f"{[s['score'] for s in rec['sections']]}, ${rec['cost']:.3f}")
            print(f"{key} #{i}: {status}   (spent ${spent:.2f})", flush=True)
    print(summary(load(out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
