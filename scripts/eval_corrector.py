"""Does the corrector (v1.3) hold up in the whole pipeline, on tasks it was not tuned on?

eval_correct.py measured the correction by itself, on nine texts for one task, and the limit of 8
was picked from those same texts. This runs the full graph with ``correct_below=8`` on three new
tasks and asks:

* does it fix the major problems in the sections it rewrites, and does it break anything?
* is 8 a good limit, or are there major problems in the sections it leaves alone?

For each task: one full run, then Claude compares every section before and after the corrector
with the judge's notes. A section that was not corrected is the same before and after, so its
problems show up as not fixed.

    python scripts/eval_corrector.py --llm stub --out tmp.jsonl   # plumbing only
    python scripts/eval_corrector.py --llm claude                 # paid: asks nothing
    python scripts/eval_corrector.py --summary                    # tables from the file

The cost of every call is written to the JSONL file as soon as it answers, and the graph keeps its
checkpoints in SQLite: a restart resumes a half-finished run instead of paying for it again.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from rich.console import Console

from eval_fallback import ROOT, append, load  # also puts src/ on the path
from eval_correct import CHECK_SYSTEM, Check, Problem, SectionCheck

from pipeline.agents import Deps, Resilience
from pipeline.faults import Fault, FaultInjector, TransientAgentError
from pipeline.graph import build_graph, sqlite_checkpointer
from pipeline.llm import make_llm
from pipeline.trace import Tracer
from pipeline.usage import UsageMeter

TASKS = {
    1: "Open a second location for a neighborhood bakery with a budget of EUR 120,000",
    2: "Move a 200-person accounting firm to a four-day work week",
    3: "Replace phone-call appointment reminders with text messages at a 12-doctor clinic",
}
LIMIT = 8
STATUSES = ("fixed", "caveated", "partly", "not_fixed", "other_section")
# What one more step may cost at most, so that the budget is not passed halfway through it.
RESERVE = {"run": 0.40, "check": 0.13}

# The checker of eval_correct.py called a figure "invented" that the plan had fixed, because it
# never saw the plan. Here it gets each section's instructions.
CHECK_NOTE = (" Each section comes with the instructions its writer had: a figure or decision stated "
              "there is not invented.")


class LedgerMeter(UsageMeter):
    """Writes the cost of each call to the file at once, so a crash loses no record of money spent."""

    def __init__(self, out: Path, n: int, records: list[dict], kind: str):
        super().__init__()
        self.out, self.n, self.records, self.kind = out, n, records, kind

    def add(self, *args, **kwargs) -> None:
        name = getattr(self._local, "name", None) or "unattributed"
        before = self.by_agent[name].cost if name in self.by_agent else 0.0
        super().add(*args, **kwargs)
        rec = {"type": "cost", "set": self.n, "agent": self.kind if name == "unattributed" else name,
               "cost": self.by_agent[name].cost - before}
        append(self.out, rec)
        self.records.append(rec)


def spent(records: list[dict]) -> float:
    return sum(r["cost"] for r in records if r["type"] == "cost")


def run(llm, n: int, saver, out: Path, records: list[dict]) -> dict:
    """One full run of the graph, or the rest of one that was cut."""
    meter = llm.meter = LedgerMeter(out, n, records, "run")
    faults = {"worker-3": Fault("flawed_output")} if llm.name == "stub" else {}
    graph = build_graph(Deps(llm=llm, faults=FaultInjector(faults), trace=Tracer(console=Console()), meter=meter,
                             resilience=Resilience(correct_below=LIMIT)), saver)
    config = {"configurable": {"thread_id": f"{llm.name}-set-{n}"}}
    found = graph.get_state(config)
    state = found.values if found.values and not found.next else graph.invoke(
        None if found.values else {"task": TASKS[n]}, config)

    before = state  # as approved, right before the first correction; the same if there was none
    for snap in graph.get_state_history(config):
        v = snap.values.get("verdict")
        if snap.next == ("corrector",) and not v["corrected"] and not v["uncorrected"]:
            before = snap.values

    def text(s, sid: str) -> str:
        return next((r["output"] for r in s["results"] if r["subtask_id"] == sid and r["status"] == "ok"), "")

    return {"type": "run", "set": n, "task": TASKS[n], "plan_source": state["plan_source"],
            "verdict": state["verdict"], "sections": [
                {"id": s.id, "title": s.title, "instructions": s.instructions,
                 "before": text(before, s.id), "after": text(state, s.id)} for s in state["subtasks"]]}


def check(llm, r: dict, i: int, out: Path, records: list[dict]) -> dict:
    llm.meter = LedgerMeter(out, r["set"], records, "check")
    blocks = "\n\n".join(
        f'<section number="{k}" title="{s["title"]}">\n<instructions>\n{s["instructions"]}\n</instructions>\n'
        f'<notes>\n{r["verdict"]["notes"].get(s["id"]) or "none"}\n</notes>\n<before>\n{s["before"]}\n</before>\n'
        f'<after>\n{s["after"]}\n</after>\n</section>' for k, s in enumerate(r["sections"], start=1))
    if llm.name == "stub":
        result = Check(sections=[SectionCheck(section=str(k), new_errors=[], problems=[
            Problem(problem="stub", major=True, evidence="",
                    status="not_fixed" if s["before"] == s["after"] else "fixed")])
            for k, s in enumerate(r["sections"], start=1)])
    else:
        try:
            result = llm._parse(Check, CHECK_SYSTEM + CHECK_NOTE, blocks, effort="medium")
        except TransientAgentError as e:  # one more try; a request cut halfway may still be billed
            print(f"  {e}; trying once more", flush=True)
            time.sleep(10)
            result = llm._parse(Check, CHECK_SYSTEM + CHECK_NOTE, blocks, effort="medium")
    return {"type": "check", "set": r["set"], "i": i, "sections": [s.model_dump() for s in result.sections]}


def summary(records: list[dict]) -> str:
    runs = {r["set"]: r for r in records if r["type"] == "run"}
    checks = [r for r in records if r["type"] == "check"]
    lines = [f"{'set':<4} {'section':<8} {'score':>5}  {'corrector':<11} words before -> after"]
    for n, r in sorted(runs.items()):
        v = r["verdict"]
        lines.append(f"set {n}: {r['task']} -> {v['decision']}, round {v['round']}, plan: {r['plan_source']}")
        for k, s in enumerate(r["sections"], start=1):
            what = ("rewritten" if s["id"] in v["corrected"] else
                    "failed" if s["id"] in v["uncorrected"] else "left alone")
            lines.append(f"{n:<4} {k:<8} {v['scores'].get(s['id'], '-'):>5}  {what:<11} "
                         f"{len(s['before'].split())} -> {len(s['after'].split())}")

    def rewritten(n: int, k: str) -> bool:
        return runs[n]["sections"][int(k) - 1]["id"] in runs[n]["verdict"]["corrected"]

    for i in sorted({r["i"] for r in checks}):
        for major in (True, False):
            for fixed in (True, False):
                got = [p["status"] for r in checks if r["i"] == i for s in r["sections"]
                       if rewritten(r["set"], s["section"]) is fixed for p in s["problems"] if p["major"] is major]
                lines.append(f"check {i}, {'major' if major else 'smaller'} problems in sections "
                             f"{'rewritten' if fixed else 'left alone'}: {len(got)}  "
                             + ", ".join(f"{got.count(x)} {x}" for x in STATUSES if got.count(x)))
    for r in checks:
        for s in r["sections"]:
            lines += [f"new error, set {r['set']} section {s['section']}, check {r['i']}"
                      f"{' MAJOR' if e['major'] else ''}: \"{e['quote']}\" - {e['why']}" for e in s["new_errors"]]
    cost = defaultdict(float)
    for r in records:
        if r["type"] == "cost":
            cost[r["set"], r["agent"]] += r["cost"]
    for n in sorted(runs):
        lines.append(f"cost of set {n}: " + ", ".join(f"{a} ${c:.3f}" for (m, a), c in cost.items() if m == n))
    lines.append(f"spent: ${spent(records):.2f}")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llm", default="stub", choices=["stub", "claude"])
    p.add_argument("--repeats", type=int, default=2, help="checks per run")
    p.add_argument("--budget", type=float, default=1.50, help="never start a step that could pass this ($)")
    p.add_argument("--out", default=str(ROOT / "docs" / "eval" / "corrector.jsonl"))
    p.add_argument("--db", default=str(Path(tempfile.gettempdir()) / "eval_corrector.sqlite"),
                   help="checkpoints, to resume a run that was cut")
    p.add_argument("--summary", action="store_true", help="only print the tables from --out")
    args = p.parse_args()
    out = Path(args.out)
    records = load(out)
    if args.summary:
        print(summary(records))
        return 0
    sys.stdout.reconfigure(encoding="utf-8")

    llm = make_llm(args.llm, latency=0.01)
    if args.llm == "claude":  # same reason as in eval_fallback: slow networks need time to connect
        from anthropic import Timeout
        llm.client = llm.client.with_options(timeout=Timeout(600.0, connect=30.0))
    saver = sqlite_checkpointer(args.db)

    steps = [("run", n, 0) for n in TASKS] + [("check", n, i) for i in range(1, args.repeats + 1) for n in TASKS]
    for kind, n, i in steps:
        runs = {r["set"]: r for r in records if r["type"] == "run"}
        if n in runs if kind == "run" else any(
                r["type"] == "check" and (r["set"], r["i"]) == (n, i) for r in records):
            continue
        if spent(records) + RESERVE[kind] > args.budget:
            print(f"stopping before {kind} {n}: ${spent(records):.2f} spent of ${args.budget:.2f}")
            break
        rec = run(llm, n, saver, out, records) if kind == "run" else check(llm, runs[n], i, out, records)
        append(out, rec)
        records.append(rec)
        print(f"== {kind} {n} done, ${spent(records):.2f} so far", flush=True)
    print(summary(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
