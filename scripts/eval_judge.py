"""Does the judge change its mind about a text that didn't change?

In `recover`, the judge reviews sections 1 and 3 twice: in round 1 without section 2 (worker-2
failed) and in round 2 with it (the fallback wrote it). A section can pass the first look and
fail the second. Two causes are possible, and one run can't tell them apart:

* noise: the judge scores the same input differently from one call to the next;
* context: section 2 gives the judge something new to check the others against.

This writes the texts once per plan, then has the judge score the same texts several times in
both forms: "partial" (sections 1 and 3, as in round 1) and "full" (all three, as in round 2).
Spread inside one form is noise. A shift between the two forms is context.

Each text set and each review is appended to a JSONL file as it finishes, and a restart skips
what is done. The budget is checked before every batch, so it can overshoot by one batch.

    python scripts/eval_judge.py --llm stub --out tmp.jsonl   # plumbing only
    python scripts/eval_judge.py --llm claude                 # paid: asks nothing
    python scripts/eval_judge.py --summary                    # table from the file
"""

from __future__ import annotations

import argparse
import copy
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from eval_fallback import ROOT, append, load  # also puts src/ on the path

from pipeline.faults import TransientAgentError
from pipeline.llm import make_llm
from pipeline.scenarios import DEFAULT_TASK
from pipeline.state import Section, SubTask, WorkerResult
from pipeline.usage import UsageMeter, total

FORMS = {"partial": (0, 2), "full": (0, 1, 2)}  # which sections the judge sees
PASS_SCORE = 6


def paid(llm, fn, tries: int = 3):
    """Call the model with its own meter. Returns (result, cost), failed tries included."""
    llm.meter = UsageMeter()
    for attempt in range(1, tries + 1):
        try:
            result = fn()
            return result, total(llm.meter.snapshot()).cost
        except TransientAgentError as e:
            if attempt == tries:
                raise
            print(f"  {type(e).__name__}: {e}; retrying", flush=True)
            time.sleep(5 * attempt)


def write_texts(llm, n: int) -> dict:
    """One plan and its three sections, written the way `recover` writes them."""
    plan, cost = paid(llm, lambda: llm.plan(DEFAULT_TASK))
    first, second, third = plan.subtasks
    texts = {}
    for st in (first, third):
        texts[st.id], c = paid(llm, lambda: llm.work(DEFAULT_TASK, st, None, None, timeout=90.0))
        cost += c
    # Section 2 comes from the fallback worker, which is given the sections that passed.
    context = [Section(title=st.title, output=texts[st.id]) for st in (first, third)]
    texts[second.id], c = paid(llm, lambda: llm.work(DEFAULT_TASK, second, None, context, timeout=90.0))
    return {"type": "texts", "set": n, "llm": llm.name, "cost": round(cost + c, 4),
            "sections": [{**st.model_dump(), "output": texts[st.id]} for st in plan.subtasks]}


def review(llm, texts: dict, form: str, i: int) -> dict:
    subtasks = [SubTask(id=s["id"], title=s["title"], instructions=s["instructions"])
                for s in texts["sections"]]
    results = [WorkerResult(subtask_id=s["id"], worker="", status="ok", output=s["output"],
                            error=None, round=1)
               for n, s in enumerate(texts["sections"]) if n in FORMS[form]]
    report, cost = paid(llm, lambda: llm.judge(DEFAULT_TASK, subtasks, results))
    by_id = {s.subtask_id: s for s in report.scores}
    # Slot numbers, not ids: they are what the sets have in common. None = the judge skipped it.
    scores = {str(n + 1): (by_id[s["id"]].score if s["id"] in by_id else None)
              for n, s in enumerate(texts["sections"]) if n in FORMS[form]}
    issues = {str(n + 1): by_id[s["id"]].issues for n, s in enumerate(texts["sections"])
              if n in FORMS[form] and s["id"] in by_id}
    return {"type": "review", "set": texts["set"], "form": form, "i": i, "scores": scores,
            "issues": issues, "cost": round(cost, 4)}


def summary(records: list[dict]) -> str:
    reviews = [r for r in records if r["type"] == "review"]
    lines = [f"{'set':<4} {'section':<8} {'form':<8} {'scores':<22} {'mean':>5} {'spread':>7} {'below ' + str(PASS_SCORE):>8}"]
    flips = pairs = 0
    shifts = []
    for n in sorted({r["set"] for r in reviews}):
        for slot in ("1", "3"):  # the two sections that both forms contain
            means = {}
            for form in FORMS:
                got = [r["scores"][slot] for r in reviews
                       if r["set"] == n and r["form"] == form and r["scores"].get(slot) is not None]
                if not got:
                    continue
                low = sum(s < PASS_SCORE for s in got)
                means[form] = statistics.mean(got)
                pairs += 1
                flips += 0 < low < len(got)
                lines.append(f"{n:<4} {slot:<8} {form:<8} {' '.join(map(str, got)):<22} "
                             f"{means[form]:>5.1f} {max(got) - min(got):>7} {f'{low}/{len(got)}':>8}")
            if len(means) == 2:
                shifts.append(means["full"] - means["partial"])
    lines.append(f"\nnoise:   the same input both passed and failed in {flips} of {pairs} cases")
    if shifts:
        lines.append("context: adding section 2 moved the mean score by "
                     + ", ".join(f"{s:+.1f}" for s in shifts) + f" (average {statistics.mean(shifts):+.1f})")
    lines.append(f"spent:   ${sum(r.get('cost', 0) for r in records):.2f}")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llm", default="stub", choices=["stub", "claude"])
    p.add_argument("--sets", type=int, default=3, help="plans, each with its own three texts")
    p.add_argument("--repeats", type=int, default=5, help="reviews of each set in each form")
    p.add_argument("--budget", type=float, default=1.5, help="stop before a paid step past this ($)")
    p.add_argument("--parallel", type=int, default=1, help="calls at the same time")
    p.add_argument("--out", default=str(ROOT / "docs" / "eval" / "judge.jsonl"))
    p.add_argument("--summary", action="store_true", help="only print the table from --out")
    args = p.parse_args()
    out = Path(args.out)
    records = load(out)
    if args.summary:
        print(summary(records))
        return 0

    llm = make_llm(args.llm, latency=0.01)
    if args.llm == "claude":  # same reason as in eval_fallback: slow networks need time to connect
        from anthropic import Timeout
        llm.client = llm.client.with_options(timeout=Timeout(600.0, connect=30.0))

    def save(rec: dict) -> dict:
        append(out, rec)
        records.append(rec)
        return rec

    def run(jobs: list) -> bool:
        """Run (label, function) jobs in batches, saving each result. False = budget reached."""
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            for start in range(0, len(jobs), args.parallel):
                spent = sum(r.get("cost", 0) for r in records)
                if spent >= args.budget:
                    print(f"budget reached: ${spent:.2f} >= ${args.budget:.2f}; stopping")
                    return False
                # Each job gets its own copy of the backend: the cost meter lives on it.
                batch = {pool.submit(fn, copy.copy(llm)): label
                         for label, fn in jobs[start:start + args.parallel]}
                error = None
                for future in as_completed(batch):
                    try:
                        rec = save(future.result())
                    except Exception as e:  # keep the rest of the batch: it is already paid
                        error = e
                        continue
                    print(f"{batch[future]}: {rec.get('scores', 'written')}, ${rec['cost']:.3f}", flush=True)
                if error:
                    raise error
        return True

    sets = range(1, args.sets + 1)
    have = {r["set"] for r in records if r["type"] == "texts"}
    if run([(f"set {n} texts", lambda b, n=n: write_texts(b, n)) for n in sets if n not in have]):
        texts = {r["set"]: r for r in records if r["type"] == "texts"}
        done = {(r["set"], r["form"], r["i"]) for r in records if r["type"] == "review"}
        # One repeat of everything before the next, so a stopped run leaves all of it comparable.
        run([(f"set {n} {form} #{i}", lambda b, n=n, form=form, i=i: review(b, texts[n], form, i))
             for i in range(1, args.repeats + 1) for n in sets for form in FORMS
             if (n, form, i) not in done])
    print(summary(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
