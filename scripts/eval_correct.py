"""Would a last correction pass, fed with the judge's notes, make an approved report better?

The judge writes criticism even for sections it approves, and v1.2 only shows it to the reader.
This measures the next step before building it: give each approved section back to a worker with
the judge's notes, then find out two things:

* does it fix what the notes point out?
* does it break anything that was right before?

It starts from the texts and reviews already in docs/eval/judge.jsonl, so only the new calls
are paid. For each set of three sections:

1. correct: one section at a time, in plan order; each sees the others as they stand by then;
2. check:   Claude compares old and new text against the notes: fixed or not, new errors or not;
3. score:   the pipeline's own judge scores the corrected set, to compare with the old scores.

    python scripts/eval_correct.py --llm stub --out tmp.jsonl   # plumbing only
    python scripts/eval_correct.py --llm claude                 # paid: asks nothing
    python scripts/eval_correct.py --summary                    # tables from the file

Every result is appended to a JSONL file as it finishes, and a restart skips what is done. The
budget is checked before every batch, so it can overshoot by one batch.
"""

from __future__ import annotations

import argparse
import copy
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from eval_fallback import ROOT, append, load  # also puts src/ on the path
from eval_judge import PASS_SCORE, paid, review

from pipeline.llm import make_llm
from pipeline.scenarios import DEFAULT_TASK

SLOTS = ("1", "2", "3")

CORRECT_SYSTEM = (
    "You are a specialist worker making the last edit to a section you wrote. A reviewer approved it "
    "but listed problems. Fix those problems and change nothing else: keep the structure, the choices "
    "and the wording of everything the reviewer did not question. Redo any calculation a fix affects, "
    "in every place where its result appears. Not every note can be fixed here: if it needs a fact you "
    "were not given, do not invent one, say in the text that the figure is an assumption to confirm; if "
    "it is really about another section, leave it. Never contradict the fixed decisions or the other "
    "sections. Keep it about as long as it was. Return only the corrected section.")

CHECK_SYSTEM = (
    "You check edits. For each section you get the reviewer's notes, the text before the edit and the "
    "text after it. First split the notes into separate problems and say for each whether the new text "
    "fixes it. Praise in the notes is not a problem. Judge the new text itself, not the intention: redo the "
    "arithmetic. Use 'fixed' only when the content itself is now right. Use 'caveated' when the text only adds a "
    "warning, such as calling a figure an assumption to confirm. Use 'other_section' when the note can only "
    "be resolved by editing another section. Then list the errors the edit introduced: something in the new text that is wrong, "
    "invented or contradicts another section, and that was not wrong in the old text. Do not list "
    "problems the old text already had, or matters of taste. An empty list is a normal answer.")


class Problem(BaseModel):
    problem: str = Field(description="The reviewer's point, in a few words")
    major: bool = Field(description="True if it changes a figure, a decision or a conclusion a reader would act on")
    status: Literal["fixed", "caveated", "partly", "not_fixed", "other_section"]
    evidence: str = Field(description="Short quote from the new text, or why it is not fixed")


class NewError(BaseModel):
    quote: str = Field(description="The words in the new text that are wrong")
    why: str
    major: bool = Field(description="True if it changes a figure, a decision or a conclusion a reader would act on")


class SectionCheck(BaseModel):
    section: Literal["1", "2", "3"]
    problems: list[Problem]
    new_errors: list[NewError]


class Check(BaseModel):
    sections: list[SectionCheck]


def approved_review(reviews: list[dict], n: int) -> dict:
    """The first review of all three sections in which every one passed: what the pipeline
    would have in hand when it approves."""
    return next(r for r in reviews if r["type"] == "review" and r["set"] == n and r["form"] == "full"
                and all(r["scores"].get(s) is not None and r["scores"][s] >= PASS_SCORE for s in SLOTS))


def correct(llm, texts: dict, notes: dict, slot: str, so_far: dict[str, str]) -> dict:
    """Correct one section. ``so_far``: text of the sections already corrected in this set."""
    me = texts["sections"][int(slot) - 1]
    others = "\n\n".join(
        f'<section title="{s["title"]}">\n{so_far.get(str(i), s["output"])}\n</section>'
        for i, s in enumerate(texts["sections"], start=1) if str(i) != slot)
    prompt = (f"Overall task: {DEFAULT_TASK}\n\nYour subtask: {me['title']}\n{me['instructions']}\n\n"
              f"The other sections of the same report:\n\n{others}\n\n"
              f"<your_section>\n{me['output']}\n</your_section>\n\n"
              f"<reviewer_notes>\n{notes[slot]}\n</reviewer_notes>")

    def call() -> str:
        if llm.name == "stub":
            return me["output"] + " (corrected)"
        response = llm._call(llm.client.beta.messages.create, max_tokens=8000, system=CORRECT_SYSTEM,
                             messages=[{"role": "user", "content": prompt}], output_config={"effort": "low"})
        if response.stop_reason == "max_tokens":
            raise RuntimeError("correction cut off at max_tokens")
        return "".join(b.text for b in response.content if b.type == "text").strip()

    output, cost = paid(llm, call)
    return {"type": "correction", "set": texts["set"], "slot": slot, "output": output, "cost": round(cost, 4)}


def check(llm, texts: dict, notes: dict, new: dict[str, str], i: int) -> dict:
    blocks = "\n\n".join(
        f'<section number="{k}" title="{s["title"]}">\n<notes>\n{notes[k]}\n</notes>\n'
        f'<before>\n{s["output"]}\n</before>\n<after>\n{new[k]}\n</after>\n</section>'
        for k, s in zip(SLOTS, texts["sections"]))

    def call() -> Check:
        if llm.name == "stub":
            return Check(sections=[SectionCheck(section=k, new_errors=[], problems=[
                Problem(problem="stub", major=True, status="fixed", evidence="")]) for k in SLOTS])
        return llm._parse(Check, CHECK_SYSTEM, blocks, effort="medium")

    result, cost = paid(llm, call)
    return {"type": "check", "set": texts["set"], "i": i,
            "sections": [s.model_dump() for s in result.sections], "cost": round(cost, 4)}


def summary(records: list[dict], source: list[dict]) -> str:
    fixes = [r for r in records if r["type"] == "correction"]
    checks = [r for r in records if r["type"] == "check"]
    lines = []
    for i in sorted({r["i"] for r in checks}):  # apart: every check reads the same nine corrections
        for label, pick in (("major problems", True), ("smaller problems", False)):
            got = [p["status"] for r in checks if r["i"] == i for s in r["sections"]
                   for p in s["problems"] if p["major"] is pick]
            if got:
                lines.append(f"check {i}, {label}: " + ", ".join(
                    f"{got.count(k)} {k}" for k in ("fixed", "caveated", "partly", "not_fixed", "other_section"))
                    + f" (of {len(got)})")
    errors = [(r["set"], r["i"], s["section"], e) for r in checks for s in r["sections"] for e in s["new_errors"]]
    lines.append(f"errors the edit introduced: {len(errors)}, {sum(e['major'] for *_, e in errors)} of them major "
                 f"(over {sum(len(r['sections']) for r in checks)} section checks)")
    lines += [f"  set {n} section {k}, check {i}{' MAJOR' if e['major'] else ''}: \"{e['quote']}\" - {e['why']}"
              for n, i, k, e in errors]
    lines.append(f"\n{'set':<4} {'section':<8} {'scores before':<14} {'scores after':<13} words before -> after")
    shifts = []
    for t in (r for r in source if r["type"] == "texts"):
        for k, s in zip(SLOTS, t["sections"]):
            before, after = ([r["scores"][k] for r in rs if r["type"] == "review" and r["set"] == t["set"]
                              and r["form"] == "full" and r["scores"].get(k) is not None] for rs in (source, records))
            new = next((f["output"] for f in fixes if f["set"] == t["set"] and f["slot"] == k), None)
            if new is None:
                continue
            if before and after:
                shifts.append(statistics.mean(after) - statistics.mean(before))
            lines.append(f"{t['set']:<4} {k:<8} {' '.join(map(str, before)):<14} {' '.join(map(str, after)):<13} "
                         f"{len(s['output'].split())} -> {len(new.split())}")
    if shifts:
        lines.append(f"mean score moved by {statistics.mean(shifts):+.2f} on average "
                     f"(up in {sum(x > 0 for x in shifts)}, same in {sum(x == 0 for x in shifts)}, "
                     f"down in {sum(x < 0 for x in shifts)} of {len(shifts)} sections)")
    for kind in ("correction", "check", "review"):
        c = [r["cost"] for r in records if r["type"] == kind]
        if c:
            lines.append(f"{kind}: {len(c)} calls, ${statistics.mean(c):.3f} each")
    lines.append(f"spent: ${sum(r['cost'] for r in records):.2f}")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llm", default="stub", choices=["stub", "claude"])
    p.add_argument("--repeats", type=int, default=2, help="checks and new scores per set")
    p.add_argument("--budget", type=float, default=1.15, help="stop before a paid batch past this ($)")
    p.add_argument("--parallel", type=int, default=3, help="calls at the same time")
    p.add_argument("--source", default=str(ROOT / "docs" / "eval" / "judge.jsonl"))
    p.add_argument("--out", default=str(ROOT / "docs" / "eval" / "correct.jsonl"))
    p.add_argument("--summary", action="store_true", help="only print the tables from --out")
    args = p.parse_args()
    out, source = Path(args.out), load(Path(args.source))
    records = load(out)
    if args.summary:
        print(summary(records, source))
        return 0

    llm = make_llm(args.llm, latency=0.01)
    if args.llm == "claude":  # same reason as in eval_fallback: slow networks need time to connect
        from anthropic import Timeout
        llm.client = llm.client.with_options(timeout=Timeout(600.0, connect=30.0))
    texts = {r["set"]: r for r in source if r["type"] == "texts"}
    notes = {n: approved_review(source, n)["issues"] for n in texts}

    def corrected(n: int) -> dict[str, str]:
        return {r["slot"]: r["output"] for r in records if r["type"] == "correction" and r["set"] == n}

    def run(jobs: list) -> bool:
        """Run jobs in parallel batches, saving each result. False = budget reached."""
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            for start in range(0, len(jobs), args.parallel):
                spent = sum(r["cost"] for r in records)
                if spent >= args.budget:
                    print(f"budget reached: ${spent:.2f} >= ${args.budget:.2f}; stopping")
                    return False
                error = None  # each job gets its own copy of the backend: the cost meter lives on it
                for f in as_completed([pool.submit(fn, copy.copy(llm)) for fn in jobs[start:start + args.parallel]]):
                    try:
                        rec = f.result()
                    except Exception as e:  # keep the rest of the batch: it is already paid
                        error = e
                        continue
                    append(out, rec)
                    records.append(rec)
                    print(f"{rec['type']} set {rec['set']} {rec.get('slot') or '#' + str(rec['i'])}: "
                          f"{rec.get('scores', 'done')}, ${rec['cost']:.3f}", flush=True)
                if error:
                    raise error
        return True

    ok = all(run([lambda b, n=n, k=k: correct(b, texts[n], notes[n], k, corrected(n))
                  for n in texts if k not in corrected(n)]) for k in SLOTS)
    if ok:
        done = {(r["type"], r["set"], r["i"]) for r in records if r["type"] != "correction"}
        new = {n: corrected(n) for n in texts}
        after = {n: {**t, "sections": [{**s, "output": new[n][k]} for k, s in zip(SLOTS, t["sections"])]}
                 for n, t in texts.items()}
        jobs = []
        for i in range(1, args.repeats + 1):  # one repeat of everything before the next
            jobs += [lambda b, n=n, i=i: check(b, texts[n], notes[n], new[n], i)
                     for n in texts if ("check", n, i) not in done]
            jobs += [lambda b, n=n, i=i: review(b, after[n], "full", i)
                     for n in texts if ("review", n, i) not in done]
        run(jobs)
    print(summary(records, source))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
