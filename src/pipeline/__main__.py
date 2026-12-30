"""CLI: python -m pipeline --scenario all"""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from .llm import make_llm
from .graph import sqlite_checkpointer
from .scenarios import DEFAULT_TASK, SCENARIOS, Outcome, resume_run, run_scenario
from .usage import AgentUsage, total


AGENT_ORDER = ["planner", "worker-1", "worker-2", "worker-3", "fallback-worker", "judge", "corrector"]


def fmt_calls(calls: dict[str, int]) -> str:
    keys = sorted(calls, key=lambda k: AGENT_ORDER.index(k) if k in AGENT_ORDER else len(AGENT_ORDER))
    return ", ".join(f"{k}={calls[k]}" for k in keys) or "-"


def k(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def fmt_cost(u: AgentUsage) -> str:
    return f"${u.cost:.3f}" + ("+" if u.unpriced else "")  # "+": a model with no known price ran


def fmt_usage(usage: dict[str, AgentUsage]) -> str:
    keys = sorted(usage, key=lambda a: AGENT_ORDER.index(a) if a in AGENT_ORDER else len(AGENT_ORDER))
    parts = [f"{a} {k(u.input_tokens)} in / {k(u.output_tokens)} out {fmt_cost(u)}" for a in keys
             for u in [usage[a]]]
    t = total(usage)
    return "; ".join(parts) + f"   [bold]total:[/bold] {k(t.tokens)} tokens, {fmt_cost(t)}"


def fmt_verdict(v: dict) -> str:
    """The decision, plus how many approved sections carry notes from the judge."""
    n, fixed = len(v.get("flagged", [])), len(v.get("corrected", []))
    notes = f"notes on {n} section{'s' if n > 1 else ''}" + (f", {fixed} corrected" if fixed else "")
    return v["decision"].upper() + (f" ({notes})" if n else "")


def show(console: Console, out: Outcome, show_report: bool) -> None:
    sc = out.scenario
    calls = fmt_calls(out.calls)
    console.print(f"\n[bold]calls per agent:[/bold] {calls}   [bold]wall time:[/bold] {out.elapsed:.2f}s")
    if out.usage:
        console.print(f"[bold]tokens and est. cost (list prices):[/bold] {fmt_usage(out.usage)}")
    if out.runs:
        for i, calls in enumerate(out.runs, start=1):
            console.print(f"  run {i}: {fmt_calls(calls)}")
    if out.crashed:
        console.print(f"[red]crashed on first run:[/red] {out.crash_error}")
    v = (out.state or {}).get("verdict")
    if v:
        color = {"approve": "green", "approve_unreviewed": "yellow", "approve_degraded": "yellow",
                 "reject": "red"}.get(v["decision"], "white")
        label = "judge's verdict so far (paused, a person decides)" if out.paused else "final verdict"
        console.print(f"[bold]{label}:[/bold] [{color}]{fmt_verdict(v)}[/{color}] "
                      f"after {v['round']} judge round(s); scores={v['scores']}")
    console.print(f"[bold]lesson:[/bold] {sc.lesson}")
    if show_report and out.state and out.state.get("final_report"):
        console.print(Panel(escape(out.state["final_report"]), title="final report", expand=False))


def hint(console: Console, out: Outcome, db: str | None) -> None:
    """After a run left in the checkpoint file, print the command that picks it up."""
    if not db or not (out.stopped or out.paused):
        return
    cmd = f"python -m pipeline --db {db} --resume {out.thread_id}"
    if out.paused:
        cmd += " --human retry   (or accept / cancel)"
    why = "waiting for a person" if out.paused else "stopped by the crash"
    console.print(f"[bold]saved in {db}, {why}.[/bold] Resume it from any new process with:\n  {cmd}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m pipeline",
                                description="Planner -> 3 parallel workers -> judge, with failure scenarios.")
    p.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    p.add_argument("--llm", default="auto", choices=["auto", "stub", "claude"],
                   help="auto = Claude if ANTHROPIC_API_KEY is set, otherwise the offline stub")
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--latency", type=float, default=0.5, help="stub worker latency in seconds")
    p.add_argument("--report", action="store_true", help="print the final report of each run")
    p.add_argument("--human", choices=["retry", "accept", "cancel"],
                   help="your answer when a run pauses for a person (scenario 'human')")
    p.add_argument("--correct-below", type=int, metavar="SCORE",
                   help="rewrite approved sections that scored below SCORE, using the judge's notes "
                        "(off by default; 8 is the value suggested in docs/measurements.md)")
    p.add_argument("--db", help="keep checkpoints in this SQLite file: a crashed or paused run is "
                                "left there, to be resumed by another process with --resume")
    p.add_argument("--resume", metavar="RUN_ID", help="resume a run saved with --db (needs --db)")
    args = p.parse_args(argv)
    if args.resume and not args.db:
        p.error("--resume needs --db, the file the run was saved in")

    # Plain ASCII-safe output even on legacy Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    console = Console()
    llm = make_llm(args.llm, latency=args.latency)
    console.print(f"[dim]LLM backend: {llm.name}[/dim]")

    checkpointer = sqlite_checkpointer(args.db) if args.db else None
    if args.resume:
        console.rule(f"[bold]resume {args.resume}[/bold]  (new process, checkpoints from {args.db})")
        try:
            out = resume_run(args.resume, llm, checkpointer, answer=args.human, console=console,
                             correct_below=args.correct_below)
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            return 2
        show(console, out, args.report)
        hint(console, out, args.db)
        return 0

    keys = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    outcomes = []
    for i, key in enumerate(keys, 1):
        sc = SCENARIOS[key]
        if args.human and sc.human_answers:
            sc = replace(sc, human_answers=[args.human])
        if args.correct_below is not None:
            sc = replace(sc, resilience=replace(sc.resilience, correct_below=args.correct_below))
        console.rule(f"[bold]{i}/{len(keys)}  {sc.title}[/bold]  ({key})")
        console.print(f"[italic]{sc.story}[/italic]\n")
        if checkpointer is None:
            out = run_scenario(sc, llm, task=args.task, console=console)
        else:  # leave crashes and pauses in the file, for another process to resume
            out = run_scenario(sc, llm, task=args.task, console=console, checkpointer=checkpointer,
                               answers=[args.human] if args.human else [], resume_after_crash=False)
        show(console, out, args.report)
        hint(console, out, args.db)
        outcomes.append(out)

    if len(outcomes) > 1:
        paid = any(o.usage for o in outcomes)
        t = Table(title="Summary: what happens when one agent fails")
        cols = ["scenario", "crashed?", "final verdict", "calls per agent", "time"]
        for col in cols + (["tokens", "est. cost"] if paid else []):
            t.add_column(col)
        for o in outcomes:
            stopped = ("yes -> saved" if o.stopped else "yes -> resumed") if o.crashed else (
                f"paused -> {', '.join(o.answers)}" if o.answers else ("paused, saved" if o.paused else "no"))
            row = [o.scenario.key, stopped, fmt_verdict(o.state["verdict"]).lower() if o.decision else "-",
                   fmt_calls(o.calls), f"{o.elapsed:.2f}s"]
            if paid:
                u = total(o.usage)
                row += [k(u.tokens), fmt_cost(u)]
            t.add_row(*row)
        console.print()
        console.print(t)
        if paid:
            grand = total({o.scenario.key: total(o.usage) for o in outcomes})
            console.print(f"[bold]all scenarios:[/bold] {k(grand.tokens)} tokens, est. {fmt_cost(grand)} "
                          "at list prices (your Console has the billed amount)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
