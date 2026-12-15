"""CLI: python -m pipeline --scenario all"""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .llm import make_llm
from .scenarios import DEFAULT_TASK, SCENARIOS, Outcome, run_scenario
from .usage import AgentUsage, total


AGENT_ORDER = ["planner", "worker-1", "worker-2", "worker-3", "fallback-worker", "judge"]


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


def show(console: Console, out: Outcome, show_report: bool) -> None:
    sc = out.scenario
    calls = fmt_calls(out.calls)
    console.print(f"\n[bold]calls per agent:[/bold] {calls}   [bold]wall time:[/bold] {out.elapsed:.2f}s")
    if out.usage:
        console.print(f"[bold]tokens and est. cost (list prices):[/bold] {fmt_usage(out.usage)}")
    if out.crashed:
        console.print(f"[red]crashed on first run:[/red] {out.crash_error}")
    v = (out.state or {}).get("verdict")
    if v:
        color = {"approve": "green", "approve_unreviewed": "yellow", "approve_degraded": "yellow",
                 "reject": "red"}.get(v["decision"], "white")
        console.print(f"[bold]final verdict:[/bold] [{color}]{v['decision'].upper()}[/{color}] "
                      f"after {v['round']} judge round(s); scores={v['scores']}")
    console.print(f"[bold]lesson:[/bold] {sc.lesson}")
    if show_report and out.state and out.state.get("final_report"):
        console.print(Panel(out.state["final_report"], title="final report", expand=False))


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
    args = p.parse_args(argv)

    # Plain ASCII-safe output even on legacy Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    console = Console()
    llm = make_llm(args.llm, latency=args.latency)
    console.print(f"[dim]LLM backend: {llm.name}[/dim]")

    keys = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    outcomes = []
    for i, key in enumerate(keys, 1):
        sc = SCENARIOS[key]
        if args.human and sc.human_answers:
            sc = replace(sc, human_answers=[args.human])
        console.rule(f"[bold]{i}/{len(keys)}  {sc.title}[/bold]  ({key})")
        console.print(f"[italic]{sc.story}[/italic]\n")
        out = run_scenario(sc, llm, task=args.task, console=console)
        show(console, out, args.report)
        outcomes.append(out)

    if len(outcomes) > 1:
        paid = any(o.usage for o in outcomes)
        t = Table(title="Summary: what happens when one agent fails")
        cols = ["scenario", "crashed?", "final verdict", "calls per agent", "time"]
        for col in cols + (["tokens", "est. cost"] if paid else []):
            t.add_column(col)
        for o in outcomes:
            stopped = "yes -> resumed" if o.crashed else (f"paused -> {', '.join(o.answers)}" if o.answers else "no")
            row = [o.scenario.key, stopped, o.decision or "-",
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
