"""Sixteen failure scenarios, each a different answer to "what happens when one agent fails?"."""

from __future__ import annotations

import time
import uuid
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Optional

from langgraph.types import Command
from rich.console import Console

from .agents import Deps, Resilience
from .breaker import CircuitBreaker, ManualClock
from .faults import Fault, FaultInjector
from .graph import build_graph
from .llm import LLM
from .trace import Event, Tracer
from .usage import AgentUsage, UsageMeter

DEFAULT_TASK = "Adopt AI agents in a 50-person logistics company"

NAIVE = Resilience(retry=False, isolate=False, recover=False)


@dataclass
class Scenario:
    key: str
    title: str
    story: str
    lesson: str
    faults: dict[str, Fault] = field(default_factory=dict)
    resilience: Resilience = field(default_factory=Resilience)
    fix_and_resume: Optional[str] = None  # agent to "repair" before resuming a crashed run
    human_answers: list[str] = field(default_factory=list)  # scripted answers to human_review pauses
    expect: str = "approve"
    runs: int = 1  # >1: the same graph serves this many runs in a row (state shared: the breaker)
    heal_before_run: Optional[int] = None  # every simulated backend is fixed before this run


SCENARIOS: dict[str, Scenario] = {s.key: s for s in [
    Scenario(
        key="happy",
        title="Happy path",
        story="No faults. Three workers run in parallel, the judge approves.",
        lesson="Wall time of the worker phase ~= the slowest worker, not the sum.",
    ),
    Scenario(
        key="transient",
        title="Transient failure -> RetryPolicy",
        story="worker-2 hits a simulated HTTP 429 twice, then succeeds on attempt 3.",
        lesson="RetryPolicy re-runs only the failing branch; worker-1 and worker-3 run exactly once.",
        faults={"worker-2": Fault("transient", times=2)},
    ),
    Scenario(
        key="crash",
        title="Unhandled crash -> checkpoint -> resume",
        story="worker-2's tool backend is down and nothing catches the error (naive graph).",
        lesson="The superstep is transactional: invoke() raises and the judge never runs. "
               "The checkpointer kept worker-1/worker-3's writes, so after the fix a resume "
               "re-runs ONLY worker-2.",
        faults={"worker-2": Fault("permanent")},
        resilience=NAIVE,
        fix_and_resume="worker-2",
    ),
    Scenario(
        key="recover",
        title="Permanent failure -> isolation -> fallback worker",
        story="Same broken worker-2, but the node catches the error and returns a failure record.",
        lesson="The run keeps going; the judge spots the gap and re-dispatches that one subtask "
               "to a fallback worker. Final answer is complete.",
        faults={"worker-2": Fault("permanent")},
    ),
    Scenario(
        key="bad_output",
        title="Silent failure -> judge catches bad output",
        story="worker-3 'succeeds' but returns an off-topic non-answer. Nothing raises.",
        lesson="Retries and try/except can't see this. Only the judge's quality gate catches it "
               "and sends the subtask back with feedback.",
        faults={"worker-3": Fault("bad_output")},
    ),
    Scenario(
        key="degraded",
        title="Fallback also fails -> degraded answer",
        story="worker-2 fails and the fallback worker fails too.",
        lesson="The judge accepts 2/3 and names the missing section explicitly instead of "
               "pretending the answer is complete.",
        faults={"worker-2": Fault("permanent"), "fallback-worker": Fault("permanent")},
        expect="approve_degraded",
    ),
    Scenario(
        key="reject",
        title="Too many failures -> reject",
        story="worker-1 and worker-2 fail, and so does every fallback attempt.",
        lesson="Below the minimum of 2 usable results the judge rejects instead of shipping a stub.",
        faults={"worker-1": Fault("permanent"), "worker-2": Fault("permanent"),
                "fallback-worker": Fault("permanent")},
        expect="reject",
    ),
    Scenario(
        key="retries_exhausted",
        title="Transient failure that never clears -> retries exhausted -> fallback",
        story="worker-2 is rate limited on every attempt, so RetryPolicy runs out after 3 tries.",
        lesson="Without a cap on retries this would end like 'crash'. The node knows its attempt "
               "number, turns the last failure into a failure record, and the fallback worker covers it.",
        faults={"worker-2": Fault("transient")},
    ),
    Scenario(
        key="planner_down",
        title="Planner fails -> template plan",
        story="The planner's model call fails permanently before any work exists.",
        lesson="There is nothing to degrade to yet, so the planner falls back to a built-in template "
               "plan. The run completes and the report says the plan was not tailored.",
        faults={"planner": Fault("permanent")},
    ),
    Scenario(
        key="judge_down",
        title="Judge fails -> rule-based checks, verdict marked unreviewed",
        story="The LLM judge fails on every round, and worker-3 also returns junk.",
        lesson="Rule-based checks still catch missing and junk output and trigger the fallback "
               "worker, but they can't judge quality, so the run ends APPROVE_UNREVIEWED, not APPROVE.",
        faults={"judge": Fault("permanent"), "worker-3": Fault("bad_output")},
        expect="approve_unreviewed",
    ),
    Scenario(
        key="inconsistent",
        title="Plausible but generic output -> sections checked against each other",
        story="worker-3 writes a fluent plan full of placeholders ([Use Case A], [Tool X]) that "
              "ignores what workers 1 and 2 chose. Nothing raises. Claude did this unprompted.",
        lesson="Parallel workers can't see each other, so the judge reviews the sections against "
               "each other, and the fallback worker gets the sections that passed as context: "
               "its redo builds on them instead of guessing again. Several redos run one at a "
               "time, so each also sees the ones before it.",
        faults={"worker-3": Fault("generic_output")},
    ),
    Scenario(
        key="hung",
        title="Hung worker -> deadline, abandon, fall back",
        story="worker-3's call never returns: no error, no answer. Each worker call has a 2 s "
              "deadline (90 s on Claude); worker-3 misses it on every attempt.",
        lesson="A hang raises nothing, so retries and error handling never fire: without a "
               "deadline the judge waits forever, because it runs only after every parallel "
               "branch is done. A deadline turns the hang into a timeout, which is retried once "
               "(errors get 3 attempts: a hang rarely clears on retry, and each one waits the "
               "full deadline) and then handed to the fallback worker like any other failure.",
        faults={"worker-3": Fault("hang")},
        resilience=Resilience(worker_timeout=2.0),
    ),
    Scenario(
        key="human",
        title="Judge would reject -> pause for a person -> retry",
        story="worker-1 and worker-2 fail, and so does the fallback's first attempt: 1 of 3 usable, "
              "so the judge would reject. Instead the run pauses with interrupt() and asks a "
              "person: retry, accept or cancel. The scripted answer is 'retry'.",
        lesson="Shipping less than asked, or nothing, is a business call, not the model's. "
               "interrupt() saves the run in the checkpoint and waits; the answer resumes it on "
               "the same thread, and only the gaps run again.",
        faults={"worker-1": Fault("permanent"), "worker-2": Fault("permanent"),
                "fallback-worker": Fault("permanent", times=1)},
        resilience=Resilience(human_review=True),
        human_answers=["retry"],
    ),
    Scenario(
        key="breaker",
        title="Backend down across runs -> circuit breaker",
        story="worker-2's backend is down for four runs in a row and fails every call (a transient "
              "error, so each run retries it 3 times). Run 5 comes after the backend is back. "
              "Time between runs is a simulated clock.",
        lesson="Retries help one call; a circuit breaker helps the next runs. After 2 runs in a row "
               "failed, the breaker stops calling the dead backend: runs 3-4 skip worker-2 and go "
               "straight to the fallback. After the cooldown, one probe call with no retries finds it "
               "back up, and the breaker closes. worker-2: 7 calls instead of 13.",
        faults={"worker-2": Fault("transient")},
        resilience=Resilience(breaker=True),
        runs=5,
        heal_before_run=5,
    ),
    Scenario(
        key="flawed",
        title="Approved with a wrong figure -> the judge's note reaches the reader",
        story="worker-3 writes a good section with one mistake: a payback of 7.6 months that ignores "
              "the running cost listed in the same paragraph (about 11 months). Nothing raises, and "
              "the judge spots it but still scores the section 7/10, above the bar.",
        lesson="A quality gate turns a review into pass or fail, and a pass used to drop what the "
               "judge had found: the report just said 'approved'. Now the notes on approved sections "
               "are printed above their text, and the verdict line points to them.",
        faults={"worker-3": Fault("flawed_output")},
    ),
    Scenario(
        key="corrected",
        title="Approved with a wrong figure -> a corrector fixes it from the judge's notes",
        story="Same section as in 'flawed', scored 7/10. This time a corrector gets the approved "
              "sections that scored below 8, with the judge's notes, and rewrites them.",
        lesson="The judge already said what is wrong, so one more call can fix it. But nobody reviews "
               "the new text, so the report says it was rewritten and keeps the notes. And a fix must not "
               "cost an answer that passed: if the corrector fails, the approved text stays.",
        faults={"worker-3": Fault("flawed_output")},
        resilience=Resilience(correct_below=8),
    ),
]}


@dataclass
class Outcome:
    scenario: Scenario
    state: Optional[dict]
    calls: dict[str, int]
    elapsed: float
    events: list[Event]
    crashed: bool = False
    crash_error: Optional[str] = None
    tasks_at_crash: list[tuple[str, str]] = field(default_factory=list)  # (task name, status)
    usage: dict[str, AgentUsage] = field(default_factory=dict)  # real model calls only
    answers: list[str] = field(default_factory=list)  # what the person answered, in order
    paused: bool = False  # still waiting for a person when the run returned
    thread_id: str = ""  # the run's id in the checkpointer: what --resume takes
    runs: list[dict[str, int]] = field(default_factory=list)  # calls per agent, per run (series)

    @property
    def stopped(self) -> bool:
        """Crashed and left in the checkpoint, not resumed in this process."""
        return self.crashed and self.state is None

    @property
    def decision(self) -> Optional[str]:
        return (self.state or {}).get("verdict", {}).get("decision")


def describe_tasks(snap) -> list[tuple[str, str]]:
    """The tasks of the step a run stopped in, and what the checkpoint holds for each."""
    out = []
    for t in snap.tasks:
        # Send tasks have path ("__pregel_push", index, ...); index i is worker-(i+1).
        label = t.name
        if t.name == "worker" and t.path and t.path[0] == "__pregel_push":
            label = f"worker[worker-{t.path[1] + 1}]"
        status = "FAILED" if t.error else ("done, writes saved" if t.result is not None else "pending")
        out.append((label, status))
    return out


def run_scenario(sc: Scenario, llm: LLM, task: str = DEFAULT_TASK,
                 console: Optional[Console] = None, quiet: bool = False,
                 checkpointer=None, answers: Optional[list[str]] = None,
                 resume_after_crash: bool = True) -> Outcome:
    """Run one scenario. By default everything happens in this process: a crash is fixed and
    resumed, and a pause gets the scenario's scripted answers. With a durable ``checkpointer``
    and ``resume_after_crash=False`` / ``answers=[]`` the run is left stopped or paused in the
    checkpoint instead, for ``resume_run`` (another process) to pick up."""
    if sc.runs > 1:
        return run_series(sc, llm, task, console, quiet, checkpointer)
    faults = FaultInjector(faults={k: replace(v) for k, v in sc.faults.items()})  # fresh copy
    tracer = Tracer(console=console, quiet=quiet)
    meter = UsageMeter()
    llm.meter = meter  # scenarios run one at a time, so one meter per run is safe
    graph = build_graph(Deps(llm=llm, faults=faults, trace=tracer, resilience=sc.resilience,
                             meter=meter), checkpointer=checkpointer)
    thread_id = f"{sc.key}-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    crashed, crash_error, tasks_at_crash = False, None, []
    t0 = time.perf_counter()
    tracer.reset_clock()
    try:
        state = graph.invoke({"task": task}, config)
    except Exception as e:
        crashed, crash_error = True, f"{type(e).__name__}: {e}"
        tracer("runtime", f"graph.invoke() raised {crash_error}")
        snap = graph.get_state(config)
        tasks_at_crash = describe_tasks(snap)
        tracer("runtime", "checkpoint after crash: " + "; ".join(f"{n}: {s}" for n, s in tasks_at_crash))
        tracer("runtime", f"judge ran? {'verdict' in snap.values}. next={snap.next}")
        if sc.fix_and_resume is None or not resume_after_crash:
            return Outcome(sc, None, dict(faults.calls), time.perf_counter() - t0, tracer.events,
                           crashed, crash_error, tasks_at_crash, meter.snapshot(), thread_id=thread_id)
        faults.clear(sc.fix_and_resume)
        tracer("operator", f"backend for {sc.fix_and_resume} fixed -> graph.invoke(None, same thread) to resume")
        state = graph.invoke(None, config)

    scripted = sc.human_answers if answers is None else answers
    state, given, paused = answer_pauses(graph, config, state, scripted, tracer)
    return Outcome(sc, state, dict(faults.calls), time.perf_counter() - t0, tracer.events,
                   crashed, crash_error, tasks_at_crash, meter.snapshot(), given, paused, thread_id)


def run_series(sc: Scenario, llm: LLM, task: str = DEFAULT_TASK,
               console: Optional[Console] = None, quiet: bool = False,
               checkpointer=None) -> Outcome:
    """Run one graph ``sc.runs`` times in a row, as a service would serve requests. Each run
    is its own thread, but the circuit breaker is shared, so what run 2 learned changes run 3.
    The breaker reads a simulated clock, so its cooldown passes without waiting."""
    res = sc.resilience
    faults = FaultInjector(faults={k: replace(v) for k, v in sc.faults.items()})
    tracer = Tracer(console=console, quiet=quiet)
    meter = UsageMeter()
    llm.meter = meter
    clock = ManualClock()
    breaker = CircuitBreaker(res.breaker_threshold, res.breaker_cooldown, clock=clock)
    graph = build_graph(Deps(llm=llm, faults=faults, trace=tracer, resilience=res, meter=meter,
                             breaker=breaker), checkpointer=checkpointer)
    per_run: list[dict[str, int]] = []
    state, thread_id = None, ""
    t0 = time.perf_counter()
    tracer.reset_clock()
    for i in range(1, sc.runs + 1):
        if i > 1:
            # Runs come a second apart; the last one comes after a full cooldown, so it probes.
            gap = res.breaker_cooldown if i == sc.runs else 1.0
            clock.advance(gap)
            tracer("operator", f"{gap:g}s later (simulated clock)")
        if i == sc.heal_before_run:
            for agent in list(faults.faults):
                faults.clear(agent)
            tracer("operator", "the backend is back up")
        thread_id = f"{sc.key}-{uuid.uuid4().hex[:8]}"
        tracer("runtime", f"=== run {i}/{sc.runs} (thread {thread_id}) ===")
        before = Counter(faults.calls)
        state = graph.invoke({"task": task}, {"configurable": {"thread_id": thread_id}})
        per_run.append(dict(Counter(faults.calls) - before))
    return Outcome(sc, state, dict(faults.calls), time.perf_counter() - t0, tracer.events,
                   usage=meter.snapshot(), thread_id=thread_id, runs=per_run)


def resume_run(thread_id: str, llm: LLM, checkpointer, answer: Optional[str] = None,
               console: Optional[Console] = None, quiet: bool = False,
               correct_below: Optional[int] = None) -> Outcome:
    """Pick up a run that another process left stopped (crash) or paused (waiting for a person).

    Nothing of the first process survives except the checkpoint: the graph, the agents and the
    fault injector are new. Time has passed, so every simulated backend is back up; the call
    counts show which agents this process actually had to run."""
    key = thread_id.rsplit("-", 1)[0]
    if key not in SCENARIOS:
        raise ValueError(f"'{thread_id}' is not a run id from this demo (expected <scenario>-<id>)")
    sc = SCENARIOS[key]
    if correct_below is not None:
        sc = replace(sc, resilience=replace(sc.resilience, correct_below=correct_below))
    faults = FaultInjector()
    tracer = Tracer(console=console, quiet=quiet)
    meter = UsageMeter()
    llm.meter = meter
    graph = build_graph(Deps(llm=llm, faults=faults, trace=tracer, resilience=sc.resilience,
                             meter=meter), checkpointer=checkpointer)
    config = {"configurable": {"thread_id": thread_id}}
    snap = graph.get_state(config)
    if not snap.values:
        raise ValueError(f"no run '{thread_id}' in this database")

    t0 = time.perf_counter()
    tracer.reset_clock()
    pending = [i for t in snap.tasks for i in t.interrupts]
    given: list[str] = []
    state = snap.values
    if not snap.next:
        tracer("runtime", "this run already finished; nothing to resume")
    elif pending and answer is None:
        pass  # answer_pauses below reports the open question and leaves it paused
    elif pending:
        given.append(answer)
        tracer("human", f"answers {answer!r} -> graph.invoke(Command(resume={answer!r}), same thread)")
        state = graph.invoke(Command(resume=answer), config)
    else:
        saved = describe_tasks(snap)
        tracer("runtime", "loaded from the checkpoint: " + "; ".join(f"{n}: {s}" for n, s in saved))
        tracer("runtime", f"next={snap.next} -> graph.invoke(None, same thread) re-runs only what didn't finish")
        state = graph.invoke(None, config)
    state, more, paused = answer_pauses(graph, config, state, [], tracer)
    return Outcome(sc, state, dict(faults.calls), time.perf_counter() - t0, tracer.events,
                   answers=given + more, paused=paused, thread_id=thread_id, usage=meter.snapshot())


def answer_pauses(graph, config, state, scripted: list[str], tracer: Tracer):
    """While the run is paused at interrupt(), give it the next scripted answer.

    With no answer left the run stays paused in the checkpoint: a person can still resume it
    later with ``graph.invoke(Command(resume=...), same config)``."""
    todo, given = list(scripted), []
    while True:
        pending = [i for t in graph.get_state(config).tasks for i in t.interrupts]
        if not pending:
            return state, given, False
        tracer("runtime", f"PAUSED, waiting for a person: {pending[0].value['question']}")
        if not todo:
            tracer("runtime", "no answer given -> the run stays paused in the checkpoint")
            return state, given, True
        answer = todo.pop(0)
        given.append(answer)
        tracer("human", f"answers {answer!r} -> graph.invoke(Command(resume={answer!r}), same thread)")
        state = graph.invoke(Command(resume=answer), config)
