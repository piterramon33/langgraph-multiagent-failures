"""The agent roles: planner, worker (x3, in parallel), fallback worker, judge, and an optional
corrector that fixes what the judge noted in sections it approved.

Every role follows the same failure rules, so no single agent can take the run down:

* transient error, retries left      -> re-raise; LangGraph's RetryPolicy re-runs that node only
* transient error, retries exhausted -> treat like a permanent error (below)
* permanent error                    -> fall back: failure record (worker), template plan
                                        (planner), rule-based checks (judge), the text that was
                                        already approved (corrector)

With ``Resilience.isolate=False`` (the naive graph) every error propagates instead.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.types import Send, interrupt

from .breaker import CircuitBreaker
from .faults import AgentTimeoutError, FaultInjector, PermanentAgentError, TransientAgentError
from .llm import FLAWED_OUTPUT, LLM, rule_based_review, template_plan
from .state import PipelineState, Section, SubTask, Verdict, WorkerInput, WorkerResult
from .trace import Tracer
from .usage import UsageMeter

# Output written by a worker whose fault mode is "bad_output": the call succeeds,
# nothing raises, and only the judge can tell the answer is useless.
BAD_OUTPUT = "As an AI, I cannot help with that. Lorem ipsum dolor sit amet."

# Output for "generic_output": fluent, on-topic, and useless, because it is a template that
# ignores what the other workers chose. The Claude happy-path run produced this unprompted.
GENERIC_OUTPUT = (
    "Rollout plan: phase 1 pilots [Use Case A] with [Tool X] in one depot. Phase 2 expands to "
    "[Use Case B/C] across sites. Success is tracked with [KPI 1] and [KPI 2], reviewed monthly "
    "by a steering group, with training for every affected team before go-live."
)


@dataclass
class Resilience:
    """Which defenses are switched on. The scenarios flip these to compare architectures."""

    retry: bool = True  # LangGraph RetryPolicy on every node (transient errors)
    isolate: bool = True  # catch errors inside the node and fall back instead of crashing
    recover: bool = True  # judge may send failed / low-quality subtasks to a fallback worker
    max_attempts: int = 3  # RetryPolicy attempts, including the first
    # Attempts for a call that missed its deadline. Fewer than for errors: an error is often a
    # blip, but a backend that hung once usually hangs again, and every retry waits the full
    # deadline (90 s on Claude). The default 2 allows one retry for a one-off network stall.
    timeout_attempts: int = 2
    max_rounds: int = 2  # judge rounds (1 = no recovery round)
    pass_score: int = 6  # judge score below this means "redo"
    min_usable: int = 2  # fewest good results for a degraded-but-accepted answer
    human_review: bool = False  # pause for a person instead of ending on approve_degraded / reject
    # Deadline for one worker call, in seconds. None = wait as long as it takes: a hung worker
    # then holds up its whole superstep, because the judge only runs once every branch is done.
    # A backend can raise it (``LLM.min_timeout``): real model calls are slower than the stub.
    worker_timeout: Optional[float] = None
    # Circuit breaker per worker backend, shared by every run of the graph: after
    # ``breaker_threshold`` failed runs in a row, skip that worker's calls for
    # ``breaker_cooldown`` seconds, then let one probe call through.
    breaker: bool = False
    breaker_threshold: int = 2
    breaker_cooldown: float = 30.0
    # Last pass: rewrite approved sections that scored below this and carry notes from the judge.
    # None = off, the notes are only shown. Off by default: it fixes most of the errors that
    # matter, but costs a call per section, makes the text longer, and nobody reviews the result.
    correct_below: Optional[int] = None


def call_with_deadline(fn, timeout: float, abandon: threading.Event, who: str):
    """Run ``fn`` in a daemon thread and stop waiting after ``timeout`` seconds.

    Python can't kill a thread, so a late call is *abandoned*: ``abandon`` is set so a call
    that checks it can stop, and nothing it returns afterwards is used. That is why the backend
    gets the deadline too: ClaudeLLM makes it the SDK's request timeout, so the SDK closes the
    connection itself, and this thread only waits a little longer as a backstop."""
    box: dict = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as e:  # handed back to the node below
            box["error"] = e

    t = threading.Thread(target=target, daemon=True, name=f"{who}-call")
    t.start()
    t.join(timeout)
    if t.is_alive():
        abandon.set()
        raise AgentTimeoutError(f"{who}: no answer after {timeout:g}s, call abandoned")
    if "error" in box:
        raise box["error"]
    return box["value"]


@dataclass
class Deps:
    llm: LLM
    faults: FaultInjector
    trace: Tracer
    resilience: Resilience
    meter: UsageMeter = field(default_factory=UsageMeter)
    # Shared across runs, unlike everything else per run. None = make one if resilience.breaker.
    breaker: Optional[CircuitBreaker] = None


def make_nodes(d: Deps):
    llm, faults, trace, res, meter = d.llm, d.faults, d.trace, d.resilience, d.meter
    breaker = None
    if res.breaker:
        breaker = d.breaker or CircuitBreaker(res.breaker_threshold, res.breaker_cooldown)
    timeout = res.worker_timeout
    if timeout is not None:
        timeout = max(timeout, getattr(llm, "min_timeout", 0.0))
    # Extra wait before the backstop abandons a call, so a backend that times out its own
    # request (and closes the connection) always gets there first.
    grace = getattr(llm, "timeout_grace", 0.0)

    def retry_or_fall_back(agent: str, err: TransientAgentError, attempt: int) -> bool:
        """For a transient error: True = re-raise (RetryPolicy retries, or the run crashes),
        False = retries are used up and the caller should fall back."""
        limit = res.timeout_attempts if isinstance(err, AgentTimeoutError) else res.max_attempts
        if res.retry and attempt < limit:
            trace(agent, f"FAIL (transient) {err} -> raising so RetryPolicy retries this node only")
            return True
        if not res.isolate:
            why = "retries exhausted" if res.retry else "no retry policy"
            trace(agent, f"FAIL (transient) {err} -> {why}, error propagates")
            return True
        kind = " (timeouts get fewer)" if isinstance(err, AgentTimeoutError) else ""
        trace(agent, f"FAIL (transient) {err} -> retries exhausted after {attempt} attempt(s){kind}, falling back")
        return False

    def run_of(config: RunnableConfig) -> str:
        return str((config or {}).get("configurable", {}).get("thread_id", ""))

    def crash(agent: str, err: Exception) -> None:
        trace(agent, f"CRASH {err} -> unhandled, the run aborts")

    def call_model(agent: str, fault: Optional[str], fn):
        """Call the backend for ``agent``: metered, under the deadline if there is one."""
        abandon = threading.Event()

        def call():
            if fault == "hang":  # simulated: blocks, then answers as if nothing happened
                if abandon.wait(faults.faults[agent].hang_seconds):
                    return ""  # abandoned by the deadline; the node has moved on
            with meter.agent(agent):  # usage is attributed per thread, so enter it here
                return fn()

        return call() if timeout is None else call_with_deadline(call, timeout + grace, abandon, agent)

    # -- planner -------------------------------------------------------------
    def planner(state: PipelineState, config: RunnableConfig) -> dict:
        task = state["task"]
        attempt, fault = faults.check("planner", "plan", run_of(config))
        trace("planner", f"planning task: {task!r} (attempt {attempt})")
        source = "llm"
        try:
            if fault in ("transient", "permanent"):
                faults.raise_for("planner", fault, attempt)
            with meter.agent("planner"):
                plan = llm.plan(task)
        except TransientAgentError as e:
            if retry_or_fall_back("planner", e, attempt):
                raise
            plan, source = template_plan(task), "template"
        except Exception as e:
            if not res.isolate:
                crash("planner", e)
                raise
            trace("planner", f"FAIL (permanent) {e} -> falling back to the built-in template plan")
            plan, source = template_plan(task), "template"
        trace("planner", f"subtasks ({source}) -> " + ", ".join(s.id for s in plan.subtasks))
        return {"subtasks": plan.subtasks, "round": 1, "plan_source": source}

    def fan_out(state: PipelineState) -> list[Send]:
        """One ``Send`` per subtask: LangGraph runs them in the same superstep, in parallel."""
        return [
            Send("worker", WorkerInput(task=state["task"], subtask=st, worker=f"worker-{i}",
                                       round=1, feedback=None, context=None))
            for i, st in enumerate(state["subtasks"], start=1)
        ]

    # -- worker (shared by the 3 parallel workers and the fallback worker) ---
    def run_worker(inp: WorkerInput, config: RunnableConfig) -> dict:
        name, st = inp["worker"], inp["subtask"]

        def failure(err) -> dict:
            return {"results": [WorkerResult(subtask_id=st.id, worker=name, status="failed",
                                             output="", error=str(err), round=inp["round"])]}

        # Before faults.check: a skipped call never reaches the backend, so it isn't counted.
        gate = breaker.before_call(name) if breaker else "closed"
        if gate == "open":
            why = (f"breaker OPEN: {name}'s backend failed {breaker.failures(name)} runs in a row; "
                   f"call skipped, next probe in {breaker.remaining(name):.0f}s")
            trace(name, f"{why} -> failure record, no retries")
            return failure(why)  # returned, not raised: RetryPolicy must not retry it

        def tripped(err) -> None:
            """One failed outcome for the breaker: retries are used up, or the probe failed."""
            if breaker and breaker.record_failure(name):
                again = "again " if gate == "probe" else ""
                trace(name, f"breaker OPENS {again}for {name}: calls skipped for the next "
                            f"{breaker.cooldown:g}s")

        attempt, fault = faults.check(name, st.id, run_of(config))
        ctx = inp.get("context") or []
        given = f", given {len(ctx)} passed section(s) as context" if ctx else ""
        probe = ", breaker probe: one try, no retries" if gate == "probe" else ""
        trace(name, f"start '{st.id}' (attempt {attempt}{given}{probe})")

        try:
            if fault in ("transient", "permanent"):
                faults.raise_for(name, fault, attempt)
            if fault == "bad_output":
                output = BAD_OUTPUT
            elif fault == "generic_output":
                output = GENERIC_OUTPUT
            elif fault == "flawed_output":
                output = FLAWED_OUTPUT
            else:
                output = call_model(name, fault, lambda: llm.work(
                    inp["task"], st, inp["feedback"], ctx or None, timeout=timeout))
        except TransientAgentError as e:
            if gate == "probe":  # one try only: a retried probe would hammer a dead backend
                trace(name, f"FAIL (transient) {e} -> the probe failed")
                tripped(e)
                return failure(e)
            if retry_or_fall_back(name, e, attempt):
                raise
            tripped(e)
            return failure(e)
        except Exception as e:  # permanent errors, refusals, bugs
            if not res.isolate:
                trace(name, f"CRASH {e} -> unhandled, the whole superstep aborts")
                raise
            trace(name, f"FAIL (permanent) {e} -> isolated, returning a failure record")
            tripped(e)
            return failure(e)

        # The backend answered (even bad or generic output is an answer): reset the breaker.
        if breaker and breaker.record_success(name):
            trace(name, f"breaker CLOSED: the probe worked, {name}'s backend is back")
        trace(name, f"done '{st.id}' ({len(output)} chars)")
        return {"results": [WorkerResult(subtask_id=st.id, worker=name, status="ok",
                                         output=output, error=None, round=inp["round"])]}

    # -- judge ---------------------------------------------------------------
    def judge(state: PipelineState, config: RunnableConfig) -> dict:
        rnd = state["round"]
        subtasks: list[SubTask] = state["subtasks"]
        results = {r["subtask_id"]: r for r in state.get("results", [])}

        # 1. Hard failures: compare against the PLAN, not against what came back.
        #    A missing result is as much a failure as an explicit error record.
        failed = [s.id for s in subtasks if results.get(s.id, {}).get("status") != "ok"]
        ok = [results[s.id] for s in subtasks if s.id not in failed]
        trace("judge", f"round {rnd}: {len(ok)}/{len(subtasks)} usable results"
                       + (f"; failed: {failed}" if failed else ""))

        # 2. Soft failures: an LLM review of the results that did come back.
        #    If the LLM judge itself is down, fall back to rule-based checks.
        report, reviewed_by = None, "llm"
        if ok:
            attempt, fault = faults.check("judge", f"round-{rnd}", run_of(config))
            try:
                if fault in ("transient", "permanent"):
                    faults.raise_for("judge", fault, attempt)
                with meter.agent("judge"):
                    report = llm.judge(state["task"], subtasks, ok)
            except TransientAgentError as e:
                if retry_or_fall_back("judge", e, attempt):
                    raise
                report, reviewed_by = rule_based_review(ok), "rules"
            except Exception as e:
                if not res.isolate:
                    crash("judge", e)
                    raise
                trace("judge", f"FAIL (permanent) {e} -> falling back to rule-based checks; "
                               "the verdict will be marked UNREVIEWED")
                report, reviewed_by = rule_based_review(ok), "rules"

        scores = {s.subtask_id: s.score for s in (report.scores if report else [])}
        notes = {s.subtask_id: s.issues for s in (report.scores if report else []) if s.issues}
        for sid in failed:
            scores[sid] = 0
            err = results.get(sid, {}).get("error") or "no result returned"
            notes[sid] = f"Previous worker failed: {err}"
        low = [r["subtask_id"] for r in ok if scores.get(r["subtask_id"], 0) < res.pass_score]
        for sid in low:
            trace("judge", f"'{sid}' scored {scores[sid]}/10 -> {notes.get(sid, 'below bar')}")

        # 3. Decide.
        redo = failed + low
        usable = len(subtasks) - len(redo)
        if not redo:
            decision = "approve" if reviewed_by == "llm" else "approve_unreviewed"
        elif res.recover and rnd < res.max_rounds:
            decision = "revise"
        elif usable >= res.min_usable:
            decision = "approve_degraded"
        else:
            decision = "reject"

        final = decision in ("approve_degraded", "reject")
        # Two different gaps: nothing was produced, or something was produced but failed review.
        # Reporting the second as "missing" would throw away text that exists.
        missing = failed if final else []
        below_bar = low if final else []
        # A pass is a score, not a clean bill: the judge often lists real errors in a section it
        # approves. The reader must see them, and the corrector (if it is on) works from them.
        flagged = [] if decision == "revise" else [
            r["subtask_id"] for r in ok
            if r["subtask_id"] not in low and notes.get(r["subtask_id"], "").strip()]
        for sid in flagged:
            fix = res.correct_below is not None and scores[sid] < res.correct_below
            trace("judge", f"'{sid}' passed with {scores[sid]}/10, with notes that "
                           f"{'go to the corrector' if fix else 'nothing will act on'}: {notes[sid]}")
        gaps = "; ".join(filter(None, [
            f"{missing} could not be produced" if missing else "",
            f"{below_bar} scored below the bar and are flagged in the report" if below_bar else "",
        ]))
        summary = {
            "approve": "All subtasks passed review.",
            "approve_unreviewed": "All subtasks passed automatic checks, but the LLM judge was down: "
                                  "quality was NOT reviewed.",
            "revise": f"Sending {redo} to the fallback worker (round {rnd + 1}).",
            "approve_degraded": f"Accepted with gaps: {gaps}.",
            "reject": f"Only {usable}/{len(subtasks)} usable results; below the minimum of {res.min_usable}.",
        }[decision]
        if flagged:
            summary += f" The judge left notes on sections that passed: {flagged}. Read them in the report."
        trace("judge", f"verdict: {decision.upper()} - {summary}")

        verdict = Verdict(decision=decision, reviewed_by=reviewed_by, decided_by="judge", round=rnd, scores=scores,
                          missing=missing, below_bar=below_bar, flagged=flagged, corrected=[], uncorrected={},
                          redo=redo if decision == "revise" else [], notes=notes, summary=summary)
        update: dict = {"verdict": verdict}
        if decision == "revise":
            update["round"] = rnd + 1
        else:
            update["final_report"] = build_report(state, results, verdict)
        return update

    def next_redo(state: PipelineState) -> Optional[Send]:
        """The next section to redo this round, or None once every one has a new result.

        The parallel workers couldn't see each other. The redo can: it gets every section that
        passed, so it builds on their choices instead of guessing again. Redos run one at a
        time, in plan order, and each also gets the sections already redone this round: run
        side by side, two redos couldn't see each other and made clashing choices."""
        v, rnd = state["verdict"], state["round"]
        results = {r["subtask_id"]: r for r in state.get("results", [])}

        def redone(sid: str) -> bool:  # has a result from this round (ok or failed)
            return results.get(sid, {}).get("round") == rnd

        todo = [s for s in state["subtasks"] if s.id in v["redo"] and not redone(s.id)]
        if not todo:
            return None
        context = [Section(title=s.title, output=results[s.id]["output"])
                   for s in state["subtasks"]
                   if results.get(s.id, {}).get("status") == "ok"
                   and (s.id not in v["redo"] or redone(s.id))]
        st = todo[0]
        return Send("fallback_worker", WorkerInput(task=state["task"], subtask=st,
                                                   worker="fallback-worker", round=rnd,
                                                   feedback=v["notes"].get(st.id), context=context))

    def route_after_fallback(state: PipelineState):
        return next_redo(state) or "judge"

    def route_after_judge(state: PipelineState):
        v = state["verdict"]
        if v["decision"] == "revise":
            return next_redo(state)
        if res.human_review and v["decision"] in ("approve_degraded", "reject"):
            return "human_review"  # shipping less than the full answer: a person decides
        return route_to_corrector(state)

    # -- corrector -----------------------------------------------------------
    def to_correct(state: PipelineState) -> list[SubTask]:
        """Approved sections still waiting for a correction, in plan order."""
        v = state["verdict"]
        if res.correct_below is None or v["decision"] not in ("approve", "approve_degraded"):
            return []
        return [s for s in state["subtasks"]
                if s.id in v["flagged"] and v["scores"][s.id] < res.correct_below
                # .get: a run paused by an older version lacks these keys
                and s.id not in v.get("corrected", []) and s.id not in v.get("uncorrected", {})]

    def route_to_corrector(state: PipelineState):
        return "corrector" if to_correct(state) else END

    def corrector(state: PipelineState, config: RunnableConfig) -> dict:
        """Fix one approved section with the judge's notes; the graph loops here until none is left.

        One at a time, so each correction sees the ones before it. This is an improvement to an
        answer that already passed, so it must never cost the run: if it fails, or comes back
        with half the text gone, the approved section stays, with its notes."""
        pending = to_correct(state)
        if not pending:  # stopped right here, then resumed with the corrector switched off
            return {}
        st, v = pending[0], state["verdict"]
        results = {r["subtask_id"]: r for r in state.get("results", [])}
        old, name = results[st.id], "corrector"
        others = [Section(title=s.title, output=results[s.id]["output"]) for s in state["subtasks"]
                  if s.id != st.id and results.get(s.id, {}).get("status") == "ok"]
        attempt, fault = faults.check(name, st.id, run_of(config))
        trace(name, f"fixing '{st.id}' with the judge's notes (attempt {attempt})")

        def finish(update: dict, new: Optional[WorkerResult] = None) -> dict:
            verdict = Verdict(**{**v, **update})
            if new:
                results[st.id] = new
            return {"verdict": verdict, "results": [new] if new else [],
                    "final_report": build_report(state, results, verdict)}

        try:
            if fault in ("transient", "permanent"):
                faults.raise_for(name, fault, attempt)
            if fault == "bad_output":
                output = BAD_OUTPUT
            else:
                output = call_model(name, fault, lambda: llm.correct(
                    state["task"], st, old["output"], v["notes"][st.id], others, timeout=timeout))
            if len(output.split()) < len(old["output"].split()) / 2:
                raise PermanentAgentError(f"{name}: the correction lost more than half of the text")
        except Exception as e:
            if isinstance(e, TransientAgentError):
                if retry_or_fall_back(name, e, attempt):
                    raise
            elif not res.isolate:
                crash(name, e)
                raise
            trace(name, f"FAIL {e} -> keeping the approved text of '{st.id}', with its notes")
            return finish({"uncorrected": {**v.get("uncorrected", {}), st.id: str(e)}})
        trace(name, f"done '{st.id}' ({len(old['output'])} -> {len(output)} chars), not reviewed again")
        return finish({"corrected": v.get("corrected", []) + [st.id]},
                      WorkerResult(**{**old, "worker": f"{old['worker']}, then {name}", "output": output}))

    # -- human review ----------------------------------------------------------
    OPTIONS = {
        "retry": "send the gaps to the fallback worker once more",
        "accept": "ship what we have, with the gaps flagged",
        "cancel": "ship nothing",
    }

    def human_review(state: PipelineState) -> dict:
        """Pause the run and let a person decide. ``interrupt`` saves the run in the checkpoint
        and returns control to the caller; the run continues when someone answers with
        ``Command(resume="retry" | "accept" | "cancel")``. On resume LangGraph re-runs this node
        from the top and ``interrupt`` returns the answer, so nothing before it has side effects."""
        v = state["verdict"]
        gaps = v["missing"] + v["below_bar"]
        question = {
            "question": f"The judge says {v['decision'].upper()}: {v['summary']} What should happen?",
            "gaps": gaps,
            "scores": v["scores"],
            "options": OPTIONS,
        }
        answer = interrupt(question)
        action = str(answer.get("action") if isinstance(answer, dict) else answer).strip().lower()
        while action not in OPTIONS:  # an unclear answer is asked again, never guessed
            answer = interrupt({**question, "question": f"{answer!r} is not one of {list(OPTIONS)}. "
                                                        + question["question"]})
            action = str(answer.get("action") if isinstance(answer, dict) else answer).strip().lower()

        results = {r["subtask_id"]: r for r in state.get("results", [])}
        if action == "retry":
            rnd = state["round"] + 1
            trace("human", f"RETRY -> sending {gaps} to the fallback worker (round {rnd})")
            return {"round": rnd, "verdict": Verdict(**{**v, "decision": "revise", "decided_by": "human",
                                                       "redo": gaps, "missing": [], "below_bar": [], "flagged": [],
                                                       "summary": f"A person asked to retry {gaps}."})}
        if action == "accept":
            verdict = Verdict(**{**v, "decision": "approve_degraded", "decided_by": "human",
                                 "summary": f"A person accepted the gaps ({gaps}). "
                                            f"The judge had said: {v['decision'].upper()} - {v['summary']}"})
        else:
            verdict = Verdict(**{**v, "decision": "reject", "decided_by": "human",
                                 "summary": f"Cancelled by a person. The judge had said: "
                                            f"{v['decision'].upper()} - {v['summary']}"})
        trace("human", f"{action.upper()} -> verdict: {verdict['decision'].upper()}")
        return {"verdict": verdict, "final_report": build_report(state, results, verdict)}

    def route_after_human(state: PipelineState):
        return next_redo(state) if state["verdict"]["decision"] == "revise" else route_to_corrector(state)

    return (planner, fan_out, run_worker, judge, route_after_judge, human_review, route_after_human,
            route_after_fallback, corrector, route_to_corrector)


def build_report(state: PipelineState, results: dict, v: Verdict) -> str:
    lines = [f"# {state['task']}", "", f"Verdict: {v['decision'].upper()} - {v['summary']}"]
    if state.get("plan_source") == "template":
        lines.append("Note: the planner was down; this report follows the built-in template plan.")
    if v["reviewed_by"] == "rules":
        lines.append("Note: the LLM judge was down; scores below come from rule-based checks only.")
    if v.get("corrected"):
        lines.append(f"Note: {v['corrected']} were rewritten after the review. The scores are for the "
                     "earlier text; nobody reviewed the new one.")
    lines.append("")
    for s in state["subtasks"]:
        r: Optional[WorkerResult] = results.get(s.id)
        if s.id in v["missing"] or r is None or r["status"] != "ok":
            lines += [f"## {s.title}", "_[MISSING - this section could not be produced]_", ""]
        elif s.id in v.get("below_bar", []):
            issue = v["notes"].get(s.id, "").strip()
            lines += [f"## {s.title}  (by {r['worker']}, score {v['scores'].get(s.id)}/10)",
                      f"_[BELOW THE BAR - read with care: {issue or 'no details'}]_", r["output"], ""]
        else:
            lines += [f"## {s.title}  (by {r['worker']}, score {v['scores'].get(s.id)}/10)"]
            if s.id in v.get("flagged", []):  # .get: runs saved by an older version lack the key
                done = ("corrected but not reviewed again. Notes on the earlier text"
                        if s.id in v.get("corrected", []) else
                        "not fixed (a correction was tried and failed)"
                        if s.id in v.get("uncorrected", {}) else "not fixed")
                lines += [f"> PASSED WITH NOTES, {done}: {' '.join(v['notes'][s.id].split())}", ""]
            lines += [r["output"], ""]
    return "\n".join(lines)
