"""The four agent roles: planner, worker (x3, in parallel), fallback worker, judge.

Every role follows the same failure rules, so no single agent can take the run down:

* transient error, retries left      -> re-raise; LangGraph's RetryPolicy re-runs that node only
* transient error, retries exhausted -> treat like a permanent error (below)
* permanent error                    -> fall back: failure record (worker), template plan
                                        (planner), rule-based checks (judge)

With ``Resilience.isolate=False`` (the naive graph) every error propagates instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from langgraph.graph import END
from langgraph.types import Send

from .faults import FaultInjector, TransientAgentError
from .llm import LLM, rule_based_review, template_plan
from .state import PipelineState, SubTask, Verdict, WorkerInput, WorkerResult
from .trace import Tracer

# Output written by a worker whose fault mode is "bad_output": the call succeeds,
# nothing raises, and only the judge can tell the answer is useless.
BAD_OUTPUT = "As an AI, I cannot help with that. Lorem ipsum dolor sit amet."


@dataclass
class Resilience:
    """Which defenses are switched on. The scenarios flip these to compare architectures."""

    retry: bool = True  # LangGraph RetryPolicy on every node (transient errors)
    isolate: bool = True  # catch errors inside the node and fall back instead of crashing
    recover: bool = True  # judge may send failed / low-quality subtasks to a fallback worker
    max_attempts: int = 3  # RetryPolicy attempts, including the first
    max_rounds: int = 2  # judge rounds (1 = no recovery round)
    pass_score: int = 6  # judge score below this means "redo"
    min_usable: int = 2  # fewest good results for a degraded-but-accepted answer


@dataclass
class Deps:
    llm: LLM
    faults: FaultInjector
    trace: Tracer
    resilience: Resilience


def make_nodes(d: Deps):
    llm, faults, trace, res = d.llm, d.faults, d.trace, d.resilience

    def retry_or_fall_back(agent: str, err: TransientAgentError, attempt: int) -> bool:
        """For a transient error: True = re-raise (RetryPolicy retries, or the run crashes),
        False = retries are used up and the caller should fall back."""
        if res.retry and attempt < res.max_attempts:
            trace(agent, f"FAIL (transient) {err} -> raising so RetryPolicy retries this node only")
            return True
        if not res.isolate:
            why = "retries exhausted" if res.retry else "no retry policy"
            trace(agent, f"FAIL (transient) {err} -> {why}, error propagates")
            return True
        trace(agent, f"FAIL (transient) {err} -> retries exhausted after {attempt} attempt(s), falling back")
        return False

    def crash(agent: str, err: Exception) -> None:
        trace(agent, f"CRASH {err} -> unhandled, the run aborts")

    # -- planner -------------------------------------------------------------
    def planner(state: PipelineState) -> dict:
        task = state["task"]
        attempt, fault = faults.check("planner", "plan")
        trace("planner", f"planning task: {task!r} (attempt {attempt})")
        source = "llm"
        try:
            if fault in ("transient", "permanent"):
                faults.raise_for("planner", fault, attempt)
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
                                       round=1, feedback=None))
            for i, st in enumerate(state["subtasks"], start=1)
        ]

    # -- worker (shared by the 3 parallel workers and the fallback worker) ---
    def run_worker(inp: WorkerInput) -> dict:
        name, st = inp["worker"], inp["subtask"]
        attempt, fault = faults.check(name, st.id)
        trace(name, f"start '{st.id}' (attempt {attempt})")

        def failure(err: Exception) -> dict:
            return {"results": [WorkerResult(subtask_id=st.id, worker=name, status="failed",
                                             output="", error=str(err), round=inp["round"])]}

        try:
            if fault in ("transient", "permanent"):
                faults.raise_for(name, fault, attempt)
            output = BAD_OUTPUT if fault == "bad_output" else llm.work(inp["task"], st, inp["feedback"])
        except TransientAgentError as e:
            if retry_or_fall_back(name, e, attempt):
                raise
            return failure(e)
        except Exception as e:  # permanent errors, refusals, bugs
            if not res.isolate:
                trace(name, f"CRASH {e} -> unhandled, the whole superstep aborts")
                raise
            trace(name, f"FAIL (permanent) {e} -> isolated, returning a failure record")
            return failure(e)

        trace(name, f"done '{st.id}' ({len(output)} chars)")
        return {"results": [WorkerResult(subtask_id=st.id, worker=name, status="ok",
                                         output=output, error=None, round=inp["round"])]}

    # -- judge ---------------------------------------------------------------
    def judge(state: PipelineState) -> dict:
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
            attempt, fault = faults.check("judge", f"round-{rnd}")
            try:
                if fault in ("transient", "permanent"):
                    faults.raise_for("judge", fault, attempt)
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

        missing = redo if decision in ("approve_degraded", "reject") else []
        summary = {
            "approve": "All subtasks passed review.",
            "approve_unreviewed": "All subtasks passed automatic checks, but the LLM judge was down: "
                                  "quality was NOT reviewed.",
            "revise": f"Sending {redo} to the fallback worker (round {rnd + 1}).",
            "approve_degraded": f"Accepted with gaps: {missing} could not be produced.",
            "reject": f"Only {usable}/{len(subtasks)} usable results; below the minimum of {res.min_usable}.",
        }[decision]
        trace("judge", f"verdict: {decision.upper()} - {summary}")

        verdict = Verdict(decision=decision, reviewed_by=reviewed_by, round=rnd, scores=scores,
                          missing=missing, redo=redo if decision == "revise" else [], notes=notes,
                          summary=summary)
        update: dict = {"verdict": verdict}
        if decision == "revise":
            update["round"] = rnd + 1
        else:
            update["final_report"] = build_report(state, results, verdict)
        return update

    def route_after_judge(state: PipelineState):
        v = state["verdict"]
        if v["decision"] != "revise":
            return END
        by_id = {s.id: s for s in state["subtasks"]}
        return [
            Send("fallback_worker", WorkerInput(task=state["task"], subtask=by_id[sid],
                                                worker="fallback-worker", round=state["round"],
                                                feedback=v["notes"].get(sid)))
            for sid in v["redo"]
        ]

    return planner, fan_out, run_worker, judge, route_after_judge


def build_report(state: PipelineState, results: dict, v: Verdict) -> str:
    lines = [f"# {state['task']}", "", f"Verdict: {v['decision'].upper()} - {v['summary']}"]
    if state.get("plan_source") == "template":
        lines.append("Note: the planner was down; this report follows the built-in template plan.")
    if v["reviewed_by"] == "rules":
        lines.append("Note: the LLM judge was down; scores below come from rule-based checks only.")
    lines.append("")
    for s in state["subtasks"]:
        r: Optional[WorkerResult] = results.get(s.id)
        if s.id in v["missing"] or r is None or r["status"] != "ok":
            lines += [f"## {s.title}", "_[MISSING - this section could not be produced]_", ""]
        else:
            lines += [f"## {s.title}  (by {r['worker']}, score {v['scores'].get(s.id)}/10)", r["output"], ""]
    return "\n".join(lines)
