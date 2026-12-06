"""The four agent roles: planner, worker (x3, in parallel), fallback worker, judge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from langgraph.graph import END
from langgraph.types import Send

from .faults import FaultInjector, TransientAgentError
from .llm import LLM
from .state import PipelineState, SubTask, Verdict, WorkerInput, WorkerResult
from .trace import Tracer

# Output written by a worker whose fault mode is "bad_output": the call succeeds,
# nothing raises, and only the judge can tell the answer is useless.
BAD_OUTPUT = "As an AI, I cannot help with that. Lorem ipsum dolor sit amet."


@dataclass
class Resilience:
    """Which defenses are switched on. The scenarios flip these to compare architectures."""

    retry: bool = True  # LangGraph RetryPolicy on worker nodes (transient errors)
    isolate: bool = True  # catch non-transient worker errors and return a failure record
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

    # -- planner -------------------------------------------------------------
    def planner(state: PipelineState) -> dict:
        trace("planner", f"planning task: {state['task']!r}")
        plan = llm.plan(state["task"])
        trace("planner", "subtasks -> " + ", ".join(s.id for s in plan.subtasks))
        return {"subtasks": plan.subtasks, "round": 1}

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
            if res.retry:
                trace(name, f"FAIL (transient) {e} -> raising so RetryPolicy retries this branch only")
            else:
                trace(name, f"FAIL (transient) {e} -> no retry policy, error propagates")
            raise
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
        report = llm.judge(state["task"], subtasks, ok) if ok else None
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
            decision = "approve"
        elif res.recover and rnd < res.max_rounds:
            decision = "revise"
        elif usable >= res.min_usable:
            decision = "approve_degraded"
        else:
            decision = "reject"

        missing = redo if decision in ("approve_degraded", "reject") else []
        summary = {
            "approve": "All subtasks passed review.",
            "revise": f"Sending {redo} to the fallback worker (round {rnd + 1}).",
            "approve_degraded": f"Accepted with gaps: {missing} could not be produced.",
            "reject": f"Only {usable}/{len(subtasks)} usable results; below the minimum of {res.min_usable}.",
        }[decision]
        trace("judge", f"verdict: {decision.upper()} - {summary}")

        verdict = Verdict(decision=decision, round=rnd, scores=scores, missing=missing,
                          redo=redo if decision == "revise" else [], notes=notes, summary=summary)
        update: dict = {"verdict": verdict}
        if decision == "revise":
            update["round"] = rnd + 1
        else:
            update["final_report"] = build_report(state["task"], subtasks, results, verdict)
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


def build_report(task: str, subtasks: list[SubTask], results: dict, v: Verdict) -> str:
    lines = [f"# {task}", "", f"Verdict: {v['decision'].upper()} - {v['summary']}", ""]
    for s in subtasks:
        r: Optional[WorkerResult] = results.get(s.id)
        if s.id in v["missing"] or r is None or r["status"] != "ok":
            lines += [f"## {s.title}", "_[MISSING - this section could not be produced]_", ""]
        else:
            lines += [f"## {s.title}  (by {r['worker']}, score {v['scores'].get(s.id)}/10)", r["output"], ""]
    return "\n".join(lines)
