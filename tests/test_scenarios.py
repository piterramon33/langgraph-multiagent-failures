"""Every scenario is asserted on behavior: verdict, who ran how often, and what the report says."""

import pytest

from pipeline.llm import StubLLM
from pipeline.scenarios import SCENARIOS, run_scenario


@pytest.fixture
def llm():
    return StubLLM(latency=0.05)


def run(key, llm):
    return run_scenario(SCENARIOS[key], llm, quiet=True)


def test_happy_path_runs_workers_in_parallel():
    out = run_scenario(SCENARIOS["happy"], StubLLM(latency=0.4), quiet=True)
    assert out.decision == "approve"
    assert out.calls == {"worker-1": 1, "worker-2": 1, "worker-3": 1}
    starts = [e.t for e in out.events if e.agent.startswith("worker-") and e.message.startswith("start")]
    dones = [e.t for e in out.events if e.agent.startswith("worker-") and e.message.startswith("done")]
    # All three start before any finishes -> they overlap, the phase takes ~1x latency, not 3x.
    assert max(starts) < min(dones)
    assert max(dones) - min(starts) < 0.4 * 2


def test_transient_failure_is_retried_on_that_branch_only(llm):
    out = run("transient", llm)
    assert out.decision == "approve"
    assert out.calls == {"worker-1": 1, "worker-2": 3, "worker-3": 1}
    assert not out.crashed


def test_unhandled_crash_aborts_superstep_then_resume_reruns_only_failed_worker(llm):
    out = run("crash", llm)
    assert out.crashed and "PermanentAgentError" in out.crash_error
    statuses = dict(out.tasks_at_crash)
    assert statuses["worker[worker-2]"] == "FAILED"
    assert statuses["worker[worker-1]"] == "done, writes saved"
    assert statuses["worker[worker-3]"] == "done, writes saved"
    # After the fix + resume, siblings were NOT re-run: their checkpointed writes were reused.
    assert out.calls == {"worker-1": 1, "worker-2": 2, "worker-3": 1}
    assert out.decision == "approve"
    assert len(out.state["results"]) == 3


def test_isolated_failure_is_recovered_by_fallback_worker(llm):
    out = run("recover", llm)
    assert out.decision == "approve"
    assert out.state["verdict"]["round"] == 2
    assert out.calls["fallback-worker"] == 1
    risks = next(r for r in out.state["results"] if r["subtask_id"] == "risks")
    assert risks["worker"] == "fallback-worker" and risks["status"] == "ok"


def test_judge_catches_silent_bad_output(llm):
    out = run("bad_output", llm)
    assert out.decision == "approve"
    assert out.calls["fallback-worker"] == 1
    plan = next(r for r in out.state["results"] if r["subtask_id"] == "plan")
    assert plan["worker"] == "fallback-worker"
    assert "revised after judge feedback" in plan["output"]


def test_double_failure_degrades_and_names_the_gap(llm):
    out = run("degraded", llm)
    v = out.state["verdict"]
    assert v["decision"] == "approve_degraded"
    assert v["missing"] == ["risks"]
    assert "MISSING" in out.state["final_report"]


def test_too_many_failures_rejects(llm):
    out = run("reject", llm)
    assert out.decision == "reject"
    assert sorted(out.state["verdict"]["missing"]) == ["landscape", "risks"]


@pytest.mark.parametrize("key", list(SCENARIOS))
def test_every_scenario_meets_its_expected_verdict(key, llm):
    assert run(key, llm).decision == SCENARIOS[key].expect
