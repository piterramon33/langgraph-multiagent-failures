"""Every scenario is asserted on behavior: verdict, who ran how often, and what the report says."""

import pytest

from pipeline.agents import Resilience
from pipeline.faults import Fault
from pipeline.llm import StubLLM
from pipeline.scenarios import NAIVE, SCENARIOS, Scenario, run_scenario


@pytest.fixture
def llm():
    return StubLLM(latency=0.05)


def run(key, llm):
    return run_scenario(SCENARIOS[key], llm, quiet=True)


def run_adhoc(llm, faults, resilience=None):
    sc = Scenario(key="adhoc", title="", story="", lesson="", faults=faults,
                  resilience=resilience or Resilience())
    return run_scenario(sc, llm, quiet=True)


ONE_EACH = {"planner": 1, "worker-1": 1, "worker-2": 1, "worker-3": 1, "judge": 1}


# -- worker failures ----------------------------------------------------------


def test_happy_path_runs_workers_in_parallel():
    out = run_scenario(SCENARIOS["happy"], StubLLM(latency=0.4), quiet=True)
    assert out.decision == "approve"
    assert out.calls == ONE_EACH
    starts = [e.t for e in out.events if e.agent.startswith("worker-") and e.message.startswith("start")]
    dones = [e.t for e in out.events if e.agent.startswith("worker-") and e.message.startswith("done")]
    # All three start before any finishes -> they overlap, the phase takes ~1x latency, not 3x.
    assert max(starts) < min(dones)
    assert max(dones) - min(starts) < 0.4 * 2


def test_transient_failure_is_retried_on_that_branch_only(llm):
    out = run("transient", llm)
    assert out.decision == "approve"
    assert out.calls == {**ONE_EACH, "worker-2": 3}
    assert not out.crashed


def test_unhandled_crash_aborts_superstep_then_resume_reruns_only_failed_worker(llm):
    out = run("crash", llm)
    assert out.crashed and "PermanentAgentError" in out.crash_error
    statuses = dict(out.tasks_at_crash)
    assert statuses["worker[worker-2]"] == "FAILED"
    assert statuses["worker[worker-1]"] == "done, writes saved"
    assert statuses["worker[worker-3]"] == "done, writes saved"
    # After the fix + resume, nothing else re-ran: not the planner, not the sibling workers.
    assert out.calls == {**ONE_EACH, "worker-2": 2}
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


def test_exhausted_retries_become_a_failure_record_not_a_crash(llm):
    out = run("retries_exhausted", llm)
    assert not out.crashed
    assert out.calls["worker-2"] == 3  # = max_attempts, then it gives up
    assert out.calls["fallback-worker"] == 1
    assert out.decision == "approve"
    risks = next(r for r in out.state["results"] if r["subtask_id"] == "risks")
    assert risks["worker"] == "fallback-worker"


# -- planner failures ---------------------------------------------------------


def test_planner_down_falls_back_to_template_plan(llm):
    out = run("planner_down", llm)
    assert out.decision == "approve"
    assert out.state["plan_source"] == "template"
    assert out.calls["planner"] == 1  # permanent: no pointless retries
    assert [s.id for s in out.state["subtasks"]] == ["landscape", "risks", "plan"]
    assert "planner was down" in out.state["final_report"]


def test_planner_transient_failure_is_retried_then_uses_real_plan(llm):
    out = run_adhoc(llm, {"planner": Fault("transient", times=2)})
    assert out.calls["planner"] == 3
    assert out.state["plan_source"] == "llm"
    assert out.decision == "approve"


def test_planner_transient_exhausted_falls_back_to_template(llm):
    out = run_adhoc(llm, {"planner": Fault("transient")})
    assert out.calls["planner"] == 3
    assert out.state["plan_source"] == "template"
    assert out.decision == "approve"


def test_naive_graph_crashes_when_planner_fails(llm):
    out = run_adhoc(llm, {"planner": Fault("permanent")}, resilience=NAIVE)
    assert out.crashed and out.state is None
    assert "worker-1" not in out.calls  # no work was ever dispatched


# -- judge failures -----------------------------------------------------------


def test_judge_down_uses_rules_and_marks_verdict_unreviewed(llm):
    out = run("judge_down", llm)
    v = out.state["verdict"]
    assert v["decision"] == "approve_unreviewed"
    assert v["reviewed_by"] == "rules"
    # The rules still caught worker-3's junk and sent it to the fallback worker.
    assert out.calls["fallback-worker"] == 1
    assert out.calls["judge"] == 2  # one failed LLM review per round
    assert "judge was down" in out.state["final_report"]


def test_judge_transient_failure_is_retried_and_review_stays_llm(llm):
    out = run_adhoc(llm, {"judge": Fault("transient", times=1)})
    assert out.calls["judge"] == 2
    assert out.state["verdict"]["reviewed_by"] == "llm"
    assert out.decision == "approve"
    assert out.calls["worker-1"] == 1  # retrying the judge does not re-run any worker


def test_naive_graph_crashes_when_judge_fails(llm):
    out = run_adhoc(llm, {"judge": Fault("permanent")}, resilience=NAIVE)
    assert out.crashed and out.state is None


# -- every scenario -----------------------------------------------------------


@pytest.mark.parametrize("key", list(SCENARIOS))
def test_every_scenario_meets_its_expected_verdict(key, llm):
    assert run(key, llm).decision == SCENARIOS[key].expect
