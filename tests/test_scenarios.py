"""Every scenario is asserted on behavior: verdict, who ran how often, and what the report says."""

from dataclasses import replace

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from pipeline.agents import Deps, Resilience
from pipeline.faults import Fault, FaultInjector
from pipeline.graph import build_graph, make_serde
from pipeline.llm import StubLLM
from pipeline.scenarios import NAIVE, SCENARIOS, Scenario, run_scenario
from pipeline.trace import Tracer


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


def test_section_that_exists_but_fails_final_review_is_flagged_not_called_missing(llm):
    # worker-3 returns junk, and so does the fallback: the section exists but never passes.
    out = run_adhoc(llm, {"worker-3": Fault("bad_output"), "fallback-worker": Fault("bad_output")})
    v = out.state["verdict"]
    assert v["decision"] == "approve_degraded"
    assert v["missing"] == [] and v["below_bar"] == ["plan"]
    assert "scored below the bar" in v["summary"] and "could not be produced" not in v["summary"]
    report = out.state["final_report"]
    assert "BELOW THE BAR" in report and "MISSING" not in report
    assert "Off-topic or non-answer" in report  # the reader sees why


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


# -- cross-section consistency ------------------------------------------------


class SpyLLM(StubLLM):
    """Records (subtask id, feedback, context) for every worker call that reaches the model."""

    def __init__(self):
        super().__init__(latency=0.05)
        self.calls = []

    def work(self, task, subtask, feedback, context=None, timeout=None):
        self.calls.append((subtask.id, feedback, context))
        return super().work(task, subtask, feedback, context, timeout)


def test_generic_output_is_caught_and_redone_with_the_passed_sections_as_context():
    spy = SpyLLM()
    out = run_scenario(SCENARIOS["inconsistent"], spy, quiet=True)
    assert out.decision == "approve"
    assert out.state["verdict"]["round"] == 2
    # The parallel workers got no context (worker-3's call was replaced by the fault).
    parallel = [c for c in spy.calls if c[1] is None]
    assert sorted(sid for sid, _, _ in parallel) == ["landscape", "risks"]
    assert all(ctx is None for _, _, ctx in parallel)
    # The redo got the judge's feedback and the two sections that passed, with their text.
    [(sid, feedback, ctx)] = [c for c in spy.calls if c[1] is not None]
    assert sid == "plan" and "Unfilled template placeholders" in feedback
    assert [c["title"] for c in ctx] == ["Landscape research", "Risk analysis"]
    assert all(len(c["output"]) > 80 for c in ctx)
    plan = next(r for r in out.state["results"] if r["subtask_id"] == "plan")
    assert plan["worker"] == "fallback-worker"
    assert "reuses the choices already made in: Landscape research, Risk analysis" in plan["output"]


def test_redos_run_one_at_a_time_and_each_sees_the_ones_before_it():
    spy = SpyLLM()
    out = run_adhoc(spy, {"worker-2": Fault("permanent"), "worker-3": Fault("bad_output")})
    redo = [(sid, ctx) for sid, fb, ctx in spy.calls if fb is not None]
    # In plan order. The first redo sees only what passed (not the failed or junk text);
    # the second also sees the first one's new text.
    assert [sid for sid, _ in redo] == ["risks", "plan"]
    assert [c["title"] for c in redo[0][1]] == ["Landscape research"]
    assert [c["title"] for c in redo[1][1]] == ["Landscape research", "Risk analysis"]
    risks = next(r for r in out.state["results"] if r["subtask_id"] == "risks")
    assert redo[1][1][1]["output"] == risks["output"] and risks["worker"] == "fallback-worker"
    assert out.decision == "approve" and out.calls["judge"] == 2


@pytest.mark.parametrize("text,flagged", [
    ("Pilot [Use Case A/B] with [Tool X] and track [KPI 1]. " * 3, True),
    ("Start on [Insert date] with the ops team and the existing TMS. " * 3, True),
    ("Per [Gartner], route optimization cuts fuel 10-15%. See [the docs](https://x.y). " * 3, False),
    ("Use route optimization (Samsara) and dock scheduling [phase 1]. " * 3, False),
])
def test_rule_check_flags_template_placeholders_only(text, flagged):
    from pipeline.llm import rule_based_review
    r = {"subtask_id": "s", "worker": "w", "status": "ok", "output": text, "error": None, "round": 1}
    [score] = rule_based_review([r]).scores
    assert (score.score < 6) is flagged


# -- errors the judge finds in sections it approves ----------------------------


def test_a_note_on_an_approved_section_reaches_the_reader(llm):
    out = run("flawed", llm)
    v = out.state["verdict"]
    assert out.decision == "approve" and out.calls == ONE_EACH  # a pass: nothing is redone
    assert v["scores"]["plan"] == 7 and v["flagged"] == ["plan"]
    assert "left notes on sections that passed: ['plan']" in v["summary"]
    report = out.state["final_report"]
    note, text = report.index("about 11 months, not 7.6"), report.index("pays back in 7.6 months")
    assert note < text  # the reader meets the correction before the wrong figure
    assert report.count("PASSED WITH NOTES") == 1


def test_a_clean_approval_mentions_no_notes(llm):
    out = run("happy", llm)
    assert out.state["verdict"]["flagged"] == []
    assert out.state["verdict"]["summary"] == "All subtasks passed review."
    assert "NOTES" not in out.state["final_report"]


def test_notes_on_approved_sections_survive_a_degraded_verdict(llm):
    out = run_adhoc(llm, {"worker-2": Fault("permanent"), "fallback-worker": Fault("permanent"),
                          "worker-3": Fault("flawed_output")})
    v = out.state["verdict"]
    assert v["decision"] == "approve_degraded"
    assert v["missing"] == ["risks"] and v["flagged"] == ["plan"]
    assert "MISSING" in out.state["final_report"] and "PASSED WITH NOTES" in out.state["final_report"]


def test_with_the_judge_down_nobody_notices_the_wrong_figure(llm):
    out = run_adhoc(llm, {"judge": Fault("permanent"), "worker-3": Fault("flawed_output")})
    v = out.state["verdict"]
    assert v["decision"] == "approve_unreviewed" and v["flagged"] == []
    assert "7.6 months" in out.state["final_report"]


# -- the corrector: fixing what the judge noted ---------------------------------


class NotesLLM(StubLLM):
    """A judge that leaves a note on every section, with chosen scores. Records corrector calls."""

    def __init__(self, scores):
        super().__init__(latency=0.01)
        self.scores, self.fixes = scores, []

    def judge(self, task, subtasks, results):
        report = super().judge(task, subtasks, results)
        for s in report.scores:
            s.score, s.issues = self.scores[s.subtask_id], f"note on {s.subtask_id}"
        return report

    def correct(self, task, subtask, draft, notes, context, timeout=None):
        self.fixes.append((subtask.id, notes, [c["output"] for c in context]))
        return super().correct(task, subtask, draft, notes, context, timeout)


CORRECT = Resilience(correct_below=8)


def test_corrector_fixes_the_figure_and_says_nobody_reviewed_it(llm):
    out = run("corrected", llm)
    v, report = out.state["verdict"], out.state["final_report"]
    assert out.decision == "approve" and out.calls == {**ONE_EACH, "corrector": 1}
    assert v["corrected"] == ["plan"] and v["uncorrected"] == {}
    assert "pays back in about 11 months" in report and "pays back in 7.6 months" not in report
    assert "corrected but not reviewed again" in report and "nobody reviewed the new one" in report
    plan = next(r for r in out.state["results"] if r["subtask_id"] == "plan")
    assert plan["worker"] == "worker-3, then corrector" and v["scores"]["plan"] == 7


def test_only_sections_below_the_limit_are_corrected_one_at_a_time_in_plan_order():
    spy = NotesLLM({"landscape": 7, "risks": 8, "plan": 6})
    out = run_adhoc(spy, {}, CORRECT)
    v = out.state["verdict"]
    assert v["flagged"] == ["landscape", "risks", "plan"] and v["corrected"] == ["landscape", "plan"]
    assert [(sid, notes) for sid, notes, _ in spy.fixes] == [
        ("landscape", "note on landscape"), ("plan", "note on plan")]
    # The second correction already sees the first one's new text.
    assert "Corrected after the judge's notes" in spy.fixes[1][2][0]
    assert out.state["final_report"].count("not fixed: note on risks") == 1


@pytest.mark.parametrize("kind,calls", [("permanent", 1), ("transient", 3), ("bad_output", 1)])
def test_a_failed_correction_keeps_the_approved_text(llm, kind, calls):
    # bad_output: a short non-answer, which must not replace a section that passed.
    out = run_adhoc(llm, {"worker-3": Fault("flawed_output"), "corrector": Fault(kind)}, CORRECT)
    v, report = out.state["verdict"], out.state["final_report"]
    assert not out.crashed and out.decision == "approve" and out.calls["corrector"] == calls
    assert v["corrected"] == [] and list(v["uncorrected"]) == ["plan"]
    assert "pays back in 7.6 months" in report
    assert "PASSED WITH NOTES, not fixed (a correction was tried and failed)" in report


def test_a_run_stopped_before_the_corrector_resumes_with_it_switched_off(llm):
    saver, cfg = InMemorySaver(serde=make_serde()), {"configurable": {"thread_id": "t"}}

    def build(resilience):
        return build_graph(Deps(llm=llm, faults=FaultInjector({"worker-3": Fault("flawed_output")}),
                                trace=Tracer(quiet=True), resilience=resilience), saver)

    on, off = build(CORRECT), build(Resilience())
    on.invoke({"task": "t"}, cfg, interrupt_before=["corrector"])
    assert on.get_state(cfg).next == ("corrector",)
    state = off.invoke(None, cfg)
    assert state["verdict"]["corrected"] == [] and "PASSED WITH NOTES, not fixed" in state["final_report"]


def test_claude_correct_sends_the_section_with_its_notes(monkeypatch):
    """The real SDK over real HTTP, against a local server that answers like the API."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from pipeline.faults import PermanentAgentError
    from pipeline.llm import CORRECT_SYSTEM, ClaudeLLM
    from pipeline.state import SubTask

    sent, stops = [], ["end_turn", "max_tokens"]

    class Api(BaseHTTPRequestHandler):
        def do_POST(self):
            sent.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({
                "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": " fixed text\n"}], "stop_reason": stops.pop(0),
                "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        args = ("the task", SubTask(id="plan", title="Plan", instructions="Write the plan."),
                "old text", "the figure is wrong", [{"title": "Risks", "output": "risk text"}])
        assert ClaudeLLM().correct(*args, timeout=30) == "fixed text"
        with pytest.raises(PermanentAgentError, match="cut off"):  # half a section must not replace a whole one
            ClaudeLLM().correct(*args)
    finally:
        server.shutdown()
        server.server_close()
    assert sent[0]["system"] == CORRECT_SYSTEM and sent[0]["output_config"] == {"effort": "low"}
    prompt = sent[0]["messages"][0]["content"]
    for part in ("the task", "Write the plan.", '<section title="Risks">\nrisk text',
                 "<your_section>\nold text", "<reviewer_notes>\nthe figure is wrong"):
        assert part in prompt


def test_a_hung_corrector_meets_the_deadline(llm):
    out = run_adhoc(llm, {"worker-3": Fault("flawed_output"), "corrector": Fault("hang")},
                    Resilience(correct_below=8, worker_timeout=0.5))
    assert out.decision == "approve" and out.calls["corrector"] == 2  # timeouts get 2 attempts
    assert "no answer after" in out.state["verdict"]["uncorrected"]["plan"]


@pytest.mark.parametrize("answer,fixed", [("accept", ["plan"]), ("cancel", [])])
def test_with_a_person_in_the_loop_corrections_wait_for_the_answer(llm, answer, fixed):
    sc = replace(SCENARIOS["corrected"], human_answers=[answer],
                 resilience=Resilience(correct_below=8, human_review=True),
                 faults={"worker-2": Fault("permanent"), "fallback-worker": Fault("permanent"),
                         "worker-3": Fault("flawed_output")})
    out = run_scenario(sc, llm, quiet=True)
    assert out.answers == [answer] and out.state["verdict"]["corrected"] == fixed
    assert out.calls.get("corrector", 0) == len(fixed)


def test_report_panel_prints_bracketed_text_literally(monkeypatch, capsys):
    from pipeline import __main__ as cli
    monkeypatch.setattr("pipeline.llm.FLAWED_NOTE", "The text leaves [number] unfilled.")
    cli.main(["--scenario", "flawed", "--llm", "stub", "--latency", "0.05", "--report"])
    assert capsys.readouterr().out.count("[number]") >= 2  # the trace and the report


# -- token usage and cost ------------------------------------------------------


class MeteredStub(StubLLM):
    """Stub that reports usage like a paid model: 1000 tokens in, 100 out, per call."""

    def _bill(self):
        if self.meter is not None:
            self.meter.add("claude-opus-5-5", 1000, 100)

    def plan(self, task):
        self._bill()
        return super().plan(task)

    def work(self, task, subtask, feedback, context=None, timeout=None):
        self._bill()
        return super().work(task, subtask, feedback, context, timeout)

    def judge(self, task, subtasks, results):
        self._bill()
        return super().judge(task, subtasks, results)


def test_price_uses_list_prices_per_million_tokens():
    from pipeline.usage import price
    assert price("claude-opus-5-5", 1_000_000, 1_000_000) == pytest.approx(24.0)
    assert price("claude-opus-5-5", 0, 0, cache_read=1_000_000) == pytest.approx(0.20)
    assert price("claude-opus-5-5", 0, 0, cache_write=1_000_000) == pytest.approx(5.0)
    assert price("some-unknown-model", 10, 10) is None


def test_record_prices_each_fallback_attempt_at_its_own_model():
    from types import SimpleNamespace as NS
    from pipeline.usage import UsageMeter
    meter = UsageMeter()
    with meter.agent("judge"):
        # No fallback: top-level usage is everything.
        meter.record(NS(model="claude-opus-5-5", usage=NS(input_tokens=1000, output_tokens=500)))
        # Fallback ran: iterations list both attempts; top-level usage would undercount.
        meter.record(NS(model="claude-opus-4-8", usage=NS(
            input_tokens=1000, output_tokens=400,
            iterations=[NS(type="message", model="claude-opus-5-5", input_tokens=1000, output_tokens=50),
                        NS(type="fallback_message", model="claude-opus-4-8",
                           input_tokens=1000, output_tokens=400)])))
    u = meter.snapshot()["judge"]
    assert u.calls == 2
    assert (u.input_tokens, u.output_tokens) == (3000, 950)
    expected = (1000 * 4 + 500 * 20 + 1000 * 4 + 50 * 20 + 1000 * 5 + 400 * 25) / 1e6
    assert u.cost == pytest.approx(expected) and not u.unpriced


def test_usage_is_attributed_per_agent_and_counts_only_real_model_calls():
    out = run_scenario(SCENARIOS["transient"], MeteredStub(latency=0.05), quiet=True)
    assert out.calls["worker-2"] == 3  # three attempts...
    assert out.usage["worker-2"].calls == 1  # ...but the two injected 429s never reached a model
    assert {a: u.calls for a, u in out.usage.items()} == ONE_EACH
    assert out.usage["worker-1"].input_tokens == 1000


def test_recovery_cost_shows_up_on_the_agents_that_did_the_extra_work():
    from pipeline.usage import total
    happy = run_scenario(SCENARIOS["happy"], MeteredStub(latency=0.05), quiet=True)
    recover = run_scenario(SCENARIOS["recover"], MeteredStub(latency=0.05), quiet=True)
    assert "worker-2" not in recover.usage  # it failed before calling the model
    assert recover.usage["fallback-worker"].calls == 1 and recover.usage["judge"].calls == 2
    assert total(recover.usage).cost > total(happy.usage).cost  # failures cost money even when recovered


def test_stub_runs_record_no_usage(llm):
    assert run("happy", llm).usage == {}


# -- hung workers and deadlines -------------------------------------------------


def _first(out, agent, prefix):
    return min(e.t for e in out.events if e.agent == agent and e.message.startswith(prefix))


def test_without_a_deadline_the_whole_step_waits_for_a_hung_worker(llm):
    out = run_adhoc(llm, {"worker-3": Fault("hang", hang_seconds=1.0)})
    assert out.decision == "approve"  # it does answer in the end...
    assert out.calls["worker-3"] == 1 and "fallback-worker" not in out.calls
    # ...but the judge starts only after the slow branch: workers 1 and 2 sat finished for ~1 s.
    assert _first(out, "judge", "round 1") - _first(out, "worker-1", "done") >= 0.9


def test_a_deadline_turns_a_hang_into_a_timeout_that_is_retried_then_covered(llm):
    import threading
    out = run_adhoc(llm, {"worker-3": Fault("hang")}, Resilience(worker_timeout=0.3))
    assert out.decision == "approve"
    assert out.calls["worker-3"] == 2  # timeouts get one retry, not two like errors
    assert out.calls["fallback-worker"] == 1
    timeouts = [e for e in out.events if e.agent == "worker-3" and "no answer after 0.3s" in e.message]
    assert len(timeouts) == 2
    assert "retries exhausted after 2 attempt(s) (timeouts get fewer)" in timeouts[-1].message
    # The abandoned calls were told to stop, so no hung thread is left behind.
    assert not [t for t in threading.enumerate() if t.name == "worker-3-call" and t.is_alive()]


def test_hung_scenario_meets_its_deadline_on_the_stub():
    out = run_scenario(SCENARIOS["hung"], StubLLM(latency=0.05), quiet=True)
    assert out.decision == "approve"
    assert out.calls["worker-3"] == 2 and out.calls["fallback-worker"] == 1
    # Two 2 s deadlines plus the rest of the run: bounded, not "forever". The margin is wide
    # on purpose, since a busy machine can stretch the rest of the run by seconds.
    assert 2 * 2.0 <= out.elapsed < 2 * 2.0 + 10


def test_timeouts_and_errors_have_separate_attempt_limits(llm):
    # A timeout limit of 1: no retry at all for a hang, straight to the fallback worker...
    out = run_adhoc(llm, {"worker-3": Fault("hang")}, Resilience(worker_timeout=0.3, timeout_attempts=1))
    assert out.calls["worker-3"] == 1 and out.calls["fallback-worker"] == 1
    assert out.decision == "approve"
    # ...while an ordinary transient error on the same graph still gets all of max_attempts.
    out = run_adhoc(llm, {"worker-3": Fault("transient", times=2)},
                    Resilience(worker_timeout=5.0, timeout_attempts=1))
    assert out.calls["worker-3"] == 3 and "fallback-worker" not in out.calls
    assert out.decision == "approve"


def test_a_slow_backend_raises_the_deadline_instead_of_timing_out_every_call(llm):
    class SlowBackend(StubLLM):
        min_timeout = 0.8  # like ClaudeLLM.min_timeout: real calls need more than a demo deadline

    out = run_adhoc(SlowBackend(latency=0.05), {"worker-3": Fault("hang", hang_seconds=0.4)},
                    Resilience(worker_timeout=0.1))
    assert out.calls["worker-3"] == 1  # 0.4 s is within the raised 0.8 s deadline
    assert "fallback-worker" not in out.calls


def test_usage_is_still_attributed_when_calls_run_under_a_deadline():
    out = run_adhoc(MeteredStub(latency=0.05), {}, Resilience(worker_timeout=5.0))
    assert {a: u.calls for a, u in out.usage.items()} == ONE_EACH


# -- a missed deadline closes the real request -------------------------------------


class SilentServer:
    """A local HTTP server that reads each request and never answers. It records when each
    connection closed, so a test can see when the client hung up."""

    def __init__(self):
        import socket
        import threading

        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        self.requests = 0
        # time.perf_counter() when each connection closed. An absolute time, so a test measures
        # from its own clock: on a busy machine this server's threads start late, and a clock
        # started here would miss part of the wait.
        self.closed_at: list[float] = []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        import threading

        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return  # server closed
            self.requests += 1
            threading.Thread(target=self._hold, args=(conn,), daemon=True).start()

    def _hold(self, conn):
        import socket
        import time

        conn.settimeout(30)
        try:
            while conn.recv(65536):  # the request, then b"" once the client closes
                pass
        except socket.timeout:
            return  # the client never hung up
        except OSError:
            pass  # a reset is a hang-up too
        finally:
            conn.close()
        self.closed_at.append(time.perf_counter())

    def wait_closed(self, n, limit=5.0):
        import time

        end = time.perf_counter() + limit
        while len(self.closed_at) < n and time.perf_counter() < end:
            time.sleep(0.02)
        return self.closed_at


@pytest.fixture
def silent_claude(monkeypatch):
    """A real ClaudeLLM (real SDK, real HTTP) pointed at the silent local server."""
    from pipeline.llm import ClaudeLLM

    server = SilentServer()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-for-local-server")  # never leaves the machine
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    yield ClaudeLLM(), server
    server.sock.close()


def test_a_claude_request_is_closed_when_its_deadline_passes(silent_claude):
    import time

    from pipeline.faults import AgentTimeoutError
    from pipeline.state import SubTask

    claude, server = silent_claude
    st = SubTask(id="plan", title="Plan", instructions="Write the plan.")
    t0 = time.perf_counter()
    with pytest.raises(AgentTimeoutError, match="request closed"):
        claude.work("task", st, None, timeout=0.5)
    assert time.perf_counter() - t0 < 3
    # The server saw the client hang up at about the deadline: the request is cut, not left open.
    closed = server.wait_closed(1)
    assert len(closed) == 1 and 0.4 <= closed[0] - t0 < 3


def test_a_worker_past_its_deadline_closes_each_request_and_leaves_no_thread(silent_claude):
    import threading

    claude, server = silent_claude

    class SilentWorker3(StubLLM):
        """The stub, except subtask 'plan' goes to the silent server for its first two calls."""

        min_timeout = 0.0
        timeout_grace = 1.0  # like ClaudeLLM: the backstop waits a little longer than the SDK

        def __init__(self):
            super().__init__(latency=0.05)
            self.sent = 0

        def work(self, task, subtask, feedback, context=None, timeout=None):
            if subtask.id == "plan" and self.sent < 2:
                self.sent += 1
                return claude.work(task, subtask, feedback, context, timeout=timeout)
            return super().work(task, subtask, feedback, context, timeout)

    out = run_adhoc(SilentWorker3(), {}, Resilience(worker_timeout=0.5))
    assert out.decision == "approve"
    assert out.calls["worker-3"] == 2 and out.calls["fallback-worker"] == 1  # timeout_attempts
    fails = [e.message for e in out.events if e.agent == "worker-3" and "FAIL" in e.message]
    assert len(fails) == 2 and all("request closed" in m for m in fails)  # not the backstop
    assert server.requests == 2 and len(server.wait_closed(2)) == 2
    assert not [t for t in threading.enumerate() if t.name == "worker-3-call" and t.is_alive()]


# -- a person decides -----------------------------------------------------------


def run_human(llm, answers):
    from dataclasses import replace
    return run_scenario(replace(SCENARIOS["human"], human_answers=answers), llm, quiet=True)


def test_retry_answer_reruns_only_the_gaps_and_the_judge_approves(llm):
    out = run_human(llm, ["retry"])
    assert out.answers == ["retry"] and not out.paused
    assert out.decision == "approve" and out.state["verdict"]["decided_by"] == "judge"
    assert out.calls["worker-3"] == 1  # the good section was not redone
    assert out.calls["fallback-worker"] == 4  # 2 gaps x (failed round 2 + retried round 3)
    assert out.calls["judge"] == 3


def test_accept_answer_ships_the_gaps_labelled_as_a_human_decision(llm):
    out = run_human(llm, ["accept"])
    v = out.state["verdict"]
    assert v["decision"] == "approve_degraded" and v["decided_by"] == "human"
    assert sorted(v["missing"]) == ["landscape", "risks"]
    assert "A person accepted the gaps" in out.state["final_report"]
    assert out.calls["fallback-worker"] == 2  # no extra work


def test_cancel_answer_rejects_and_says_who_decided(llm):
    out = run_human(llm, ["cancel"])
    v = out.state["verdict"]
    assert v["decision"] == "reject" and v["decided_by"] == "human"
    assert v["summary"].startswith("Cancelled by a person")


def test_an_unclear_answer_is_asked_again_not_guessed(llm):
    out = run_human(llm, ["maybe", "cancel"])
    assert out.answers == ["maybe", "cancel"]
    pauses = [e for e in out.events if e.message.startswith("PAUSED")]
    assert len(pauses) == 2 and "'maybe' is not one of" in pauses[1].message
    assert out.state["verdict"]["decision"] == "reject"


def test_without_an_answer_the_run_stays_paused_and_can_be_resumed_later(llm):
    import uuid
    from langgraph.types import Command
    from pipeline.agents import Deps
    from pipeline.faults import FaultInjector
    from pipeline.graph import build_graph
    from pipeline.trace import Tracer

    out = run_human(llm, [])
    assert out.paused and out.answers == []
    assert out.state["verdict"]["decided_by"] == "judge"  # nothing decided yet

    # Same thing by hand: the pause survives in the checkpoint until someone answers.
    sc = SCENARIOS["human"]
    graph = build_graph(Deps(llm=llm, faults=FaultInjector(faults=dict(sc.faults)),
                             trace=Tracer(quiet=True), resilience=sc.resilience))
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    graph.invoke({"task": "t"}, cfg)
    snap = graph.get_state(cfg)
    assert snap.next == ("human_review",)
    assert set(snap.tasks[0].interrupts[0].value["options"]) == {"retry", "accept", "cancel"}
    final = graph.invoke(Command(resume="accept"), cfg)
    assert final["verdict"]["decision"] == "approve_degraded"
    assert graph.get_state(cfg).next == ()


def test_reject_without_human_review_ends_without_pausing(llm):
    out = run("reject", llm)
    assert out.decision == "reject" and not out.paused and out.answers == []


# -- durable runs: resume in a new process --------------------------------------


def test_a_crashed_run_resumes_from_sqlite_with_a_fresh_graph(tmp_path, llm):
    from pipeline.graph import sqlite_checkpointer
    from pipeline.scenarios import resume_run

    db = str(tmp_path / "runs.sqlite")
    first = run_scenario(SCENARIOS["crash"], llm, quiet=True, checkpointer=sqlite_checkpointer(db),
                         resume_after_crash=False)
    assert first.stopped and first.thread_id.startswith("crash-")

    # Nothing shared with the first run but the file: new connection, graph, agents, faults.
    second = resume_run(first.thread_id, llm, sqlite_checkpointer(db), quiet=True)
    assert second.decision == "approve"
    assert second.calls == {"worker-2": 1, "judge": 1}  # workers 1 and 3 came from the file


def test_a_paused_run_waits_in_sqlite_until_someone_answers(tmp_path, llm):
    from pipeline.graph import sqlite_checkpointer
    from pipeline.scenarios import resume_run

    db = str(tmp_path / "runs.sqlite")
    first = run_scenario(SCENARIOS["human"], llm, quiet=True, checkpointer=sqlite_checkpointer(db),
                         answers=[])
    assert first.paused

    later = resume_run(first.thread_id, llm, sqlite_checkpointer(db), quiet=True)
    assert later.paused and later.calls == {}  # no answer: still waiting, nothing ran

    done = resume_run(first.thread_id, llm, sqlite_checkpointer(db), answer="accept", quiet=True)
    assert done.state["verdict"]["decision"] == "approve_degraded"
    assert done.state["verdict"]["decided_by"] == "human"

    again = resume_run(first.thread_id, llm, sqlite_checkpointer(db), answer="retry", quiet=True)
    assert again.calls == {} and again.decision == "approve_degraded"  # finished runs stay finished


def test_resume_rejects_ids_that_are_not_in_the_file(tmp_path, llm):
    from pipeline.graph import sqlite_checkpointer
    from pipeline.scenarios import resume_run

    cp = sqlite_checkpointer(str(tmp_path / "runs.sqlite"))
    with pytest.raises(ValueError, match="not a run id"):
        resume_run("nope-123", llm, cp, quiet=True)
    with pytest.raises(ValueError, match="no run"):
        resume_run("crash-00000000", llm, cp, quiet=True)


def test_crash_and_resume_in_two_real_processes(tmp_path):
    """The real thing: the first process exits after the crash; a second one finishes the run."""
    import os
    import pathlib
    import re
    import subprocess
    import sys

    db = str(tmp_path / "runs.sqlite")
    env = {**os.environ, "PYTHONPATH": str(pathlib.Path(__file__).parents[1] / "src"), "COLUMNS": "400"}
    env.pop("ANTHROPIC_API_KEY", None)  # stay on the offline stub
    cli = [sys.executable, "-m", "pipeline", "--llm", "stub", "--latency", "0.05", "--db", db]

    first = subprocess.run(cli + ["--scenario", "crash"], capture_output=True, text=True,
                           encoding="utf-8", env=env, timeout=120)
    assert first.returncode == 0, first.stderr
    run_id = re.search(r"--resume (\S+)", first.stdout).group(1)

    second = subprocess.run(cli + ["--resume", run_id], capture_output=True, text=True,
                            encoding="utf-8", env=env, timeout=120)
    assert second.returncode == 0, second.stderr
    both = f"--- first process ---\n{first.stdout}\n--- second process ---\n{second.stdout}"
    assert "calls per agent: worker-2=1, judge=1" in second.stdout, both
    assert "APPROVE" in second.stdout, both


# -- circuit breaker across runs ------------------------------------------------


def test_breaker_opens_closes_and_allows_one_probe():
    from pipeline.breaker import CircuitBreaker, ManualClock

    clock = ManualClock()
    b = CircuitBreaker(threshold=2, cooldown=30, clock=clock)
    assert b.before_call("w") == "closed"
    assert not b.record_failure("w")  # 1 of 2
    assert b.record_failure("w")  # 2 of 2: opens
    assert b.before_call("w") == "open" and b.remaining("w") == 30
    clock.advance(29.9)
    assert b.before_call("w") == "open"
    clock.advance(0.1)
    assert b.before_call("w") == "probe"
    assert b.before_call("w") == "open"  # one probe at a time
    assert b.record_failure("w")  # the probe failed: open again, for a new cooldown
    assert b.remaining("w") == 30
    clock.advance(30)
    assert b.before_call("w") == "probe"
    assert b.record_success("w")  # the probe worked: closed
    assert b.before_call("w") == "closed" and b.failures("w") == 0


def test_a_success_resets_the_count_so_only_failures_in_a_row_open_it():
    from pipeline.breaker import CircuitBreaker

    b = CircuitBreaker(threshold=2)
    b.record_failure("w")
    b.record_success("w")
    assert not b.record_failure("w") and b.before_call("w") == "closed"


def test_breaker_scenario_skips_the_dead_backend_then_probes_it():
    out = run_scenario(SCENARIOS["breaker"], StubLLM(latency=0.05), quiet=True)
    assert out.decision == "approve"
    assert [r.get("worker-2", 0) for r in out.runs] == [3, 3, 0, 0, 1]
    assert [r.get("fallback-worker", 0) for r in out.runs] == [1, 1, 1, 1, 0]
    msgs = [e.message for e in out.events if e.agent == "worker-2"]
    assert sum("breaker OPENS" in m for m in msgs) == 1
    assert sum("call skipped" in m for m in msgs) == 2
    assert any("breaker CLOSED" in m for m in msgs)


def test_without_the_breaker_every_run_pays_all_its_retries():
    sc = replace(SCENARIOS["breaker"], resilience=Resilience())
    out = run_scenario(sc, StubLLM(latency=0.05), quiet=True)
    assert [r.get("worker-2", 0) for r in out.runs] == [3, 3, 3, 3, 1]  # 13, not 7


def test_a_failed_probe_is_not_retried_and_reopens_the_breaker():
    sc = replace(SCENARIOS["breaker"], heal_before_run=None)  # the backend never comes back
    out = run_scenario(sc, StubLLM(latency=0.05), quiet=True)
    assert out.decision == "approve"  # the fallback still covers every run
    assert out.runs[-1].get("worker-2") == 1  # the probe: one try, no retries
    assert any("breaker OPENS again" in e.message for e in out.events)


def test_bad_output_does_not_trip_the_breaker():
    # The backend answered, even if the answer was junk: that's the judge's problem, not an outage.
    sc = replace(SCENARIOS["breaker"], faults={"worker-2": Fault("bad_output")}, heal_before_run=None)
    out = run_scenario(sc, StubLLM(latency=0.05), quiet=True)
    assert [r.get("worker-2", 0) for r in out.runs] == [1, 1, 1, 1, 1]
    assert not any("breaker" in e.message for e in out.events if e.agent == "worker-2")


# -- LangGraph Studio graphs ---------------------------------------------------


def test_studio_graphs_match_langgraph_json_and_bring_no_checkpointer(monkeypatch):
    import importlib
    import json
    import pathlib
    monkeypatch.setenv("PIPELINE_LATENCY", "0.05")
    monkeypatch.delenv("PIPELINE_LLM", raising=False)
    studio = importlib.reload(importlib.import_module("pipeline.studio"))
    cfg = json.loads((pathlib.Path(__file__).parents[1] / "langgraph.json").read_text())
    assert set(cfg["graphs"]) == set(SCENARIOS)
    for key, path in cfg["graphs"].items():
        assert path == f"./src/pipeline/studio.py:{key}"
        graph = getattr(studio, key)
        assert graph.checkpointer is None  # the server brings its own persistence
        assert isinstance(graph.builder.nodes, dict)


def test_studio_graph_fails_the_same_way_on_every_run(monkeypatch):
    """One graph serves many runs in Studio: 'fail twice' must mean twice per run."""
    import importlib
    monkeypatch.setenv("PIPELINE_LATENCY", "0.05")
    monkeypatch.delenv("PIPELINE_LLM", raising=False)
    studio = importlib.reload(importlib.import_module("pipeline.studio"))
    for n, thread in enumerate(["run-a", "run-b"], start=1):
        state = studio.transient.invoke({"task": "t"}, {"configurable": {"thread_id": thread}})
        assert state["verdict"]["decision"] == "approve"
        assert studio.INJECTORS["transient"].calls["worker-2"] == 3 * n  # 2 failures + 1 success, each run


# -- every scenario -----------------------------------------------------------


@pytest.mark.parametrize("key", list(SCENARIOS))
def test_every_scenario_meets_its_expected_verdict(key, llm):
    assert run(key, llm).decision == SCENARIOS[key].expect
