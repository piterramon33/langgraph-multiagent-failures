"""LLM backends.

* ``StubLLM``   - deterministic, offline, no API key. Default; used by tests and CI.
* ``ClaudeLLM`` - real Claude calls via the official Anthropic SDK (structured outputs).

Both expose the same three methods, so the graph never knows which one it is talking to.
"""

from __future__ import annotations

import os
import re
import time
from typing import Optional, Protocol

from .faults import AgentTimeoutError, PermanentAgentError, TransientAgentError
from .usage import UsageMeter
from .state import JudgeReport, Plan, ResultScore, Section, SubTask, WorkerResult


class LLM(Protocol):
    name: str
    meter: Optional[UsageMeter]  # when set, every paid response is recorded here

    def plan(self, task: str) -> Plan: ...

    # ``timeout``: the worker's deadline, in seconds. A backend that can cut its own request
    # (ClaudeLLM) closes the connection when it passes; the stub ignores it.
    def work(self, task: str, subtask: SubTask, feedback: Optional[str],
             context: Optional[list[Section]] = None, timeout: Optional[float] = None) -> str: ...

    def judge(self, task: str, subtasks: list[SubTask], results: list[WorkerResult]) -> JudgeReport: ...

    # Rewrite an approved section to fix what the judge noted. ``context``: the other sections.
    def correct(self, task: str, subtask: SubTask, draft: str, notes: str,
                context: list[Section], timeout: Optional[float] = None) -> str: ...


# ---------------------------------------------------------------------------
# Model-free fallbacks: what the graph uses when the planner or judge is down
# ---------------------------------------------------------------------------

JUNK_MARKERS = ("lorem ipsum", "as an ai", "i cannot help")
# Unfilled template slots such as "[Use Case A/B]", "[Tool X]", "[KPI 1]" or "[Insert date]".
# Deliberately narrow, so citations like "[Gartner]" and markdown links don't match.
PLACEHOLDER = re.compile(r"\[(?:Insert [^\]]+|(?:[A-Z][A-Za-z]* )+(?:[A-Z]|\d)(?:/(?:[A-Z]|\d))?)\]")


def template_plan(task: str) -> Plan:
    """A fixed three-part plan that works for almost any task. Worse than a real plan,
    far better than no plan: it lets the workers start when the planner is down."""
    return Plan(
        subtasks=[
            SubTask(id="landscape", title="Landscape research",
                    instructions=f"Map the current landscape for: {task}. Name key players and trends."),
            SubTask(id="risks", title="Risk analysis",
                    instructions=f"List the main risks and failure modes for: {task}, with mitigations."),
            SubTask(id="plan", title="Action plan",
                    instructions=f"Propose a concrete 30/60/90-day plan for: {task}."),
        ]
    )


def rule_based_review(results: list[WorkerResult], good_score: int = 6) -> JudgeReport:
    """Cheap deterministic checks: is there an answer, and is it obviously junk?

    It can catch empty, tiny or boilerplate output. It cannot judge quality, so a run
    approved by it must be labelled as unreviewed."""
    scores = []
    for r in results:
        text = r["output"].lower()
        slots = sorted(set(PLACEHOLDER.findall(r["output"])))
        if len(text) < 80 or any(m in text for m in JUNK_MARKERS):
            scores.append(ResultScore(subtask_id=r["subtask_id"], score=2,
                                      issues="Off-topic or non-answer; does not address the subtask."))
        elif slots:
            scores.append(ResultScore(subtask_id=r["subtask_id"], score=3,
                                      issues=f"Unfilled template placeholders ({', '.join(slots)}): "
                                             "generic text, not tied to the other sections."))
        else:
            scores.append(ResultScore(subtask_id=r["subtask_id"], score=good_score, issues=""))
    return JudgeReport(scores=scores, summary=f"Rule-checked {len(scores)} result(s).")


# ---------------------------------------------------------------------------
# Offline stub
# ---------------------------------------------------------------------------

# Output for the "flawed_output" fault: specific and useful, with one wrong figure. The error and
# the note are modelled on a real case: Claude's judge scored such a section 7/10 in every review
# (docs/eval/judge.jsonl, set 1, section 3), so it passed. 60,000 / 7,875 = 7.6 months, but the
# saving net of the running cost is 5,375 a month: 11.2 months.
FLAWED_OUTPUT = (
    "Action plan: build the invoice-matching agent in days 1-30, pilot it with 7 people in days "
    "31-60, and roll it out to 20 people by day 90. It costs EUR 60,000 to build and about EUR 2,500 "
    "a month to run. It saves EUR 7,875 a month in handling time, so it pays back in 7.6 months."
)
FLAWED_NOTE = (
    "The payback ignores the EUR 2,500 a month running cost that the section itself lists. On a net "
    "saving of EUR 5,375 a month, payback is about 11 months, not 7.6."
)
FIXED_ENDING = ("a month in handling time, or EUR 5,375 after the running cost, so it pays back in "
                "about 11 months.")


class StubLLM:
    """Deterministic stand-in for a model. ``latency`` makes parallelism visible."""

    name = "stub"
    meter: Optional[UsageMeter] = None  # the stub makes no paid calls, so it records nothing
    min_timeout = 0.0  # any worker deadline works: the stub answers in ``latency`` seconds

    def __init__(self, latency: float = 0.5):
        self.latency = latency

    def plan(self, task: str) -> Plan:
        time.sleep(self.latency / 4)
        return template_plan(task)

    def work(self, task: str, subtask: SubTask, feedback: Optional[str],
             context: Optional[list[Section]] = None, timeout: Optional[float] = None) -> str:
        time.sleep(self.latency)
        redo = " (revised after judge feedback)" if feedback else ""
        fits = (" It reuses the choices already made in: "
                + ", ".join(c["title"] for c in context) + ".") if context else ""
        return (
            f"{subtask.title}{redo}: for '{task}', the three most important findings are "
            f"(1) scope the problem before buying tools, (2) measure a baseline so impact is provable, "
            f"and (3) start with one workflow and expand once it is stable. "
            f"Each point is backed by the instructions: {subtask.instructions}{fits}"
        )

    def judge(self, task: str, subtasks: list[SubTask], results: list[WorkerResult]) -> JudgeReport:
        time.sleep(self.latency / 4)
        report = rule_based_review(results, good_score=8)
        # Scripted, because a stub can't check arithmetic. It lives here and not in
        # rule_based_review: with the LLM judge down, nobody notices this kind of error.
        for r, s in zip(results, report.scores):
            if r["output"] == FLAWED_OUTPUT:
                s.score, s.issues = 7, FLAWED_NOTE
        return report

    def correct(self, task: str, subtask: SubTask, draft: str, notes: str,
                context: list[Section], timeout: Optional[float] = None) -> str:
        time.sleep(self.latency)
        if draft == FLAWED_OUTPUT:  # scripted, like the note it answers
            return draft.replace("a month in handling time, so it pays back in 7.6 months.", FIXED_ENDING)
        return f"{draft} (Corrected after the judge's notes.)"


# ---------------------------------------------------------------------------
# Real Claude backend
# ---------------------------------------------------------------------------


# The prompt measured by scripts/eval_correct.py (docs/measurements.md). Change it and those
# numbers no longer describe it.
CORRECT_SYSTEM = (
    "You are a specialist worker making the last edit to a section you wrote. A reviewer approved it "
    "but listed problems. Fix those problems and change nothing else: keep the structure, the choices "
    "and the wording of everything the reviewer did not question. Redo any calculation a fix affects, "
    "in every place where its result appears. Not every note can be fixed here: if it needs a fact you "
    "were not given, do not invent one, say in the text that the figure is an assumption to confirm; if "
    "it is really about another section, leave it. Never contradict the fixed decisions or the other "
    "sections. Keep it about as long as it was. Return only the corrected section.")


class ClaudeLLM:
    """Claude via the Anthropic SDK.

    SDK-level retries are disabled (``max_retries=0``) on purpose: in this demo the *graph*
    owns retries (LangGraph ``RetryPolicy``), so you can see them happen. SDK errors are
    translated into the demo's failure taxonomy so the graph knows which ones to retry.
    """

    name = "claude"
    meter: Optional[UsageMeter] = None  # set per run; records tokens of every response
    # A worker call takes ~10-25 s, so a scenario's short demo deadline is raised to this.
    min_timeout = 90.0
    # The deadline is the SDK's request timeout, so the SDK closes the connection itself. The
    # graph's own deadline thread waits this much longer, as a backstop that rarely fires.
    timeout_grace = 5.0

    def __init__(self, model: Optional[str] = None):
        import anthropic  # lazy: the stub path must work without network or credentials

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=0)
        self.model = model or os.environ.get("PIPELINE_MODEL", "claude-opus-5-5")

    # -- helpers ------------------------------------------------------------

    def _call(self, fn, **kwargs):
        a = self._anthropic
        try:
            response = fn(
                model=self.model,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # server-side fallback model if a request is refused
                **kwargs,
            )
        except a.APITimeoutError as e:  # before APIConnectionError, its parent class
            # The SDK gave up and closed the connection: the request is cut, not left running.
            # Typed as a timeout so it gets the timeout retry limit, not the one for errors.
            raise AgentTimeoutError(f"no response within the deadline, request closed ({type(e).__name__})") from e
        except (a.RateLimitError, a.InternalServerError, a.APIConnectionError) as e:
            raise TransientAgentError(f"{type(e).__name__}: {e}") from e
        except a.APIStatusError as e:  # 400/401/403/404 ... retrying will not help
            raise PermanentAgentError(f"{type(e).__name__}: {e}") from e
        if self.meter is not None:  # before the refusal check: a declined call can still bill
            self.meter.record(response)
        if response.stop_reason == "refusal":
            raise PermanentAgentError("model refused the request")
        return response

    def _parse(self, schema, system: str, prompt: str, effort: str):
        response = self._call(
            self.client.beta.messages.parse,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
            output_config={"effort": effort},
        )
        if response.parsed_output is None:
            raise PermanentAgentError("structured output missing from response")
        return response.parsed_output

    # -- agent roles --------------------------------------------------------

    def plan(self, task: str) -> Plan:
        plan = self._parse(
            Plan,
            # The workers can't see each other, but the judge checks that their results fit
            # together. Left to itself, the planner kept subtasks apart by telling a worker to
            # stay generic ("refer to the selected platform"), and the judge then rejected that
            # section for placeholders. Shared decisions have to be made here, once, for everyone.
            system="You are a planner. Split the task into exactly three subtasks that three "
                   "specialists will work on in parallel, without seeing each other's work. A "
                   "reviewer will then check that the three results fit together: the same use "
                   "cases, tools, names and numbers, and no placeholders. So when a subtask depends "
                   "on a choice another subtask makes (such as which use case to pilot, which "
                   "platform, the budget or the success metrics), make that choice yourself in the "
                   "plan and write it into the instructions of every subtask that needs it. Never "
                   "tell a specialist to stay generic, to use placeholders, or to avoid naming "
                   "something another subtask decides.",
            prompt=f"Task: {task}",
            effort="low",
        )
        if len(plan.subtasks) != 3:
            raise PermanentAgentError(f"planner returned {len(plan.subtasks)} subtasks, expected 3")
        return plan

    def work(self, task: str, subtask: SubTask, feedback: Optional[str],
             context: Optional[list[Section]] = None, timeout: Optional[float] = None) -> str:
        prompt = f"Overall task: {task}\n\nYour subtask: {subtask.title}\n{subtask.instructions}"
        if context:
            sections = "\n\n".join(f'<section title="{c["title"]}">\n{c["output"]}\n</section>'
                                    for c in context)
            prompt += ("\n\nOther specialists already wrote these sections of the same answer. "
                       "Yours must fit with them: reuse the use cases, tools, names "
                       "and numbers they chose, don't contradict or repeat them, and don't leave "
                       f"placeholders.\n\n{sections}")
        if feedback:
            prompt += f"\n\nA previous attempt was rejected. Feedback to address:\n{feedback}"
        client = self.client if timeout is None else self.client.with_options(timeout=timeout)
        response = self._call(
            client.beta.messages.create,
            max_tokens=4000,
            system="You are a specialist worker. Answer only your subtask, in under 200 words.",
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low"},
        )
        return "".join(b.text for b in response.content if b.type == "text").strip()

    def judge(self, task: str, subtasks: list[SubTask], results: list[WorkerResult]) -> JudgeReport:
        by_id = {s.id: s for s in subtasks}
        blocks = "\n\n".join(
            f"<result subtask_id=\"{r['subtask_id']}\" title=\"{by_id[r['subtask_id']].title}\">\n"
            f"{r['output']}\n</result>"
            for r in results
        )
        return self._parse(
            JudgeReport,
            system="You are a strict reviewer. Score each result 0-10 for how well it answers its "
                   "subtask AND fits with the other results. The results were written in parallel "
                   "by specialists who could not see each other, so check them against each other: "
                   "if a result ignores, contradicts or duplicates choices made in another (use "
                   "cases, tools, numbers), or leaves template placeholders like [Tool X], lower its "
                   "score and name the other section in its issues. Blame the result that deviates, "
                   "not the one it deviates from. Below 6 means it must be redone. List concrete issues.",
            prompt=f"Overall task: {task}\n\n{blocks}",
            effort="medium",
        )

    def correct(self, task: str, subtask: SubTask, draft: str, notes: str,
                context: list[Section], timeout: Optional[float] = None) -> str:
        others = "\n\n".join(f'<section title="{c["title"]}">\n{c["output"]}\n</section>' for c in context)
        prompt = (f"Overall task: {task}\n\nYour subtask: {subtask.title}\n{subtask.instructions}\n\n"
                  f"The other sections of the same report:\n\n{others}\n\n"
                  f"<your_section>\n{draft}\n</your_section>\n\n"
                  f"<reviewer_notes>\n{notes}\n</reviewer_notes>")
        client = self.client if timeout is None else self.client.with_options(timeout=timeout)
        response = self._call(
            client.beta.messages.create,
            max_tokens=8000,
            system=CORRECT_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low"},
        )
        if response.stop_reason == "max_tokens":
            raise PermanentAgentError("the correction was cut off at the token limit")
        return "".join(b.text for b in response.content if b.type == "text").strip()


def make_llm(kind: str = "auto", latency: float = 0.5) -> LLM:
    if kind == "claude" or (kind == "auto" and os.environ.get("ANTHROPIC_API_KEY")):
        return ClaudeLLM()
    return StubLLM(latency=latency)
