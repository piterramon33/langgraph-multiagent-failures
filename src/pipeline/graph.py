"""Wiring: planner -> 3 parallel workers -> judge -> (fallback worker, one section at a time
-> judge)* -> END,
with an optional pause for a person (human_review) before ending on less than the full answer, and
an optional corrector that fixes the judge's notes on approved sections, one at a time."""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from .agents import Deps, make_nodes
from .faults import AgentTimeoutError, TransientAgentError
from .state import PipelineState


def make_serde() -> JsonPlusSerializer:
    # Register our Pydantic type so the checkpoint serializer may restore it on resume.
    return JsonPlusSerializer(allowed_msgpack_modules=[("pipeline.state", "SubTask")])


def sqlite_checkpointer(path: str):
    """A checkpointer that outlives the process: a crashed or paused run can be resumed by a
    new process that opens the same file."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    # Workers run in parallel threads; SqliteSaver serializes access with its own lock.
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False), serde=make_serde())


def build_graph(deps: Deps, checkpointer=None, persistent: bool = True):
    """``persistent=False`` compiles without a checkpointer, for servers that bring their own
    (``langgraph dev`` / Agent Server). The CLI keeps one so a crashed run can be resumed."""
    (planner, fan_out, run_worker, judge, route_after_judge, human_review, route_after_human,
     route_after_fallback, corrector, route_to_corrector) = make_nodes(deps)
    res = deps.resilience

    retry = None
    if res.retry:
        common = dict(initial_interval=0.05, backoff_factor=2.0, jitter=False)  # deterministic demo
        # LangGraph applies the first policy whose retry_on matches, so timeouts (a subclass of
        # TransientAgentError) must come first to get their own, smaller attempt limit.
        retry = [
            RetryPolicy(max_attempts=res.timeout_attempts, retry_on=AgentTimeoutError, **common),
            # Explicit on purpose: the default retry_on skips RuntimeError, ValueError, OSError...
            RetryPolicy(max_attempts=res.max_attempts, retry_on=TransientAgentError, **common),
        ]

    g = StateGraph(PipelineState)
    g.add_node("planner", planner, retry_policy=retry)
    g.add_node("worker", run_worker, retry_policy=retry)
    g.add_node("fallback_worker", run_worker, retry_policy=retry)
    g.add_node("judge", judge, retry_policy=retry)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["worker"])  # fan-out via Send
    g.add_edge("worker", "judge")  # fan-in: judge runs once, after every worker branch
    g.add_node("human_review", human_review)  # only reached when Resilience.human_review is on
    g.add_conditional_edges("judge", route_after_judge, ["fallback_worker", "human_review", "corrector", END])
    g.add_conditional_edges("human_review", route_after_human, ["fallback_worker", "corrector", END])
    g.add_node("corrector", corrector, retry_policy=retry)  # only reached with Resilience.correct_below
    g.add_conditional_edges("corrector", route_to_corrector, ["corrector", END])
    # Redos run one after another, so each sees the ones before it; the judge runs after the last.
    g.add_conditional_edges("fallback_worker", route_after_fallback, ["fallback_worker", "judge"])

    if not persistent:
        return g.compile()
    if checkpointer is None:
        checkpointer = InMemorySaver(serde=make_serde())  # lives as long as this process
    return g.compile(checkpointer=checkpointer)
