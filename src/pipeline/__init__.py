"""Planner -> 3 parallel workers -> judge, built to show what happens when one agent fails."""

from .agents import Deps, Resilience
from .faults import Fault, FaultInjector, PermanentAgentError, TransientAgentError
from .graph import build_graph
from .llm import ClaudeLLM, StubLLM, make_llm
from .scenarios import SCENARIOS, run_scenario

__all__ = [
    "Deps", "Resilience", "Fault", "FaultInjector", "PermanentAgentError", "TransientAgentError",
    "build_graph", "ClaudeLLM", "StubLLM", "make_llm", "SCENARIOS", "run_scenario",
]
