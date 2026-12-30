"""Graphs for LangGraph Studio and ``langgraph dev``: one graph per scenario.

``langgraph.json`` points at the variables below, so Studio lists every scenario and you can
watch the planner, the parallel workers, the judge and the recovery round as they run.

* The server brings its own persistence, so these graphs compile without a checkpointer.
* Faults count attempts per thread, so every run of a scenario fails the same way.
* The offline stub is the default, so opening Studio costs nothing. Set
  ``PIPELINE_LLM=claude`` (and an Anthropic credential) to run the agents on Claude.
* ``crash`` uses the naive graph on purpose: the run stops with the error. Studio has no
  "fix the backend" step, so it shows the crash and the checkpoint, not the resume.
* ``breaker`` keeps its breaker for as long as the server runs, on the real clock: start it
  a few times to see it open, then wait out the 30 s cooldown for the probe. Its backend
  never comes back here, so the probe fails and the breaker opens again.

Absolute imports on purpose: the server loads this file by its path, not as ``pipeline.studio``.
"""

from __future__ import annotations

import os
from dataclasses import replace

from pipeline.agents import Deps
from pipeline.breaker import CircuitBreaker
from pipeline.faults import FaultInjector
from pipeline.graph import build_graph
from pipeline.llm import LLM, ClaudeLLM, StubLLM
from pipeline.scenarios import SCENARIOS
from pipeline.trace import Tracer


def _llm() -> LLM:
    if os.environ.get("PIPELINE_LLM", "stub") == "claude":
        return ClaudeLLM()
    return StubLLM(latency=float(os.environ.get("PIPELINE_LATENCY", "0.5")))


INJECTORS: dict[str, FaultInjector] = {}


def _graph(key: str):
    sc = SCENARIOS[key]
    INJECTORS[key] = faults = FaultInjector(faults={k: replace(v) for k, v in sc.faults.items()})
    deps = Deps(llm=_llm(), faults=faults, trace=Tracer(), resilience=sc.resilience,
                breaker=CircuitBreaker(sc.resilience.breaker_threshold, sc.resilience.breaker_cooldown))
    return build_graph(deps, persistent=False)


happy = _graph("happy")
transient = _graph("transient")
crash = _graph("crash")
recover = _graph("recover")
bad_output = _graph("bad_output")
degraded = _graph("degraded")
reject = _graph("reject")
retries_exhausted = _graph("retries_exhausted")
planner_down = _graph("planner_down")
judge_down = _graph("judge_down")
inconsistent = _graph("inconsistent")
hung = _graph("hung")
human = _graph("human")
breaker = _graph("breaker")
flawed = _graph("flawed")
corrected = _graph("corrected")
