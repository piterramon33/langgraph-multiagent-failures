"""Failure taxonomy and a thread-safe fault injector.

Agents in production fail in three different ways, and each one needs a different answer:

* ``TransientAgentError`` - rate limits, timeouts, 5xx. Retrying the same call usually works.
* ``PermanentAgentError`` - bad credentials, a tool backend that is down, invalid input.
  Retrying the same call is pointless; you need isolation, a fallback, or a human.
* Bad output - the call "succeeds" but the answer is garbage. Nothing raises, so only a
  judge / validator downstream can catch it.
* A hang - the call neither answers nor fails. Nothing raises either, so without a deadline
  the whole step waits for it. ``AgentTimeoutError`` turns a hang into a transient error.
"""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal, Optional


class TransientAgentError(Exception):
    """Retryable failure (rate limit, timeout, overloaded upstream)."""


class PermanentAgentError(Exception):
    """Non-retryable failure (auth error, tool down, refusal, invalid request)."""


class AgentTimeoutError(TransientAgentError):
    """The agent missed its deadline; the call was abandoned. Retried like any transient error."""


# bad_output: an obvious non-answer. generic_output: fluent text full of template
# placeholders that ignores what the other workers chose. flawed_output: a good section with one
# wrong figure, so the judge passes it and notes the error. None of the three raises.
# hang: the call blocks (for hang_seconds, or until abandoned) and then answers normally.
FaultKind = Literal["transient", "permanent", "bad_output", "generic_output", "flawed_output", "hang"]


@dataclass
class Fault:
    kind: FaultKind
    times: Optional[int] = None  # fail the first N calls only; None = every call
    hang_seconds: Optional[float] = None  # for "hang": how long it blocks; None = until abandoned
    active: bool = True


@dataclass
class FaultInjector:
    """Decides, per agent name, whether the current call should fail and how.

    It also counts every call per agent. A failed attempt writes nothing to graph state,
    so this counter is how the demo proves which agents ran (and re-ran) and how often.
    """

    faults: dict[str, Fault] = field(default_factory=dict)
    calls: Counter = field(default_factory=Counter)  # total calls per agent
    attempts: Counter = field(default_factory=Counter)  # calls per (run, agent, subtask)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check(self, agent: str, subtask_id: str, run: str = "") -> tuple[int, Optional[FaultKind]]:
        """Register a call. Returns (attempt number for this subtask, fault kind or None).

        Attempts are counted per run (the thread id), so a graph that serves many runs, as in
        LangGraph Studio, gives every run the same faults: "fail twice" means twice per run."""
        with self._lock:
            self.calls[agent] += 1
            self.attempts[(run, agent, subtask_id)] += 1
            n = self.attempts[(run, agent, subtask_id)]
        fault = self.faults.get(agent)
        if fault is None or not fault.active:
            return n, None
        if fault.times is not None and n > fault.times:
            return n, None
        return n, fault.kind

    def raise_for(self, agent: str, kind: FaultKind, attempt: int) -> None:
        if kind == "transient":
            raise TransientAgentError(f"{agent}: HTTP 429 rate limited (simulated, attempt {attempt})")
        if kind == "permanent":
            what = "model API unavailable" if agent in ("planner", "judge") else "search tool backend unavailable"
            raise PermanentAgentError(f"{agent}: {what} (simulated)")

    def clear(self, agent: str) -> None:
        """Turn a fault off, e.g. 'the operator fixed the backend' before a resume."""
        if agent in self.faults:
            self.faults[agent].active = False
