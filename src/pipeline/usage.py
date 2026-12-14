"""Token usage and cost per agent.

Failures cost money even when the run recovers: every retry, fallback attempt and extra
judge round is another model call. The meter makes that visible per agent.

How attribution works: a node wraps its model call in ``meter.agent("worker-2")``. LangGraph
runs each node call in one thread, so a thread-local name is enough to know which agent a
response belongs to, even while the three workers run in parallel.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Optional

# USD per million tokens: (input, output, cache read). Anthropic list prices, cached
# 2026-11-03; check https://platform.claude.com/docs/en/about-claude/pricing for current ones.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-opus-4-8": (5.00, 25.00, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}
CACHE_WRITE_MULTIPLIER = 1.25  # 5-minute cache writes cost 1.25x the input price


@dataclass
class AgentUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens, which are billed as output
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost: float = 0.0
    unpriced: bool = False  # a model not in PRICES answered; cost is a lower bound

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens


def price(model: str, input_tokens: int, output_tokens: int,
          cache_read: int = 0, cache_write: int = 0) -> Optional[float]:
    p = PRICES.get(model)
    if p is None:
        return None
    inp, out, read = p
    return (input_tokens * inp + output_tokens * out + cache_read * read
            + cache_write * inp * CACHE_WRITE_MULTIPLIER) / 1_000_000


class UsageMeter:
    """Thread-safe usage totals, keyed by agent name."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local = threading.local()
        self.by_agent: dict[str, AgentUsage] = {}

    @contextmanager
    def agent(self, name: str):
        prev = getattr(self._local, "name", None)
        self._local.name = name
        try:
            yield
        finally:
            self._local.name = prev

    def add(self, model: str, input_tokens: int, output_tokens: int,
            cache_read: int = 0, cache_write: int = 0, call: bool = True) -> None:
        name = getattr(self._local, "name", None) or "unattributed"
        cost = price(model, input_tokens, output_tokens, cache_read, cache_write)
        with self._lock:
            u = self.by_agent.setdefault(name, AgentUsage())
            u.calls += 1 if call else 0
            u.input_tokens += input_tokens
            u.output_tokens += output_tokens
            u.cache_read_tokens += cache_read
            u.cache_write_tokens += cache_write
            if cost is None:
                u.unpriced = True
            else:
                u.cost += cost

    def record(self, response: Any) -> None:
        """Record one Messages API response.

        With server-side fallbacks, ``usage.iterations`` lists every attempt (a declined one
        included) and each is billed at its own model's rates; top-level ``usage`` covers only
        the attempt that produced the message. Without iterations, top-level usage is all.
        """
        usage = response.usage
        iterations = getattr(usage, "iterations", None) or []
        if iterations:
            for i, it in enumerate(iterations):
                self.add(getattr(it, "model", None) or response.model,
                         getattr(it, "input_tokens", 0) or 0, getattr(it, "output_tokens", 0) or 0,
                         getattr(it, "cache_read_input_tokens", 0) or 0,
                         getattr(it, "cache_creation_input_tokens", 0) or 0,
                         call=(i == 0))
            return
        self.add(response.model, usage.input_tokens or 0, usage.output_tokens or 0,
                 getattr(usage, "cache_read_input_tokens", 0) or 0,
                 getattr(usage, "cache_creation_input_tokens", 0) or 0)

    def snapshot(self) -> dict[str, AgentUsage]:
        with self._lock:
            return {k: AgentUsage(**vars(v)) for k, v in self.by_agent.items()}


def total(usage: dict[str, AgentUsage]) -> AgentUsage:
    t = AgentUsage()
    for u in usage.values():
        t.calls += u.calls
        t.input_tokens += u.input_tokens
        t.output_tokens += u.output_tokens
        t.cache_read_tokens += u.cache_read_tokens
        t.cache_write_tokens += u.cache_write_tokens
        t.cost += u.cost
        t.unpriced |= u.unpriced
    return t
