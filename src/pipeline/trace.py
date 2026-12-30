"""Timestamped, thread-safe event log so you can *see* parallelism, retries and recovery."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from rich.console import Console
from rich.markup import escape

COLORS = {
    "planner": "cyan",
    "worker-1": "green",
    "worker-2": "yellow",
    "worker-3": "magenta",
    "fallback-worker": "bright_blue",
    "judge": "bold white",
    "corrector": "bright_cyan",
    "runtime": "red",
    "operator": "bright_black",
}


@dataclass
class Event:
    t: float
    agent: str
    message: str


@dataclass
class Tracer:
    console: Console | None = None
    quiet: bool = False
    events: list[Event] = field(default_factory=list)
    t0: float = field(default_factory=time.perf_counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __call__(self, agent: str, message: str) -> None:
        t = time.perf_counter() - self.t0
        with self._lock:
            self.events.append(Event(t, agent, message))
            if not self.quiet and self.console is not None:
                color = COLORS.get(agent, "white")
                self.console.print(
                    f"[dim]{t:6.2f}s[/dim]  [{color}]{agent:<16}[/{color}] {escape(message)}",
                    highlight=False,
                )

    def reset_clock(self) -> None:
        self.t0 = time.perf_counter()
