"""Circuit breaker: stop calling a backend that keeps failing, then probe it after a cooldown.

Retries help a single call. They don't help the next run: each new run retries a dead backend
from scratch, paying every attempt (and every wait) again. A breaker remembers across runs.

* closed    - calls go through. Each failed node outcome (retries exhausted) counts; a
              success resets the count. After ``threshold`` failures in a row it opens.
* open      - calls are skipped without touching the backend, for ``cooldown`` seconds.
* half-open - after the cooldown, one call goes through as a probe, with no retries. Success
              closes the breaker; failure opens it for another cooldown.

The state lives in memory, so it is shared by the runs of one process. Several processes
would need a shared store (Redis, a database row) to agree on it.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Literal

Gate = Literal["closed", "probe", "open"]


@dataclass
class _Circuit:
    failures: int = 0
    state: Literal["closed", "open", "half_open"] = "closed"
    opened_at: float = 0.0


@dataclass
class CircuitBreaker:
    threshold: int = 2  # failed node outcomes in a row before the breaker opens
    cooldown: float = 30.0  # seconds it stays open before one probe call
    clock: Callable[[], float] = time.monotonic  # injectable, so a demo or test needn't wait
    circuits: dict[str, _Circuit] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def before_call(self, key: str) -> Gate:
        """'closed': call normally. 'probe': this call is the one trial after the cooldown, and
        must not be retried. 'open': skip the call."""
        with self._lock:
            c = self.circuits.setdefault(key, _Circuit())
            if c.state == "closed":
                return "closed"
            if c.state == "open" and self.clock() - c.opened_at >= self.cooldown:
                c.state = "half_open"
                return "probe"
            return "open"  # still cooling down, or another call is already probing

    def remaining(self, key: str) -> float:
        """Seconds until the next probe (0 if the breaker isn't open)."""
        with self._lock:
            c = self.circuits.get(key)
            if c is None or c.state != "open":
                return 0.0
            return max(0.0, self.cooldown - (self.clock() - c.opened_at))

    def failures(self, key: str) -> int:
        with self._lock:
            return self.circuits.get(key, _Circuit()).failures

    def record_success(self, key: str) -> bool:
        """Returns True if this success closed an open breaker (a probe that worked)."""
        with self._lock:
            c = self.circuits.setdefault(key, _Circuit())
            was_open = c.state != "closed"
            c.failures, c.state = 0, "closed"
            return was_open

    def record_failure(self, key: str) -> bool:
        """Count one failed outcome. Returns True if the breaker (re)opened just now."""
        with self._lock:
            c = self.circuits.setdefault(key, _Circuit())
            c.failures += 1
            if c.state == "half_open" or (c.state == "closed" and c.failures >= self.threshold):
                c.state, c.opened_at = "open", self.clock()
                return True
            return False


class ManualClock:
    """A clock the demo moves by hand, so 'thirty seconds later' takes no time."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds
