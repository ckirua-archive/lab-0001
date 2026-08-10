"""Retry / backoff helpers for Kraken REST resilience."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class BackoffPolicy:
    """Exponential backoff with full jitter."""

    base_s: float = 0.5
    factor: float = 2.0
    cap_s: float = 20.0
    jitter: float = 1.0  # 1.0 = full jitter in [0, delay]

    def delay(self, attempt: int) -> float:
        """Sleep duration before ``attempt`` (0-based) retry."""
        exp = min(self.cap_s, self.base_s * (self.factor**attempt))
        if self.jitter <= 0:
            return exp
        # Full jitter scaled by ``jitter`` (1.0 → uniform in [0, exp]).
        return random.uniform(0.0, exp * self.jitter)


# Defaults tuned for Kraken private REST (conservative under rate limits).
DEFAULT_BACKOFF = BackoffPolicy(base_s=0.6, factor=2.0, cap_s=20.0, jitter=1.0)
RATE_LIMIT_BACKOFF = BackoffPolicy(base_s=1.5, factor=2.0, cap_s=45.0, jitter=1.0)


def sleep_backoff(policy: BackoffPolicy, attempt: int) -> float:
    """Sleep according to policy; return the sleep duration used."""
    d = policy.delay(attempt)
    if d > 0:
        time.sleep(d)
    return d


def with_backoff(
    fn: Callable[[], T],
    *,
    max_attempts: int,
    should_retry: Callable[[BaseException], bool],
    policy: BackoffPolicy = DEFAULT_BACKOFF,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
) -> T:
    """Call ``fn`` with retries. Raises last exception if all attempts fail."""
    last: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except BaseException as e:
            last = e
            if attempt + 1 >= max_attempts or not should_retry(e):
                raise
            delay = policy.delay(attempt)
            if on_retry is not None:
                on_retry(attempt, e, delay)
            if delay > 0:
                time.sleep(delay)
    assert last is not None
    raise last
