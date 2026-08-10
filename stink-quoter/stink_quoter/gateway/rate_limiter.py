"""Per-venue token-bucket rate limiter for the exchange gateway.

Public spot + futures REST that share Kraken public IP limits use one shared
bucket (``spot_public`` / ``futures_public`` / ``kraken_public`` aliases).

Defaults are conservative for multipair (env-overridable)::

    STINK_KRAKEN_REST_RPS=1.0
    STINK_KRAKEN_REST_BURST=3.0
    STINK_KRAKEN_PRIVATE_REST_RPS=1.5
    STINK_KRAKEN_PRIVATE_REST_BURST=4.0

Related gateway/runner knobs (not bucket math, but private REST budget)::

    STINK_OPEN_ORDERS_CACHE_TTL_S=3.0          # gateway spot OpenOrders coalesce
    STINK_FUTURES_OPEN_ORDERS_CACHE_TTL_S=3.0  # REST fallback only (WS preferred)
    STINK_ORDER_SYNC_MIN_S=10.0                # spot broker OpenOrders poll gate
    STINK_FUTURES_BOOK_SYNC_MIN_S=10.0         # futures REST book poll when WS down
    STINK_FUTURES_REST_REFRESH_S=90.0          # per-pair spot-proxy cadence (≤1/cycle)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

log = logging.getLogger("stink_quoter.gateway.rate_limiter")

# Routine local pacing is DEBUG; INFO only for long waits / remote cooldown,
# and at most once per venue in this window (ops heartbeat).
_WAIT_DEBUG_S = 0.05
_WAIT_INFO_S = 2.0
_WAIT_INFO_INTERVAL_S = 30.0

# Aliases → one shared public bucket instance.
PUBLIC_VENUE_ALIASES = frozenset({"kraken_public", "spot_public", "futures_public"})


@dataclass
class BucketConfig:
    """``rate`` tokens/sec, ``burst`` max tokens, ``min_interval`` floor between takes."""

    rate: float = 5.0
    burst: float = 10.0
    min_interval: float = 0.05


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def public_bucket_config() -> BucketConfig:
    """Conservative public REST defaults (~1 rps, burst 3)."""
    rps = max(0.05, _env_float("STINK_KRAKEN_REST_RPS", 1.0))
    burst = max(1.0, _env_float("STINK_KRAKEN_REST_BURST", 3.0))
    # Floor gap ≈ 1/rps so sustained cannot exceed configured RPS.
    min_interval = max(0.05, 1.0 / rps)
    return BucketConfig(rate=rps, burst=burst, min_interval=min_interval)


def private_bucket_config() -> BucketConfig:
    """Slightly higher private/trading bucket (separate from public)."""
    rps = max(0.05, _env_float("STINK_KRAKEN_PRIVATE_REST_RPS", 1.5))
    burst = max(1.0, _env_float("STINK_KRAKEN_PRIVATE_REST_BURST", 4.0))
    min_interval = max(0.05, 1.0 / rps)
    return BucketConfig(rate=rps, burst=burst, min_interval=min_interval)


def default_venue_configs() -> dict[str, BucketConfig]:
    """Build venue configs (public aliases share one config object for clarity)."""
    pub = public_bucket_config()
    priv = private_bucket_config()
    return {
        "spot_private": priv,
        "futures_private": priv,
        "kraken_public": pub,
        "spot_public": pub,
        "futures_public": pub,
    }


# Module-level snapshot of defaults at import (tests may rebuild via factories).
DEFAULT_VENUES: dict[str, BucketConfig] = default_venue_configs()


class TokenBucket:
    def __init__(self, cfg: BucketConfig, *, name: str = "") -> None:
        self.name = name or "bucket"
        self.rate = float(cfg.rate)
        self.burst = float(cfg.burst)
        self.min_interval = float(cfg.min_interval)
        self._tokens = float(cfg.burst)
        self._updated = time.monotonic()
        self._last_take = 0.0
        self._lock = threading.Lock()
        self.limited_until = 0.0
        self.hits = 0
        self.last_error = ""
        self._last_wait_info_mono = 0.0

    def _log_wait(
        self,
        *,
        waited: float,
        est: float | None = None,
        remote: bool = False,
        done: bool = False,
    ) -> None:
        """DEBUG for routine pacing; INFO for long/remote or sparse heartbeat."""
        amount = float(waited if done else (est if est is not None else waited))
        if amount < _WAIT_DEBUG_S and not remote:
            return
        now = time.monotonic()
        heartbeat = (now - self._last_wait_info_mono) >= _WAIT_INFO_INTERVAL_S
        use_info = remote or amount >= _WAIT_INFO_S or heartbeat
        if use_info:
            self._last_wait_info_mono = now
        level = logging.INFO if use_info else logging.DEBUG
        if done:
            log.log(
                level,
                "rate_limiter wait=%.2fs venue=%s rate=%.2f burst=%.1f%s",
                waited,
                self.name,
                self.rate,
                self.burst,
                " (remote cooldown)" if remote else "",
            )
        else:
            log.log(
                level,
                "rate_limiter waiting venue=%s est=%.2fs (%s)",
                self.name,
                amount,
                "remote cooldown" if remote else "local pace / cooldown",
            )

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._updated)
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate)
        self._updated = now

    def note_remote_limit(self, message: str, *, cooldown_s: float) -> None:
        """Reactive cooldown: extend limited_until and empty the bucket."""
        with self._lock:
            self.hits += 1
            self.last_error = message
            self.limited_until = max(self.limited_until, time.time() + max(0.0, cooldown_s))
            self._tokens = 0.0
            self._updated = time.monotonic()

    def cooldown_remaining(self) -> float:
        with self._lock:
            return max(0.0, self.limited_until - time.time())

    def should_slow_poll(self) -> bool:
        return self.cooldown_remaining() > 0.0

    def poll_delay(self, base_poll_s: float) -> float:
        rem = self.cooldown_remaining()
        if rem <= 0:
            return max(1.0, base_poll_s)
        return max(base_poll_s, min(60.0, rem + 1.0))

    def acquire(self, tokens: float = 1.0, *, timeout: float = 60.0) -> float:
        """Block until tokens available. Return seconds waited."""
        deadline = time.monotonic() + max(0.0, timeout)
        waited = 0.0
        logged_wait = False
        saw_remote = False
        while True:
            with self._lock:
                now_wall = time.time()
                remote = max(0.0, self.limited_until - now_wall)
                now = time.monotonic()
                self._refill(now)
                since = now - self._last_take
                need_gap = max(0.0, self.min_interval - since)
                if remote <= 0 and self._tokens >= tokens and need_gap <= 0:
                    self._tokens -= tokens
                    self._last_take = now
                    if waited > _WAIT_DEBUG_S:
                        self._log_wait(waited=waited, remote=saw_remote, done=True)
                    return waited
                if remote > 0:
                    saw_remote = True
                sleep_for = max(remote, need_gap, 0.01)
                if self._tokens < tokens and self.rate > 0:
                    sleep_for = max(sleep_for, (tokens - self._tokens) / self.rate)
            if time.monotonic() + sleep_for > deadline:
                raise TimeoutError(
                    f"rate limiter acquire timeout after {timeout:.1f}s venue={self.name}"
                )
            # One log when we first know we will wait (level chosen inside helper).
            if not logged_wait and waited + sleep_for > _WAIT_DEBUG_S:
                self._log_wait(
                    waited=waited,
                    est=waited + sleep_for,
                    remote=saw_remote,
                    done=False,
                )
                logged_wait = True
            chunk = min(sleep_for, 0.25)
            time.sleep(chunk)
            waited += chunk

    def snapshot(self) -> dict[str, float | int | str]:
        with self._lock:
            self._refill(time.monotonic())
            return {
                "tokens": round(self._tokens, 3),
                "burst": self.burst,
                "rate": self.rate,
                "hits": self.hits,
                "cooldown_remaining": max(0.0, self.limited_until - time.time()),
                "last_error": self.last_error,
                "name": self.name,
            }


class VenueRateLimiter:
    """Named buckets for spot/futures private+public (shared public aliases)."""

    def __init__(self, venues: dict[str, BucketConfig] | None = None) -> None:
        cfgs = venues if venues is not None else default_venue_configs()
        self._buckets: dict[str, TokenBucket] = {}
        public_bucket: TokenBucket | None = None
        for name, cfg in cfgs.items():
            if name in PUBLIC_VENUE_ALIASES:
                if public_bucket is None:
                    public_bucket = TokenBucket(cfg, name="kraken_public")
                self._buckets[name] = public_bucket
            else:
                self._buckets[name] = TokenBucket(cfg, name=name)
        # Ensure public aliases exist even if caller omitted them.
        if public_bucket is None:
            public_bucket = TokenBucket(public_bucket_config(), name="kraken_public")
        for alias in PUBLIC_VENUE_ALIASES:
            self._buckets.setdefault(alias, public_bucket)

    def bucket(self, venue: str) -> TokenBucket:
        if venue not in self._buckets:
            if venue in PUBLIC_VENUE_ALIASES:
                pub = self._buckets.get("kraken_public")
                if pub is None:
                    pub = TokenBucket(public_bucket_config(), name="kraken_public")
                    self._buckets["kraken_public"] = pub
                self._buckets[venue] = pub
            else:
                self._buckets[venue] = TokenBucket(BucketConfig(), name=venue)
        return self._buckets[venue]

    def acquire(self, venue: str, tokens: float = 1.0, *, timeout: float = 60.0) -> float:
        return self.bucket(venue).acquire(tokens, timeout=timeout)

    def status(self) -> dict[str, dict[str, float | int | str]]:
        # Deduplicate shared public bucket in status under kraken_public + aliases.
        seen: set[int] = set()
        out: dict[str, dict[str, float | int | str]] = {}
        for name, b in self._buckets.items():
            snap = b.snapshot()
            out[name] = snap
            seen.add(id(b))
        return out


__all__ = [
    "BucketConfig",
    "DEFAULT_VENUES",
    "PUBLIC_VENUE_ALIASES",
    "TokenBucket",
    "VenueRateLimiter",
    "default_venue_configs",
    "private_bucket_config",
    "public_bucket_config",
]
