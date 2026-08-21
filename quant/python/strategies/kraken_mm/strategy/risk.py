"""Risk guards: flatten config + hedge-side clip reservation."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def kill_switch_active() -> bool:
    return _env_bool("KRAKEN_MM_KILL", False)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


@dataclass(frozen=True)
class FlattenConfig:
    """Auto reduce-only flatten when hard net-delta fuse trips (sim-stubbable)."""

    enabled: bool = True
    cooldown_s: float = 5.0
    timeout_s: float = 30.0
    poll_s: float = 0.25
    # Consecutive venue rejects of the *same* attempt before the breaker trips
    # and the runner stops resending (2026-08-20 invalidSize retry storm).
    max_rejects: int = 3
    # Rate limit for the loud breaker log so a stuck book cannot flood journald.
    breaker_log_every_s: float = 30.0

    @classmethod
    def from_env(cls) -> FlattenConfig:
        return cls(
            enabled=_env_bool("KRAKEN_MM_AUTO_FLATTEN", True),
            cooldown_s=max(0.0, _env_float("KRAKEN_MM_FLATTEN_COOLDOWN_S", 5.0)),
            timeout_s=max(0.5, _env_float("KRAKEN_MM_FLATTEN_TIMEOUT_S", 30.0)),
            poll_s=max(0.05, _env_float("KRAKEN_MM_FLATTEN_POLL_S", 0.25)),
            max_rejects=max(1, _env_int("KRAKEN_MM_FLATTEN_MAX_REJECTS", 3)),
            breaker_log_every_s=max(
                1.0, _env_float("KRAKEN_MM_FLATTEN_BREAKER_LOG_S", 30.0)
            ),
        )


def reserve_hedge_side_clips(
    bid_clips: int,
    ask_clips: int,
    net_delta: float,
) -> tuple[int, int]:
    """Always reserve ≥1 clip for the correcting side when ``|net| > 0``."""
    bid = max(0, int(bid_clips))
    ask = max(0, int(ask_clips))
    net = float(net_delta)
    if net > 0.0 and ask < 1:
        ask = 1
    elif net < 0.0 and bid < 1:
        bid = 1
    return bid, ask
