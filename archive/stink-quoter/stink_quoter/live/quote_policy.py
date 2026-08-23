"""Pure quote-reconcile policy: amend threshold, post-only cooldown, poll pacing.

Knobs (env, all optional)::

    STINK_AMEND_BPS              default 12.0   (was 5 — quieter markets)
    STINK_POST_ONLY_COOLDOWN_S   default 30.0
    STINK_POST_ONLY_NUDGE_BPS    default 5.0    (farther from mid on reject)
    STINK_POLL_IDLE_S            default 45.0
    STINK_POLL_ACTIVE_S          default 15.0   (or CLI --poll)
    STINK_POLL_HOLDING_S         default 10.0
    STINK_RATE_LIMIT_EXTRA_S     default 30.0
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return float(raw)


@dataclass(frozen=True, slots=True)
class QuotePolicy:
    """Live quote churn / cooldown / poll pacing knobs."""

    amend_bps: float = 12.0
    post_only_cooldown_s: float = 30.0
    post_only_nudge_bps: float = 5.0
    poll_idle_s: float = 45.0
    poll_active_s: float = 15.0
    poll_holding_s: float = 10.0
    rate_limit_extra_s: float = 30.0


def load_quote_policy(*, poll_active_s: float | None = None) -> QuotePolicy:
    """Build policy from env; ``poll_active_s`` is CLI ``--poll`` when env unset."""
    if os.environ.get("STINK_POLL_ACTIVE_S", "").strip():
        active = _env_float("STINK_POLL_ACTIVE_S", 15.0)
    elif poll_active_s is not None:
        active = float(poll_active_s)
    else:
        active = 15.0
    return QuotePolicy(
        amend_bps=_env_float("STINK_AMEND_BPS", 12.0),
        post_only_cooldown_s=_env_float("STINK_POST_ONLY_COOLDOWN_S", 30.0),
        post_only_nudge_bps=_env_float("STINK_POST_ONLY_NUDGE_BPS", 5.0),
        poll_idle_s=_env_float("STINK_POLL_IDLE_S", 45.0),
        poll_active_s=active,
        poll_holding_s=_env_float("STINK_POLL_HOLDING_S", 10.0),
        rate_limit_extra_s=_env_float("STINK_RATE_LIMIT_EXTRA_S", 30.0),
    )


def limit_drift_bps(resting_px: float, desired_px: float) -> float:
    """Absolute limit drift in bps vs resting price. 0 if resting invalid."""
    if resting_px <= 0 or desired_px <= 0:
        return 0.0
    return abs(desired_px - resting_px) / resting_px * 1e4


def should_replace_limit(
    resting_px: float,
    desired_px: float,
    amend_bps: float,
) -> bool:
    """True when desired limit drifted enough to justify cancel+repost."""
    if amend_bps <= 0:
        return True
    return limit_drift_bps(resting_px, desired_px) >= amend_bps


def is_post_only_reject(exc: BaseException | str) -> bool:
    """Detect Kraken post-only / would-take rejects (burn rate-limit points)."""
    msg = str(exc).lower()
    if "post only" in msg or "post-only" in msg:
        return True
    if "would be immediately" in msg and "taken" in msg:
        return True
    if "immediate or cancel" in msg and "post" in msg:
        return True
    return False


def nudge_buy_limit_away_from_mid(
    limit: float,
    mid: float | None,
    nudge_bps: float,
) -> float:
    """For a buy stink: push limit farther below mid (more stinky).

    If mid is unknown/invalid, scale limit down by ``nudge_bps`` directly.
    Never raises the limit toward mid.
    """
    if limit <= 0 or nudge_bps <= 0:
        return limit
    nudged = limit * (1.0 - nudge_bps * 1e-4)
    if mid is not None and mid > 0:
        # Also keep a mid-relative floor so we don't hug the touch after reject.
        mid_floor = mid * (1.0 - nudge_bps * 1e-4)
        nudged = min(nudged, mid_floor)
    return nudged


def choose_poll_seconds(
    policy: QuotePolicy,
    *,
    armed: bool,
    holding: bool,
    rate_limited: bool = False,
) -> float:
    """Slower when idle/unarmed; faster with inventory or armed quotes."""
    if holding:
        base = policy.poll_holding_s
    elif armed:
        base = policy.poll_active_s
    else:
        base = policy.poll_idle_s
    if rate_limited:
        base = max(base, policy.poll_idle_s) + policy.rate_limit_extra_s
    return max(1.0, float(base))


def rate_limit_remaining_s(client: Any, *, now: float | None = None) -> float:
    """Duck-type optional REST-layer rate-limit signal.

    Recognizes:
    - ``client.rate_limit`` with ``should_slow_poll`` / ``cooldown_remaining`` /
      ``poll_delay`` (kraken_rest.RateLimitState)
    - ``rate_limit_backoff_until``, ``backoff_until``, ``_rate_limit_until``
    - ``last_rate_limit_ts`` / ``rate_limited`` / ``rate_limit_penalty_s()``
    """
    if client is None:
        return 0.0
    now = float(now if now is not None else time.time())

    rl = getattr(client, "rate_limit", None)
    if rl is not None:
        rem_fn = getattr(rl, "cooldown_remaining", None)
        if callable(rem_fn):
            try:
                rem = float(rem_fn())
                if rem > 0:
                    return rem
            except (TypeError, ValueError):
                pass
        slow_fn = getattr(rl, "should_slow_poll", None)
        if callable(slow_fn):
            try:
                if slow_fn():
                    return 1.0
            except (TypeError, ValueError):
                pass
        until = getattr(rl, "until", None) or getattr(rl, "cooldown_until", None) or getattr(
            rl, "limited_until", None
        )
        if until is not None:
            try:
                rem = float(until) - now
                if rem > 0:
                    return rem
            except (TypeError, ValueError):
                pass

    for attr in (
        "rate_limit_backoff_until",
        "backoff_until",
        "_rate_limit_until",
        "rate_limit_until",
    ):
        until = getattr(client, attr, None)
        if until is None:
            continue
        try:
            rem = float(until) - now
        except (TypeError, ValueError):
            continue
        if rem > 0:
            return rem

    flag = getattr(client, "rate_limited", None)
    if flag is True:
        return 1.0

    ts = getattr(client, "last_rate_limit_ts", None)
    if ts is not None:
        try:
            age = now - float(ts)
        except (TypeError, ValueError):
            return 0.0
        # Treat a rate-limit hit in the last 15s as still hot.
        if 0 <= age < 15.0:
            return max(0.0, 15.0 - age)

    getter = getattr(client, "rate_limit_penalty_s", None)
    if callable(getter):
        try:
            return max(0.0, float(getter()))
        except (TypeError, ValueError):
            return 0.0

    return 0.0


def is_rate_limited(client: Any, *, now: float | None = None) -> bool:
    return rate_limit_remaining_s(client, now=now) > 0.0


def resolve_poll_delay(
    policy: QuotePolicy,
    client: Any,
    *,
    armed: bool,
    holding: bool,
) -> float:
    """Combine quote pacing with optional REST ``rate_limit.poll_delay``."""
    rl_hot = is_rate_limited(client)
    delay = choose_poll_seconds(
        policy, armed=armed, holding=holding, rate_limited=rl_hot
    )
    if client is None:
        return delay
    rl = getattr(client, "rate_limit", None)
    if rl is None:
        return delay
    poll_fn = getattr(rl, "poll_delay", None)
    if callable(poll_fn):
        try:
            # Pass our policy-chosen base so REST stretch stacks on idle/active pacing.
            delay = max(delay, float(poll_fn(delay)))
        except (TypeError, ValueError):
            pass
    return delay
