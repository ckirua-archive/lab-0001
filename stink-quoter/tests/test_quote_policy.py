"""Unit tests for live quote reconcile / poll pacing policy."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.live.quote_policy import (
    QuotePolicy,
    choose_poll_seconds,
    is_post_only_reject,
    is_rate_limited,
    limit_drift_bps,
    load_quote_policy,
    nudge_buy_limit_away_from_mid,
    rate_limit_remaining_s,
    resolve_poll_delay,
    should_replace_limit,
)


def test_amend_threshold_default_quieter_than_5bps():
    p = load_quote_policy()
    assert p.amend_bps == 12.0
    # 8 bps drift should NOT replace at default 12
    assert not should_replace_limit(100.0, 100.08, p.amend_bps)
    # 15 bps should
    assert should_replace_limit(100.0, 100.15, p.amend_bps)


def test_limit_drift_and_replace_edge():
    assert limit_drift_bps(100.0, 100.12) == pytest.approx(12.0)
    # Exact boundary: drift == threshold → replace
    assert should_replace_limit(100.0, 100.12, 12.0)
    assert not should_replace_limit(100.0, 100.11, 12.0)
    assert not should_replace_limit(0.0, 100.0, 12.0)  # invalid resting



def test_post_only_reject_detection():
    assert is_post_only_reject(
        RuntimeError("Kraken private error: EOrder:Post only order would be immediately taken")
    )
    assert is_post_only_reject("post-only rejected")
    assert not is_post_only_reject(RuntimeError("EOrder:Insufficient funds"))


def test_nudge_buy_more_stinky():
    # Pure scale when mid unknown
    assert nudge_buy_limit_away_from_mid(100.0, None, 5.0) == pytest.approx(99.95)
    # With mid: never raise toward mid
    out = nudge_buy_limit_away_from_mid(99.0, 100.0, 10.0)
    assert out < 99.0
    assert out <= 100.0 * (1.0 - 10.0 * 1e-4)


def test_poll_pacing_idle_vs_armed_vs_holding():
    p = QuotePolicy(
        poll_idle_s=45.0,
        poll_active_s=15.0,
        poll_holding_s=10.0,
        rate_limit_extra_s=30.0,
    )
    assert choose_poll_seconds(p, armed=False, holding=False) == 45.0
    assert choose_poll_seconds(p, armed=True, holding=False) == 15.0
    assert choose_poll_seconds(p, armed=False, holding=True) == 10.0
    # holding wins over armed
    assert choose_poll_seconds(p, armed=True, holding=True) == 10.0
    # rate-limit stretches
    assert choose_poll_seconds(p, armed=False, holding=False, rate_limited=True) == 75.0


def test_load_quote_policy_env_and_cli_poll():
    with mock.patch.dict(os.environ, {}, clear=False):
        for k in (
            "STINK_AMEND_BPS",
            "STINK_POLL_ACTIVE_S",
            "STINK_POLL_IDLE_S",
            "STINK_POST_ONLY_COOLDOWN_S",
            "STINK_POST_ONLY_NUDGE_BPS",
            "STINK_POLL_HOLDING_S",
            "STINK_RATE_LIMIT_EXTRA_S",
        ):
            os.environ.pop(k, None)
        p = load_quote_policy(poll_active_s=20.0)
        assert p.poll_active_s == 20.0
        assert p.amend_bps == 12.0
        assert p.post_only_cooldown_s == 30.0
        assert p.post_only_nudge_bps == 5.0
        assert p.poll_idle_s == 45.0
        assert p.poll_holding_s == 10.0

    with mock.patch.dict(
        os.environ,
        {
            "STINK_AMEND_BPS": "15",
            "STINK_POLL_IDLE_S": "60",
            "STINK_POLL_ACTIVE_S": "12",
            "STINK_POST_ONLY_COOLDOWN_S": "45",
        },
        clear=False,
    ):
        p2 = load_quote_policy(poll_active_s=20.0)
        assert p2.amend_bps == 15.0
        assert p2.poll_idle_s == 60.0
        assert p2.poll_active_s == 12.0  # env wins over CLI
        assert p2.post_only_cooldown_s == 45.0


def test_rate_limit_duck_type_kraken_rest_state():
    now = time.time()

    class RL:
        def __init__(self) -> None:
            self.limited_until = now + 20.0

        def should_slow_poll(self) -> bool:
            return self.limited_until > time.time()

        def cooldown_remaining(self) -> float:
            return max(0.0, self.limited_until - time.time())

        def poll_delay(self, base: float) -> float:
            rem = self.cooldown_remaining()
            return max(base, rem + 1.0) if rem > 0 else base

    client = SimpleNamespace(rate_limit=RL())
    assert is_rate_limited(client)
    rem = rate_limit_remaining_s(client)
    assert rem > 15.0

    p = QuotePolicy(poll_idle_s=45.0, poll_active_s=15.0, poll_holding_s=10.0, rate_limit_extra_s=5.0)
    delay = resolve_poll_delay(p, client, armed=False, holding=False)
    # idle 45 + extra 5 = 50, then poll_delay stretches to rem+1 ≈ 21... wait rem~20 so max(50, 21)=50
    assert delay >= 45.0


def test_rate_limit_duck_type_plain_until_attr():
    client = SimpleNamespace(rate_limit_backoff_until=time.time() + 8.0)
    assert is_rate_limited(client)
    assert rate_limit_remaining_s(client) > 5.0
    assert not is_rate_limited(SimpleNamespace())
