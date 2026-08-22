"""Focused tests for fee-aware futures exit profitability."""

from __future__ import annotations

import pytest

from stink_quoter.futures.exit_profit import ExitProfitPolicy
from stink_quoter.futures.live_engine import FuturesLiveEngine, futures_live_params
from stink_quoter.live.market import TickerSnap


def _engine() -> FuturesLiveEngine:
    return FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        ["PF_XRPUSD"],
        exit_profit_policy=ExitProfitPolicy(),
    )


def test_known_maker_entry_fee_plus_expected_maker_fallback_exit():
    engine = _engine()
    pos = engine.register_fill(
        "PF_XRPUSD",
        side="long",
        fill_px=1.0,
        size=100.0,
        depth=0.02,
        entry_fee=0.02,
        entry_fill_type="maker",
    )
    decision = engine.exit_profit_decision(
        pos, exit_px=1.002, reason="trail"
    )
    assert decision["entry_fee_bps"] == pytest.approx(2.0)
    # Planned maker 2 bps + 3 bps market-fallback buffer.
    assert decision["expected_exit_fee_bps"] == pytest.approx(5.0)
    assert decision["expected_net_bps"] == pytest.approx(13.0)
    assert decision["allowed"] is True


def test_known_taker_entry_fee_is_inferred():
    engine = _engine()
    pos = engine.register_fill(
        "PF_XRPUSD",
        side="short",
        fill_px=1.0,
        size=100.0,
        depth=0.02,
        entry_fill_type="taker",
    )
    decision = engine.exit_profit_decision(
        pos, exit_px=0.998, reason="trail"
    )
    assert decision["entry_fee_bps"] == pytest.approx(5.0)


def test_missing_fee_uses_conservative_unknown_fallback():
    engine = _engine()
    pos = engine.register_fill(
        "PF_XRPUSD",
        side="short",
        fill_px=1.0,
        size=100.0,
        depth=0.02,
    )
    decision = engine.exit_profit_decision(
        pos, exit_px=0.998, reason="trail"
    )
    assert decision["entry_fee_bps"] == pytest.approx(5.0)


def test_xrp_like_13_7_gross_is_blocked_when_fees_consume_it():
    engine = _engine()
    # Actual entry fee is 7 bps; expected fallback-aware exit is 5 bps.
    pos = engine.register_fill(
        "PF_XRPUSD",
        side="short",
        fill_px=1.0,
        size=100.0,
        depth=0.02,
        entry_fee=0.07,
        entry_fill_type="maker",
    )
    decision = engine.exit_profit_decision(
        pos, exit_px=1.0 - 13.7e-4, reason="trail"
    )
    assert decision["gross_bps"] == pytest.approx(13.7)
    assert decision["expected_net_bps"] == pytest.approx(1.7)
    assert decision["allowed"] is False


def test_sufficiently_profitable_trail_is_allowed():
    engine = _engine()
    pos = engine.register_fill(
        "PF_XRPUSD",
        side="short",
        fill_px=1.0,
        size=100.0,
        depth=0.02,
        entry_fee=0.02,
        entry_fill_type="maker",
    )
    decision = engine.exit_profit_decision(
        pos, exit_px=0.997, reason="trail"
    )
    assert decision["expected_net_bps"] == pytest.approx(23.0)
    assert decision["allowed"] is True


def test_stop_loss_bypasses_fee_aware_profit_gate():
    engine = _engine()
    pos = engine.register_fill(
        "PF_XRPUSD",
        side="long",
        fill_px=1.0,
        size=100.0,
        depth=0.02,
        entry_fee=0.07,
        entry_fill_type="taker",
    )
    decision = engine.exit_profit_decision(
        pos, exit_px=0.99, reason="sl"
    )
    assert decision["expected_net_bps"] < 0
    assert decision["allowed"] is True


def test_unprofitable_timeout_is_forced_at_bounded_deadline():
    engine = _engine()
    fill_ts = 1_700_000_000.0
    pos = engine.register_fill(
        "PF_XRPUSD",
        side="long",
        fill_px=1.0,
        size=100.0,
        depth=0.02,
        now=fill_ts,
        entry_fee=0.07,
        entry_fill_type="taker",
    )
    ticker = TickerSnap(
        pair="PF_XRPUSD",
        bid=0.99,
        ask=1.01,
        last=1.0,
        mid=1.0,
        ts=fill_ts,
    )
    hard_deadline = (
        fill_ts
        + engine.params.exit_horizon_m * 60.0
        + ExitProfitPolicy().timeout_max_defer_s
    )
    due = engine.check_exits({"PF_XRPUSD": ticker}, now=hard_deadline + 1.0)
    assert due == [pos]
    assert pos.pending_exit_reason == "timeout"
