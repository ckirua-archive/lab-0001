"""Unit/integration tests for event-driven mm_sim fill/queue/latency/adverse."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mm_prof.research.load import ResearchData
from mm_prof.research.mm_sim import (
    MMSimParams,
    _adverse_markouts,
    _build_static_quote_schedule,
    _simulate_against_schedule,
    run_mm_sim,
    run_static_spread_sim,
    run_strategy_sim,
)
from mm_prof.strategy import SPEC_VERSION, StrategyParams


def _synth_tape(
    *,
    n: int = 500,
    mid0: float = 100.0,
    dt_us: int = 1_000,
    qty: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Alternating buy/sell aggressors oscillating around mid."""
    ts = (np.arange(n, dtype=np.int64) + 1) * dt_us
    # mild random walk
    rng = np.random.default_rng(0)
    shocks = rng.normal(0.0, 0.02, size=n)
    mid = mid0 + np.cumsum(shocks)
    px = mid.copy()
    side = np.where(np.arange(n) % 2 == 0, np.int8(1), np.int8(-1))
    # aggressors trade through by a tick occasionally
    px = px + side.astype(np.float64) * 0.05
    q = np.full(n, qty, dtype=np.float64)
    return ts, px.astype(np.float64), q, side


def _empty_research(ts, px, qty, side) -> ResearchData:
    return ResearchData(
        root=Path("."),
        symbol="TEST",
        trades={
            "ts": ts,
            "price": px,
            "quantity": qty,
            "aggressor_side": side,
        },
        sessions={
            "session_start": np.asarray([int(ts[0])], dtype=np.int64),
            "session_end": np.asarray([int(ts[-1]) + 1], dtype=np.int64),
            "vwap": np.asarray([float(px[0])], dtype=np.float64),
            "vwap_std": np.asarray([0.5], dtype=np.float64),
            "poc": np.asarray([float(px[0])], dtype=np.float64),
            "vah": np.asarray([float(px[0]) * 1.001], dtype=np.float64),
            "val": np.asarray([float(px[0]) * 0.999], dtype=np.float64),
            "session_id": np.asarray(["s0"], dtype=object),
        },
        profiles={},
        zones={},
        oi={"ts": np.empty(0, dtype=np.int64), "sum_open_interest": np.empty(0)},
        funding={
            "ts": np.asarray([int(ts[len(ts) // 2])], dtype=np.int64),
            "funding_rate": np.asarray([1e-4], dtype=np.float64),
        },
        bar_delta={},
        depth={
            "ts": np.asarray([int(ts[0])], dtype=np.int64),
            "imbalance_near": np.asarray([0.0], dtype=np.float64),
            "bid_near": np.asarray([50.0], dtype=np.float64),
            "ask_near": np.asarray([50.0], dtype=np.float64),
        },
        n_calendar_days=1,
    )


def test_spec_version_pin() -> None:
    with pytest.raises(ValueError):
        MMSimParams(spec_version="0.0.0")
    assert MMSimParams().spec_version == SPEC_VERSION


def test_queue_must_be_exhausted_before_fill() -> None:
    """Conservative queue: traded qty must exceed queue_ahead before any fill."""
    # One resting bid/ask; only sell aggressors at/through bid
    trade_ts = np.asarray([1000, 2000, 3000, 4000], dtype=np.int64)
    trade_px = np.asarray([99.0, 99.0, 99.0, 99.0], dtype=np.float64)
    trade_qty = np.asarray([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    trade_side = np.asarray([-1, -1, -1, -1], dtype=np.int8)

    q_live = np.asarray([500], dtype=np.int64)
    q_bid = np.asarray([99.0], dtype=np.float64)
    q_ask = np.asarray([101.0], dtype=np.float64)
    q_bsz = np.asarray([2.0], dtype=np.float64)
    q_asz = np.asarray([2.0], dtype=np.float64)
    q_bq = np.asarray([2.5], dtype=np.float64)  # need >2.5 qty before fill
    q_aq = np.asarray([2.5], dtype=np.float64)

    fills = _simulate_against_schedule(
        trade_ts,
        trade_px,
        trade_qty,
        trade_side,
        q_live,
        q_bid,
        q_ask,
        q_bsz,
        q_asz,
        q_bq,
        q_aq,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        10.0,
        0.0,
        0.0,
        True,
        0,
        100,
    )
    fill_ts, fill_px, fill_qty, fill_side, fill_is_taker = fills[:5]
    # After 3 trades (3.0) queue 2.5 exhausted → fill 0.5 on 3rd; 4th fills more
    assert fill_ts.size >= 1
    assert fill_ts[0] == 3000
    assert fill_qty[0] == pytest.approx(0.5)
    assert int(fill_side[0]) == 1
    assert int(fill_is_taker[0]) == 0


def test_no_fill_when_trade_does_not_reach_quote() -> None:
    trade_ts = np.asarray([1000, 2000], dtype=np.int64)
    trade_px = np.asarray([100.0, 100.0], dtype=np.float64)
    trade_qty = np.asarray([10.0, 10.0], dtype=np.float64)
    trade_side = np.asarray([-1, 1], dtype=np.int8)
    # bid 99 / ask 101 — trades at 100 never hit
    q_live = np.asarray([0], dtype=np.int64)
    out = _simulate_against_schedule(
        trade_ts,
        trade_px,
        trade_qty,
        trade_side,
        q_live,
        np.asarray([99.0]),
        np.asarray([101.0]),
        np.asarray([1.0]),
        np.asarray([1.0]),
        np.asarray([0.0]),
        np.asarray([0.0]),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        10.0,
        0.0,
        0.0,
        True,
        0,
        50,
    )
    assert out[0].size == 0


def test_signal_to_quote_latency_delays_live_quotes() -> None:
    ts, px, qty, side = _synth_tape(n=200, dt_us=1_000)
    # latency 50ms = 50_000 us → first quote live after 50 trades at 1ms step
    q = _build_static_quote_schedule(
        ts, px, 0.001, 0.1, 0.05, 0.0, 50_000, 1e-9, 10_000
    )
    q_live = q[0]
    assert q_live.size >= 1
    assert int(q_live[0]) >= int(ts[0]) + 50_000


def test_fill_ack_latency_blocks_requote() -> None:
    """After a fill, next quote update waits for fill_to_ack."""
    # Quote A live at t=0; fill at t=1000; quote B scheduled at 1100 but ack=5000
    trade_ts = np.asarray([1000, 2000, 6000, 7000], dtype=np.int64)
    trade_px = np.asarray([99.0, 99.0, 99.0, 99.0], dtype=np.float64)
    trade_qty = np.asarray([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    trade_side = np.asarray([-1, -1, -1, -1], dtype=np.int8)

    q_live = np.asarray([0, 1100], dtype=np.int64)
    q_bid = np.asarray([99.0, 98.0], dtype=np.float64)  # second quote worse
    q_ask = np.asarray([101.0, 102.0], dtype=np.float64)
    q_sz = np.asarray([1.0, 1.0], dtype=np.float64)
    q_q = np.asarray([0.0, 0.0], dtype=np.float64)

    fills = _simulate_against_schedule(
        trade_ts,
        trade_px,
        trade_qty,
        trade_side,
        q_live,
        q_bid,
        q_ask,
        q_sz,
        q_sz,
        q_q,
        q_q,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        10.0,
        0.0,
        0.0,
        True,
        5_000,  # ack latency
        50,
    )
    fill_ts, fill_px = fills[0], fills[1]
    assert fill_ts.size >= 1
    # First fill at first quote bid 99; second quote (98) only after ack at t>=6000
    assert fill_px[0] == pytest.approx(99.0)
    # If later fills exist at 98, they must be at t>=6000
    for t, px in zip(fill_ts, fill_px):
        if px == pytest.approx(98.0):
            assert int(t) >= 6000


def test_maker_fee_and_taker_cross_accounting() -> None:
    trade_ts = np.asarray([1000, 2000], dtype=np.int64)
    trade_px = np.asarray([100.0, 100.0], dtype=np.float64)
    trade_qty = np.asarray([1.0, 1.0], dtype=np.float64)
    trade_side = np.asarray([-1, 1], dtype=np.int8)
    # queue 0, bid/ask at 100 so both sides can fill depending on aggressor
    q_live = np.asarray([0], dtype=np.int64)
    out = _simulate_against_schedule(
        trade_ts,
        trade_px,
        trade_qty,
        trade_side,
        q_live,
        np.asarray([100.0]),
        np.asarray([100.0]),  # degenerate; use 100/100 with bid<ask fail
        np.asarray([1.0]),
        np.asarray([1.0]),
        np.asarray([0.0]),
        np.asarray([0.0]),
        np.asarray([1500], dtype=np.int64),
        np.asarray([-0.5], dtype=np.float64),  # taker sell 0.5
        10.0,
        2e-4,  # maker 2 bps
        4e-4,  # taker 4 bps
        True,
        0,
        50,
    )
    # bid==ask → quotes_live False; only taker fill should land
    fill_is_taker = out[4]
    taker_fees = out[6]
    assert np.any(fill_is_taker == 1)
    assert taker_fees == pytest.approx(4e-4 * 100.0 * 0.5)


def test_adverse_markout_sign() -> None:
    """Buy fill then mid drops → adverse positive."""
    trade_ts = np.asarray([0, 1_000_000, 5_000_000], dtype=np.int64)
    trade_px = np.asarray([100.0, 100.0, 99.0], dtype=np.float64)
    fill_ts = np.asarray([1_000_000], dtype=np.int64)
    fill_qty = np.asarray([1.0], dtype=np.float64)
    fill_side = np.asarray([1], dtype=np.int8)  # we bought
    adv = _adverse_markouts(
        fill_ts,
        fill_qty,
        fill_side,
        trade_ts,
        trade_px,
        (4_000_000,),
    )
    # key is 4s
    key = "4s"
    assert key in adv
    # mid 100 → 99, we bought → markout = -1, adverse = +1
    assert adv[key]["adverse_usd"] == pytest.approx(1.0)
    assert adv[key]["mean_adverse_bps"] == pytest.approx(100.0)  # 1/100 * 1e4


def test_static_spread_end_to_end_synth() -> None:
    ts, px, qty, side = _synth_tape(n=2000, dt_us=10_000, qty=2.0)
    data = _empty_research(ts, px, qty, side)
    params = MMSimParams(
        mode="static_spread",
        signal_to_quote_latency_us=20_000,
        fill_to_ack_latency_us=10_000,
        queue_ahead_qty=0.5,
        queue_use_depth=False,
        static_half_spread=5e-4,
        quote_size=0.1,
        maker_fee_bps=2.0,
        apply_funding=True,
        requote_thresh=1e-4,
    )
    res = run_static_spread_sim(data, params=params)
    assert res.stats["spec_version"] == SPEC_VERSION
    assert res.stats["n_trades"] == 2000
    assert "maker_fees" in res.pnl_components
    assert "funding_pnl" in res.pnl_components
    assert "1s" in res.adverse and "5s" in res.adverse and "30s" in res.adverse
    # With thin queue and crossing tape we expect some maker activity
    assert res.stats["n_quote_updates"] > 0


def test_strategy_mode_pins_decision_api() -> None:
    ts, px, qty, side = _synth_tape(n=800, dt_us=50_000, qty=1.0)
    data = _empty_research(ts, px, qty, side)
    params = MMSimParams(
        mode="strategy",
        quote_interval_us=200_000,
        signal_to_quote_latency_us=50_000,
        queue_ahead_qty=0.25,
        queue_use_depth=False,
        apply_funding=False,
    )
    sp = StrategyParams(max_pos=1.0, s0=8e-4)
    res = run_strategy_sim(data, params=params, strategy_params=sp)
    assert res.mode == "strategy"
    assert res.stats["spec_version"] == SPEC_VERSION
    assert res.stats["n_quote_updates"] > 0


def test_old_sim_still_importable_ablation() -> None:
    from mm_prof.research import sim as mid_sim
    from mm_prof.research.sim import run_paper_sim

    assert callable(run_paper_sim)
    assert hasattr(mid_sim, "SimParams")


def test_reject_bad_strategy_spec() -> None:
    ts, px, qty, side = _synth_tape(n=50)
    data = _empty_research(ts, px, qty, side)
    bad = StrategyParams(spec_version="9.9.9")
    with pytest.raises(ValueError, match="SPEC_VERSION"):
        run_mm_sim(data, params=MMSimParams(queue_use_depth=False), strategy_params=bad)
