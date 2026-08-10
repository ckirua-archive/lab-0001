"""Smoke tests for PF_ futures research sim (no network)."""

from __future__ import annotations

import numpy as np

from stink_quoter.futures.fees import FuturesCostModel, funding_cashflow, liquidation_price
from stink_quoter.futures.sim import (
    CALIBRATED_FILL,
    LIVE_LIKE_FILL,
    decide_touch_entry_fill,
    fill_short_touches,
    limit_crosses_mid,
    resolve_fill_profile,
    run_futures_backtest,
)
from stink_quoter.strategy.sim import DenseBars
from stink_quoter.strategy.stink import tuned_params
from stink_quoter.futures.data import FundingSeries
from stink_quoter.futures.sim import FutPairState, _compute_short_features
from stink_quoter.strategy.sim import _compute_features


def _toy_bars(n: int = 300) -> DenseBars:
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    # Dump then bounce then rally — room for long and short stinks.
    close = np.full(n, 100.0)
    close[80:100] = np.linspace(100, 96, 20)  # dump
    close[100:130] = np.linspace(96, 101, 30)
    close[180:210] = np.linspace(100, 104, 30)  # rally
    close[210:240] = np.linspace(104, 99, 30)
    high = close + 0.4
    low = close - 0.4
    # Deep prints to touch fixed 2% limits
    low[90:95] = 96.5
    high[200:205] = 103.5
    sell = np.zeros(n)
    buy = np.zeros(n)
    sell[85:95] = 10.0
    buy[195:205] = 10.0
    return DenseBars(
        pair="PF_TEST",
        ts=ts,
        open=close.copy(),
        high=high,
        low=low,
        close=close,
        volume=sell + buy + 1.0,
        sell_vol=sell,
        buy_vol=buy,
        bar_minutes=1,
    )


def test_funding_sign():
    # Positive rate: long pays, short receives
    assert funding_cashflow(side="long", size=1.0, mark_px=100.0, relative_funding_rate=0.01) < 0
    assert funding_cashflow(side="short", size=1.0, mark_px=100.0, relative_funding_rate=0.01) > 0


def test_liq_price_distance():
    long_liq = liquidation_price(side="long", entry_px=100.0, leverage=2.0, maintenance_margin=0.005)
    assert long_liq < 100.0
    short_liq = liquidation_price(side="short", entry_px=100.0, leverage=2.0, maintenance_margin=0.005)
    assert short_liq > 100.0


def test_short_fill_touch():
    bars = _toy_bars()
    assert fill_short_touches(bars, 202, 103.0)


def test_both_mode_runs():
    bars = _toy_bars()
    p = tuned_params().with_updates(
        sizing_mode="risk",
        equity_usd=100.0,
        max_base_qty=None,
        max_notional=40.0,
        placement_mode="fixed_depth",
        exit_mode="trail",
        exit_horizon_m=15,
        warmup_m=60,
        vol_gate=False,
        sell_flow_arm=False,
        min_dd_to_arm=0.0,
    )
    feat_l = _compute_features(bars, p)
    feat_s = _compute_short_features(bars, p)
    fund = FundingSeries(
        symbol="PF_TEST",
        ts=np.array([bars.ts[0] + 3600], dtype=np.int64),
        funding_rate=np.array([0.0]),
        relative_rate=np.array([0.0]),
    )
    st = FutPairState(
        pair="PF_TEST",
        bars=bars,
        feat_long=feat_l,
        feat_short=feat_s,
        long_limits=None,
        short_limits=None,
        ts_index={int(t): i for i, t in enumerate(bars.ts.tolist())},
        funding=fund,
        ref_low=feat_s.ref_low,
    )
    res = run_futures_backtest(
        [st],
        p,
        mode="both",
        costs=FuturesCostModel(maker_bps=2.0, taker_bps=5.0),
        leverage=1.0,
    )
    assert res.fills >= 0
    assert res.mode == "both"
    assert "fill_profile=optimistic" in res.notes


def _pair_state(bars: DenseBars, p) -> FutPairState:
    feat_l = _compute_features(bars, p)
    feat_s = _compute_short_features(bars, p)
    fund = FundingSeries(
        symbol=bars.pair,
        ts=np.array([int(bars.ts[0]) + 3600], dtype=np.int64),
        funding_rate=np.array([0.0]),
        relative_rate=np.array([0.0]),
    )
    return FutPairState(
        pair=bars.pair,
        bars=bars,
        feat_long=feat_l,
        feat_short=feat_s,
        long_limits=None,
        short_limits=None,
        ts_index={int(t): i for i, t in enumerate(bars.ts.tolist())},
        funding=fund,
        ref_low=feat_s.ref_low,
    )


def _gate_off_params(**extra):
    kw = dict(
        sizing_mode="flat",
        base_size=0.01,
        depths=(0.02,),
        size_fractions=(1.0,),
        placement_mode="fixed_depth",
        exit_mode="timeout",
        exit_horizon_m=5,
        warmup_m=30,
        lookback_w=15,
        vol_gate=False,
        sell_flow_arm=False,
        session_gate=False,
        min_dd_to_arm=0.0,
    )
    kw.update(extra)
    return tuned_params().with_updates(**kw)


def test_resolve_live_like_profile():
    fp = resolve_fill_profile("live_like")
    assert fp == LIVE_LIKE_FILL
    assert fp.arm_delay_bars == 1
    assert fp.post_only_reject is True
    assert fp.taker_cross_fill is True
    assert limit_crosses_mid("long", 100.0, 99.0)
    assert not limit_crosses_mid("long", 98.0, 100.0)


def test_arm_delay_blocks_same_bar_decide_fill():
    """Touch+arm on the same first dump bar fills optimistic; delay=1 skips it."""
    n = 80
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    close = np.full(n, 100.0)
    high = close + 0.2
    low = close - 0.2
    # First bar where dd-to-arm trips AND wick touches 2% limit — only this bar.
    dump = 50
    close[dump] = 98.5  # dd vs ref_high≈100 → 1.5% >= 1%
    high[dump] = 98.7
    low[dump] = 97.5  # touches limit 98
    # Next bar: still soft but no touch (delay cannot catch up)
    close[dump + 1] = 99.0
    high[dump + 1] = 99.2
    low[dump + 1] = 98.8
    bars = DenseBars(
        pair="PF_ARM",
        ts=ts,
        open=close.copy(),
        high=high,
        low=low,
        close=close,
        volume=np.ones(n),
        sell_vol=np.zeros(n),
        buy_vol=np.zeros(n),
        bar_minutes=1,
    )
    p = _gate_off_params(min_dd_to_arm=0.01)
    st = _pair_state(bars, p)
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)
    opt = run_futures_backtest([st], p, mode="long_only", costs=costs)
    delayed = run_futures_backtest(
        [st], p, mode="long_only", costs=costs, arm_delay_bars=1
    )
    assert opt.fills >= 1
    assert opt.positions[0].fill_i == dump
    assert delayed.fills == 0


def test_post_only_reject_skips_marketable_limit():
    """When mid is already through the stink limit, post-only rejects the rest."""
    n = 80
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    close = np.full(n, 100.0)
    high = close + 0.2
    low = close - 0.2
    dump = 50
    # mid below limit (98): post-only would cross; optimistic still fills on wick.
    close[dump] = 97.0
    high[dump] = 97.2
    low[dump] = 96.5
    bars = DenseBars(
        pair="PF_PO",
        ts=ts,
        open=close.copy(),
        high=high,
        low=low,
        close=close,
        volume=np.ones(n),
        sell_vol=np.zeros(n),
        buy_vol=np.zeros(n),
        bar_minutes=1,
    )
    p = _gate_off_params(min_dd_to_arm=0.0)
    st = _pair_state(bars, p)
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)
    opt = run_futures_backtest([st], p, mode="long_only", costs=costs)
    rejected = run_futures_backtest(
        [st], p, mode="long_only", costs=costs, post_only_reject=True
    )
    assert opt.fills >= 1
    assert rejected.fills == 0


def test_resolve_calibrated_profile():
    fp = resolve_fill_profile("calibrated")
    assert fp == CALIBRATED_FILL
    assert fp.post_only_reject is True
    assert fp.taker_cross_fill is False
    assert 0.0 < fp.maker_touch_p < 1.0
    assert fp.taker_cross_p == 1.0
    overridden = resolve_fill_profile("calibrated", maker_touch_p=0.5, arm_delay_bars=1)
    assert overridden.maker_touch_p == 0.5
    assert overridden.arm_delay_bars == 1


def test_decide_touch_entry_fill_live_like_blunt():
    fp = LIVE_LIKE_FILL
    assert decide_touch_entry_fill(fp, touched=True, crossed=True) == (True, True)
    assert decide_touch_entry_fill(fp, touched=True, crossed=False) == (True, False)
    assert decide_touch_entry_fill(fp, touched=False, crossed=True) == (False, False)


def test_decide_touch_entry_fill_probabilistic_maker_then_taker():
    """maker_touch_p miss + trade-through → taker when taker_cross_p=1."""
    fp = resolve_fill_profile("calibrated", maker_touch_p=0.0, taker_cross_p=1.0)
    filled, taker = decide_touch_entry_fill(
        fp, touched=True, crossed=True, rng=np.random.default_rng(0)
    )
    assert filled and taker
    # Touch-only miss → no fill
    filled2, _ = decide_touch_entry_fill(
        fp, touched=True, crossed=False, rng=np.random.default_rng(0)
    )
    assert not filled2


def test_decide_touch_entry_fill_always_maker_when_p1():
    fp = resolve_fill_profile("calibrated", maker_touch_p=1.0)
    # No rng needed when deterministic
    assert decide_touch_entry_fill(fp, touched=True, crossed=True) == (True, False)


def test_calibrated_fill_rate_between_optimistic_and_zero():
    """maker_touch_p=0.5 on a crossed touch fills ~half as maker + rest as taker."""
    rng = np.random.default_rng(42)
    fp = resolve_fill_profile("calibrated", maker_touch_p=0.5, taker_cross_p=1.0)
    n = 2000
    makers = takers = 0
    for _ in range(n):
        filled, is_taker = decide_touch_entry_fill(
            fp, touched=True, crossed=True, rng=rng
        )
        assert filled
        if is_taker:
            takers += 1
        else:
            makers += 1
    assert abs(makers / n - 0.5) < 0.05
    assert abs(takers / n - 0.5) < 0.05


def test_calibrated_backtest_runs_and_notes():
    bars = _toy_bars()
    p = _gate_off_params()
    st = _pair_state(bars, p)
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)
    res = run_futures_backtest(
        [st],
        p,
        mode="both",
        costs=costs,
        fill_profile="calibrated",
        rng=np.random.default_rng(1),
    )
    assert "fill_profile=calibrated" in res.notes
    assert "maker_touch_p=" in res.notes
    assert res.fills >= 0


def _flat_bars(pair: str, n: int = 80) -> DenseBars:
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    close = np.full(n, 100.0)
    return DenseBars(
        pair=pair,
        ts=ts,
        open=close.copy(),
        high=close + 0.2,
        low=close - 0.2,
        close=close,
        volume=np.ones(n),
        sell_vol=np.zeros(n),
        buy_vol=np.zeros(n),
        bar_minutes=1,
    )


def test_min_rest_bars_blocks_immediate_rearm():
    """Resting arm on PF_B holds the slot; stealer cannot rearm before min_rest."""
    n = 80
    arm_i = 50
    steal_i = 51
    # Stealer name sorts ahead of rester at equal depth (tie-break by pair).
    bars_rest = _flat_bars("PF_B_REST", n)
    bars_steal = _flat_bars("PF_A_STEAL", n)

    # Rester dumps first: arms (dd) but wick does not touch 2% limit.
    bars_rest.close[arm_i] = 98.5
    bars_rest.high[arm_i] = 98.7
    bars_rest.low[arm_i] = 98.3  # limit≈98; no touch
    # Keep soft so gates can stay armed while stealer appears.
    bars_rest.close[steal_i] = 98.6
    bars_rest.high[steal_i] = 98.8
    bars_rest.low[steal_i] = 98.4

    # Stealer dumps next bar with a touch — would fill if it owns the slot.
    bars_steal.close[steal_i] = 98.5
    bars_steal.high[steal_i] = 98.7
    bars_steal.low[steal_i] = 97.5  # touches limit 98

    p = _gate_off_params(min_dd_to_arm=0.01)
    st_rest = _pair_state(bars_rest, p)
    st_steal = _pair_state(bars_steal, p)
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)
    states = [st_rest, st_steal]

    # Legacy fill-first: stealer touch wins on steal_i (no resting slot).
    legacy = run_futures_backtest(
        states, p, mode="long_only", costs=costs, min_rest_bars=0
    )
    assert legacy.fills >= 1
    assert legacy.positions[0].pair == "PF_A_STEAL"
    assert legacy.positions[0].fill_i == steal_i

    # Resting + min_rest=5: rester holds slot; stealer blocked on next bar.
    blocked = run_futures_backtest(
        states,
        p,
        mode="long_only",
        costs=costs,
        min_rest_bars=5,
        model_resting_arms=True,
    )
    steal_fills = [c for c in blocked.positions if c.pair == "PF_A_STEAL"]
    assert not any(c.fill_i == steal_i for c in steal_fills)
    assert "min_rest_bars=5" in blocked.notes

    # Resting + min_rest=0: immediate equal-depth steal allowed → stealer fills.
    free = run_futures_backtest(
        states,
        p,
        mode="long_only",
        costs=costs,
        min_rest_bars=0,
        model_resting_arms=True,
    )
    assert free.fills >= 1
    assert free.positions[0].pair == "PF_A_STEAL"
    assert free.positions[0].fill_i == steal_i


def test_depth_improve_bps_blocks_equal_depth_steal():
    """With depth_improve_bps>0, equal-depth cross-symbol steal is rejected."""
    n = 80
    arm_i = 50
    steal_i = 55  # after min_rest=3 from arm_i
    bars_rest = _flat_bars("PF_B_REST", n)
    bars_steal = _flat_bars("PF_A_STEAL", n)

    for i in range(arm_i, steal_i + 1):
        bars_rest.close[i] = 98.5
        bars_rest.high[i] = 98.7
        bars_rest.low[i] = 98.3

    bars_steal.close[steal_i] = 98.5
    bars_steal.high[steal_i] = 98.7
    bars_steal.low[steal_i] = 97.5

    p = _gate_off_params(min_dd_to_arm=0.01)
    states = [_pair_state(bars_rest, p), _pair_state(bars_steal, p)]
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)

    # min_rest elapsed but equal depth < improve threshold → no steal fill.
    blocked = run_futures_backtest(
        states,
        p,
        mode="long_only",
        costs=costs,
        min_rest_bars=3,
        depth_improve_bps=10.0,
        model_resting_arms=True,
    )
    assert not any(
        c.pair == "PF_A_STEAL" and c.fill_i == steal_i for c in blocked.positions
    )

    # improve=0 → equal depth steal after min_rest.
    allowed = run_futures_backtest(
        states,
        p,
        mode="long_only",
        costs=costs,
        min_rest_bars=3,
        depth_improve_bps=0.0,
        model_resting_arms=True,
    )
    assert any(
        c.pair == "PF_A_STEAL" and c.fill_i == steal_i for c in allowed.positions
    )
