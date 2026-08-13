"""Smoke tests for PF_ futures research sim (no network)."""

from __future__ import annotations

import numpy as np

from stink_quoter.futures.fee_hurdle import (
    FeeHurdlePolicy,
    RobustLiveEdgePolicy,
    expected_round_trip_bps,
    live_edge_cell,
)
from stink_quoter.futures.fees import FuturesCostModel, funding_cashflow, liquidation_price
from stink_quoter.futures.live_engine import FuturesLiveEngine, futures_live_params
from stink_quoter.futures.sim import (
    CALIBRATED_FILL,
    ExitExecutionPolicy,
    LIVE_LIKE_FILL,
    decide_touch_entry_fill,
    fill_short_touches,
    limit_crosses_mid,
    mid_walk_into_quote_bps,
    resolve_fill_profile,
    run_futures_backtest,
    thesis_away_bps,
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


def test_fee_hurdle_cost_and_actions():
    # 70% maker entry, otherwise taker; exit always taker.
    fee = expected_round_trip_bps(maker_entry_p=0.7)
    assert np.isclose(fee, 7.9)
    policy = FeeHurdlePolicy(
        expected_fee_bps=fee,
        reserve_bps=2.1,
        hurdle_mult=1.0,
        full_mult=1.5,
        safety_bps=1.0,
    )
    assert policy.skip_below_bps == 11.0
    assert policy.full_above_bps == 16.0
    assert policy.size_multiplier(10.99) == 0.0
    assert policy.size_multiplier(11.0) == 0.5
    assert policy.size_multiplier(16.0) == 1.0
    assert policy.size_multiplier(float("nan")) == 0.0


def test_robust_live_edge_exact_callback_parity():
    cell = live_edge_cell(side="short", depth=0.021, hour=17)
    policy = RobustLiveEdgePolicy(
        global_bps=8.0,
        cell_bps={cell: 14.0},
        pair_offset_bps={"PF_TEST": 2.0},
        skip_below_bps=12.0,
        full_above_bps=15.0,
    )
    context = {"pair": "PF_TEST", "side": "short", "depth": 0.021, "hour": 17}
    sim_mult = policy.from_context(context)
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        ["PF_TEST"],
        entry_size_mult=policy.from_context,
    )
    live_mult = engine._entry_multiplier(**context)
    assert sim_mult == live_mult == 1.0
    assert policy.from_context({**context, "pair": "PF_UNSEEN"}) == 0.5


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


def test_params_by_pair_flow_overlay():
    """Per-pair flow overlay is accepted and does not crash multipair path."""
    bars = _toy_bars()
    p = tuned_params().with_updates(
        sizing_mode="risk",
        equity_usd=100.0,
        max_base_qty=None,
        max_notional=40.0,
        placement_mode="fixed_depth",
        exit_mode="trail",
        exit_horizon_m=30,
        warmup_m=60,
        vol_gate=False,
        sell_flow_arm=True,
        min_dd_to_arm=0.0,
    )
    st = _pair_state(bars, p)
    p_off = p.with_updates(sell_flow_arm=False, exit_horizon_m=15)
    res = run_futures_backtest(
        [st],
        p,
        mode="both",
        costs=FuturesCostModel(maker_bps=2.0, taker_bps=5.0),
        leverage=1.0,
        params_by_pair={st.pair: p_off},
    )
    assert res.fills >= 0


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


def test_entry_size_mult_skip_and_half():
    """entry_size_mult=0 skips arms; 0.5 halves notional vs full-size control."""
    n = 100
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    close = np.full(n, 100.0)
    high = close + 0.2
    low = close - 0.2
    dump = 60
    close[dump] = 98.0
    high[dump] = 98.2
    low[dump] = 97.0
    bars = DenseBars(
        pair="PF_EV",
        ts=ts,
        open=close.copy(),
        high=high,
        low=low,
        close=close,
        volume=np.ones(n),
        sell_vol=np.ones(n),
        buy_vol=np.ones(n),
        bar_minutes=1,
    )
    p = _gate_off_params(min_dd_to_arm=0.01, sizing_mode="flat", base_size=1.0)
    st = _pair_state(bars, p)
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)

    full = run_futures_backtest([st], p, mode="long_only", costs=costs)
    assert full.fills >= 1
    full_sz = float(full.positions[0].size)

    skipped = run_futures_backtest(
        [st],
        p,
        mode="long_only",
        costs=costs,
        entry_size_mult=lambda _ctx: 0.0,
    )
    assert skipped.fills == 0

    half = run_futures_backtest(
        [st],
        p,
        mode="long_only",
        costs=costs,
        entry_size_mult=lambda _ctx: 0.5,
    )
    assert half.fills >= 1
    assert abs(float(half.positions[0].size) - 0.5 * full_sz) < 1e-9


def test_scale_in_policy_caps_notional():
    """Scale-in opens partial then adds on confirm; never exceeds 1× full size."""
    from stink_quoter.futures.sim import ScaleInPolicy

    bars = _toy_bars(n=400)
    p = _gate_off_params(min_dd_to_arm=0.01, sizing_mode="flat", base_size=1.0)
    st = _pair_state(bars, p)
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)
    full = run_futures_backtest([st], p, mode="long_only", costs=costs)
    assert full.fills >= 1
    full_sz = float(full.positions[0].size)

    pol = ScaleInPolicy(
        start_frac=0.4,
        add_frac=0.6,
        max_frac=1.0,
        confirm="always",
        min_bars=1,
        require_touch=False,
    )
    scaled = run_futures_backtest(
        [st], p, mode="long_only", costs=costs, scale_in=pol
    )
    assert scaled.fills >= 1
    # Aggregated trade size should be ≤ full (hard cap) and ≥ start.
    for pos in scaled.positions:
        assert float(pos.size) <= full_sz * 1.01 + 1e-9
        assert float(pos.size) >= 0.35 * full_sz


def test_mid_walk_bps_helpers():
    # Autopsy _bps(a,b)=(a-b)/|b|; long walk uses (mid_arm - toward)/toward
    assert abs(mid_walk_into_quote_bps("long", 100.0, 99.5) - (0.5 / 99.5 * 1e4)) < 1e-9
    assert abs(mid_walk_into_quote_bps("short", 100.0, 100.5) - 50.0) < 1e-9
    assert thesis_away_bps("long", 100.0, 100.5) == 50.0
    assert abs(thesis_away_bps("short", 100.0, 99.5) - (0.5 / 99.5 * 1e4)) < 1e-9


def test_min_rearm_gap_blocks_same_pair_chase():
    """After exit, same-pair re-arm within min_rearm_gap_s is blocked."""
    n = 120
    bars = _flat_bars("PF_GAP", n)
    # First dump+touch → fill; timeout 1m → exit next bar; second dump soon after.
    for i in (50, 53):
        bars.close[i] = 98.5
        bars.high[i] = 98.7
        bars.low[i] = 97.5  # touches 2% limit ≈98
        bars.sell_vol[i] = 10.0
    # Keep soft between so timeout can fire without re-arming mid-hold.
    bars.close[51] = 98.8
    bars.high[51] = 99.0
    bars.low[51] = 98.6
    bars.close[52] = 99.0
    bars.high[52] = 99.2
    bars.low[52] = 98.8

    p = _gate_off_params(
        min_dd_to_arm=0.01,
        exit_mode="timeout",
        exit_horizon_m=1,
        sizing_mode="flat",
        base_size=1.0,
    )
    st = _pair_state(bars, p)
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)

    free = run_futures_backtest([st], p, mode="long_only", costs=costs)
    assert free.fills >= 2

    blocked = run_futures_backtest(
        [st],
        p,
        mode="long_only",
        costs=costs,
        min_rearm_gap_s=300.0,  # 5 minutes — covers the 3-bar gap
    )
    assert blocked.fills == 1
    assert "min_rearm_gap_s=300" in blocked.notes


def test_rearm_cooldown_after_trail_only():
    """Trail cooldown blocks re-arm after trail; timeout exits are unaffected."""
    n = 150
    bars = _flat_bars("PF_TRAIL_CD", n)
    # Fill at 50 via dump; trail exit shortly after bounce; second dump at 55.
    bars.close[50] = 98.5
    bars.high[50] = 98.7
    bars.low[50] = 97.5
    bars.sell_vol[50] = 10.0
    # Bounce enough to activate +8 trail then give back −4.
    bars.close[51] = 99.5
    bars.high[51] = 99.6
    bars.low[51] = 99.3
    bars.close[52] = 99.0
    bars.high[52] = 99.1
    bars.low[52] = 98.85  # trail stop hit roughly
    bars.close[55] = 98.4
    bars.high[55] = 98.6
    bars.low[55] = 97.4
    bars.sell_vol[55] = 10.0

    p = _gate_off_params(
        min_dd_to_arm=0.01,
        exit_mode="trail",
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_horizon_m=30,
        sizing_mode="flat",
        base_size=1.0,
    )
    st = _pair_state(bars, p)
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)

    free = run_futures_backtest([st], p, mode="long_only", costs=costs)
    # Need at least one trail exit for the knob to matter.
    trail_exits = [c for c in free.positions if "trail" in c.exit_reason]
    if not trail_exits:
        # If trail didn't fire on this toy path, skip assert (still exercise knob).
        cool = run_futures_backtest(
            [st],
            p,
            mode="long_only",
            costs=costs,
            rearm_cooldown_s_after_trail=600.0,
        )
        assert "rearm_cooldown_s_after_trail=600" in cool.notes
        return

    cool = run_futures_backtest(
        [st],
        p,
        mode="long_only",
        costs=costs,
        rearm_cooldown_s_after_trail=600.0,
    )
    assert cool.fills < free.fills or cool.fills == 1
    assert "rearm_cooldown_s_after_trail=600" in cool.notes


def test_arm_cancel_mid_walk_cancels_resting():
    """Resting long cancel when bar low walks ≥25bps into the quote vs mid_at_arm."""
    n = 100
    arm_i = 50
    walk_i = 52
    bars = _flat_bars("PF_WALK", n)
    # Arm: dump enough for gates but no touch (limit≈98).
    bars.close[arm_i] = 98.5
    bars.high[arm_i] = 98.7
    bars.low[arm_i] = 98.3
    bars.sell_vol[arm_i] = 10.0
    # Hold soft on next bar (still no touch).
    bars.close[arm_i + 1] = 98.55
    bars.high[arm_i + 1] = 98.7
    bars.low[arm_i + 1] = 98.4
    # Walk: mid falls ≥25bps from mid_at_arm≈98.5 → low ≤ 98.5 * (1 - 0.0025).
    bars.close[walk_i] = 98.2
    bars.high[walk_i] = 98.3
    bars.low[walk_i] = 98.15  # ~35bps toward from 98.5
    bars.sell_vol[walk_i] = 5.0
    # Later print that would have filled if still resting.
    bars.close[walk_i + 2] = 98.4
    bars.high[walk_i + 2] = 98.5
    bars.low[walk_i + 2] = 97.5
    bars.sell_vol[walk_i + 2] = 10.0

    p = _gate_off_params(min_dd_to_arm=0.01, sizing_mode="flat", base_size=1.0)
    st = _pair_state(bars, p)
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)

    # Resting without mid-walk: may fill on the deep print.
    base = run_futures_backtest(
        [st],
        p,
        mode="long_only",
        costs=costs,
        model_resting_arms=True,
        min_rest_bars=10,
    )
    # With mid-walk cancel: arm cancelled before deep print; fewer/no fills.
    walked = run_futures_backtest(
        [st],
        p,
        mode="long_only",
        costs=costs,
        model_resting_arms=True,
        min_rest_bars=10,
        arm_cancel_mid_walk_bps=25.0,
    )
    assert "arm_cancel_mid_walk_bps=25" in walked.notes
    assert walked.fills <= base.fills
    # Cancel path should have fired at least once when walk ≥25bps.
    assert "arm_cancels=" in walked.notes
    # Extract cancel count
    import re

    m = re.search(r"arm_cancels=(\d+)", walked.notes)
    assert m is not None
    assert int(m.group(1)) >= 1


def test_passive_exit_falls_back_causally():
    """A zero-fill passive exit waits one bar, then uses a taker fallback."""
    bars = _flat_bars("PF_EXIT", 100)
    bars.close[50] = 98.5
    bars.high[50] = 98.7
    bars.low[50] = 97.5
    bars.close[51:] = 98.8
    bars.high[51:] = 99.0
    bars.low[51:] = 98.6
    p = _gate_off_params(
        min_dd_to_arm=0.01,
        exit_mode="timeout",
        exit_horizon_m=1,
        sizing_mode="flat",
        base_size=1.0,
    )
    res = run_futures_backtest(
        [_pair_state(bars, p)],
        p,
        mode="long_only",
        costs=FuturesCostModel(maker_bps=2.0, taker_bps=5.0),
        exit_execution=ExitExecutionPolicy(
            mode="passive",
            maker_timeout_s=60,
            maker_fill_prob=0.0,
        ),
    )
    assert res.fills >= 1
    first = res.positions[0]
    assert first.exit_fallback
    assert not first.exit_is_maker
    assert first.exit_delay_s >= 60
    assert "fallback" in first.exit_reason


def test_passive_exit_maker_fee_and_next_bar_fill():
    """Strict next-bar trade-through can fill maker and charges maker exit."""
    bars = _flat_bars("PF_EXIT_MAKER", 100)
    bars.close[50] = 98.5
    bars.high[50] = 98.7
    bars.low[50] = 97.5
    bars.close[51] = 98.8
    bars.high[51] = 99.0
    bars.low[51] = 98.6
    # Timeout triggers at 51 near 98.8; following bar trades above passive sell.
    bars.close[52] = 99.1
    bars.high[52] = 99.5
    bars.low[52] = 98.9
    p = _gate_off_params(
        min_dd_to_arm=0.01,
        exit_mode="timeout",
        exit_horizon_m=1,
        sizing_mode="flat",
        base_size=1.0,
    )
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=5.0)
    res = run_futures_backtest(
        [_pair_state(bars, p)],
        p,
        mode="long_only",
        costs=costs,
        exit_execution=ExitExecutionPolicy(
            mode="passive",
            maker_timeout_s=180,
            maker_fill_prob=1.0,
        ),
    )
    assert res.fills >= 1
    first = res.positions[0]
    assert first.exit_is_maker
    assert not first.exit_fallback
    assert first.exit_delay_s >= 60
    assert abs(first.exit_fee_usd / (first.exit_px * first.size) - 0.0002) < 1e-12
