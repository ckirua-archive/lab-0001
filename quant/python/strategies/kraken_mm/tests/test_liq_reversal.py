from __future__ import annotations

from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer
from kraken_mm.strategy.liq_reversal import (
    LiqCluster,
    LiqDecision,
    LiqPrint,
    LiqReversalConfig,
    LiqReversalTracker,
    LiqSparseFilterConfig,
    SparseLiqFilter,
    apply_liq_reversal,
    at_wick_extreme,
    cluster_dominance,
    count_regime_episodes,
    parse_binance_force_order,
    parse_kraken_liq_trade,
    tail_notional_ok,
    um_symbol_for_kraken,
    underlying_for_binance,
)


def _cfg(**kwargs) -> LiqReversalConfig:
    base = dict(
        enabled=True,
        window_s=10.0,
        min_count=3,
        min_notional_btc_usd=1_000.0,
        min_notional_eth_usd=1_000.0,
        two_way_frac=0.35,
        ttl_s=30.0,
        exhaustion_ratio=0.55,
        exhaustion_lag_s=1.0,
        through_bps=12.0,
        min_stink_bps=8.0,
        max_stink_bps=80.0,
    )
    base.update(kwargs)
    return LiqReversalConfig(**base)


def _sell(ts: float, notional: float, *, price: float = 100.0, source: str = "um") -> LiqPrint:
    qty = notional / price
    return LiqPrint(ts, "BTCUSDT", "XBT", "sell", price, qty, notional, source, f"s-{ts}-{notional}")


def _buy(ts: float, notional: float, *, price: float = 100.0, source: str = "um") -> LiqPrint:
    qty = notional / price
    return LiqPrint(ts, "BTCUSDT", "XBT", "buy", price, qty, notional, source, f"b-{ts}-{notional}")


def test_um_mapping_and_force_order_parse():
    assert um_symbol_for_kraken("PF_XBTUSD") == "BTCUSDT"
    assert um_symbol_for_kraken("FF_ETHUSD_260925") == "ETHUSDT"
    assert underlying_for_binance("BTCUSDT") == "XBT"
    payload = {
        "stream": "!forceOrder@arr",
        "data": {
            "e": "forceOrder",
            "E": 1_700_000_000_500,
            "o": {
                "s": "BTCUSDT",
                "S": "SELL",
                "ap": "73000.5",
                "z": "1.5",
                "T": 1_700_000_000_400,
            },
        },
    }
    prints = parse_binance_force_order(payload)
    assert len(prints) == 1
    p = prints[0]
    assert p.underlying == "XBT"
    assert p.side == "sell"
    assert p.source == "um"
    assert p.notional == 73000.5 * 1.5
    arr = parse_binance_force_order(
        [
            {
                "e": "forceOrder",
                "o": {"s": "ETHUSDT", "S": "BUY", "ap": "3500", "l": "2", "T": 1_700_000_001_000},
            }
        ],
        source="um",
    )
    assert arr[0].underlying == "ETH"
    assert arr[0].side == "buy"


def test_kraken_liquidation_tag_only():
    fill = parse_kraken_liq_trade(
        {"product_id": "PF_XBTUSD", "side": "sell", "type": "fill", "price": 1, "qty": 1, "time": 1}
    )
    assert fill is None
    liq = parse_kraken_liq_trade(
        {
            "product_id": "PF_XBTUSD",
            "side": "sell",
            "type": "liquidation",
            "price": 73100,
            "qty": 0.2,
            "time": 1_700_000_000_000,
            "uid": "abc",
        }
    )
    assert liq is not None
    assert liq.source == "kraken"
    assert liq.notional == 73100 * 0.2
    assert liq.event_id == "abc"


def test_window_aggregation_is_causal_and_sell_heavy():
    cfg = _cfg()
    tracker = LiqReversalTracker(cfg)
    tracker.push(_sell(10.0, 400.0))
    tracker.push(_sell(12.0, 400.0))
    tracker.push(_sell(14.0, 400.0))
    tracker.push(_buy(100.0, 50_000.0))  # future print must not leak into t=14
    d = tracker.evaluate("XBT", now=14.0, mid=100.0)
    assert d.cluster is not None
    assert d.cluster.sell_notional == 1200.0
    assert d.cluster.buy_notional == 0.0
    assert d.cluster.n == 3
    assert d.cluster.cluster_score == 1.0
    assert d.regime == "cascade"
    assert d.withdraw_bid and not d.withdraw_ask
    assert d.fade_side == "buy"
    assert d.stink_bid is None


def test_exhaustion_turns_into_fade_magnet():
    cfg = _cfg(exhaustion_lag_s=1.0, min_stink_bps=0.0, max_stink_bps=500.0)
    tracker = LiqReversalTracker(cfg)
    for i, n in enumerate((2000.0, 2000.0, 2000.0)):
        tracker.push(_sell(10.0 + i, n, price=99.0))
    cascade = tracker.evaluate("XBT", now=12.0, mid=100.0)
    assert cascade.regime == "cascade"
    fade = tracker.evaluate("XBT", now=14.5, mid=100.0)
    assert fade.regime == "fade"
    assert fade.keep_fade_join
    assert fade.fade_side == "buy"
    assert not fade.withdraw_bid
    assert fade.withdraw_ask
    assert fade.stink_bid is not None
    assert fade.stink_bid < 100.0
    assert fade.stink_ask is None


def test_two_way_cluster_does_not_tighten():
    cfg = _cfg(two_way_frac=0.3)
    tracker = LiqReversalTracker(cfg)
    tracker.push(_sell(10.0, 600.0))
    tracker.push(_sell(11.0, 600.0))
    tracker.push(_buy(12.0, 700.0))
    d = tracker.evaluate("XBT", now=12.0, mid=100.0)
    assert d.regime == "two_way"
    assert not d.withdraw_bid and not d.withdraw_ask
    assert d.stink_bid is None and d.stink_ask is None


def test_through_cluster_disarms():
    cfg = _cfg(through_bps=10.0, min_stink_bps=0.0)
    tracker = LiqReversalTracker(cfg)
    tracker.push(_sell(10.0, 2000.0, price=100.0))
    tracker.push(_sell(10.1, 2000.0, price=100.0))
    tracker.push(_sell(10.2, 2000.0, price=100.0))
    d = tracker.evaluate("XBT", now=11.5, mid=99.7)
    assert d.regime == "idle"
    assert d.reason == "through_cluster"


def test_disabled_by_default():
    tracker = LiqReversalTracker(LiqReversalConfig())
    tracker.push(_sell(1.0, 1e9))
    d = tracker.evaluate("XBT", now=1.0)
    assert not d.enabled
    assert d.reason == "disabled"


def test_evaluate_now_none_uses_wall_clock():
    """Runner calls evaluate without now; float(None) used to kill LIVE poll."""
    tracker = LiqReversalTracker(_cfg())
    d = tracker.evaluate("XBT", now=None, mid=100.0)
    assert d.enabled
    assert d.regime == "idle"
    assert d.reason == "no_prints"


def test_evaluate_omitted_now_and_bad_mid():
    """Omit now= entirely; invalid mid must not TypeError."""
    tracker = LiqReversalTracker(_cfg())
    d = tracker.evaluate("XBT", mid=None)
    assert d.regime == "idle"
    d2 = tracker.evaluate("XBT", now=float("nan"), mid="not-a-number")  # type: ignore[arg-type]
    assert d2.regime == "idle"
    d3 = tracker.evaluate("XBT", now="bad")  # type: ignore[arg-type]
    assert d3.regime == "idle"


def test_apply_strips_swept_side_and_does_not_pull_inward():
    intent = QuoteIntent(
        symbol="PF_XBTUSD",
        bids=[QuoteLayer("buy", 99.0, 0.0001, 0)],
        asks=[QuoteLayer("sell", 101.0, 0.0001, 0)],
        reason="as_join",
    )
    cfg = _cfg()
    tracker = LiqReversalTracker(cfg)
    tracker.push(_sell(10.0, 500.0))
    tracker.push(_sell(11.0, 500.0))
    tracker.push(_sell(12.0, 500.0))
    decision = tracker.evaluate("XBT", now=12.0, mid=100.0)
    ask_before = intent.asks[0].price
    out, note = apply_liq_reversal(intent, decision)
    assert note == "withdraw_bid"
    assert out.bids == []
    assert out.asks[0].price == ask_before
    assert "liq_cascade" in out.reason


def _cluster(*, ts: float, sell: float, buy: float = 0.0, vwap: float = 100.0) -> LiqCluster:
    total = sell + buy
    n = (3 if sell else 0) + (3 if buy else 0) or 1
    dominant = "sell" if sell > buy else ("buy" if buy > sell else "")
    return LiqCluster(
        underlying="XBT",
        asof_ts=ts,
        window_s=15.0,
        buy_notional=buy,
        sell_notional=sell,
        buy_count=3 if buy else 0,
        sell_count=3 if sell else 0,
        total_notional=total,
        signed_notional=buy - sell,
        cluster_score=-(buy - sell) / total if total else 0.0,
        intensity=total / 15.0,
        peak_intensity=total / 15.0,
        exhaustion=True,
        vwap=vwap,
        last_ts=ts - 6.0,
        n=n,
        dominant_side=dominant,
        sources=("um",),
    )


def _fade_decision(cluster: LiqCluster) -> LiqDecision:
    fade = "buy" if cluster.dominant_side == "sell" else "sell"
    return LiqDecision(
        True,
        True,
        "fade",
        fade,
        "sell" if fade == "buy" else "buy",
        fade != "buy",
        fade != "sell",
        True,
        None,
        None,
        cluster,
        "fade",
    )


def test_tail_notional_is_causal():
    past = [10.0, 12.0, 11.0, 9.0, 10.5]
    ok, z, thresh = tail_notional_ok(
        11.0, past, min_samples=5, z_min=0.0, quantile=0.9
    )
    assert not ok
    assert thresh == 12.0
    ok_hi, z_hi, _ = tail_notional_ok(
        50.0, past, min_samples=5, z_min=0.0, quantile=0.9
    )
    assert ok_hi
    assert z_hi > z
    # Helper trusts ``past``; callers must exclude ts >= now (see filter test).
    leaked = past + [1_000_000.0]
    _, _, thresh_leak = tail_notional_ok(
        11.0, leaked, min_samples=5, z_min=0.0, quantile=0.9
    )
    assert thresh_leak >= thresh


def test_sparse_filter_ignores_future_baseline_prints():
    cfg = LiqSparseFilterConfig(
        enabled=True,
        min_baseline=4,
        notional_quantile=0.75,
        notional_z=0.0,
        min_dominance=0.6,
        min_quiet_lag_s=0.0,
        wick_extreme_bps=0.0,
        episode_gap_s=0.0,
        cooldown_s=0.0,
    )
    filt = SparseLiqFilter(cfg)
    filt._st("XBT").notionals.append((500.0, 1_000_000.0))  # future
    for i, n in enumerate((8_000.0, 8_200.0, 7_800.0, 8_100.0)):
        filt.gate(_fade_decision(_cluster(ts=10.0 + i, sell=n)))
    small = filt.gate(_fade_decision(_cluster(ts=20.0, sell=8_050.0)))
    assert small.reason == "sparse_tail"
    assert not small.armed
    huge = filt.gate(_fade_decision(_cluster(ts=21.0, sell=80_000.0)))
    assert huge.armed
    assert huge.regime == "fade"


def test_sparse_episode_collapses_overlapping_fades():
    cfg = LiqSparseFilterConfig(
        enabled=True,
        min_baseline=1,
        notional_quantile=0.0,
        min_dominance=0.6,
        min_quiet_lag_s=0.0,
        wick_extreme_bps=0.0,
        episode_gap_s=30.0,
        episode_ttl_s=60.0,
        cooldown_s=20.0,
    )
    filt = SparseLiqFilter(cfg)
    first = filt.gate(_fade_decision(_cluster(ts=10.0, sell=50_000.0, vwap=99.0)))
    second = filt.gate(_fade_decision(_cluster(ts=25.0, sell=48_000.0, vwap=99.0)))
    third = filt.gate(_fade_decision(_cluster(ts=80.0, sell=49_000.0, vwap=99.0)))
    assert first.armed and first.episode_id == 1
    assert not second.armed
    assert second.reason == "sparse_overlap"
    assert third.armed and third.episode_id == 2
    assert count_regime_episodes((first.episode_id, second.episode_id, third.episode_id)) == 2


def test_sparse_episode_keeps_one_cycle_across_minute_streak():
    cfg = LiqSparseFilterConfig(
        enabled=True,
        min_baseline=1,
        notional_quantile=0.0,
        min_dominance=0.6,
        min_quiet_lag_s=0.0,
        wick_extreme_bps=0.0,
        episode_gap_s=120.0,
        episode_ttl_s=60.0,
        cooldown_s=90.0,
    )
    filt = SparseLiqFilter(cfg)
    decisions = [
        filt.gate(_fade_decision(_cluster(ts=100.0 + 60.0 * i, sell=40_000.0)))
        for i in range(6)
    ]
    armed = [d for d in decisions if d.armed]
    assert len(armed) == 1
    assert armed[0].episode_id == 1
    assert all(d.reason == "sparse_overlap" for d in decisions[1:])


def test_wick_extreme_and_dominance_helpers():
    c = _cluster(ts=1.0, sell=80.0, buy=20.0, vwap=99.0)
    assert 0.59 < cluster_dominance(c) < 0.61
    assert at_wick_extreme(
        vwap=99.0, dominant="sell", range_high=110.0, range_low=99.0, extreme_bps=15.0
    )
    assert not at_wick_extreme(
        vwap=105.0, dominant="sell", range_high=110.0, range_low=99.0, extreme_bps=15.0
    )
    assert at_wick_extreme(
        vwap=105.0, dominant="sell", range_high=110.0, range_low=99.0, extreme_bps=0.0
    )


def test_tracker_sparse_filter_does_not_see_future_prints():
    cfg = _cfg(
        sparse=LiqSparseFilterConfig(
            enabled=True,
            min_baseline=3,
            notional_quantile=0.8,
            min_dominance=0.6,
            min_quiet_lag_s=0.0,
            wick_extreme_bps=0.0,
            episode_gap_s=0.0,
            cooldown_s=0.0,
        )
    )
    tracker = LiqReversalTracker(cfg)
    for ts, n in ((10.0, 2_000.0), (11.0, 2_000.0), (12.0, 2_000.0)):
        tracker.push(_sell(ts, n))
    tracker.push(_sell(200.0, 500_000.0))
    early = tracker.evaluate("XBT", now=12.0, mid=100.0)
    assert early.cluster is not None
    assert early.cluster.sell_notional == 6_000.0
    assert early.cluster.n == 3
    later = tracker.evaluate("XBT", now=200.0, mid=100.0)
    assert later.cluster is not None
    assert later.cluster.total_notional >= 500_000.0


def test_require_cascade_first_converts_cold_fade():
    cfg = LiqSparseFilterConfig(
        enabled=True,
        min_baseline=1,
        notional_quantile=0.0,
        min_dominance=0.6,
        min_quiet_lag_s=0.0,
        wick_extreme_bps=0.0,
        episode_gap_s=120.0,
        episode_ttl_s=90.0,
        cooldown_s=0.0,
        require_cascade_first=True,
    )
    filt = SparseLiqFilter(cfg)
    cold = filt.gate(_fade_decision(_cluster(ts=10.0, sell=50_000.0, vwap=99.0)))
    assert cold.armed
    assert cold.regime == "cascade"
    assert cold.episode_id == 1
    # Same episode, still exhausted after cascade was recorded → fade allowed.
    fade = filt.gate(_fade_decision(_cluster(ts=40.0, sell=49_000.0, vwap=99.0)))
    assert fade.armed
    assert fade.regime == "fade"
    assert fade.episode_id == 1


def test_fade_hold_and_quote_plan_helpers():
    import pandas as pd
    from kraken_mm.research.run_liq_reversal_equity import (
        _fade_hold_sides,
        _quote_plan,
        leave_one_out_markout,
        _signed_markout_bps,
        simulate_equity,
    )
    from kraken_mm.strategy.liq_reversal import is_late_cascade

    assert is_late_cascade(
        intensity=50.0,
        peak_intensity=100.0,
        intensity_peak_frac=0.7,
    )
    assert not is_late_cascade(
        intensity=100.0,
        peak_intensity=100.0,
        intensity_peak_frac=0.7,
    )
    assert is_late_cascade(
        intensity=100.0,
        peak_intensity=100.0,
        intensity_peak_frac=0.7,
        cascade_age_s=20.0,
        min_cascade_age_s=8.0,
    )
    assert is_late_cascade(
        intensity=100.0,
        peak_intensity=100.0,
        intensity_peak_frac=0.7,
        quiet_s=5.0,
        quiet_late_s=4.0,
    )
    assert abs(_signed_markout_bps("buy", 100.0, 100.1) - 10.0) < 1e-9
    assert abs(_signed_markout_bps("sell", 100.0, 100.1) + 10.0) < 1e-9

    frame = pd.DataFrame(
        [
            {
                "ts": 0.0,
                "regime": "idle",
                "fade_side": "",
                "withdraw_bid": False,
                "withdraw_ask": False,
                "stink_bid": None,
                "stink_ask": None,
                "episode_id": 0,
                "close": 100.0,
                "open": 100.0,
                "high": 100.2,
                "low": 99.8,
                "cluster_score": 0.0,
                "late_cascade": False,
            },
            {
                "ts": 60.0,
                "regime": "fade",
                "fade_side": "buy",
                "withdraw_bid": False,
                "withdraw_ask": True,
                "stink_bid": 99.5,
                "stink_ask": None,
                "episode_id": 1,
                "close": 100.0,
                "open": 100.0,
                "high": 100.2,
                "low": 99.8,
                "cluster_score": 1.0,
                "late_cascade": False,
            },
            {
                "ts": 120.0,
                "regime": "idle",
                "fade_side": "",
                "withdraw_bid": False,
                "withdraw_ask": False,
                "stink_bid": None,
                "stink_ask": None,
                "episode_id": 0,
                "close": 100.2,
                "open": 100.1,
                "high": 100.3,
                "low": 100.0,
                "cluster_score": 0.0,
                "late_cascade": False,
            },
            {
                "ts": 180.0,
                "regime": "idle",
                "fade_side": "",
                "withdraw_bid": False,
                "withdraw_ask": False,
                "stink_bid": None,
                "stink_ask": None,
                "episode_id": 0,
                "close": 100.1,
                "open": 100.2,
                "high": 100.25,
                "low": 100.0,
                "cluster_score": 0.0,
                "late_cascade": False,
            },
        ]
    )
    hold = _fade_hold_sides(frame, hold_bars=2)
    assert hold == ["", "buy", "buy", ""]
    row = frame.iloc[1]
    qb, qa, bid, ask, mult = _quote_plan(row, policy="E_fade_join", mid=100.0)
    assert qb and not qa and mult == 1.5
    assert abs(bid - 100.0 * (1.0 - 3e-4)) < 1e-9
    qb_d, qa_d, bid_d, _, _ = _quote_plan(row, policy="D_fade_stink_only", mid=100.0)
    assert qb_d and not qa_d and bid_d == 99.5

    # G late-cascade join: quote fade side while cascade+late.
    late_row = pd.Series(
        {
            "regime": "cascade",
            "fade_side": "buy",
            "withdraw_bid": True,
            "withdraw_ask": False,
            "stink_bid": None,
            "stink_ask": None,
            "late_cascade": True,
        }
    )
    qb_g, qa_g, _, _, mult_g = _quote_plan(
        late_row, policy="G_late_cascade_join", mid=100.0
    )
    assert qb_g and not qa_g and mult_g == 1.5
    # H cascade inventory: fade-side join even without late.
    early = pd.Series(
        {
            "regime": "cascade",
            "fade_side": "buy",
            "withdraw_bid": True,
            "withdraw_ask": False,
            "stink_bid": None,
            "stink_ask": None,
            "late_cascade": False,
        }
    )
    qb_h, qa_h, _, _, mult_h = _quote_plan(
        early, policy="H_cascade_inventory", mid=100.0
    )
    assert qb_h and not qa_h and mult_h == 0.5

    # Fill-conditional markout present when wick-through fills.
    sim = simulate_equity(frame, policy="E_fade_join")
    assert "fill_conditional_markout_1m_bps" in sim
    assert "fill_conditional_markout_open_proxy_bps" in sim
    assert "fill_conditional_markout_midbar_proxy_bps" in sim

    # LOO on a tiny synthetic fade series
    tiny = pd.DataFrame(
        [
            {"regime": "fade", "fade_side": "buy", "close": 100.0, "episode_id": 1, "ts": 0.0},
            {"regime": "idle", "fade_side": "", "close": 100.1, "episode_id": 0, "ts": 60.0},
            {"regime": "fade", "fade_side": "sell", "close": 100.1, "episode_id": 2, "ts": 120.0},
            {"regime": "idle", "fade_side": "", "close": 100.0, "episode_id": 0, "ts": 180.0},
        ]
    )
    loo = leave_one_out_markout(tiny)
    assert loo["n"] == 2
    assert loo["min_loo_bps"] is not None


def test_is_late_cascade_intensity_and_quiet():
    from kraken_mm.strategy.liq_reversal import is_late_cascade

    # Equal intensity/peak is not roll-off.
    assert not is_late_cascade(intensity=10.0, peak_intensity=10.0, intensity_peak_frac=0.7)
    # 70% of peak qualifies only when strictly below peak *and* <= frac*peak.
    assert is_late_cascade(intensity=6.0, peak_intensity=10.0, intensity_peak_frac=0.7)
    assert not is_late_cascade(intensity=8.0, peak_intensity=10.0, intensity_peak_frac=0.7)
