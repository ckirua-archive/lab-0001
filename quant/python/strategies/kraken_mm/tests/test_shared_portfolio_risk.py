"""Deterministic shared Kraken BTC+ETH account-risk tests."""

from dataclasses import replace

from kraken_mm.strategy.shared_risk import (
    OrderExposure,
    SharedRiskAggregator,
    SharedRiskConfig,
    estimate_soft_reservation_usd,
)

MARKS = {"XBT": 100_000.0, "ETH": 4_000.0, "PF_XBTUSD": 100_000.0,
         "FF_XBTUSD_261225": 101_000.0, "PF_ETHUSD": 4_000.0,
         "FF_ETHUSD_261225": 4_080.0}
TS = {"XBT": 100.0, "ETH": 100.0}


def cfg(**kwargs):
    base = SharedRiskConfig(
        gross_cap_usd=250.0, correlated_delta_cap_usd=100.0,
        underlying_caps_usd={"XBT": 150.0, "ETH": 100.0},
        min_available_margin_usd=20.0, min_liquidation_headroom_usd=15.0,
        recovery_good_samples=2,
    )
    return replace(base, **kwargs)


def check(risk, positions, *, equity=500.0, available=None, orders=(), marks=None,
          market_ts=None, connected=True, basis=0.0):
    return risk.evaluate(
        positions=positions, marks=marks or MARKS, equity_usd=equity,
        available_margin_usd=available, open_orders=orders, now=100.0,
        market_ts=TS if market_ts is None else market_ts, account_ts=100.0,
        connected=connected, basis_blowout_frac=basis,
    )


def test_default_off(monkeypatch):
    monkeypatch.delenv("KRAKEN_MM_SHARED_RISK", raising=False)
    assert not SharedRiskConfig.from_env().enabled


def test_estimate_soft_reservation_usd_live_btc_band():
    # soft_net×mid + legs×layers×clip×mid at ~$77k → ~$92 (success band $90–130)
    soft_77k = estimate_soft_reservation_usd("XBT", 0.0006, 0.0001, 2, 3, 77_000.0)
    assert abs(soft_77k - 92.4) < 1e-9
    assert 90.0 <= soft_77k <= 130.0
    soft_100k = estimate_soft_reservation_usd("XBT", 0.0006, 0.0001, 2, 3, 100_000.0)
    assert abs(soft_100k - 120.0) < 1e-9
    assert estimate_soft_reservation_usd("ETH", 0.0, 0.002, 1, 2, 4_000.0) == 16.0


def test_estimate_soft_reservation_usd_non_negative_guards():
    assert estimate_soft_reservation_usd("XBT", -1.0, -0.1, -2, -3, -50.0) == 0.0


def test_simultaneous_pf_ff_btc_eth_fills():
    orders = [
        OrderExposure("PF_XBTUSD", "buy", 0.0004),
        OrderExposure("FF_XBTUSD_261225", "buy", 0.0004),
        OrderExposure("PF_ETHUSD", "buy", 0.006),
        OrderExposure("FF_ETHUSD_261225", "buy", 0.006),
    ]
    decision = check(SharedRiskAggregator(cfg()), {}, orders=orders)
    assert decision.metrics.gross_usd == 128.88
    assert decision.mode == "close_only"
    assert "correlated_delta_hard" in decision.reasons


def test_basis_and_corr_one_stress_are_conservative():
    risk = SharedRiskAggregator(cfg(correlated_delta_cap_usd=1_000.0))
    flat = check(risk, {"PF_XBTUSD": 0.0005, "PF_ETHUSD": -0.0125})
    assert flat.metrics.net_usd == 0.0
    assert flat.metrics.stress_loss_usd == 35.0
    assert flat.metrics.correlated_delta_usd == -12.5
    positions = {"PF_XBTUSD": 0.001, "FF_XBTUSD_261225": -0.001}
    assert check(risk, positions, basis=0.20).metrics.estimated_initial_margin_usd > check(
        risk, positions
    ).metrics.estimated_initial_margin_usd


def test_100_equity_cannot_support_current_dual_caps():
    decision = check(
        SharedRiskAggregator(cfg()),
        {"PF_XBTUSD": 0.002, "PF_ETHUSD": 0.025},
        equity=100.0, available=40.0,
    )
    assert decision.mode == "close_only"
    assert {"gross_hard", "margin_hard"} <= set(decision.reasons)


def test_stale_missing_disconnect_cancel_all():
    stale = check(SharedRiskAggregator(cfg()), {"PF_XBTUSD": 0.0001},
                  market_ts={"XBT": 90.0, "ETH": 100.0})
    assert stale.mode == "emergency_cancel" and stale.cancel_all
    assert check(SharedRiskAggregator(cfg()), {}, connected=False).cancel_all
    missing = check(SharedRiskAggregator(cfg()), {"PF_ETHUSD": 0.001},
                    marks={"XBT": 100_000.0})
    assert missing.cancel_all and "missing_mark:ETH" in missing.reasons


def test_restart_latch_and_drawdown_state(tmp_path):
    path = tmp_path / "risk.json"
    risk = SharedRiskAggregator(cfg())
    check(risk, {}, equity=500.0)
    assert check(risk, {"PF_XBTUSD": 0.002}, equity=440.0).mode == "close_only"
    risk.save_state(path)
    restored = SharedRiskAggregator(cfg())
    restored.load_state(path)
    assert check(restored, {}, equity=500.0).mode == "close_only"
    assert check(restored, {}, equity=500.0).mode == "normal"


def test_close_only_requires_genuine_reduce_only():
    risk = SharedRiskAggregator(cfg())
    positions = {"PF_XBTUSD": 0.002}
    baseline = check(risk, positions)
    close = OrderExposure("PF_XBTUSD", "sell", 0.0005, reduce_only=True)
    add = OrderExposure("PF_XBTUSD", "buy", 0.0001)
    assert risk.permits_order(baseline, check(risk, positions, orders=[close]), close, positions)
    assert not risk.permits_order(baseline, check(risk, positions, orders=[add]), add, positions)
    assert not baseline.allow_speculative_taker


def test_larger_account_balanced_book_is_normal():
    risk = SharedRiskAggregator(cfg(
        gross_cap_usd=1_000.0, correlated_delta_cap_usd=400.0,
        underlying_caps_usd={"XBT": 300.0, "ETH": 250.0},
    ))
    decision = check(risk, {"PF_XBTUSD": 0.0005, "PF_ETHUSD": -0.005},
                     equity=1_000.0, available=900.0)
    assert decision.mode == "normal"
    assert decision.metrics.liquidation_headroom_usd > 900.0

def test_stress_btc_reservation_tiers():
    from kraken_mm.research.run_shared_risk_stress import (
        BTC_LIVE_CLIP,
        BTC_LIVE_HARD_NET,
        BTC_LIVE_SOFT_NET,
        btc_reservation_hard,
        btc_reservation_soft,
        current_btc_reservation,
        eth_room_usd,
        estimate_hard_reservation_usd,
    )

    soft_pos, soft_ord = btc_reservation_soft()
    hard_pos, hard_ord = btc_reservation_hard()
    ceil_pos, ceil_ord = current_btc_reservation()
    assert soft_pos == {"PF_XBTUSD": BTC_LIVE_SOFT_NET}
    assert hard_pos == {"PF_XBTUSD": BTC_LIVE_HARD_NET}
    assert len(soft_ord) == len(hard_ord) == 6
    assert all(o.size == BTC_LIVE_CLIP for o in soft_ord)
    assert set(ceil_pos) == {"PF_XBTUSD", "FF_XBTUSD_260925", "FF_XBTUSD_261225"}
    soft = estimate_soft_reservation_usd("XBT", 0.0006, 0.0001, 2, 3, 77_000.0)
    hard = estimate_hard_reservation_usd(0.001, 0.0001, 2, 3, 77_000.0)
    assert abs(soft - 92.4) < 1e-9
    assert abs(hard - 123.2) < 1e-9
    # $500 util budget minus soft×corr_buffer at 77k → ~$211
    assert abs(eth_room_usd(500.0, soft) - 211.4) < 1e-9
