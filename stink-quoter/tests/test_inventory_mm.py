"""Tests for inventory MM signals, sim, and engine."""

from __future__ import annotations

import numpy as np
import pytest

from stink_quoter.futures.inventory_mm.engine import InventoryMmEngine
from stink_quoter.futures.inventory_mm.signals import (
    InventoryFeatures,
    InventorySignalEngine,
    build_features_from_ohlcv,
    compute_ofif_arrays,
    generate_inventory_targets,
    merge_binance_tape_volumes,
)
from stink_quoter.futures.inventory_mm.sim import InventorySimConfig, run_inventory_rebalance_sim
from stink_quoter.futures.rest import FutInstrumentMeta
from stink_quoter.strategy.sim import DenseBars


def _synthetic_bars(n: int = 120) -> DenseBars:
    ts = np.arange(n, dtype=np.int64) * 60 + 1_700_000_000
    close = 100.0 + np.sin(np.linspace(0, 4 * np.pi, n)) * 2.0
    high = close + 0.5
    low = close - 0.5
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    vol = np.full(n, 10.0)
    return DenseBars(
        pair="PF_XBTUSD",
        ts=ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=vol,
        sell_vol=vol * 0.4,
        buy_vol=vol * 0.6,
        bar_minutes=1,
    )


def test_compute_ofif_arrays_runs() -> None:
    n = 50
    o = np.linspace(100, 101, n)
    h = o + 0.3
    l = o - 0.3
    c = o + 0.01
    out = compute_ofif_arrays(o, h, l, c, max_zones=10)
    assert out.top_active.shape[0] == n
    assert out.bottom_active.shape[0] == n


def test_generate_inventory_targets_bounded() -> None:
    n = 80
    close = np.full(n, 100.0)
    feats = build_features_from_ohlcv(
        open_=close,
        high=close + 0.2,
        low=close - 0.2,
        close=close,
        volume=np.full(n, 5.0),
    )
    targets = generate_inventory_targets(feats, inventory_params={"max_inventory": 0.5})
    assert targets.shape[0] == n
    assert np.all(targets >= -0.5 - 1e-9)
    assert np.all(targets <= 0.5 + 1e-9)


def test_inventory_sim_produces_equity_curve() -> None:
    bars = _synthetic_bars(100)
    n = len(bars)
    targets = np.sin(np.linspace(0, 3, n)) * 0.3
    res = run_inventory_rebalance_sim(
        bars, targets, config=InventorySimConfig(pair_cap_usd=10.0), profile="calibrated"
    )
    assert res.equity_usd.shape[0] == n
    assert res.fills >= 0
    assert "net_pnl_usd" in res.summary()


def test_inventory_sim_exit_modes() -> None:
    bars = _synthetic_bars(100)
    n = len(bars)
    # Push inventory to cap so hard-band paths activate.
    targets = np.full(n, 1.0)
    maker = run_inventory_rebalance_sim(
        bars,
        targets,
        config=InventorySimConfig(
            pair_cap_usd=10.0,
            exit_mode="maker_only",
            hard_band_frac=1.0,
        ),
        profile="calibrated",
    )
    market = run_inventory_rebalance_sim(
        bars,
        targets,
        config=InventorySimConfig(
            pair_cap_usd=10.0,
            exit_mode="hard_band_market",
            hard_band_frac=1.0,
        ),
        profile="calibrated",
    )
    limit = run_inventory_rebalance_sim(
        bars,
        targets,
        config=InventorySimConfig(
            pair_cap_usd=10.0,
            exit_mode="hard_band_limit",
            hard_band_frac=1.0,
        ),
        profile="calibrated",
    )
    assert market.taker_fills >= maker.taker_fills
    assert limit.fills >= 0
    with pytest.raises(ValueError, match="unknown exit_mode"):
        InventorySimConfig(exit_mode="bogus")


def test_engine_desired_quotes() -> None:
    meta = {
        "PF_XBTUSD": FutInstrumentMeta(
            symbol="PF_XBTUSD",
            tick_size=0.5,
            size_decimals=4,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        )
    }
    eng = InventoryMmEngine(["PF_XBTUSD"], meta, pair_cap_usd=10.0)
    eng.set_target("PF_XBTUSD", 0.3, 50000.0)
    quotes = eng.desired_quotes("PF_XBTUSD")
    assert len(quotes) >= 1
    assert quotes[0].side in ("buy", "sell")
    assert quotes[0].price > 0


def test_signal_engine_basis_ewma() -> None:
    eng = InventorySignalEngine(pairs=["PF_XBTUSD"])
    b1 = eng.update_basis("PF_XBTUSD", 50100.0, 50000.0)
    b2 = eng.update_basis("PF_XBTUSD", 50100.0, 50000.0)
    assert abs(b2) >= abs(b1) * 0.9


def test_merge_binance_tape_volumes_uses_tape_and_signed_notional() -> None:
    vol = np.asarray([10.0, 10.0, 10.0])
    bn_buy = np.asarray([0.0, 6.0, 0.0])
    bn_sell = np.asarray([0.0, 4.0, 0.0])
    buy, sell = merge_binance_tape_volumes(
        vol, binance_buy=bn_buy, binance_sell=bn_sell, signed_notional_60=0.4
    )
    assert buy[1] == 6.0 and sell[1] == 4.0
    assert buy[0] == pytest.approx(7.0) and sell[0] == pytest.approx(3.0)
    assert buy[2] == pytest.approx(7.0) and sell[2] == pytest.approx(3.0)


def test_bar_aggressor_volumes_splits_taker_side() -> None:
    from stink_quoter.futures.binance_toxicity import LiveTradeToxicity
    from stink_quoter.live.ws_bars import minute_floor

    buf = LiveTradeToxicity()
    bar0 = minute_floor(1_700_000_000)
    bar1 = bar0 + 60
    # taker buy on bar0, taker sell on bar1
    buf.on_agg_trade(transact_time_ms=bar0 * 1000 + 1000, price=100.0, quantity=2.0, is_buyer_maker=False)
    buf.on_agg_trade(transact_time_ms=bar1 * 1000 + 2000, price=100.0, quantity=3.0, is_buyer_maker=True)
    buy, sell = buf.bar_aggressor_volumes(np.asarray([bar0, bar1], dtype=np.int64))
    assert buy[0] == pytest.approx(2.0)
    assert sell[0] == pytest.approx(0.0)
    assert buy[1] == pytest.approx(0.0)
    assert sell[1] == pytest.approx(3.0)


def test_toxicity_skip_uses_composite_score_not_burstiness() -> None:
    """Raw burstiness (~2-4) must not trip toxicity_skip=0.75 on its own."""
    n = 40
    close = np.full(n, 100.0)
    vol = np.full(n, 10.0)
    buy = np.full(n, 7.0)
    sell = np.full(n, 3.0)
    feats = build_features_from_ohlcv(
        open_=close,
        high=close + 0.2,
        low=close - 0.2,
        close=close,
        volume=vol,
        buy_vol=buy,
        sell_vol=sell,
        toxicity=np.full(n, 3.0),
    )
    targets = generate_inventory_targets(feats)
    assert abs(float(targets[-1])) < 1e-6

    from stink_quoter.futures.binance_toxicity import composite_toxicity_score

    composite = composite_toxicity_score({"burstiness": 3.0, "signed_notional_60": 0.0})
    assert composite < 0.75
    feats_ok = build_features_from_ohlcv(
        open_=close,
        high=close + 0.2,
        low=close - 0.2,
        close=close,
        volume=vol,
        buy_vol=buy,
        sell_vol=sell,
        toxicity=np.full(n, composite),
    )
    targets_ok = generate_inventory_targets(feats_ok)
    assert abs(float(targets_ok[-1])) > 1e-6


def test_flow_features_nonzero_with_binance_tape() -> None:
    n = 40
    close = np.full(n, 100.0)
    vol = np.full(n, 10.0)
    buy = np.full(n, 7.0)
    sell = np.full(n, 3.0)
    feats = build_features_from_ohlcv(
        open_=close,
        high=close + 0.2,
        low=close - 0.2,
        close=close,
        volume=vol,
        buy_vol=buy,
        sell_vol=sell,
    )
    assert float(feats.flow_ema[-1]) > 0.05
    targets = generate_inventory_targets(feats)
    assert abs(float(targets[-1])) > 1e-6


def test_target_hysteresis_delays_sign_flip() -> None:
    eng = InventorySignalEngine(pairs=["PF_XBTUSD"], target_hysteresis_bars=2)
    eng.set_last_target("PF_XBTUSD", 0.1055)
    assert eng.apply_target_hysteresis("PF_XBTUSD", -0.1055) == pytest.approx(0.1055)
    assert eng.apply_target_hysteresis("PF_XBTUSD", -0.1055) == pytest.approx(-0.1055)
    eng.set_last_target("PF_XBTUSD", 0.1055)
    assert eng.apply_target_hysteresis("PF_XBTUSD", 0.08) == pytest.approx(0.08)


def test_broker_maker_only_no_flatten_at_hard_band() -> None:
    from unittest import mock

    from stink_quoter.futures.inventory_mm.broker import InventoryMmBroker

    meta = {
        "PF_XBTUSD": FutInstrumentMeta(
            symbol="PF_XBTUSD",
            tick_size=0.5,
            size_decimals=4,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        )
    }
    engine = InventoryMmEngine(["PF_XBTUSD"], meta, pair_cap_usd=10.0, hard_band_frac=1.0)
    engine.update_inventory("PF_XBTUSD", 0.0002, 50000.0)  # ~$10 long → inv_frac=1
    router = mock.Mock()
    router.submit = mock.Mock(return_value={"result": "ok", "sendStatus": {"order_id": "1"}})
    router.cancel_order = mock.Mock()
    broker = InventoryMmBroker(
        client=mock.Mock(),
        engine=engine,
        router=router,
        exit_mode="maker_only",
        hard_band_frac=1.0,
    )
    from stink_quoter.futures.inventory_mm.engine import MmQuoteIntent

    intent = MmQuoteIntent(
        pair="PF_XBTUSD",
        side="sell",
        price=50100.0,
        size=0.0001,
        target_frac=0.1055,
        inv_frac=1.0,
        mid=50000.0,
    )
    broker.reconcile([intent])
    assert router.submit.call_count == 1
    oi = router.submit.call_args[0][0]
    assert oi.order_type != "mkt"
    assert oi.post_only is True
    assert oi.reduce_only is True


def test_seed_kraken_bars_from_rest() -> None:
    from unittest import mock

    from stink_quoter.futures.inventory_mm.runner import _seed_kraken_bars_from_rest
    from stink_quoter.futures.ws_market import FuturesWsMarketFeed
    from stink_quoter.live.market import OhlcBar

    pairs = ["PF_XBTUSD"]
    kraken = FuturesWsMarketFeed(pairs)
    t0 = 1_700_000_000
    bars = [
        OhlcBar(
            ts=t0 + i * 60,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.5,
            volume=10.0,
            n_trades=5,
        )
        for i in range(120)
    ]
    mc = mock.Mock()
    mc.ohlc = mock.Mock(return_value=bars)

    counts = _seed_kraken_bars_from_rest(kraken, mc, pairs, warmup_ohlc=120)
    mc.ohlc.assert_called_once_with("PF_XBTUSD", lookback_m=120)
    assert len(kraken.bars("PF_XBTUSD")) >= 30
    assert counts["PF_XBTUSD"] >= 30

    mc.reset_mock()
    assert _seed_kraken_bars_from_rest(kraken, mc, pairs, seed_rest=False) == {}
    mc.ohlc.assert_not_called()
