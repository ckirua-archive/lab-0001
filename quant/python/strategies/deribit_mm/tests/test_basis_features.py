"""Unit tests for Binance basis / microprice / HVN helpers."""

from __future__ import annotations

from deribit_mm.strategy.basis_features import (
    BasisEwma,
    BasisFeatureConfig,
    basis_bps,
    book_imbalance,
    compute_basis_snapshot,
    dist_to_nearest_hvn_bps,
    fair_mid_from_basis,
    microprice,
    volume_profile_hvn,
)
from deribit_mm.strategy.engine import EngineConfig, InstrumentMeta, MarketMakerEngine


def test_basis_bps_sign() -> None:
    # Deribit rich vs Binance → positive basis
    assert abs(basis_bps(100.1, 100.0) - 10.0) < 1e-6
    assert basis_bps(100.0, None) is None


def test_microprice_and_imbalance() -> None:
    mp = microprice(100.0, 101.0, bid_sz=3.0, ask_sz=1.0)
    assert mp is not None
    # Heavier bid → micro closer to ask
    assert mp > 100.5
    imb = book_imbalance(3.0, 1.0)
    assert imb is not None and abs(imb - 0.5) < 1e-12


def test_ewma_moves_toward_new() -> None:
    e = BasisEwma(halflife_s=10.0)
    e.update(0.0, ts_ms=0)
    v = e.update(10.0, ts_ms=10_000)  # 1 half-life → halfway
    assert abs(v - 5.0) < 1e-6


def test_fair_mid_alpha_and_disabled() -> None:
    assert fair_mid_from_basis(100.0, 110.0, fair_alpha=0.5) == 105.0
    off = BasisFeatureConfig(enabled=False, fair_alpha=1.0)
    snap = compute_basis_snapshot(100.0, binance_mid=110.0, config=off)
    assert snap.fair_mid == 100.0


def test_enabled_blend_and_skew() -> None:
    cfg = BasisFeatureConfig(
        enabled=True,
        fair_alpha=0.5,
        basis_skew_scale=0.0,
        microprice_alpha=0.0,
    )
    snap = compute_basis_snapshot(100.0, binance_mid=110.0, config=cfg)
    assert abs(snap.fair_mid - 105.0) < 1e-9
    assert snap.basis_bps is not None and snap.basis_bps < 0  # deribit cheap


def test_hvn_poc_near_cluster() -> None:
    prices = [100.0] * 20 + [105.0] * 5 + [95.0] * 3
    hvn, vols, poc = volume_profile_hvn(prices, n_bins=20, top_k=2)
    assert poc is not None
    assert abs(poc - 100.0) < 2.0
    assert dist_to_nearest_hvn_bps(100.0, hvn) is not None
    assert dist_to_nearest_hvn_bps(100.0, hvn) < 50.0


def test_engine_basis_default_off_identical(monkeypatch) -> None:
    monkeypatch.delenv("DERIBIT_MM_BASIS_FEATURES", raising=False)
    cfg = EngineConfig.from_env()
    assert cfg.basis.enabled is False
    eng = MarketMakerEngine(
        EngineConfig(max_layers=1, max_position_btc=0.0, max_net_delta_btc=0.0)
    )
    meta = InstrumentMeta("BTC-PERPETUAL", tick_size=0.5)
    for _ in range(25):
        eng.ensure_symbols([meta.instrument_name])
        eng._bb[meta.instrument_name].update(50_000.0)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=2.0,
        position_size=0.0,
        n_instruments=1,
        binance_mid=60_000.0,  # would yank fair if enabled
    )
    # Quotes should still orbit Deribit mid (~50k), not 60k.
    assert intent.bids or intent.asks
    px = intent.bids[0].price if intent.bids else intent.asks[0].price
    assert abs(px - 50_000.0) < 50.0


def test_engine_basis_enabled_shifts_as() -> None:
    def _mk() -> MarketMakerEngine:
        return MarketMakerEngine(
            EngineConfig(
                max_layers=1,
                max_position_btc=0.0,
                max_net_delta_btc=0.0,
                quote_model="as",
                basis=BasisFeatureConfig(enabled=True, fair_alpha=1.0),
            )
        )

    meta = InstrumentMeta("BTC-PERPETUAL", tick_size=0.5)
    kwargs = dict(
        instrument=meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=2.0,
        position_size=0.0,
        n_instruments=1,
    )
    eng_local = _mk()
    eng_bn = _mk()
    for e in (eng_local, eng_bn):
        e.ensure_symbols([meta.instrument_name])
        for _ in range(25):
            e._bb[meta.instrument_name].update(50_000.0)
    local = eng_local.compute_quotes(**kwargs)
    rich_bn = eng_bn.compute_quotes(**kwargs, binance_mid=50_050.0)
    assert local.bids and rich_bn.bids and local.asks and rich_bn.asks
    # With α=1, reservation mid ≈ Binance → both sides higher than Deribit-only.
    assert rich_bn.bids[0].price > local.bids[0].price
    assert rich_bn.asks[0].price > local.asks[0].price
