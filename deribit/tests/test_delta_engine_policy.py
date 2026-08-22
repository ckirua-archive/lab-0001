"""Agent T — soft/hard band, hedge-only, flatten_required, inventory shorts.

Contracts (portfolio delta engine plan):
- below soft: two-sided MM
- soft→hard: hedge-only correcting side; **no** book-wide ``cancel_all``
- at/above hard: ``reason=max_net_delta`` + ``flatten_required`` + cancel resting
- long inventory → more asks (shorts); clip budget reserves hedge side
"""

from __future__ import annotations

from deribit_mm.strategy.engine import EngineConfig, InstrumentMeta, MarketMakerEngine
from deribit_mm.strategy.portfolio import (
    band_mode,
    hedge_side,
    soft_band_btc,
    soft_hard_bands,
    target_flatten_sizes,
)
from deribit_mm.strategy.risk import FlattenConfig, reserve_hedge_side_clips


def _seed_bb(eng: MarketMakerEngine, name: str, px: float = 50_000.0) -> None:
    eng.ensure_symbols([name])
    for _ in range(25):
        eng._bb[name].update(px)


def _roomy_cfg(**kwargs) -> EngineConfig:
    base = dict(
        max_layers=1,
        max_position_btc=0.0,
        pct_lim_long=1.0,
        pct_lim_short=2.0,
        pct_qty_base=1e-6,
        bb_cancel_width=9.0,
        bb_no_trade_width=9.0,
    )
    base.update(kwargs)
    return EngineConfig(**base)


def test_soft_band_long_net_asks_only_no_cancel_all():
    """Long net in soft band → asks only; never book-wide cancel_all."""
    hard = 0.0002
    soft = soft_band_btc(hard)
    assert soft < hard
    # Mid soft zone: soft ≤ |net| < hard
    net = 0.5 * (soft + hard)
    assert band_mode(abs(net), soft, hard) == "soft"
    assert hedge_side(net) == "ask"

    eng = MarketMakerEngine(_roomy_cfg(max_net_delta_btc=hard))
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    _seed_bb(eng, meta.instrument_name)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta_btc=net,
    )
    assert intent.reason == "hedge_mode"
    assert intent.cancel_all is False
    assert intent.flatten_required is False
    assert not intent.bids
    assert intent.asks


def test_soft_band_short_net_bids_only():
    hard = 0.0002
    soft = soft_band_btc(hard)
    net = -0.5 * (soft + hard)
    assert band_mode(abs(net), soft, hard) == "soft"
    assert hedge_side(net) == "bid"

    eng = MarketMakerEngine(_roomy_cfg(max_net_delta_btc=hard))
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    _seed_bb(eng, meta.instrument_name)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta_btc=net,
    )
    assert intent.reason == "hedge_mode"
    assert intent.cancel_all is False
    assert intent.flatten_required is False
    assert intent.bids
    assert not intent.asks


def test_hard_band_sets_flatten_required():
    hard = 0.0001
    eng = MarketMakerEngine(_roomy_cfg(max_net_delta_btc=hard))
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    _seed_bb(eng, meta.instrument_name)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta_btc=0.0002,
    )
    assert intent.reason == "max_net_delta"
    assert intent.flatten_required is True
    assert intent.no_trade is True
    assert intent.cancel_all is True
    assert not intent.bids and not intent.asks


def test_below_soft_is_two_sided():
    hard = 0.00035
    soft, _ = soft_hard_bands(hard_band=hard)
    net = 0.5 * soft  # clearly below soft
    assert band_mode(abs(net), soft, hard) == "ok"

    eng = MarketMakerEngine(_roomy_cfg(max_net_delta_btc=hard, max_layers=1))
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    _seed_bb(eng, meta.instrument_name)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.01,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta_btc=net,
    )
    assert intent.reason == "ok"
    assert intent.flatten_required is False
    assert intent.cancel_all is False
    assert intent.bids and intent.asks


def test_long_inventory_creates_short_capacity():
    """Local long inventory (example.py pos_lim_short += pos) → more asks."""
    eng = MarketMakerEngine(
        EngineConfig(
            max_layers=5,
            max_position_btc=0.0,
            max_net_delta_btc=0.0,
            pct_lim_long=0.5,
            pct_lim_short=0.5,
            pct_qty_base=0.01,
            bb_cancel_width=9.0,
            bb_no_trade_width=9.0,
        )
    )
    meta = InstrumentMeta("BTC-27MAR26", 0.5, contract_size=10.0)
    _seed_bb(eng, meta.instrument_name)
    kwargs = dict(
        instrument=meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=1.0,
        n_instruments=1,
    )
    flat = eng.compute_quotes(position_size=0.0, **kwargs)
    _seed_bb(eng, meta.instrument_name)
    long = eng.compute_quotes(position_size=0.15, **kwargs)
    assert flat.reason == "ok" and long.reason == "ok"
    assert len(long.asks) >= len(flat.asks)
    assert len(long.bids) <= len(flat.bids)
    assert long.asks  # shorts / offers available after long inventory


def test_portfolio_skew_flat_name_gets_correcting_asks():
    """Flat local name with long portfolio net still gets ask capacity."""
    hard = 0.001
    eng = MarketMakerEngine(
        _roomy_cfg(
            max_net_delta_btc=hard,
            max_layers=2,
            pct_lim_long=0.5,
            pct_lim_short=0.5,
            pct_qty_base=1e-4,
        )
    )
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    _seed_bb(eng, meta.instrument_name)
    # Below soft so two-sided skew path (not hedge_mode), but portfolio long.
    soft = soft_band_btc(hard)
    net = 0.4 * soft
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.01,
        position_size=0.0,
        n_instruments=4,
        portfolio_net_delta_btc=net,
    )
    assert intent.reason == "ok"
    assert intent.asks  # correcting shorts even when local flat


def test_flatten_targets_feed_hard_path():
    """Hard breach flatten map prefers largest same-sign legs (reduce-only)."""
    names = ["A", "B", "C"]
    sizes = {"A": 0.0004, "B": 0.0001, "C": -0.00005}
    soft, hard = soft_hard_bands(hard_band=0.00035, soft_band=0.0002)
    net = sum(sizes.values())
    assert abs(net) >= hard
    out = target_flatten_sizes(
        names, sizes, spot=50_000.0, target_abs_net=soft
    )
    assert out
    assert all(v < 0 for v in out.values())  # sell/close longs
    assert "A" in out  # largest long first
    assert "C" not in out
    new_net = sum(sizes[n] + out.get(n, 0.0) for n in names)
    assert abs(new_net) <= soft + 1e-12


def test_reserve_hedge_side_clips_long_and_short():
    assert reserve_hedge_side_clips(0, 0, 0.0002) == (0, 1)
    assert reserve_hedge_side_clips(0, 0, -0.0002) == (1, 0)
    assert reserve_hedge_side_clips(2, 3, 0.0) == (2, 3)
    assert reserve_hedge_side_clips(0, 4, 0.0001) == (0, 4)


def test_flatten_config_defaults_on(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_AUTO_FLATTEN", raising=False)
    cfg = FlattenConfig.from_env()
    assert cfg.enabled is True
    monkeypatch.setenv("DERIBIT_MM_AUTO_FLATTEN", "0")
    assert FlattenConfig.from_env().enabled is False
