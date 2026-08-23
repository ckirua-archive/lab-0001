"""Tests for SHM-path risk guards."""

from __future__ import annotations

import time

from deribit_mm.event_loop import MmEventLoopConfig
from deribit_mm.strategy.engine import EngineConfig
from deribit_mm.strategy.risk import (
    FlattenConfig,
    MaxLossConfig,
    MdFreshnessConfig,
    MdQuote,
    ShmMdCache,
    kill_switch_active,
    max_loss_breach,
    position_size_btc,
    reserve_hedge_side_clips,
)


def test_kill_switch_default_off(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_KILL", raising=False)
    assert kill_switch_active() is False
    monkeypatch.setenv("DERIBIT_MM_KILL", "1")
    assert kill_switch_active() is True


def test_position_size_btc_prefers_size_currency():
    assert position_size_btc({"size_currency": 0.05, "size": 5000}, spot=50_000) == 0.05


def test_position_size_btc_converts_usd_notional():
    # |size| large vs spot → treat as USD
    assert abs(position_size_btc({"size": 50_000}, spot=50_000) - 1.0) < 1e-9


def test_position_size_btc_passthrough_small():
    assert position_size_btc({"size": 0.02}, spot=50_000) == 0.02


def test_shm_md_cache_freshness():
    cache = ShmMdCache(MdFreshnessConfig(stale_ms=50.0))
    cache._by_inst["X"] = MdQuote(
        instrument="X",
        bid=1.0,
        ask=1.1,
        mid=1.05,
        ts_ns=1,
        mono_recv=time.monotonic(),
    )
    assert cache.is_fresh("X")
    time.sleep(0.06)
    assert not cache.is_fresh("X")


def test_event_loop_shm_defaults():
    cfg = MmEventLoopConfig()
    assert cfg.requote_min_ms == 400.0
    assert cfg.mid_drift_bps == 1.5


def test_engine_tuned_defaults():
    cfg = EngineConfig()
    assert cfg.mkt_impact == 1.0e-4
    assert abs(cfg.vol_prior - 0.40) < 1e-12
    assert abs(cfg.pct_lim_long - 0.50) < 1e-12
    assert cfg.inventory_skew_bps == 5.0
    assert cfg.portfolio_skew_bps == 8.0
    assert cfg.max_position_btc == 0.0008
    assert cfg.max_net_delta_btc == 0.00035
    assert cfg.max_layers == 1


def test_auto_flatten_default_on(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_AUTO_FLATTEN", raising=False)
    assert FlattenConfig.from_env().enabled is True
    monkeypatch.setenv("DERIBIT_MM_AUTO_FLATTEN", "0")
    assert FlattenConfig.from_env().enabled is False


def test_max_loss_default_off(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_MAX_LOSS_USD", raising=False)
    monkeypatch.delenv("DERIBIT_MM_MAX_LOSS_FLATTEN", raising=False)
    cfg = MaxLossConfig.from_env()
    assert cfg.max_loss_usd == 0.0
    assert cfg.flatten is True
    monkeypatch.setenv("DERIBIT_MM_MAX_LOSS_USD", "5")
    monkeypatch.setenv("DERIBIT_MM_MAX_LOSS_FLATTEN", "0")
    cfg = MaxLossConfig.from_env()
    assert cfg.max_loss_usd == 5.0
    assert cfg.flatten is False


def test_max_loss_breach_session_and_daily():
    # session −6 USD at spot 100k → trip vs $5
    tripped, pnl, src = max_loss_breach(
        session_pnl_btc=-6e-5,
        daily_pnl_btc=-1e-5,
        spot_usd=100_000.0,
        max_loss_usd=5.0,
    )
    assert tripped is True
    assert pnl is not None and pnl <= -5.0
    assert "session" in src

    # both flat → no trip
    tripped, pnl, src = max_loss_breach(
        session_pnl_btc=0.0,
        daily_pnl_btc=0.0,
        spot_usd=100_000.0,
        max_loss_usd=5.0,
    )
    assert tripped is False
    assert pnl == 0.0

    # off when limit ≤ 0
    tripped, _, src = max_loss_breach(
        session_pnl_btc=-1.0,
        daily_pnl_btc=-1.0,
        spot_usd=100_000.0,
        max_loss_usd=0.0,
    )
    assert tripped is False
    assert src == "off"


def test_reserve_hedge_side_clips_long_prefers_asks():
    bid, ask = reserve_hedge_side_clips(0, 0, 0.0002)
    assert ask >= 1
    assert bid == 0


def test_reserve_hedge_side_clips_short_prefers_bids():
    bid, ask = reserve_hedge_side_clips(0, 0, -0.0002)
    assert bid >= 1
    assert ask == 0


def test_reserve_hedge_side_clips_flat_unchanged():
    assert reserve_hedge_side_clips(2, 3, 0.0) == (2, 3)
