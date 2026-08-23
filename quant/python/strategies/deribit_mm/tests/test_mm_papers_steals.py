"""Unit tests for MM Papers steal helpers (default OFF)."""

from __future__ import annotations

import math

import pytest

from deribit_mm.strategy.book_imbalance import (
    RhoFilterConfig,
    book_rho,
    evaluate_rho,
    rho_filter_enabled,
)
from deribit_mm.strategy.inventory_withdraw import (
    InventoryWithdrawConfig,
    evaluate_inventory_withdraw,
    inventory_withdraw_enabled,
)
from deribit_mm.strategy.ofi_features import (
    BboSample,
    OfiConfig,
    OfiTracker,
    cont_ofi_increment,
    ofi_contribution,
    ofi_enabled,
)
from deribit_mm.strategy.volume_clock import (
    VolumeClock,
    VolumeClockConfig,
    volume_clock_enabled,
)


def test_defaults_off(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_RHO_FILTER", raising=False)
    monkeypatch.delenv("DERIBIT_MM_VOLUME_CLOCK", raising=False)
    monkeypatch.delenv("DERIBIT_MM_INVENTORY_WITHDRAW", raising=False)
    monkeypatch.delenv("DERIBIT_MM_OFI", raising=False)
    assert rho_filter_enabled() is False
    assert volume_clock_enabled() is False
    assert inventory_withdraw_enabled() is False
    assert ofi_enabled() is False


def test_book_rho_buckets():
    assert abs(book_rho(100.0, 0.0) - 1.0) < 1e-9
    assert abs(book_rho(0.0, 100.0) + 1.0) < 1e-9
    assert abs(book_rho(50.0, 50.0)) < 1e-9
    cfg = RhoFilterConfig(enabled=True, bucket=1.0 / 3.0, widen_bps=2.0)
    buy = evaluate_rho(80.0, 20.0, config=cfg)
    assert buy.no_trade_ask and not buy.no_trade_bid
    sell = evaluate_rho(20.0, 80.0, config=cfg)
    assert sell.no_trade_bid and not sell.no_trade_ask
    off = evaluate_rho(80.0, 20.0, config=RhoFilterConfig(enabled=False))
    assert not off.no_trade_ask and off.reason == "disabled"


def test_volume_clock_window():
    cfg = VolumeClockConfig(enabled=True, window_vol=1.0, max_events=64)
    clock = VolumeClock(cfg)
    clock.push_trade(1.0, 0.4)
    clock.push_trade(2.0, 0.4)
    clock.push_trade(5.0, 0.4)
    assert clock.cum_vol == pytest.approx(1.2)
    span = clock.wall_window_s_proxy(5.0)
    assert span == pytest.approx(4.0)  # earliest in-window print at t=1
    assert clock.window_lo_cum() == pytest.approx(0.2)


def test_inventory_withdraw_sides():
    cfg = InventoryWithdrawConfig(enabled=True, soft_frac=0.55, hard_frac=0.90)
    soft = 0.01
    d = evaluate_inventory_withdraw(0.006, soft, config=cfg)
    assert d.no_trade_bid and not d.no_trade_ask
    assert d.size_mult < 1.0
    d2 = evaluate_inventory_withdraw(-0.006, soft, config=cfg)
    assert d2.no_trade_ask and not d2.no_trade_bid
    d3 = evaluate_inventory_withdraw(0.001, soft, config=cfg)
    assert not d3.no_trade_bid and not d3.no_trade_ask
    assert d3.size_mult == 1.0


def test_cont_ofi_and_tracker():
    prev = BboSample(ts=1.0, bid_px=100.0, bid_sz=10.0, ask_px=100.5, ask_sz=10.0)
    curr = BboSample(ts=2.0, bid_px=100.5, bid_sz=12.0, ask_px=100.5, ask_sz=10.0)
    assert cont_ofi_increment(prev, curr) == 12.0
    cfg = OfiConfig(enabled=True, window_s=3.0, weight=0.25)
    tr = OfiTracker(cfg)
    tr.push_bbo(1.0, 100.0, 10.0, 100.5, 10.0)
    tr.push_bbo(2.0, 100.5, 12.0, 100.5, 10.0)
    assert tr.ofi_window(now=2.0) == 12.0
    c = ofi_contribution(12.0, cfg)
    assert 0.0 < c < 0.25
