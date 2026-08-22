"""Unit tests for short-horizon RV / range → AS widen + size."""

from __future__ import annotations

import math

import pytest

from deribit_mm.strategy.inventory import (
    ReservationParams,
    bump_sigma_for_risk_z,
    optimal_half_spread,
    optimal_half_spread_widened,
)
from deribit_mm.strategy.vol_widen import (
    BP,
    MidSample,
    PrintSample,
    RvWidenConfig,
    RvWidenTracker,
    apply_rv_widen_half_spread,
    apply_rv_widen_sigma,
    apply_rv_widen_size,
    evaluate_rv_widen,
    mid_range_bps,
    mid_rv_bps,
    risk_z_from_proxy,
    rv_widen_enabled,
    size_mult_from_z,
)


def _cfg(**kwargs) -> RvWidenConfig:
    base = dict(
        enabled=True,
        window_s=15.0,
        baseline_s=300.0,
        widen_bps=2.0,
        risk_z_cap=4.0,
        min_mids=5,
        min_baseline=8,
        fallback_median_bps=2.0,
        fallback_iqr_bps=1.0,
        size_floor=0.25,
        size_z_scale=0.20,
        sigma_z_scale=0.10,
    )
    base.update(kwargs)
    return RvWidenConfig(**base)


def _calm_mids(now: float = 30.0, n: int = 10, px0: float = 50_000.0) -> list[MidSample]:
    """Near-flat mids over ~10s."""
    return [
        MidSample(ts=now - 10.0 + i, mid=px0 * (1.0 + 0.05 * BP * (i % 2)))
        for i in range(n)
    ]


def _spike_mids(now: float = 30.0, n: int = 10, px0: float = 50_000.0) -> list[MidSample]:
    """Large mid range / RV over the window (~20 bps peak-to-peak)."""
    out: list[MidSample] = []
    for i in range(n):
        # ramp then snap — ~20 bps high/low
        frac = i / max(1, n - 1)
        mid = px0 * (1.0 + 20.0 * BP * frac)
        out.append(MidSample(ts=now - 10.0 + i, mid=mid))
    return out


def test_rv_widen_default_off(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_RV_WIDEN", raising=False)
    assert rv_widen_enabled() is False
    cfg = RvWidenConfig.from_env()
    assert cfg.enabled is False
    d = evaluate_rv_widen(_spike_mids(), now=30.0, config=cfg)
    assert d.widen_half_spread_bps == 0.0
    assert d.size_mult == 1.0
    assert d.sigma_mult == 1.0
    assert d.reason == "disabled"


def test_rv_widen_env_on(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_RV_WIDEN", "1")
    monkeypatch.setenv("DERIBIT_MM_RV_WIDEN_BPS", "3.5")
    monkeypatch.setenv("DERIBIT_MM_RV_WIDEN_WINDOW_S", "12")
    assert rv_widen_enabled() is True
    cfg = RvWidenConfig.from_env()
    assert cfg.enabled is True
    assert abs(cfg.widen_bps - 3.5) < 1e-12
    assert abs(cfg.window_s - 12.0) < 1e-12


def test_window_clamped_5_to_30(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_RV_WIDEN", "1")
    monkeypatch.setenv("DERIBIT_MM_RV_WIDEN_WINDOW_S", "2")
    assert abs(RvWidenConfig.from_env().window_s - 5.0) < 1e-12
    monkeypatch.setenv("DERIBIT_MM_RV_WIDEN_WINDOW_S", "90")
    assert abs(RvWidenConfig.from_env().window_s - 30.0) < 1e-12


def test_mid_rv_and_range_positive_on_spike():
    mids = _spike_mids()
    rv = mid_rv_bps(mids, now=30.0, window_s=15.0)
    rng = mid_range_bps(mids, now=30.0, window_s=15.0)
    assert rv > 0.0
    assert rng > 10.0  # ~20 bps ramp


def test_risk_z_and_widen_on_spike_vs_fallback():
    cfg = _cfg(fallback_median_bps=2.0, fallback_iqr_bps=1.0, widen_bps=2.0)
    d = evaluate_rv_widen(_spike_mids(), now=30.0, config=cfg, baseline_history_bps=())
    assert d.risk_z > 0.0
    assert d.widen_half_spread_bps == pytest.approx(cfg.widen_bps * d.risk_z)
    assert d.size_mult < 1.0
    assert d.sigma_mult > 1.0
    assert d.reason == "rv_widen"


def test_calm_tape_low_or_zero_widen():
    cfg = _cfg(fallback_median_bps=5.0, fallback_iqr_bps=2.0, widen_bps=2.0)
    d = evaluate_rv_widen(_calm_mids(), now=30.0, config=cfg, baseline_history_bps=())
    # calm mid noise << fallback median → risk_z ~ 0
    assert d.risk_z == pytest.approx(0.0, abs=1e-9)
    assert d.widen_half_spread_bps == pytest.approx(0.0, abs=1e-9)
    assert d.size_mult == pytest.approx(1.0)
    assert d.sigma_mult == pytest.approx(1.0)


def test_print_range_enriches_proxy():
    cfg = _cfg(min_mids=3, fallback_median_bps=1.0, fallback_iqr_bps=0.5)
    now = 20.0
    px0 = 50_000.0
    mids = [MidSample(ts=now - i, mid=px0) for i in range(5, 0, -1)]
    mids.append(MidSample(ts=now, mid=px0))
    prints = [
        PrintSample(ts=now - 4.0, price=px0),
        PrintSample(ts=now - 2.0, price=px0 * (1.0 + 15.0 * BP)),
        PrintSample(ts=now, price=px0 * (1.0 + 15.0 * BP)),
    ]
    d = evaluate_rv_widen(mids, prints, now=now, config=cfg, baseline_history_bps=())
    assert d.range_bps >= 14.0
    assert d.risk_proxy_bps >= d.range_bps - 1e-9


def test_risk_z_cap():
    z = risk_z_from_proxy(100.0, median_bps=1.0, iqr_bps=1.0, z_cap=4.0)
    assert z == pytest.approx(4.0)


def test_size_mult_floor():
    m = size_mult_from_z(100.0, size_floor=0.25, size_z_scale=0.5)
    assert m == pytest.approx(0.25)


def test_apply_helpers():
    cfg = _cfg()
    d = evaluate_rv_widen(_spike_mids(), now=30.0, config=cfg)
    half = apply_rv_widen_half_spread(5.0, d)
    assert half == pytest.approx(5.0 + d.widen_half_spread_bps)
    qty = apply_rv_widen_size(0.001, d)
    assert qty == pytest.approx(0.001 * d.size_mult)
    sig = apply_rv_widen_sigma(0.4, d)
    assert sig == pytest.approx(0.4 * d.sigma_mult)


def test_inventory_widened_and_sigma_bump():
    params = ReservationParams(gamma=0.1, kappa=1.5)
    base = optimal_half_spread(0.4, 1e-4, fee_floor_bps=2.0, params=params)
    wide = optimal_half_spread_widened(
        0.4, 1e-4, fee_floor_bps=2.0, params=params, widen_bps=3.0
    )
    assert wide == pytest.approx(base + 3.0)
    assert bump_sigma_for_risk_z(0.4, 2.0, scale=0.1, z_cap=4.0) == pytest.approx(0.48)


def test_tracker_records_baseline_and_reacts():
    cfg = _cfg(min_baseline=3, fallback_median_bps=50.0, fallback_iqr_bps=1.0)
    tr = RvWidenTracker(cfg)
    # Seed calm baseline samples via evaluate cadence (flat mids → low proxy).
    for t in range(0, 60, 8):
        for i in range(6):
            tr.push_mid(float(t) + i * 0.2, 50_000.0)
        d = tr.evaluate(now=float(t) + 1.2)
        assert d.reason in ("calm", "rv_widen", "thin_mids")
    assert len(tr._baseline) >= 3
    # Spike vs calm baseline → positive risk_z
    now = 80.0
    for i in range(8):
        tr.push_mid(now - 8.0 + i, 50_000.0 * (1.0 + 25.0 * BP * i / 7.0))
    d = tr.evaluate(now=now)
    assert d.risk_median_bps < 10.0  # learned from calm, not fallback 50
    assert d.risk_z > 0.0
    assert d.widen_half_spread_bps > 0.0


def test_thin_mids_neutral():
    cfg = _cfg(min_mids=5)
    mids = [MidSample(ts=1.0, mid=50_000.0), MidSample(ts=2.0, mid=50_001.0)]
    d = evaluate_rv_widen(mids, now=2.0, config=cfg)
    assert d.reason == "thin_mids"
    assert d.widen_half_spread_bps == 0.0
    assert d.size_mult == 1.0
