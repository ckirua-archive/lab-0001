"""Unit tests for sim-only fair-mid blend / asof lookup."""

from __future__ import annotations

from deribit_mm.strategy.sim_fair_mid import asof_mid, blend_fair_mid


def test_blend_alpha_extremes() -> None:
    assert blend_fair_mid(100.0, 110.0, alpha=0.0) == 100.0
    assert blend_fair_mid(100.0, 110.0, alpha=1.0) == 110.0
    assert abs(blend_fair_mid(100.0, 110.0, alpha=0.5) - 105.0) < 1e-12


def test_blend_falls_back_without_binance() -> None:
    assert blend_fair_mid(100.0, None, alpha=1.0) == 100.0
    assert blend_fair_mid(100.0, 0.0, alpha=1.0) == 100.0


def test_asof_mid_last_at_or_before() -> None:
    ts = [1000, 2000, 3000]
    mids = [10.0, 20.0, 30.0]
    assert asof_mid(2500, ts, mids) == 20.0
    assert asof_mid(3000, ts, mids) == 30.0
    assert asof_mid(999, ts, mids) is None
    assert asof_mid(5000, ts, mids) == 30.0
