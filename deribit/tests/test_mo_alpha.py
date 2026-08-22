"""Unit tests for Cartea–Wang MO alpha (synthetic aggressor counts)."""

from __future__ import annotations

import math

import pytest

from deribit_mm.strategy.mo_alpha import (
    BP,
    MoAlphaConfig,
    MoAlphaTracker,
    alpha_path,
    alpha_step,
    apply_mo_alpha_reservation,
    decay_factor,
    evaluate_mo_alpha,
    mo_alpha_enabled,
    skew_bps_from_alpha,
)


def _cfg(**kwargs) -> MoAlphaConfig:
    base = dict(
        enabled=True,
        kappa=1.0,
        eta_pos=1.0,
        eta_neg=1.0,
        skew_scale=0.5,
        max_skew_bps=8.0,
        no_trade_abs=3.0,
        min_events=1,
    )
    base.update(kwargs)
    return MoAlphaConfig(**base)


def test_mo_alpha_default_off(monkeypatch) -> None:
    monkeypatch.delenv("DERIBIT_MM_MO_ALPHA", raising=False)
    assert mo_alpha_enabled() is False
    cfg = MoAlphaConfig.from_env()
    assert cfg.enabled is False
    d = evaluate_mo_alpha(5.0, n_buy=5.0, config=cfg)
    assert d.skew_bps == 0.0
    assert not d.no_trade_bid and not d.no_trade_ask
    assert d.reason == "disabled"


def test_alpha_step_decay_and_shock() -> None:
    # No time → pure shock
    assert alpha_step(0.0, n_buy=2.0, n_sell=0.0, dt_s=0.0, kappa=1.0, eta_pos=1.0, eta_neg=1.0) == 2.0
    # One half-life of pure decay (κ=ln2 → hl=1s)
    kappa = math.log(2.0)
    a = alpha_step(4.0, n_buy=0.0, n_sell=0.0, dt_s=1.0, kappa=kappa, eta_pos=1.0, eta_neg=1.0)
    assert abs(a - 2.0) < 1e-9
    assert abs(decay_factor(kappa, 1.0) - 0.5) < 1e-12


def test_alpha_path_matches_iterative() -> None:
    nb = [1.0, 0.0, 2.0]
    ns = [0.0, 1.0, 0.0]
    path = alpha_path(nb, ns, kappa=0.5, eta_pos=1.0, eta_neg=1.0, dt_s=0.1)
    a = 0.0
    for i, (b, s) in enumerate(zip(nb, ns)):
        a = alpha_step(a, n_buy=b, n_sell=s, dt_s=0.1, kappa=0.5, eta_pos=1.0, eta_neg=1.0)
        assert abs(path[i] - a) < 1e-12


def test_buy_burst_raises_reservation_and_suppresses_ask() -> None:
    cfg = _cfg(no_trade_abs=2.0, skew_scale=1.0, max_skew_bps=10.0)
    tr = MoAlphaTracker(cfg)
    ts = 1.0
    for i in range(4):
        tr.push_aggressor(ts + 0.01 * i, "buy")
    d = tr.evaluate()
    assert d.alpha > 0.0
    assert d.skew_bps > 0.0
    assert d.no_trade_ask is True
    assert d.no_trade_bid is False
    r0 = 50_000.0
    r1 = apply_mo_alpha_reservation(r0, 50_000.0, d)
    assert r1 > r0
    assert abs(r1 - (r0 + 50_000.0 * d.skew_bps * BP)) < 1e-9


def test_sell_burst_lowers_reservation_and_suppresses_bid() -> None:
    cfg = _cfg(no_trade_abs=2.0, skew_scale=1.0)
    tr = MoAlphaTracker(cfg)
    for i in range(4):
        tr.push_aggressor(1.0 + 0.01 * i, "sell")
    d = tr.evaluate()
    assert d.alpha < 0.0
    assert d.skew_bps < 0.0
    assert d.no_trade_bid is True
    assert d.no_trade_ask is False
    r1 = apply_mo_alpha_reservation(50_000.0, 50_000.0, d)
    assert r1 < 50_000.0


def test_skew_clip() -> None:
    assert skew_bps_from_alpha(100.0, skew_scale=1.0, max_skew_bps=8.0) == 8.0
    assert skew_bps_from_alpha(-100.0, skew_scale=1.0, max_skew_bps=8.0) == -8.0


def test_disabled_tracker_still_tracks_shadow() -> None:
    cfg = _cfg(enabled=False)
    tr = MoAlphaTracker(cfg)
    tr.push_aggressor(1.0, "buy", weight=3.0)
    assert tr.alpha == pytest.approx(3.0)
    d = tr.evaluate()
    assert d.reason == "disabled"
    assert d.skew_bps == 0.0


def test_from_env_knobs(monkeypatch) -> None:
    monkeypatch.setenv("DERIBIT_MM_MO_ALPHA", "1")
    monkeypatch.setenv("DERIBIT_MM_MO_ALPHA_KAPPA", "2.0")
    monkeypatch.setenv("DERIBIT_MM_MO_ALPHA_SKEW_SCALE", "0.25")
    monkeypatch.setenv("DERIBIT_MM_MO_ALPHA_NO_TRADE_ABS", "5")
    cfg = MoAlphaConfig.from_env()
    assert cfg.enabled is True
    assert cfg.kappa == 2.0
    assert cfg.skew_scale == 0.25
    assert cfg.no_trade_abs == 5.0
    assert abs(cfg.half_life_s() - math.log(2.0) / 2.0) < 1e-12
