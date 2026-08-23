"""Unit tests for Sepp discrete hedge bands + Carr soft-PT / hard fuse."""

from __future__ import annotations

import math

import pytest

from deribit_mm.strategy.discrete_hedge import (
    DiscreteHedgeConfig,
    alpha_s,
    band_zone,
    discrete_hedge_enabled,
    evaluate_discrete_hedge,
    futures_sharpe_proxy_coeffs,
    hedge_urgency,
    optimal_n_star,
    recommend_bands,
    sharpe_ratio,
    should_flatten,
    soft_pt_intensity,
)


def _cfg(**kwargs) -> DiscreteHedgeConfig:
    base = dict(
        enabled=True,
        horizon_s=3600.0,
        rv=0.40,
        maker_fee_bps=1.5,
        taker_fee_bps=3.5,
        cost_bps=3.5,
        edge_frac_of_k=0.5,
        irreducible_frac=0.05,
        soft_pt_sigma=1.5,
        hard_sl_sigma=2.5,
        tolerate_frac=0.5,
        band_scale=1.0,
        min_band_btc=0.0,
        max_hard_btc=0.0,
        n_star_floor=2.0,
        n_star_cap=5000.0,
    )
    base.update(kwargs)
    return DiscreteHedgeConfig(**base)


def test_discrete_hedge_default_off(monkeypatch) -> None:
    monkeypatch.delenv("DERIBIT_MM_DISCRETE_HEDGE", raising=False)
    assert discrete_hedge_enabled() is False
    cfg = DiscreteHedgeConfig.from_env()
    assert cfg.enabled is False
    d = evaluate_discrete_hedge(0.0002, 0.001, rv=0.4, config=cfg)
    assert d.reason == "disabled"
    assert d.should_flatten is False
    assert d.hedge_urgency == 0.0
    assert d.soft_pt_intensity == 0.0


def test_from_env_knobs(monkeypatch) -> None:
    monkeypatch.setenv("DERIBIT_MM_DISCRETE_HEDGE", "1")
    monkeypatch.setenv("DERIBIT_MM_DISCRETE_HEDGE_HORIZON_S", "7200")
    monkeypatch.setenv("DERIBIT_MM_DISCRETE_HEDGE_RV", "0.55")
    monkeypatch.setenv("DERIBIT_MM_DISCRETE_HEDGE_COST_BPS", "4.0")
    monkeypatch.setenv("DERIBIT_MM_DISCRETE_HEDGE_SOFT_PT_SIGMA", "1.2")
    monkeypatch.setenv("DERIBIT_MM_DISCRETE_HEDGE_HARD_SL_SIGMA", "3.0")
    monkeypatch.setenv("DERIBIT_MM_DISCRETE_HEDGE_TOLERATE_FRAC", "0.4")
    cfg = DiscreteHedgeConfig.from_env()
    assert cfg.enabled is True
    assert cfg.horizon_s == 7200.0
    assert cfg.rv == 0.55
    assert cfg.cost_bps == 4.0
    assert cfg.soft_pt_sigma == 1.2
    assert cfg.hard_sl_sigma == 3.0
    assert cfg.tolerate_frac == 0.4
    assert abs(cfg.soft_frac_of_hard - 1.2 / 3.0) < 1e-12


def test_sepp_table2_n_star_reproduces_paper() -> None:
    # Published Case I / II DF coeffs (unit notional). Case II N* rounds to 129;
    # Case I analytic peak is ~245 vs paper 239 (Sharpe identical to ~1e-4).
    n1 = optimal_n_star(0.5692e-2, 0.0151e-2, 0.2461e-2, 0.0004e-2)
    n2 = optimal_n_star(1.8558e-2, 0.0571e-2, 0.5998e-2, 0.0040e-2)
    assert abs(round(n2) - 129) <= 1
    assert 220 <= n1 <= 260
    s_paper = sharpe_ratio(239, 0.5692e-2, 0.0151e-2, 0.2461e-2, 0.0004e-2)
    s_star = sharpe_ratio(n1, 0.5692e-2, 0.0151e-2, 0.2461e-2, 0.0004e-2)
    assert abs(s_star - s_paper) < 5e-4
    s2 = sharpe_ratio(129, 1.8558e-2, 0.0571e-2, 0.5998e-2, 0.0040e-2)
    assert s2 > 1.0


def test_alpha_s_scales_with_n() -> None:
    a1 = alpha_s(0.25, 1.0, 100.0)
    a4 = alpha_s(0.25, 1.0, 400.0)
    assert abs(a1 - 0.25 * math.sqrt(0.01)) < 1e-12
    assert abs(a4 - a1 * 0.5) < 1e-12


def test_proxy_coeffs_positive_and_n_star_finite() -> None:
    cf = futures_sharpe_proxy_coeffs(0.001, 0.40, 3.5e-4, 3600.0 / (365 * 24 * 3600))
    assert cf.u > 0.0 and cf.c > 0.0 and cf.p > 0.0
    n = optimal_n_star(cf.u, cf.c, cf.p, cf.f)
    assert math.isfinite(n) and n > 0.0


def test_recommend_bands_carr_asymmetry() -> None:
    cfg = _cfg(soft_pt_sigma=1.5, hard_sl_sigma=2.5, tolerate_frac=0.5)
    rec = recommend_bands(0.001, sigma_r=0.40, k=3.5e-4, config=cfg)
    assert rec.hard_band_btc > rec.soft_band_btc > 0.0
    assert abs(rec.soft_band_btc / rec.hard_band_btc - 1.5 / 2.5) < 1e-9
    assert abs(rec.tolerate_band_btc - 0.5 * rec.soft_band_btc) < 1e-12
    assert rec.n_star >= cfg.n_star_floor
    assert rec.alpha_s > 0.0


def test_higher_cost_or_rv_moves_bands() -> None:
    cfg = _cfg()
    cheap = recommend_bands(0.001, sigma_r=0.30, k=1.5e-4, config=cfg)
    dear = recommend_bands(0.001, sigma_r=0.30, k=8.0e-4, config=cfg)
    # Higher k -> lower N* (less often) -> wider alpha_S -> wider soft band.
    assert dear.n_star <= cheap.n_star + 1e-9
    assert dear.soft_band_btc >= cheap.soft_band_btc - 1e-18
    calm = recommend_bands(0.001, sigma_r=0.20, k=3.5e-4, config=cfg)
    wild = recommend_bands(0.001, sigma_r=0.80, k=3.5e-4, config=cfg)
    assert wild.soft_band_btc > calm.soft_band_btc


def test_max_hard_cap() -> None:
    cfg = _cfg(max_hard_btc=1e-4)
    rec = recommend_bands(0.01, sigma_r=0.50, k=3.5e-4, config=cfg)
    assert rec.hard_band_btc <= 1e-4 + 1e-18
    assert rec.soft_band_btc <= rec.hard_band_btc + 1e-18


def test_zone_and_urgency_geometry() -> None:
    tol, soft, hard = 0.0001, 0.0002, 0.0004
    assert band_zone(0.0, tol, soft, hard) == "ok"
    assert band_zone(0.00015, tol, soft, hard) == "tolerate"
    assert band_zone(0.00025, tol, soft, hard) == "soft"
    assert band_zone(0.0005, tol, soft, hard) == "hard"
    assert hedge_urgency(0.0, tol, soft, hard) == 0.0
    assert hedge_urgency(hard, tol, soft, hard) == 1.0
    mid_soft = soft_pt_intensity(0.5 * (tol + soft), tol, soft, hard)
    assert 0.0 < mid_soft < 0.5
    mid_hard = soft_pt_intensity(0.5 * (soft + hard), tol, soft, hard)
    assert 0.5 < mid_hard < 1.0
    assert hedge_urgency(0.00025, tol, soft, hard) == soft_pt_intensity(
        0.00025, tol, soft, hard
    )


def test_should_flatten() -> None:
    assert should_flatten(0.0005, 0.0004, enabled=True) is True
    assert should_flatten(0.0003, 0.0004, enabled=True) is False
    assert should_flatten(0.001, 0.0004, enabled=False) is False
    assert should_flatten(0.001, 0.0, enabled=True) is False


def test_evaluate_enabled_hard_fuse() -> None:
    cfg = _cfg(enabled=True, soft_pt_sigma=1.0, hard_sl_sigma=2.0, band_scale=1.0)
    rec = recommend_bands(0.001, sigma_r=0.40, k=3.5e-4, config=cfg)
    d = evaluate_discrete_hedge(
        rec.hard_band_btc * 1.01,
        0.001,
        rv=0.40,
        fee_bps=3.5,
        config=cfg,
    )
    assert d.enabled is True
    assert d.should_flatten is True
    assert d.zone == "hard"
    assert d.hedge_urgency == 1.0
    assert d.reason == "hard_fuse"


def test_evaluate_tolerate_not_flatten() -> None:
    cfg = _cfg(enabled=True)
    rec = recommend_bands(0.001, sigma_r=0.40, k=3.5e-4, config=cfg)
    mid = 0.5 * (rec.tolerate_band_btc + rec.soft_band_btc)
    d = evaluate_discrete_hedge(mid, 0.001, rv=0.40, fee_bps=3.5, config=cfg)
    assert d.should_flatten is False
    assert d.zone == "tolerate"
    assert d.reason == "tolerate_residual"
    assert 0.0 < d.hedge_urgency < 0.5


def test_degenerate_u_falls_back_to_floor() -> None:
    cfg = _cfg(enabled=True, edge_frac_of_k=0.0, n_star_floor=7.0)
    rec = recommend_bands(0.001, sigma_r=0.40, k=3.5e-4, config=cfg)
    assert rec.n_star == pytest.approx(7.0)
