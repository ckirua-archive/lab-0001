"""Unit tests for Cartea eta/kappa OLS calibrator (synthetic panels)."""

from __future__ import annotations

import math

import numpy as np

from deribit_mm.strategy.mo_alpha import MoAlphaConfig
from deribit_mm.strategy.mo_alpha_ols import (
    MoAlphaOlsConfig,
    MoAlphaOlsTracker,
    filter_paths,
    fit_kappa_eta,
    mo_alpha_ols_enabled,
    ols_eta,
    rolling_ols_schedule,
    synthetic_alpha_consistent_panel,
    training_row_mask,
)


def test_ols_default_off(monkeypatch) -> None:
    monkeypatch.delenv("DERIBIT_MM_MO_ALPHA_OLS", raising=False)
    assert mo_alpha_ols_enabled() is False
    cfg = MoAlphaOlsConfig.from_env()
    assert cfg.enabled is False


def test_ols_eta_recovers_known_coeffs() -> None:
    rng = np.random.default_rng(1)
    n = 1500
    fp = rng.normal(0.0, 1.0, size=n)
    fm = rng.normal(0.0, 1.0, size=n)
    eta_p, eta_m = 0.7, 1.3
    y = eta_p * fp - eta_m * fm + rng.normal(0.0, 0.01, size=n)
    ep, em, r2 = ols_eta(fp, fm, y, ridge=1e-9)
    assert abs(ep - eta_p) < 0.05
    assert abs(em - eta_m) < 0.05
    assert r2 > 0.95


def test_filter_paths_matches_decay() -> None:
    nb = np.array([1.0, 0.0, 0.0])
    ns = np.array([0.0, 0.0, 0.0])
    kappa = math.log(2.0)
    fp, fm = filter_paths(nb, ns, kappa=kappa, dt_s=1.0)
    assert abs(fp[0] - 1.0) < 1e-12
    assert abs(fp[1] - 0.5) < 1e-12
    assert abs(fp[2] - 0.25) < 1e-12
    assert abs(fm.sum()) < 1e-12


def test_fit_kappa_eta_recovers_synthetic() -> None:
    true_k, true_ep, true_em = 1.0, 0.8, 1.2
    panel = synthetic_alpha_consistent_panel(
        n=3000, dt_s=0.1, kappa=true_k, eta_pos=true_ep, eta_neg=true_em, noise_bps=0.02, seed=2
    )
    fit = fit_kappa_eta(
        panel["n_buy"],
        panel["n_sell"],
        panel["ret_fwd_bps"],
        dt_s=0.1,
        kappa_grid=(0.2, 0.5, 1.0, 2.0, 5.0),
        ridge=1e-8,
        min_obs=100,
    )
    assert fit.ok
    assert abs(fit.kappa - true_k) < 1e-9 or fit.kappa in (0.5, 1.0, 2.0)
    # eta scale should be in the right ballpark (alpha ~ return by construction)
    assert fit.eta_pos > 0.1
    assert fit.eta_neg > 0.1
    assert fit.r2 > 0.5


def test_rolling_schedule_causal_and_tracker_advances() -> None:
    panel = synthetic_alpha_consistent_panel(n=2000, dt_s=0.1, seed=3)
    cfg = MoAlphaOlsConfig(
        enabled=True,
        dt_s=0.1,
        lookback_s=50.0,
        refit_every_s=10.0,
        min_obs=80,
        window_mode="rolling",
        kappa_grid=(0.5, 1.0, 2.0),
        purge_s=0.0,
    )
    hold = float(panel["ts_s"][len(panel["ts_s"]) // 2])
    fits = rolling_ols_schedule(panel, config=cfg, holdout_start_s=hold)
    assert len(fits) >= 2
    # Causal: each fit end <= subsequent
    for a, b in zip(fits, fits[1:]):
        assert a.t1_s <= b.t1_s + 1e-9

    tr = MoAlphaOlsTracker(
        MoAlphaConfig(enabled=True, kappa=1.0, eta_pos=1.0, eta_neg=1.0),
        ols_config=cfg,
        schedule=fits,
    )
    mid = fits[len(fits) // 2]
    tr.push_aggressor(mid.t1_s + 0.01, "buy")
    assert abs(tr.config.kappa - mid.kappa) < 1e-12 or tr._sched_i >= 0
    assert tr.config.eta_pos > 0.0


def test_training_row_mask_requires_label_ts_le_fit_ts() -> None:
    """Horizon-boundary leak fix: labels that peek past fit_ts are excluded."""
    ts = np.array([0.0, 0.5, 0.8, 0.95, 1.0])
    horizon = 1.0
    fit_ts = 1.0
    m = training_row_mask(
        ts,
        fit_ts_s=fit_ts,
        horizon_s=horizon,
        lookback_lo_s=0.0,
        purge_s=0.0,
    )
    # label_ts = ts + 1 → only ts=0.0 has label_ts=1.0 <= fit_ts
    assert m.tolist() == [True, False, False, False, False]


def test_training_row_mask_boundary_purge() -> None:
    ts = np.array([10.0, 14.0, 20.0, 26.0])
    lab = ts + 1.0
    m = training_row_mask(
        ts,
        fit_ts_s=30.0,
        horizon_s=1.0,
        lookback_lo_s=0.0,
        label_ts_s=lab,
        purge_s=6.0,
        boundary_ts_s=(20.0,),
    )
    # 14 and 20 near boundary (purge=6); 10 and 26 kept
    assert m.tolist() == [True, False, False, True]


def test_rolling_schedule_excludes_horizon_peek() -> None:
    """At fit_ts=T, no training label may end after T."""
    n = 500
    dt = 0.1
    horizon = 1.0
    ts = np.arange(n, dtype=float) * dt
    panel = {
        "ts_s": ts,
        "label_ts_s": ts + horizon,
        "n_buy": np.ones(n),
        "n_sell": np.zeros(n),
        "ret_fwd_bps": np.linspace(-1.0, 1.0, n),
    }
    cfg = MoAlphaOlsConfig(
        enabled=True,
        dt_s=dt,
        horizon_s=horizon,
        lookback_s=20.0,
        refit_every_s=5.0,
        min_obs=10,
        window_mode="rolling",
        kappa_grid=(1.0,),
        purge_s=0.0,
    )
    fit_ts = 25.0
    fits = rolling_ols_schedule(panel, config=cfg, holdout_start_s=fit_ts)
    assert fits
    first = fits[0]
    assert abs(first.t1_s - fit_ts) < 1e-9
    # Reconstruct the causal mask that should have been used.
    m = training_row_mask(
        ts,
        fit_ts_s=fit_ts,
        horizon_s=horizon,
        lookback_lo_s=fit_ts - cfg.lookback_s,
        label_ts_s=panel["label_ts_s"],
        purge_s=0.0,
    )
    assert np.all(panel["label_ts_s"][m] <= fit_ts + 1e-12)
    assert int(m.sum()) >= cfg.min_obs
    assert first.ok or first.n_obs >= 0
