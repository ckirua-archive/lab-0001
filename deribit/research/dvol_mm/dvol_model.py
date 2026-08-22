"""Causal forecast models for DVOL.

A DVOL future settles to the DVOL index at expiry, so fair value is
E[DVOL_T | info_t], not spot DVOL. Everything here is fit walk-forward on an
expanding window: a forecast for time t only ever uses data strictly before t.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np


# --------------------------------------------------------------------------
# OU / mean reversion
# --------------------------------------------------------------------------
@dataclass
class OUFit:
    kappa: float          # mean-reversion speed per unit time
    theta: float          # long-run level
    sigma: float          # diffusion
    half_life: float      # in the same time units as dt
    rho: float            # AR(1) slope
    n: int
    r2: float


def fit_ou(x: np.ndarray, dt: float = 1.0) -> OUFit | None:
    """Discrete AR(1) MLE/OLS fit of dX = kappa (theta - X) dt + sigma dW."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 30:
        return None
    x0, x1 = x[:-1], x[1:]
    A = np.column_stack([np.ones_like(x0), x0])
    try:
        coef, *_ = np.linalg.lstsq(A, x1, rcond=None)
    except Exception:
        return None
    c, rho = float(coef[0]), float(coef[1])
    resid = x1 - (c + rho * x0)
    sse = float(resid @ resid)
    sst = float(((x1 - x1.mean()) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    # rho must be a genuine contraction for a finite mean-reversion speed
    if not (0.0 < rho < 1.0):
        return None
    kappa = -math.log(rho) / dt
    theta = c / (1.0 - rho)
    resid_sd = math.sqrt(sse / max(1, x1.size - 2))
    denom = 1.0 - rho * rho
    sigma = resid_sd * math.sqrt(2.0 * kappa / denom) if denom > 0 else float("nan")
    return OUFit(
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        half_life=math.log(2.0) / kappa,
        rho=rho,
        n=int(x.size),
        r2=r2,
    )


def ou_forecast(x_t: float, fit: OUFit, horizon: float) -> float:
    """E[X_{t+h}] under the fitted OU."""
    decay = math.exp(-fit.kappa * horizon)
    return fit.theta + (x_t - fit.theta) * decay


def ou_forecast_sd(fit: OUFit, horizon: float) -> float:
    """sd of X_{t+h} under the fitted OU (for quote-width sizing)."""
    if fit.kappa <= 0:
        return float("nan")
    var = (fit.sigma ** 2) / (2.0 * fit.kappa) * (1.0 - math.exp(-2.0 * fit.kappa * horizon))
    return math.sqrt(max(0.0, var))


# --------------------------------------------------------------------------
# HAR-RV
# --------------------------------------------------------------------------
@dataclass
class HARFit:
    const: float
    beta_d: float
    beta_w: float
    beta_m: float
    n: int
    r2: float


def realized_vol(closes: np.ndarray, bars_per_day: float, window_bars: int) -> np.ndarray:
    """Annualized rolling realized vol (%) from log returns, causal."""
    closes = np.asarray(closes, dtype=float)
    r = np.diff(np.log(closes), prepend=np.log(closes[0]))
    r[0] = 0.0
    out = np.full(closes.size, np.nan)
    ann = math.sqrt(bars_per_day * 365.0)
    for i in range(window_bars, closes.size):
        seg = r[i - window_bars + 1 : i + 1]
        out[i] = float(np.std(seg, ddof=1)) * ann * 100.0
    return out


def har_features(rv: np.ndarray, d: int, w: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Build causal HAR regressors (daily/weekly/monthly averages of past RV)."""
    n = rv.size
    X = np.full((n, 3), np.nan)
    for i in range(n):
        if i - d >= 0:
            X[i, 0] = np.nanmean(rv[max(0, i - d + 1) : i + 1])
        if i - w >= 0:
            X[i, 1] = np.nanmean(rv[max(0, i - w + 1) : i + 1])
        if i - m >= 0:
            X[i, 2] = np.nanmean(rv[max(0, i - m + 1) : i + 1])
    ok = np.isfinite(X).all(axis=1)
    return X, ok


def fit_har(X: np.ndarray, y: np.ndarray) -> HARFit | None:
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    if ok.sum() < 40:
        return None
    Xo, yo = X[ok], y[ok]
    A = np.column_stack([np.ones(Xo.shape[0]), Xo])
    try:
        coef, *_ = np.linalg.lstsq(A, yo, rcond=None)
    except Exception:
        return None
    pred = A @ coef
    sse = float(((yo - pred) ** 2).sum())
    sst = float(((yo - yo.mean()) ** 2).sum())
    return HARFit(
        const=float(coef[0]),
        beta_d=float(coef[1]),
        beta_w=float(coef[2]),
        beta_m=float(coef[3]),
        n=int(ok.sum()),
        r2=1.0 - sse / sst if sst > 0 else float("nan"),
    )


# --------------------------------------------------------------------------
# Walk-forward evaluation
# --------------------------------------------------------------------------
@dataclass
class WalkForwardResult:
    model: str
    horizon: int
    n: int
    rmse: float
    mae: float
    rmse_rw: float          # random-walk (last value) benchmark
    rmse_mean: float        # trailing-mean benchmark
    skill_vs_rw: float      # 1 - rmse/rmse_rw ; >0 beats random walk
    bias: float
    hit_rate_dir: float     # fraction of correct sign-of-change calls

    def to_dict(self) -> dict:
        return asdict(self)


def walk_forward_ou(
    series: np.ndarray,
    horizon: int,
    min_train: int = 120,
    dt: float = 1.0,
    refit_every: int = 1,
) -> tuple[WalkForwardResult | None, np.ndarray]:
    """Expanding-window OU forecast of series[t+horizon] using data <= t only."""
    s = np.asarray(series, dtype=float)
    n = s.size
    preds = np.full(n, np.nan)
    fit: OUFit | None = None
    for t in range(min_train, n - horizon):
        if fit is None or (t - min_train) % refit_every == 0:
            fit = fit_ou(s[: t + 1], dt=dt)
        if fit is None:
            continue
        preds[t] = ou_forecast(s[t], fit, horizon * dt)

    idx = np.arange(n - horizon)
    valid = np.isfinite(preds[: n - horizon])
    if valid.sum() < 20:
        return None, preds
    actual = s[idx[valid] + horizon]
    pred = preds[: n - horizon][valid]
    last = s[idx[valid]]
    trailing_mean = np.array([np.mean(s[max(0, i - min_train) : i + 1]) for i in idx[valid]])

    err = pred - actual
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rmse_rw = float(np.sqrt(np.mean((last - actual) ** 2)))
    rmse_mean = float(np.sqrt(np.mean((trailing_mean - actual) ** 2)))
    dir_pred = np.sign(pred - last)
    dir_act = np.sign(actual - last)
    both = (dir_pred != 0) & (dir_act != 0)
    hit = float(np.mean(dir_pred[both] == dir_act[both])) if both.sum() else float("nan")
    return (
        WalkForwardResult(
            model="ou",
            horizon=horizon,
            n=int(valid.sum()),
            rmse=rmse,
            mae=float(np.mean(np.abs(err))),
            rmse_rw=rmse_rw,
            rmse_mean=rmse_mean,
            skill_vs_rw=1.0 - rmse / rmse_rw if rmse_rw > 0 else float("nan"),
            bias=float(np.mean(err)),
            hit_rate_dir=hit,
        ),
        preds,
    )


def walk_forward_har(
    rv: np.ndarray,
    horizon: int,
    d: int = 1,
    w: int = 5,
    m: int = 22,
    min_train: int = 120,
) -> tuple[WalkForwardResult | None, np.ndarray]:
    """Expanding-window HAR-RV forecast of rv[t+horizon]."""
    rv = np.asarray(rv, dtype=float)
    n = rv.size
    X, _ = har_features(rv, d, w, m)
    preds = np.full(n, np.nan)
    for t in range(min_train, n - horizon):
        ytr = np.full(t + 1, np.nan)
        ytr[: t + 1 - horizon] = rv[horizon : t + 1]
        fit = fit_har(X[: t + 1], ytr)
        if fit is None or not np.isfinite(X[t]).all():
            continue
        preds[t] = (
            fit.const + fit.beta_d * X[t, 0] + fit.beta_w * X[t, 1] + fit.beta_m * X[t, 2]
        )

    idx = np.arange(n - horizon)
    valid = np.isfinite(preds[: n - horizon]) & np.isfinite(rv[idx + horizon])
    if valid.sum() < 20:
        return None, preds
    actual = rv[idx[valid] + horizon]
    pred = preds[: n - horizon][valid]
    last = rv[idx[valid]]
    trailing_mean = np.array([np.nanmean(rv[max(0, i - min_train) : i + 1]) for i in idx[valid]])
    err = pred - actual
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rmse_rw = float(np.sqrt(np.mean((last - actual) ** 2)))
    dir_pred = np.sign(pred - last)
    dir_act = np.sign(actual - last)
    both = (dir_pred != 0) & (dir_act != 0)
    hit = float(np.mean(dir_pred[both] == dir_act[both])) if both.sum() else float("nan")
    return (
        WalkForwardResult(
            model="har_rv",
            horizon=horizon,
            n=int(valid.sum()),
            rmse=rmse,
            mae=float(np.mean(np.abs(err))),
            rmse_rw=rmse_rw,
            rmse_mean=float(np.sqrt(np.mean((trailing_mean - actual) ** 2))),
            skill_vs_rw=1.0 - rmse / rmse_rw if rmse_rw > 0 else float("nan"),
            bias=float(np.mean(err)),
            hit_rate_dir=hit,
        ),
        preds,
    )
