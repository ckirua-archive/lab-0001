"""Empirical fill intensity vs distance-from-touch, and the Avellaneda-Stoikov kappa.

Turns `quote_snapshots` into per-side exposure intervals ("we were resting at depth d
for dt seconds"), attributes `fills` to the interval containing them, and fits

    lambda(d) = A * exp(-kappa * d)          d in bps from touch, lambda in fills/second

by exact Poisson maximum likelihood on the intervals (not on binned means, which
throws away exposure weighting and biases kappa when the bins are unevenly filled).

Shared by `kraken_mm/notebooks/fill_rate_vs_depth_kappa.ipynb`; kept importable so the
fit can be re-run headless.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

BP = 1e-4
# A gap longer than this means the runner was down or not quoting, not that a quote
# rested that long; counting it as exposure would silently deflate the intensity.
DEFAULT_MAX_INTERVAL_S = 30.0


@dataclass
class IntensityFit:
    instrument: str
    side: str
    n_fills: int
    exposure_s: float
    A: float          # fills/second at the touch (d = 0)
    kappa: float      # per bp
    A_se: float
    kappa_se: float
    converged: bool
    n_intervals: int
    depth_p50: float
    depth_p90: float
    note: str = ""

    @property
    def half_life_bps(self) -> float:
        """Depth at which intensity halves."""
        return math.log(2.0) / self.kappa if self.kappa > 0 else float("inf")

    def rate_per_hour(self, depth_bps: float) -> float:
        return 3600.0 * self.A * math.exp(-self.kappa * float(depth_bps))

    def max_useful_depth_bps(self, min_fills_per_hour: float = 0.5) -> float:
        """Depth beyond which expected fills/hour drops under the threshold."""
        if self.A <= 0 or self.kappa <= 0:
            return float("nan")
        lam_h = 3600.0 * self.A
        if lam_h <= min_fills_per_hour:
            return 0.0
        return math.log(lam_h / min_fills_per_hour) / self.kappa


def build_intervals(
    quotes: pd.DataFrame,
    *,
    side: str,
    max_interval_s: float = DEFAULT_MAX_INTERVAL_S,
) -> pd.DataFrame:
    """One row per (instrument, snapshot) with the depth held and for how long.

    A snapshot states where our quote sat at that instant; we treat it as holding
    until the next snapshot for the same instrument.
    """
    dist_col = "bid_dist_bps" if side == "bid" else "ask_dist_bps"
    cols = ["ts", "instrument", dist_col, "book_spread_bps", "mid"]
    df = quotes[cols].copy()
    df = df.rename(columns={dist_col: "depth_bps"})
    df = df.dropna(subset=["depth_bps"])
    df = df.sort_values(["instrument", "ts"])
    df["ts_next"] = df.groupby("instrument")["ts"].shift(-1)
    df["dt_s"] = (df["ts_next"] - df["ts"]).dt.total_seconds()
    df = df.dropna(subset=["dt_s"])
    df["exposure_s"] = df["dt_s"].clip(upper=max_interval_s)
    df = df[df["exposure_s"] > 0]
    df["side"] = side
    df["hour"] = df["ts"].dt.hour
    return df.reset_index(drop=True)


def attribute_fills(
    intervals: pd.DataFrame,
    fills: pd.DataFrame,
    *,
    side: str,
) -> pd.DataFrame:
    """Count fills falling inside each interval (bid side <- buys, ask side <- sells).

    A fill is attributed to the most recent snapshot at or before it, and only if it
    landed within that snapshot's clipped exposure window — a fill arriving during a
    gap we clipped away tells us nothing about the depth we were quoting.
    """
    want = "buy" if side == "bid" else "sell"
    out = intervals.copy().reset_index(drop=True)
    out["n_fills"] = 0
    f = fills[fills["side"].str.lower() == want]
    if f.empty:
        return out

    out["_row"] = out.index
    left = f[["ts", "instrument"]].sort_values("ts")
    right = out[["ts", "instrument", "exposure_s", "_row"]].sort_values("ts")
    matched = pd.merge_asof(
        left,
        right,
        on="ts",
        by="instrument",
        direction="backward",
        suffixes=("", "_q"),
    ).dropna(subset=["_row"])
    if matched.empty:
        return out.drop(columns=["_row"])

    q_ts = out.loc[matched["_row"].astype(int), "ts"].values
    age_s = (matched["ts"].values - q_ts) / np.timedelta64(1, "s")
    matched = matched[age_s <= matched["exposure_s"].values]
    if matched.empty:
        return out.drop(columns=["_row"])

    counts = matched["_row"].astype(int).value_counts()
    out.loc[counts.index, "n_fills"] = counts.values
    return out.drop(columns=["_row"])


def poisson_fit(
    depth_bps: Sequence[float],
    exposure_s: Sequence[float],
    n_fills: Sequence[float],
) -> tuple[float, float, float, float, bool]:
    """Exact Poisson MLE for lambda(d) = A exp(-kappa d).

    Returns (A, kappa, A_se, kappa_se, converged). Parameterised as
    log A = b0, kappa = -b1 so the model is a Poisson GLM with log link, log
    exposure offset, and depth as the single covariate — Newton-Raphson on two
    parameters, no dependency on statsmodels.
    """
    d = np.asarray(depth_bps, dtype=float)
    E = np.asarray(exposure_s, dtype=float)
    y = np.asarray(n_fills, dtype=float)
    ok = np.isfinite(d) & np.isfinite(E) & (E > 0)
    d, E, y = d[ok], E[ok], y[ok]
    if len(d) == 0 or y.sum() <= 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), False

    X = np.column_stack([np.ones_like(d), d])
    beta = np.array([math.log(max(y.sum() / E.sum(), 1e-12)), 0.0])
    converged = False
    for _ in range(100):
        eta = X @ beta + np.log(E)
        eta = np.clip(eta, -50, 50)
        mu = np.exp(eta)
        grad = X.T @ (y - mu)
        W = np.diag(mu)
        H = X.T @ W @ X
        try:
            step = np.linalg.solve(H + 1e-10 * np.eye(2), grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            converged = True
            break
    eta = np.clip(X @ beta + np.log(E), -50, 50)
    mu = np.exp(eta)
    try:
        cov = np.linalg.inv(X.T @ np.diag(mu) @ X + 1e-10 * np.eye(2))
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.array([float("nan"), float("nan")])
    A = float(np.exp(beta[0]))
    kappa = float(-beta[1])
    return A, kappa, float(A * se[0]), float(se[1]), converged


def poisson_fit_grouped(
    depth_bps: Sequence[float],
    exposure_s: Sequence[float],
    n_fills: Sequence[float],
    groups: Sequence[Any],
) -> tuple[float, float, dict[Any, float], bool]:
    """Poisson MLE with a per-group base intensity and one shared kappa.

    Pooling instruments with a single intercept is not safe here: an instrument that
    happens to quote wide *and* fill often (because it is the liquid one) drags the
    slope positive, so the pooled estimate can even come out with the wrong sign.
    Giving each group its own `log A` removes that between-group variation and
    identifies kappa from *within*-group depth variation only.

    Returns (A_reference, kappa, {group: A_group}, converged) with rates in
    fills/second.
    """
    d = np.asarray(depth_bps, dtype=float)
    E = np.asarray(exposure_s, dtype=float)
    y = np.asarray(n_fills, dtype=float)
    g = np.asarray(groups)
    ok = np.isfinite(d) & np.isfinite(E) & (E > 0)
    d, E, y, g = d[ok], E[ok], y[ok], g[ok]
    if len(d) == 0 or y.sum() <= 0:
        return float("nan"), float("nan"), {}, False

    levels = list(dict.fromkeys(g.tolist()))
    D = np.column_stack([(g == lv).astype(float) for lv in levels])
    X = np.column_stack([D, d])
    beta = np.zeros(X.shape[1])
    beta[: len(levels)] = math.log(max(y.sum() / E.sum(), 1e-12))
    converged = False
    for _ in range(200):
        eta = np.clip(X @ beta + np.log(E), -50, 50)
        mu = np.exp(eta)
        grad = X.T @ (y - mu)
        H = X.T @ (X * mu[:, None])
        try:
            step = np.linalg.solve(H + 1e-8 * np.eye(X.shape[1]), grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            converged = True
            break
    kappa = float(-beta[-1])
    per_group = {lv: float(np.exp(b)) for lv, b in zip(levels, beta[: len(levels)])}
    # Exposure-weighted average base intensity, so the headline A is comparable
    # to the single-group fit.
    weights = np.array([E[g == lv].sum() for lv in levels], dtype=float)
    A_ref = float(np.average([per_group[lv] for lv in levels], weights=weights))
    return A_ref, kappa, per_group, converged


def fit_instrument_side(
    intervals: pd.DataFrame,
    *,
    instrument: str,
    side: str,
    min_fills: int = 20,
) -> IntensityFit:
    sub = intervals[intervals["instrument"] == instrument]
    n_fills = int(sub["n_fills"].sum())
    exposure = float(sub["exposure_s"].sum())
    depth_p50 = float(sub["depth_bps"].quantile(0.5)) if len(sub) else float("nan")
    depth_p90 = float(sub["depth_bps"].quantile(0.9)) if len(sub) else float("nan")
    if n_fills < min_fills:
        return IntensityFit(
            instrument=instrument, side=side, n_fills=n_fills, exposure_s=exposure,
            A=float("nan"), kappa=float("nan"), A_se=float("nan"), kappa_se=float("nan"),
            converged=False, n_intervals=len(sub), depth_p50=depth_p50, depth_p90=depth_p90,
            note=f"only {n_fills} fills (<{min_fills}); not identifiable",
        )
    A, kappa, A_se, kappa_se, conv = poisson_fit(
        sub["depth_bps"], sub["exposure_s"], sub["n_fills"]
    )
    note = ""
    spread = float(sub["depth_bps"].quantile(0.95) - sub["depth_bps"].quantile(0.05))
    if spread < 1.0:
        note = f"depth varies by only {spread:.2f} bps — kappa poorly identified"
    return IntensityFit(
        instrument=instrument, side=side, n_fills=n_fills, exposure_s=exposure,
        A=A, kappa=kappa, A_se=A_se, kappa_se=kappa_se, converged=conv,
        n_intervals=len(sub), depth_p50=depth_p50, depth_p90=depth_p90, note=note,
    )


def depth_curve(
    intervals: pd.DataFrame,
    *,
    bins: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Binned empirical intensity, for plotting against the fitted curve."""
    if bins is None:
        hi = float(np.nanquantile(intervals["depth_bps"], 0.99))
        bins = np.linspace(min(0.0, intervals["depth_bps"].min()), max(hi, 1.0), 13)
    d = intervals.copy()
    d["bin"] = pd.cut(d["depth_bps"], bins=bins, include_lowest=True)
    g = d.groupby("bin", observed=True).agg(
        depth_mid=("depth_bps", "mean"),
        exposure_s=("exposure_s", "sum"),
        n_fills=("n_fills", "sum"),
        n_intervals=("depth_bps", "size"),
    )
    g["lambda_per_s"] = g["n_fills"] / g["exposure_s"].replace(0, np.nan)
    g["fills_per_hour"] = 3600.0 * g["lambda_per_s"]
    # Poisson counting error on the bin.
    g["fills_per_hour_se"] = 3600.0 * np.sqrt(g["n_fills"]) / g["exposure_s"].replace(0, np.nan)
    return g.reset_index()
