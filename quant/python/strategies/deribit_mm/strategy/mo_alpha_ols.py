"""Rolling / expanding OLS calibration of Cartea eta+/eta- (and kappa via grid).

Pure research helpers behind ``DERIBIT_MM_MO_ALPHA_OLS=0`` (default **off**).
Does **not** wire the LIVE or paper runners — sim / notebook only until a
paper A/B is explicitly deployed.

Cartea discrete alpha (eq. 14 / ``mo_alpha.alpha_step``)::

    alpha_{t+dt} = e^{-kappa * dt} * alpha_t + eta+ * n_buy_t - eta- * n_sell_t

Alpha is latent. We calibrate by projecting short-horizon mid returns onto the
unit-jump filtered MO paths (Cartea-style aggressor -> mid map, OLS form of
APPLY_RESEARCH_ML §3.1 / §4)::

    f+_t = e^{-kappa * dt} * f+_{t-1} + n_buy_t
    f-_t = e^{-kappa * dt} * f-_{t-1} + n_sell_t
    r_{t->t+h} (bps) = eta+ * f+_t - eta- * f-_t + eps

kappa is chosen on a small grid by maximising in-sample R^2; eta+/- come from
ridge OLS at that kappa. Rolling / expanding windows keep the fit causal for
sim A/B.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from typing import Literal, Sequence

import numpy as np

from deribit_mm.strategy.mo_alpha import (
    DEFAULT_ETA_NEG,
    DEFAULT_ETA_POS,
    DEFAULT_KAPPA,
    MoAlphaConfig,
    MoAlphaTracker,
    alpha_step,
    decay_factor,
)

BP = 1e-4

DEFAULT_ENABLED = False
DEFAULT_DT_S = 0.10
DEFAULT_HORIZON_S = 1.0
DEFAULT_LOOKBACK_S = 1800.0
DEFAULT_REFIT_EVERY_S = 60.0
DEFAULT_MIN_OBS = 80
DEFAULT_RIDGE = 1e-6
DEFAULT_ETA_MIN = 0.01
DEFAULT_ETA_MAX = 5.0
DEFAULT_KAPPA_MIN = 0.05
DEFAULT_KAPPA_MAX = 10.0
DEFAULT_KAPPA_GRID: tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 5.0)
# 5s max label horizon + 1s assumed quote latency (causal ridge / OLS purge).
DEFAULT_PURGE_S = 6.0

WindowMode = Literal["rolling", "expanding"]


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def mo_alpha_ols_enabled() -> bool:
    """``DERIBIT_MM_MO_ALPHA_OLS=1`` turns online OLS on (default off)."""
    return _env_bool("DERIBIT_MM_MO_ALPHA_OLS", DEFAULT_ENABLED)


@dataclass(frozen=True)
class MoAlphaOlsConfig:
    """Env-driven knobs for eta/kappa OLS (research; default disabled)."""

    enabled: bool = DEFAULT_ENABLED
    dt_s: float = DEFAULT_DT_S
    horizon_s: float = DEFAULT_HORIZON_S
    lookback_s: float = DEFAULT_LOOKBACK_S
    refit_every_s: float = DEFAULT_REFIT_EVERY_S
    min_obs: int = DEFAULT_MIN_OBS
    ridge: float = DEFAULT_RIDGE
    eta_min: float = DEFAULT_ETA_MIN
    eta_max: float = DEFAULT_ETA_MAX
    kappa_min: float = DEFAULT_KAPPA_MIN
    kappa_max: float = DEFAULT_KAPPA_MAX
    kappa_grid: tuple[float, ...] = DEFAULT_KAPPA_GRID
    window_mode: WindowMode = "rolling"
    kappa0: float = DEFAULT_KAPPA
    eta_pos0: float = DEFAULT_ETA_POS
    eta_neg0: float = DEFAULT_ETA_NEG
    purge_s: float = DEFAULT_PURGE_S

    @classmethod
    def from_env(cls) -> MoAlphaOlsConfig:
        mode_raw = os.environ.get("DERIBIT_MM_MO_ALPHA_OLS_MODE", "rolling").strip().lower()
        mode: WindowMode = "expanding" if mode_raw.startswith("exp") else "rolling"
        grid_raw = os.environ.get("DERIBIT_MM_MO_ALPHA_OLS_KAPPA_GRID", "").strip()
        if grid_raw:
            parts = [p.strip() for p in grid_raw.replace(";", ",").split(",") if p.strip()]
            grid = tuple(float(p) for p in parts)
        else:
            grid = DEFAULT_KAPPA_GRID
        return cls(
            enabled=mo_alpha_ols_enabled(),
            dt_s=max(1e-3, _env_float("DERIBIT_MM_MO_ALPHA_OLS_DT_S", DEFAULT_DT_S)),
            horizon_s=max(1e-3, _env_float("DERIBIT_MM_MO_ALPHA_OLS_HORIZON_S", DEFAULT_HORIZON_S)),
            lookback_s=max(1.0, _env_float("DERIBIT_MM_MO_ALPHA_OLS_LOOKBACK_S", DEFAULT_LOOKBACK_S)),
            refit_every_s=max(
                1.0, _env_float("DERIBIT_MM_MO_ALPHA_OLS_REFIT_EVERY_S", DEFAULT_REFIT_EVERY_S)
            ),
            min_obs=max(10, _env_int("DERIBIT_MM_MO_ALPHA_OLS_MIN_OBS", DEFAULT_MIN_OBS)),
            ridge=max(0.0, _env_float("DERIBIT_MM_MO_ALPHA_OLS_RIDGE", DEFAULT_RIDGE)),
            eta_min=max(0.0, _env_float("DERIBIT_MM_MO_ALPHA_OLS_ETA_MIN", DEFAULT_ETA_MIN)),
            eta_max=max(0.0, _env_float("DERIBIT_MM_MO_ALPHA_OLS_ETA_MAX", DEFAULT_ETA_MAX)),
            kappa_min=max(1e-9, _env_float("DERIBIT_MM_MO_ALPHA_OLS_KAPPA_MIN", DEFAULT_KAPPA_MIN)),
            kappa_max=max(1e-9, _env_float("DERIBIT_MM_MO_ALPHA_OLS_KAPPA_MAX", DEFAULT_KAPPA_MAX)),
            kappa_grid=tuple(max(1e-9, float(k)) for k in grid) or DEFAULT_KAPPA_GRID,
            window_mode=mode,
            kappa0=max(1e-9, _env_float("DERIBIT_MM_MO_ALPHA_KAPPA", DEFAULT_KAPPA)),
            eta_pos0=max(0.0, _env_float("DERIBIT_MM_MO_ALPHA_ETA_POS", DEFAULT_ETA_POS)),
            eta_neg0=max(0.0, _env_float("DERIBIT_MM_MO_ALPHA_ETA_NEG", DEFAULT_ETA_NEG)),
            purge_s=max(0.0, _env_float("DERIBIT_MM_MO_ALPHA_OLS_PURGE_S", DEFAULT_PURGE_S)),
        )


@dataclass(frozen=True)
class MoAlphaOlsFit:
    """One OLS / kappa-grid fit snapshot."""

    kappa: float
    eta_pos: float
    eta_neg: float
    r2: float
    n_obs: int
    t0_s: float
    t1_s: float
    ok: bool
    reason: str


def filter_paths(
    n_buy: Sequence[float] | np.ndarray,
    n_sell: Sequence[float] | np.ndarray,
    *,
    kappa: float,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Unit-eta filtered buy / sell paths f+, f-."""
    nb = np.asarray(n_buy, dtype=float)
    ns = np.asarray(n_sell, dtype=float)
    if nb.shape != ns.shape:
        raise ValueError("n_buy and n_sell must have equal shape")
    decay = decay_factor(kappa, dt_s)
    fp = np.zeros(len(nb), dtype=float)
    fm = np.zeros(len(ns), dtype=float)
    a_p = 0.0
    a_m = 0.0
    for i in range(len(nb)):
        a_p = decay * a_p + float(nb[i])
        a_m = decay * a_m + float(ns[i])
        fp[i] = a_p
        fm[i] = a_m
    return fp, fm


def ols_eta(
    f_pos: np.ndarray,
    f_neg: np.ndarray,
    y: np.ndarray,
    *,
    ridge: float = DEFAULT_RIDGE,
) -> tuple[float, float, float]:
    """Ridge OLS: y = eta+ * f+ - eta- * f- (no intercept). Returns eta+, eta-, R^2."""
    y = np.asarray(y, dtype=float)
    xp = np.asarray(f_pos, dtype=float)
    xm = np.asarray(f_neg, dtype=float)
    mask = np.isfinite(y) & np.isfinite(xp) & np.isfinite(xm)
    y = y[mask]
    xp = xp[mask]
    xm = xm[mask]
    n = int(len(y))
    if n < 2:
        return 0.0, 0.0, 0.0
    X = np.column_stack([xp, -xm])
    xtx = X.T @ X
    if ridge > 0.0:
        xtx = xtx + float(ridge) * np.eye(2)
    xty = X.T @ y
    try:
        beta = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    eta_p = float(beta[0])
    eta_m = float(beta[1])
    y_hat = X @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
    if not math.isfinite(r2):
        r2 = 0.0
    return eta_p, eta_m, float(r2)


def _clip_eta(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return lo
    return float(max(lo, min(hi, v)))


def _clip_kappa(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v) or v <= 0.0:
        return lo
    return float(max(lo, min(hi, v)))


def fit_kappa_eta(
    n_buy: np.ndarray,
    n_sell: np.ndarray,
    y_bps: np.ndarray,
    *,
    dt_s: float,
    kappa_grid: Sequence[float],
    ridge: float = DEFAULT_RIDGE,
    eta_min: float = DEFAULT_ETA_MIN,
    eta_max: float = DEFAULT_ETA_MAX,
    kappa_min: float = DEFAULT_KAPPA_MIN,
    kappa_max: float = DEFAULT_KAPPA_MAX,
    min_obs: int = DEFAULT_MIN_OBS,
    t0_s: float = 0.0,
    t1_s: float = 0.0,
    fallback_kappa: float = DEFAULT_KAPPA,
    fallback_eta_pos: float = DEFAULT_ETA_POS,
    fallback_eta_neg: float = DEFAULT_ETA_NEG,
) -> MoAlphaOlsFit:
    """Grid kappa + OLS eta+/- on one window; returns best R^2 fit (clipped)."""
    y = np.asarray(y_bps, dtype=float)
    nb = np.asarray(n_buy, dtype=float)
    ns = np.asarray(n_sell, dtype=float)
    mask = np.isfinite(y) & np.isfinite(nb) & np.isfinite(ns)
    n_ok = int(mask.sum())
    if n_ok < int(min_obs):
        return MoAlphaOlsFit(
            kappa=_clip_kappa(fallback_kappa, kappa_min, kappa_max),
            eta_pos=_clip_eta(fallback_eta_pos, eta_min, eta_max),
            eta_neg=_clip_eta(fallback_eta_neg, eta_min, eta_max),
            r2=0.0,
            n_obs=n_ok,
            t0_s=float(t0_s),
            t1_s=float(t1_s),
            ok=False,
            reason="thin_sample",
        )

    best: MoAlphaOlsFit | None = None
    for kap in kappa_grid:
        kap_c = _clip_kappa(float(kap), kappa_min, kappa_max)
        # Filter on the contiguous window, then OLS on finite-y rows only.
        fp, fm = filter_paths(nb, ns, kappa=kap_c, dt_s=dt_s)
        eta_p, eta_m, r2 = ols_eta(fp[mask], fm[mask], y[mask], ridge=ridge)
        eta_p = _clip_eta(eta_p, eta_min, eta_max)
        eta_m = _clip_eta(eta_m, eta_min, eta_max)
        cand = MoAlphaOlsFit(
            kappa=kap_c,
            eta_pos=eta_p,
            eta_neg=eta_m,
            r2=float(r2),
            n_obs=n_ok,
            t0_s=float(t0_s),
            t1_s=float(t1_s),
            ok=True,
            reason="ok",
        )
        if best is None or cand.r2 > best.r2:
            best = cand
    assert best is not None
    return best


def build_mo_bins(
    mid_ts_ms: np.ndarray,
    mid: np.ndarray,
    trade_ts_ms: np.ndarray,
    trade_side: Sequence[str],
    *,
    dt_s: float,
    horizon_s: float,
) -> dict[str, np.ndarray]:
    """Bin prints + asof mid; forward return in bps over ``horizon_s``."""
    dt_ms = max(1, int(round(float(dt_s) * 1000.0)))
    mid_ts = np.asarray(mid_ts_ms, dtype=np.int64)
    mid_px = np.asarray(mid, dtype=float)
    order = np.argsort(mid_ts)
    mid_ts = mid_ts[order]
    mid_px = mid_px[order]
    empty = np.array([], dtype=float)
    if len(mid_ts) < 2:
        return {
            "ts_s": empty,
            "label_ts_s": empty,
            "n_buy": empty,
            "n_sell": empty,
            "mid": empty,
            "ret_fwd_bps": empty,
        }

    t0 = int(mid_ts[0])
    t1 = int(mid_ts[-1])
    edges = np.arange(t0, t1 + dt_ms, dt_ms, dtype=np.int64)
    if len(edges) < 3:
        return {
            "ts_s": empty,
            "label_ts_s": empty,
            "n_buy": empty,
            "n_sell": empty,
            "mid": empty,
            "ret_fwd_bps": empty,
        }

    mid_at = np.empty(len(edges) - 1, dtype=float)
    for i, te in enumerate(edges[1:]):
        j = int(np.searchsorted(mid_ts, te, side="right") - 1)
        j = max(0, min(j, len(mid_px) - 1))
        mid_at[i] = float(mid_px[j])

    n_buy = np.zeros(len(edges) - 1, dtype=float)
    n_sell = np.zeros(len(edges) - 1, dtype=float)
    tr_ts = np.asarray(trade_ts_ms, dtype=np.int64)
    sides = list(trade_side)
    if len(tr_ts) and len(sides) == len(tr_ts):
        for ts, side in zip(tr_ts, sides):
            if ts < t0 or ts > t1:
                continue
            bi = int((int(ts) - t0) // dt_ms)
            if bi < 0 or bi >= len(n_buy):
                continue
            s = str(side).strip().lower()
            if s in ("buy", "b", "bid", "1", "buyer", "aggressor_buy"):
                n_buy[bi] += 1.0
            elif s in ("sell", "s", "ask", "offer", "-1", "seller", "aggressor_sell"):
                n_sell[bi] += 1.0

    h_ms = max(dt_ms, int(round(float(horizon_s) * 1000.0)))
    ret = np.full(len(mid_at), np.nan, dtype=float)
    bin_ts = edges[1:]
    for i, te in enumerate(bin_ts):
        m0 = mid_at[i]
        if not math.isfinite(m0) or m0 <= 0.0:
            continue
        j = int(np.searchsorted(mid_ts, int(te) + h_ms, side="right") - 1)
        if j < 0 or j >= len(mid_px):
            continue
        m1 = float(mid_px[j])
        if not math.isfinite(m1) or m1 <= 0.0:
            continue
        if int(mid_ts[j]) < int(te) + h_ms // 2:
            continue
        ret[i] = (m1 / m0 - 1.0) / BP

    return {
        "ts_s": (bin_ts.astype(float) / 1000.0),
        "label_ts_s": (bin_ts.astype(float) / 1000.0) + float(horizon_s),
        "n_buy": n_buy,
        "n_sell": n_sell,
        "mid": mid_at,
        "ret_fwd_bps": ret,
    }


def training_row_mask(
    feature_ts_s: np.ndarray,
    *,
    fit_ts_s: float,
    horizon_s: float,
    lookback_lo_s: float,
    label_ts_s: np.ndarray | None = None,
    purge_s: float = 0.0,
    boundary_ts_s: Sequence[float] | None = None,
) -> np.ndarray:
    """Causal train mask: ``label_ts <= fit_ts`` and optional boundary purge.

    Rows with feature timestamps in ``[lookback_lo_s, fit_ts_s)`` are eligible
    only when their forward label is fully observed by ``fit_ts_s``. When
    ``boundary_ts_s`` is set, any row whose ``[feature_ts, label_ts]`` interval
    intersects a ``purge_s`` embargo around a boundary is dropped.
    """
    ts = np.asarray(feature_ts_s, dtype=float)
    if label_ts_s is None:
        lab = ts + float(horizon_s)
    else:
        lab = np.asarray(label_ts_s, dtype=float)
    if lab.shape != ts.shape:
        raise ValueError("label_ts_s must match feature_ts_s shape")
    fit = float(fit_ts_s)
    lo = float(lookback_lo_s)
    m = (ts >= lo) & (ts < fit) & (lab <= fit) & np.isfinite(lab) & np.isfinite(ts)
    purge = max(0.0, float(purge_s))
    if purge > 0.0 and boundary_ts_s:
        for b in boundary_ts_s:
            bb = float(b)
            # Drop if feature or label falls inside the embargo, or the
            # (feature, label) span crosses the boundary.
            near = (np.abs(ts - bb) < purge) | (np.abs(lab - bb) < purge)
            crosses = (ts < bb) & (lab > bb)
            m = m & ~(near | crosses)
    return m


def rolling_ols_schedule(
    bins: dict[str, np.ndarray],
    *,
    config: MoAlphaOlsConfig | None = None,
    holdout_start_s: float | None = None,
    boundary_ts_s: Sequence[float] | None = None,
    purge_s: float | None = None,
) -> list[MoAlphaOlsFit]:
    """Causal rolling / expanding OLS fits at ``refit_every_s`` cadence.

    Training rows must satisfy ``label_ts <= fit_ts`` (no horizon peek past the
    fit instant). Optional ``purge_s`` embargoes around ``boundary_ts_s`` (and
    ``holdout_start_s`` when provided) drop near-boundary rows.
    """
    cfg = config or MoAlphaOlsConfig()
    ts = np.asarray(bins["ts_s"], dtype=float)
    nb = np.asarray(bins["n_buy"], dtype=float)
    ns = np.asarray(bins["n_sell"], dtype=float)
    y = np.asarray(bins["ret_fwd_bps"], dtype=float)
    if "label_ts_s" in bins:
        label_ts = np.asarray(bins["label_ts_s"], dtype=float)
    else:
        label_ts = ts + float(cfg.horizon_s)
    if len(ts) == 0:
        return []

    t_min = float(ts[0])
    t_max = float(ts[-1])
    start = float(holdout_start_s) if holdout_start_s is not None else t_min
    start = max(start, t_min)
    purge = float(cfg.purge_s if purge_s is None else purge_s)
    boundaries: list[float] = []
    if boundary_ts_s:
        boundaries.extend(float(b) for b in boundary_ts_s)
    if holdout_start_s is not None:
        boundaries.append(float(holdout_start_s))
    # De-dupe while preserving order.
    seen: set[float] = set()
    uniq_bounds: list[float] = []
    for b in boundaries:
        if b not in seen:
            seen.add(b)
            uniq_bounds.append(b)

    fits: list[MoAlphaOlsFit] = []
    t = start
    while t <= t_max + 1e-9:
        if cfg.window_mode == "expanding":
            lo = t_min
        else:
            lo = max(t_min, t - float(cfg.lookback_s))
        hi = t  # fit_ts
        # Contiguous time slice keeps AR filter continuity; non-causal /
        # purged rows get NaN labels so fit_kappa_eta drops them from OLS.
        contig = (ts >= lo) & (ts < hi)
        if (
            int((contig & np.isfinite(y) & (label_ts <= hi)).sum()) < cfg.min_obs
            and holdout_start_s is not None
            and t <= start + 1e-9
        ):
            contig = ts < start
            lo = t_min
        causal = training_row_mask(
            ts,
            fit_ts_s=hi,
            horizon_s=cfg.horizon_s,
            lookback_lo_s=lo,
            label_ts_s=label_ts,
            purge_s=purge,
            boundary_ts_s=uniq_bounds or None,
        )
        y_fit = np.asarray(y, dtype=float).copy()
        y_fit[~(causal & np.isfinite(y))] = np.nan
        fit = fit_kappa_eta(
            nb[contig],
            ns[contig],
            y_fit[contig],
            dt_s=cfg.dt_s,
            kappa_grid=cfg.kappa_grid,
            ridge=cfg.ridge,
            eta_min=cfg.eta_min,
            eta_max=cfg.eta_max,
            kappa_min=cfg.kappa_min,
            kappa_max=cfg.kappa_max,
            min_obs=cfg.min_obs,
            t0_s=lo,
            t1_s=hi,
            fallback_kappa=cfg.kappa0,
            fallback_eta_pos=cfg.eta_pos0,
            fallback_eta_neg=cfg.eta_neg0,
        )
        fits.append(fit)
        t += float(cfg.refit_every_s)
    return fits


class MoAlphaOlsTracker(MoAlphaTracker):
    """MoAlphaTracker that swaps kappa/eta from a causal OLS schedule.

    Safe always; when ``ols_config.enabled`` is false, behaves like a normal
    tracker with the base ``MoAlphaConfig``.
    """

    def __init__(
        self,
        mo_config: MoAlphaConfig | None = None,
        *,
        ols_config: MoAlphaOlsConfig | None = None,
        schedule: Sequence[MoAlphaOlsFit] | None = None,
    ) -> None:
        base = mo_config or MoAlphaConfig.from_env()
        if not base.enabled:
            base = replace(base, enabled=True)
        super().__init__(base)
        self.ols_config = ols_config or MoAlphaOlsConfig.from_env()
        self._schedule: list[MoAlphaOlsFit] = list(schedule or [])
        self._sched_i = 0
        self._last_fit: MoAlphaOlsFit | None = self._schedule[0] if self._schedule else None
        if self._last_fit is not None and self.ols_config.enabled:
            self._apply_fit(self._last_fit)

    def set_schedule(self, schedule: Sequence[MoAlphaOlsFit]) -> None:
        self._schedule = list(schedule)
        self._sched_i = 0
        self._last_fit = self._schedule[0] if self._schedule else None
        if self._last_fit is not None and self.ols_config.enabled:
            self._apply_fit(self._last_fit)

    def _apply_fit(self, fit: MoAlphaOlsFit) -> None:
        self.config = replace(
            self.config,
            kappa=float(fit.kappa),
            eta_pos=float(fit.eta_pos),
            eta_neg=float(fit.eta_neg),
        )
        self._last_fit = fit

    def _advance_schedule(self, ts: float) -> None:
        if not self.ols_config.enabled or not self._schedule:
            return
        i = self._sched_i
        while i + 1 < len(self._schedule) and float(self._schedule[i + 1].t1_s) <= float(ts):
            i += 1
        if i != self._sched_i:
            self._sched_i = i
            self._apply_fit(self._schedule[i])

    def update_counts(
        self,
        *,
        n_buy: float,
        n_sell: float,
        ts: float,
        dt_s: float | None = None,
    ) -> float:
        self._advance_schedule(float(ts))
        return super().update_counts(n_buy=n_buy, n_sell=n_sell, ts=ts, dt_s=dt_s)

    def push_aggressor(self, ts: float, side: str, *, weight: float = 1.0) -> float:
        self._advance_schedule(float(ts))
        return super().push_aggressor(ts, side, weight=weight)

    def evaluate(self, *, now: float | None = None):
        if now is not None:
            self._advance_schedule(float(now))
        return super().evaluate(now=now)


def synthetic_alpha_consistent_panel(
    *,
    n: int = 2_000,
    dt_s: float = 0.1,
    kappa: float = 1.0,
    eta_pos: float = 0.8,
    eta_neg: float = 1.2,
    noise_bps: float = 0.05,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Synthetic panel where mid returns approx alpha (for unit tests)."""
    rng = np.random.default_rng(seed)
    n_buy = rng.poisson(0.15, size=n).astype(float)
    n_sell = rng.poisson(0.15, size=n).astype(float)
    alpha = 0.0
    alphas = np.zeros(n, dtype=float)
    for i in range(n):
        alpha = alpha_step(
            alpha,
            n_buy=float(n_buy[i]),
            n_sell=float(n_sell[i]),
            dt_s=dt_s,
            kappa=kappa,
            eta_pos=eta_pos,
            eta_neg=eta_neg,
        )
        alphas[i] = alpha
    y = alphas + rng.normal(0.0, noise_bps, size=n)
    ts_s = np.arange(n, dtype=float) * dt_s
    mid0 = 50_000.0
    mid = mid0 * np.cumprod(1.0 + y * BP)
    return {
        "ts_s": ts_s,
        "n_buy": n_buy,
        "n_sell": n_sell,
        "mid": mid,
        "ret_fwd_bps": y,
        "alpha_true": alphas,
    }


__all__ = [
    "DEFAULT_ENABLED",
    "DEFAULT_KAPPA_GRID",
    "DEFAULT_PURGE_S",
    "MoAlphaOlsConfig",
    "MoAlphaOlsFit",
    "MoAlphaOlsTracker",
    "build_mo_bins",
    "filter_paths",
    "fit_kappa_eta",
    "mo_alpha_ols_enabled",
    "ols_eta",
    "rolling_ols_schedule",
    "synthetic_alpha_consistent_panel",
    "training_row_mask",
]
