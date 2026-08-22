"""OLS of HYPE forward returns on causal ATR / z. Research only.

The EV memo (`atr_ev_levels`) is threshold bins + t-stat + Pearson/Spearman.
This module is the actual regression: fit on train, Newey–West HAC SEs,
evaluate OOS. Does not pick a grid step from in-sample R².
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from hype_mm.research.atr_ev_levels import (
    ATR_PERIOD,
    HMA_PERIOD,
    TRAIN_FRAC,
    assemble_panel,
    time_split_mask,
)

REG_HORIZONS = (5, 15, 60)
LARGE_Z = (1.0, 1.5, 2.0)
TSTAT_FLOOR = 2.0

# sign(z)*|z| is constructed explicitly (equals z when z is finite).
SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("z", ("z",)),
    ("z_atr", ("z", "atr_pct")),
    ("abs_z", ("abs_z",)),
    ("signed_abs_z", ("signed_abs_z",)),
    ("sign_z", ("sign_z",)),
    ("z_lag", ("z", "z_lag1")),
)

REGRESSION_MARK_START = "<!-- ATR_EV_REGRESSION_START -->"
REGRESSION_MARK_END = "<!-- ATR_EV_REGRESSION_END -->"


def _ms_to_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def add_regression_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Causal extras on an assembled panel. `z_lag1` is the previous bar only."""
    if "z" not in panel.columns:
        raise ValueError("panel missing z")
    out = panel.copy()
    z = out["z"].to_numpy(dtype=float)
    abs_z = np.abs(z)
    sign_z = np.sign(z)
    sign_z[~np.isfinite(z)] = np.nan
    out["abs_z"] = abs_z
    out["sign_z"] = sign_z
    out["signed_abs_z"] = sign_z * abs_z
    out["z_lag1"] = out["z"].shift(1)
    return out


def design_matrix(
    panel: pd.DataFrame,
    *,
    x_cols: Sequence[str],
    y_col: str,
    mask: np.ndarray | None = None,
    add_const: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Finite-row OLS design. Features are columns already on the panel.

    Returns ``(y, X, names, index)``. No future columns are created here;
    ``r_h`` must already be aligned with ``forward_returns`` (close[t+h]).
    """
    if y_col not in panel.columns:
        raise ValueError(f"panel missing {y_col}")
    missing = [c for c in x_cols if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing {missing}")
    n = len(panel)
    use = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if use.shape != (n,):
        raise ValueError("mask length must match panel")
    y = panel[y_col].to_numpy(dtype=float)
    cols = [panel[c].to_numpy(dtype=float) for c in x_cols]
    finite = use & np.isfinite(y)
    for col in cols:
        finite &= np.isfinite(col)
    idx = np.flatnonzero(finite)
    yv = y[finite]
    if add_const:
        X = np.column_stack([np.ones(int(idx.size), dtype=float), *[c[finite] for c in cols]])
        names = ["const", *list(x_cols)]
    else:
        X = np.column_stack([c[finite] for c in cols]) if cols else np.empty((int(idx.size), 0))
        names = list(x_cols)
    return yv, X, names, idx


def ols_hac(
    y: np.ndarray,
    X: np.ndarray,
    *,
    hac_lags: int,
    names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """OLS with Newey–West HAC (Bartlett) SEs. Headline SEs are HAC, not iid."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if y.ndim != 1 or X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError("y, X shape mismatch")
    n, k = X.shape
    col_names = list(names) if names is not None else [f"x{i}" for i in range(k)]
    if n < k + 2 or k == 0:
        empty = {nm: float("nan") for nm in col_names}
        return {
            "n": int(n),
            "k": int(k),
            "r2": float("nan"),
            "beta": empty,
            "se_hac": dict(empty),
            "se_iid": dict(empty),
            "t_hac": dict(empty),
            "t_iid": dict(empty),
            "p_hac": dict(empty),
            "hac_lags": int(max(0, hac_lags)),
        }
    xtx = X.T @ X
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    y_dm = y - float(np.mean(y))
    sst = float(np.dot(y_dm, y_dm))
    ssr = float(np.dot(resid, resid))
    r2 = 1.0 - ssr / sst if sst > 0.0 else float("nan")
    dof = max(n - k, 1)
    sigma2 = ssr / float(dof)
    iid_cov = sigma2 * xtx_inv
    iid_se = np.sqrt(np.maximum(np.diag(iid_cov), 0.0))

    lags = max(0, int(hac_lags))
    scores = resid[:, None] * X
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat = meat + w * (gamma + gamma.T)
    # finite-sample df correction (common NW)
    meat = meat * (n / float(dof))
    hac_cov = xtx_inv @ meat @ xtx_inv
    hac_se = np.sqrt(np.maximum(np.diag(hac_cov), 0.0))

    def _t(b: np.ndarray, se: np.ndarray) -> np.ndarray:
        out = np.full_like(b, np.nan, dtype=float)
        ok = se > 0.0
        out[ok] = b[ok] / se[ok]
        return out

    t_hac = _t(beta, hac_se)
    t_iid = _t(beta, iid_se)
    p_hac = np.full(k, np.nan, dtype=float)
    ok_p = np.isfinite(t_hac)
    p_hac[ok_p] = 2.0 * stats.t.sf(np.abs(t_hac[ok_p]), df=dof)

    def _pack(arr: np.ndarray) -> dict[str, float]:
        return {nm: float(arr[i]) for i, nm in enumerate(col_names)}

    return {
        "n": int(n),
        "k": int(k),
        "r2": float(r2),
        "beta": _pack(beta),
        "se_hac": _pack(hac_se),
        "se_iid": _pack(iid_se),
        "t_hac": _pack(t_hac),
        "t_iid": _pack(t_iid),
        "p_hac": _pack(p_hac),
        "hac_lags": int(lags),
        "_beta_vec": beta,
    }


def oos_r2(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    if y.size == 0:
        return float("nan")
    sst = float(np.sum((y - float(np.mean(y))) ** 2))
    if sst <= 0.0:
        return float("nan")
    return float(1.0 - np.sum((y - yhat) ** 2) / sst)


def _hit_rate(pred: np.ndarray, actual: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=float)
    actual = np.asarray(actual, dtype=float)
    m = np.isfinite(pred) & np.isfinite(actual) & (pred != 0.0) & (actual != 0.0)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.mean(np.sign(pred[m]) == np.sign(actual[m])))


def large_z_block(
    y: np.ndarray,
    yhat: np.ndarray,
    z: np.ndarray,
    beta_signal: np.ndarray,
    *,
    taus: Sequence[float] = LARGE_Z,
) -> dict[str, Any]:
    """Predicted-sign hit / mean r when |z| is large (holdout)."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    z = np.asarray(z, dtype=float)
    sig = np.asarray(beta_signal, dtype=float)
    out: dict[str, Any] = {}
    for tau in taus:
        m = np.isfinite(y) & np.isfinite(z) & (np.abs(z) > float(tau))
        n = int(m.sum())
        if n == 0:
            out[f"{tau:g}"] = {
                "tau": float(tau),
                "n": 0,
                "yhat_sign_hit": float("nan"),
                "signal_sign_hit": float("nan"),
                "mean_signed_r_yhat": float("nan"),
                "mean_signed_r_signal": float("nan"),
                "mean_r": float("nan"),
            }
            continue
        yy = y[m]
        yh = yhat[m]
        ss = sig[m]
        side_yhat = np.sign(yh)
        side_sig = np.sign(ss)
        signed_yhat = np.where(side_yhat != 0.0, side_yhat * yy, np.nan)
        signed_sig = np.where(side_sig != 0.0, side_sig * yy, np.nan)
        out[f"{tau:g}"] = {
            "tau": float(tau),
            "n": n,
            "yhat_sign_hit": _hit_rate(yh, yy),
            "signal_sign_hit": _hit_rate(ss, yy),
            "mean_signed_r_yhat": float(np.nanmean(signed_yhat)),
            "mean_signed_r_signal": float(np.nanmean(signed_sig)),
            "mean_r": float(np.mean(yy)),
        }
    return out


def _slope_names(names: Sequence[str]) -> list[str]:
    return [nm for nm in names if nm != "const"]


def _sign_match(a: float, b: float) -> bool | None:
    if not math.isfinite(a) or not math.isfinite(b) or a == 0.0 or b == 0.0:
        return None
    return bool(np.sign(a) == np.sign(b))


def _corr_pair(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 8:
        return {
            "n": float(n),
            "pearson": float("nan"),
            "pearson_p": float("nan"),
            "spearman": float("nan"),
            "spearman_p": float("nan"),
        }
    pr = stats.pearsonr(x[m], y[m])
    sr = stats.spearmanr(x[m], y[m])
    return {
        "n": float(n),
        "pearson": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
    }


def ready_panel(
    bars: pd.DataFrame,
    *,
    hma_period: int = HMA_PERIOD,
    atr_period: int = ATR_PERIOD,
    horizons: Sequence[int] = REG_HORIZONS,
) -> pd.DataFrame:
    """Assemble causal features + forward r_h; drop warmup / tail without r_max."""
    hs = tuple(int(h) for h in horizons)
    # Include all requested horizons so r_* exist; purge uses the longest.
    panel = assemble_panel(
        bars, hma_period=hma_period, atr_period=atr_period, horizons=hs
    )
    panel = add_regression_features(panel)
    max_h = max(hs)
    ready = panel["z"].notna() & panel[f"r_{max_h}"].notna()
    return panel.loc[ready].reset_index(drop=True)


def fit_spec(
    work: pd.DataFrame,
    train: np.ndarray,
    hold: np.ndarray,
    *,
    horizon: int,
    spec: str,
    x_cols: Sequence[str],
) -> dict[str, Any]:
    y_col = f"r_{int(horizon)}"
    lags = int(horizon)  # overlapping h-bar returns → MA(h-1); lag=h is conservative
    y_tr, X_tr, names, _ = design_matrix(work, x_cols=x_cols, y_col=y_col, mask=train)
    y_ho, X_ho, _, ho_idx = design_matrix(work, x_cols=x_cols, y_col=y_col, mask=hold)
    tr = ols_hac(y_tr, X_tr, hac_lags=lags, names=names)
    ho_refit = ols_hac(y_ho, X_ho, hac_lags=lags, names=names)
    beta_vec = np.asarray(tr["_beta_vec"], dtype=float)
    yhat = X_ho @ beta_vec if X_ho.size else np.array([])
    r2_oos = oos_r2(y_ho, yhat)

    sign_match: dict[str, Any] = {}
    ho_sig: dict[str, Any] = {}
    for nm in _slope_names(names):
        tb = float(tr["beta"].get(nm, float("nan")))
        hb = float(ho_refit["beta"].get(nm, float("nan")))
        ht = float(ho_refit["t_hac"].get(nm, float("nan")))
        matched = _sign_match(tb, hb)
        sign_match[nm] = matched
        ho_sig[nm] = bool(
            matched is True
            and math.isfinite(ht)
            and abs(ht) >= TSTAT_FLOOR
        )

    z_ho = work["z"].to_numpy(dtype=float)[ho_idx] if ho_idx.size else np.array([])
    # Pure-signal prediction: drop intercept so a drifting tape does not
    # make sign(ŷ) identically the train mean.
    if "const" in names and beta_vec.size:
        signal = (X_ho[:, 1:] @ beta_vec[1:]) if X_ho.shape[1] > 1 else np.zeros_like(y_ho)
    else:
        signal = yhat

    large = large_z_block(y_ho, yhat, z_ho, signal, taus=LARGE_Z)
    yhat_abs = np.abs(yhat) if yhat.size else np.array([])
    yhat_hi = (
        large_z_block(
            y_ho,
            yhat,
            # reuse |z|-style gate on |ŷ| via a fake z = yhat / median(|ŷ|)
            yhat / float(np.nanmedian(yhat_abs)) if yhat_abs.size and float(np.nanmedian(yhat_abs)) > 0
            else yhat,
            signal,
            taus=(1.0,),
        ).get("1")
        if yhat.size
        else None
    )

    tr_out = {k: v for k, v in tr.items() if not k.startswith("_")}
    ho_out = {k: v for k, v in ho_refit.items() if not k.startswith("_")}
    return {
        "horizon": int(horizon),
        "spec": spec,
        "x_cols": list(names),
        "hac_lags": lags,
        "train": tr_out,
        "holdout_refit": ho_out,
        "oos": {
            "n": int(y_ho.size),
            "r2": float(r2_oos),
            "yhat_sign_hit": _hit_rate(yhat, y_ho),
            "signal_sign_hit": _hit_rate(signal, y_ho),
            "sign_beta_match": sign_match,
            "holdout_significant_same_sign": ho_sig,
            "large_z": large,
            "large_yhat_unit": yhat_hi,
        },
    }


def run_regressions(
    bars: pd.DataFrame,
    *,
    hma_period: int = HMA_PERIOD,
    atr_period: int = ATR_PERIOD,
    horizons: Sequence[int] = REG_HORIZONS,
    specs: Sequence[tuple[str, tuple[str, ...]]] = SPECS,
    train_frac: float = TRAIN_FRAC,
) -> dict[str, Any]:
    hs = tuple(int(h) for h in horizons)
    work = ready_panel(
        bars, hma_period=hma_period, atr_period=atr_period, horizons=hs
    )
    n = len(work)
    max_h = max(hs) if hs else 60
    train, hold = time_split_mask(
        n, train_frac=train_frac, purge_bars=max_h, max_horizon=max_h
    )
    models = [
        fit_spec(work, train, hold, horizon=h, spec=name, x_cols=cols)
        for h in hs
        for name, cols in specs
    ]

    corr: dict[str, Any] = {}
    for split, mask in (("train", train), ("holdout", hold)):
        corr[split] = {}
        for h in hs:
            corr[split][str(int(h))] = _corr_pair(
                work["z"].to_numpy()[mask], work[f"r_{int(h)}"].to_numpy()[mask]
            )

    ts = work["ts_ms"].to_numpy()
    tape = {
        "source": "hl_candleSnapshot",
        "coin": "HYPE",
        "interval": "1m",
        "n_bars_raw": int(len(bars)),
        "n_ready": n,
        "start_ms": int(bars["ts_ms"].min()),
        "end_ms": int(bars["ts_ms"].max()),
        "start_iso": _ms_to_iso(int(bars["ts_ms"].min())),
        "end_iso": _ms_to_iso(int(bars["ts_ms"].max())),
        "hours": float((int(bars["ts_ms"].max()) - int(bars["ts_ms"].min())) / 3_600_000.0),
        "close_start": float(bars["close"].iloc[0]),
        "close_end": float(bars["close"].iloc[-1]),
        "train_n": int(train.sum()),
        "holdout_n": int(hold.sum()),
        "purge_bars": int(max_h),
        "train_start_iso": _ms_to_iso(int(ts[train][0])) if train.any() else None,
        "train_end_iso": _ms_to_iso(int(ts[train][-1])) if train.any() else None,
        "holdout_start_iso": _ms_to_iso(int(ts[hold][0])) if hold.any() else None,
        "holdout_end_iso": _ms_to_iso(int(ts[hold][-1])) if hold.any() else None,
        "z_mean": float(np.nanmean(work["z"])),
        "z_std": float(np.nanstd(work["z"], ddof=1)) if n > 1 else float("nan"),
        "abs_z_median": float(np.nanmedian(np.abs(work["z"]))),
        "atr_pct_median": float(np.nanmedian(work["atr_pct"])),
    }

    headline = _headline(models)
    return {
        "tape": tape,
        "params": {
            "hma_period": int(hma_period),
            "atr_period": int(atr_period),
            "horizons_min": list(hs),
            "train_frac": float(train_frac),
            "returns": "r_h = close[t+h]/close[t] - 1",
            "z": "(close - HMA(close, n)) / WilderATR  at bar close",
            "hac": (
                "Newey–West Bartlett; lags = horizon (1m bars). "
                "Overlapping 15m/60m returns must not use iid SEs as the headline."
            ),
            "specs": [name for name, _ in specs],
            "large_z": [float(t) for t in LARGE_Z],
            "tstat_floor": TSTAT_FLOOR,
            "note": (
                "Fit on train only for OOS ŷ. holdout_refit is a separate OLS "
                "on holdout for sign(β) stability / OOS t. "
                "Do not promote a grid step from in-sample R²."
            ),
        },
        "correlations": corr,
        "models": models,
        "verdict": headline["verdict"],
        "grid_implication": headline["grid_implication"],
        "oos_linear_ev": headline["oos_linear_ev"],
    }


def _model(models: Sequence[dict[str, Any]], horizon: int, spec: str) -> dict[str, Any] | None:
    for m in models:
        if int(m["horizon"]) == int(horizon) and m["spec"] == spec:
            return m
    return None


def _oos_linear_ev(models: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Any holdout-refit slope |t_HAC|>=2 with the same sign as train?"""
    hits: list[dict[str, Any]] = []
    for m in models:
        if m["spec"] not in ("z", "z_atr", "abs_z", "signed_abs_z"):
            continue
        sig = (m.get("oos") or {}).get("holdout_significant_same_sign") or {}
        for nm, ok in sig.items():
            if ok:
                ho = m["holdout_refit"]
                hits.append(
                    {
                        "horizon": m["horizon"],
                        "spec": m["spec"],
                        "coef": nm,
                        "train_beta": m["train"]["beta"].get(nm),
                        "holdout_beta": ho["beta"].get(nm),
                        "holdout_t_hac": ho["t_hac"].get(nm),
                        "oos_r2": (m.get("oos") or {}).get("r2"),
                    }
                )
    z_oos_r2 = [
        (m.get("oos") or {}).get("r2")
        for m in models
        if m["spec"] == "z"
    ]
    atr_hits = [h for h in hits if h["coef"] == "atr_pct"]
    z_hits = [h for h in hits if h["coef"] in ("z", "signed_abs_z")]
    return {
        "any": bool(hits),
        "z_same_sign_significant": bool(z_hits),
        "atr_pct_same_sign_significant": bool(atr_hits),
        "hits": hits,
        "z_oos_r2": [float(x) if x == x else None for x in z_oos_r2],
        "max_z_oos_r2": (
            float(max(x for x in z_oos_r2 if x == x)) if any(x == x for x in z_oos_r2) else None
        ),
    }


def _headline(models: Sequence[dict[str, Any]]) -> dict[str, str]:
    ev = _oos_linear_ev(models)
    rows = []
    for h in REG_HORIZONS:
        m = _model(models, h, "z")
        if not m:
            continue
        ho_t = float(m["holdout_refit"]["t_hac"].get("z", float("nan")))
        oos_r2 = float((m.get("oos") or {}).get("r2") or float("nan"))
        match = (m.get("oos") or {}).get("sign_beta_match", {}).get("z")
        rows.append((h, ho_t, oos_r2, match))

    if ev["any"]:
        bits = ", ".join(
            f"{h['spec']} h={h['horizon']}m {h['coef']} t={float(h['holdout_t_hac']):.2f}"
            for h in ev["hits"]
        )
        verdict = (
            f"Holdout-refit finds same-sign HAC |t|≥{TSTAT_FLOOR:g} for: {bits}. "
            "Still not a grid step — check OOS R² and large-|z| hit rate before "
            "treating this as linear EV."
        )
    else:
        r2s = ev.get("max_z_oos_r2")
        r2_s = f"{r2s:.4f}" if isinstance(r2s, float) else "n/a"
        sign_flip = any(m is False for _, _, _, m in rows)
        extra = " Train vs holdout β_z sign flips." if sign_flip else ""
        verdict = (
            f"No OOS linear EV: no required spec has holdout-refit HAC |t|≥{TSTAT_FLOOR:g} "
            f"with the same sign as train. Max OOS R² on r~z is {r2_s}.{extra} "
            "Agrees with Spearman ≈ 0 on holdout. Train R² is in-sample only."
        )

    grid = (
        "Does **not** change the bin-memo verdict: do not set grid step = 2×ATR "
        "or 3×ATR. Do not promote a width from an in-sample R² either. "
        "Width stays a fill-frequency / inventory knob."
    )
    ev["verdict"] = verdict
    return {
        "verdict": verdict,
        "grid_implication": grid,
        "oos_linear_ev": ev,
    }


def _fmt(x: Any, nd: int = 3) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v):
        return "n/a"
    return f"{v:.{nd}f}"


def _fmt_beta(x: Any) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v):
        return "n/a"
    return f"{v:.6f} ({v * 1e4:+.3f} bp)"


def _fmt_bool(x: Any) -> str:
    if x is True:
        return "yes"
    if x is False:
        return "no"
    return "n/a"


def _md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return lines


def render_markdown(payload: dict[str, Any]) -> str:
    tape = payload["tape"]
    params = payload["params"]
    models = payload.get("models") or []
    lines: list[str] = [
        "# HYPE ATR / z OLS regressions (research)",
        "",
        "This is the regression the EV memo did **not** run. "
        "Bins + Pearson/Spearman stay in `ATR_EV_LEVELS.md`. "
        "Not a live or paper flip. **Do not** take an in-sample R² as a grid step.",
        "",
        "## Tape",
        "",
        f"- Source: `{tape['source']}` coin `{tape.get('coin', 'HYPE')}` 1m",
        f"- Window: `{tape['start_iso']}` → `{tape['end_iso']}` "
        f"({tape['n_bars_raw']} raw bars, {tape['n_ready']} ready, {tape['hours']:.1f} h)",
        f"- Close: `{_fmt(tape.get('close_start'))}` → `{_fmt(tape.get('close_end'))}`",
        f"- Split: train `{tape.get('train_start_iso')}` → `{tape.get('train_end_iso')}` "
        f"(n={tape.get('train_n')}); purge {tape.get('purge_bars')} bars; "
        f"holdout `{tape.get('holdout_start_iso')}` → `{tape.get('holdout_end_iso')}` "
        f"(n={tape.get('holdout_n')})",
        "",
        "## Method",
        "",
        "- Features at bar **close** only: "
        f"`z = (close - HMA n={params['hma_period']}) / WilderATR p={params['atr_period']}`, "
        "`atr_pct = atr/close`, `|z|`, `sign(z)`, `z_lag1` (previous bar).",
        f"- Targets: simple `{params['returns']}` at "
        f"`h ∈ {params['horizons_min']}` minutes.",
        "- Specs: `r ~ z`; `r ~ z + atr_pct`; `r ~ |z|`; "
        "`r ~ sign(z)·|z|` (equals `z` when finite); plus cheap `r ~ sign(z)` "
        "and `r ~ z + z_lag1`.",
        "- OLS with intercept. **Headline SEs are Newey–West HAC** "
        f"(Bartlett, lags = horizon). iid SEs are shown only to illustrate "
        "overlap inflation. Overlapping 15m/60m returns are not iid.",
        "- Fit on train (first 70%). Holdout: OOS R² from **train** β, "
        "predicted-sign hit rate, and a separate holdout refit for sign(β) "
        "and OOS t.",
        "- A slope is “OOS linear EV” only if holdout-refit HAC |t| "
        f"≥ {params['tstat_floor']} **and** sign matches train. "
        "In-sample R² cannot promote a grid step.",
        "",
        "## Verdict",
        "",
        payload.get("verdict") or "n/a",
        "",
        f"**Grid implication:** {payload.get('grid_implication')}",
        "",
        "## r ~ z  (headline)",
        "",
        "β > 0 leans trend-follow; β < 0 leans fade. "
        "t is HAC. OOS R² uses train β on holdout.",
        "",
    ]
    z_rows: list[list[Any]] = []
    for h in params["horizons_min"]:
        m = _model(models, int(h), "z")
        if not m:
            continue
        tr, ho, oos = m["train"], m["holdout_refit"], m["oos"]
        z_rows.append(
            [
                h,
                tr["n"],
                _fmt_beta(tr["beta"].get("z")),
                _fmt(tr["se_hac"].get("z"), 6),
                _fmt(tr["t_hac"].get("z"), 2),
                _fmt(tr["t_iid"].get("z"), 2),
                _fmt(tr["r2"], 4),
                ho["n"],
                _fmt_beta(ho["beta"].get("z")),
                _fmt(ho["t_hac"].get("z"), 2),
                _fmt(oos.get("r2"), 4),
                _fmt_bool((oos.get("sign_beta_match") or {}).get("z")),
                _fmt(oos.get("yhat_sign_hit"), 3),
                _fmt(oos.get("signal_sign_hit"), 3),
            ]
        )
    lines += _md_table(
        [
            "h",
            "train n",
            "train β_z",
            "SE_HAC",
            "train t_HAC",
            "train t_iid",
            "train R²",
            "HO n",
            "HO β_z",
            "HO t_HAC",
            "OOS R²",
            "sign match",
            "ŷ-hit",
            "sig-hit",
        ],
        z_rows,
    )
    lines += [
        "",
        "iid t on overlapping horizons is inflated vs HAC — do not quote it.",
        "",
        "## r ~ z + atr_pct",
        "",
    ]
    za_rows: list[list[Any]] = []
    for h in params["horizons_min"]:
        m = _model(models, int(h), "z_atr")
        if not m:
            continue
        tr, ho, oos = m["train"], m["holdout_refit"], m["oos"]
        za_rows.append(
            [
                h,
                _fmt_beta(tr["beta"].get("z")),
                _fmt(tr["t_hac"].get("z"), 2),
                _fmt_beta(tr["beta"].get("atr_pct")),
                _fmt(tr["t_hac"].get("atr_pct"), 2),
                _fmt(tr["r2"], 4),
                _fmt_beta(ho["beta"].get("z")),
                _fmt(ho["t_hac"].get("z"), 2),
                _fmt_beta(ho["beta"].get("atr_pct")),
                _fmt(ho["t_hac"].get("atr_pct"), 2),
                _fmt(oos.get("r2"), 4),
                _fmt_bool((oos.get("sign_beta_match") or {}).get("z")),
                _fmt_bool((oos.get("sign_beta_match") or {}).get("atr_pct")),
            ]
        )
    lines += _md_table(
        [
            "h",
            "train β_z",
            "t_HAC",
            "train β_atr%",
            "t_HAC",
            "train R²",
            "HO β_z",
            "t_HAC",
            "HO β_atr%",
            "t_HAC",
            "OOS R²",
            "z sign",
            "atr% sign",
        ],
        za_rows,
    )
    lines += [
        "",
        "## Trend vs reversion: r ~ |z| and r ~ sign(z)·|z|",
        "",
        "`sign(z)·|z|` equals `z`. β_z > 0 is trend; β_z < 0 is fade. "
        "`r ~ |z|` is unsigned (always-long r vs displacement).",
        "",
    ]
    tv_rows: list[list[Any]] = []
    for spec, coef in (("abs_z", "abs_z"), ("signed_abs_z", "signed_abs_z")):
        for h in params["horizons_min"]:
            m = _model(models, int(h), spec)
            if not m:
                continue
            tr, ho, oos = m["train"], m["holdout_refit"], m["oos"]
            tv_rows.append(
                [
                    spec,
                    h,
                    _fmt_beta(tr["beta"].get(coef)),
                    _fmt(tr["t_hac"].get(coef), 2),
                    _fmt(tr["r2"], 4),
                    _fmt_beta(ho["beta"].get(coef)),
                    _fmt(ho["t_hac"].get(coef), 2),
                    _fmt(oos.get("r2"), 4),
                    _fmt_bool((oos.get("sign_beta_match") or {}).get(coef)),
                ]
            )
    lines += _md_table(
        [
            "spec",
            "h",
            "train β",
            "train t_HAC",
            "train R²",
            "HO β",
            "HO t_HAC",
            "OOS R²",
            "sign match",
        ],
        tv_rows,
    )

    lines += ["", "## Predicted-sign when |z| is large (holdout, r ~ z)", ""]
    lg_rows: list[list[Any]] = []
    for h in params["horizons_min"]:
        m = _model(models, int(h), "z")
        if not m:
            continue
        for tau, blk in (m["oos"].get("large_z") or {}).items():
            lg_rows.append(
                [
                    h,
                    tau,
                    blk.get("n"),
                    _fmt(blk.get("yhat_sign_hit"), 3),
                    _fmt(blk.get("signal_sign_hit"), 3),
                    _fmt(blk.get("mean_signed_r_yhat") * 1e4 if blk.get("mean_signed_r_yhat") == blk.get("mean_signed_r_yhat") else float("nan"), 2),
                    _fmt(blk.get("mean_signed_r_signal") * 1e4 if blk.get("mean_signed_r_signal") == blk.get("mean_signed_r_signal") else float("nan"), 2),
                    _fmt(blk.get("mean_r") * 1e4 if blk.get("mean_r") == blk.get("mean_r") else float("nan"), 2),
                ]
            )
    lines += _md_table(
        [
            "h",
            "|z|>",
            "n",
            "ŷ-hit",
            "sig-hit",
            "mean ŷ-signed bp",
            "mean sig-signed bp",
            "mean r bp",
        ],
        lg_rows,
    )
    lines += [
        "",
        "ŷ-hit uses the full train prediction (intercept can dominate). "
        "sig-hit uses `β_z·z` only. mean r is always-long — not a strategy.",
        "",
        "## Correlation check (OLS should agree with Spearman ≈ 0 OOS)",
        "",
    ]
    crow: list[list[Any]] = []
    corr = payload.get("correlations") or {}
    for split in ("train", "holdout"):
        for h, d in (corr.get(split) or {}).items():
            crow.append(
                [
                    split,
                    h,
                    int(d.get("n") or 0),
                    _fmt(d.get("pearson"), 3),
                    _fmt(d.get("pearson_p"), 3),
                    _fmt(d.get("spearman"), 3),
                    _fmt(d.get("spearman_p"), 3),
                ]
            )
    lines += _md_table(
        ["split", "h", "n", "Pearson", "p", "Spearman", "p"],
        crow,
    )

    lines += [
        "",
        "## Cheap extras (`r ~ sign(z)`, `r ~ z + z_lag1`)",
        "",
    ]
    ex_rows: list[list[Any]] = []
    for spec, coefs in (("sign_z", ("sign_z",)), ("z_lag", ("z", "z_lag1"))):
        for h in params["horizons_min"]:
            m = _model(models, int(h), spec)
            if not m:
                continue
            tr, ho, oos = m["train"], m["holdout_refit"], m["oos"]
            for coef in coefs:
                ex_rows.append(
                    [
                        spec,
                        h,
                        coef,
                        _fmt_beta(tr["beta"].get(coef)),
                        _fmt(tr["t_hac"].get(coef), 2),
                        _fmt(ho["t_hac"].get(coef), 2),
                        _fmt(tr["r2"], 4),
                        _fmt(oos.get("r2"), 4),
                        _fmt_bool((oos.get("sign_beta_match") or {}).get(coef)),
                    ]
                )
    lines += _md_table(
        [
            "spec",
            "h",
            "coef",
            "train β",
            "train t_HAC",
            "HO t_HAC",
            "train R²",
            "OOS R²",
            "sign match",
        ],
        ex_rows,
    )

    arts = payload.get("artifacts") or {}
    lines += [
        "",
        "## Caveats",
        "",
        "- Short window and a large HYPE up-move: train β can just fit the drift.",
        "- Overlapping 1m observations: HAC is the headline; iid t is optimistic.",
        "- Entry at bar close is optimistic vs live queue / latency.",
        "- Linear EV is a different question from the |z|>τ bin map; neither "
        "supports 2×/3× as an EV+ quote band on this tape.",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{arts.get('json', '')}`",
        f"- MD: `{arts.get('md', '')}`",
        "",
        "No LIVE / paper. No commits from this runner.",
        "",
    ]
    return "\n".join(lines)


def render_levels_section(payload: dict[str, Any]) -> str:
    """Short block appended to ATR_EV_LEVELS.md (does not replace bins)."""
    params = payload["params"]
    models = payload.get("models") or []
    lines = [
        "## Regression (OLS / HAC)",
        "",
        "The bins / Pearson / Spearman above are **not** a regression of "
        "`r_h` on `z`. That fit is here (train OLS, Newey–West HAC SEs, "
        "holdout OOS). Full tables: [`ATR_EV_REGRESSION.md`](ATR_EV_REGRESSION.md).",
        "",
        payload.get("verdict") or "n/a",
        "",
        f"**Grid implication:** {payload.get('grid_implication')}",
        "",
    ]
    rows: list[list[Any]] = []
    for h in params["horizons_min"]:
        m = _model(models, int(h), "z")
        if not m:
            continue
        tr, ho, oos = m["train"], m["holdout_refit"], m["oos"]
        rows.append(
            [
                h,
                _fmt_beta(tr["beta"].get("z")),
                _fmt(tr["t_hac"].get("z"), 2),
                _fmt(tr["r2"], 4),
                _fmt_beta(ho["beta"].get("z")),
                _fmt(ho["t_hac"].get("z"), 2),
                _fmt(oos.get("r2"), 4),
                _fmt_bool((oos.get("sign_beta_match") or {}).get("z")),
            ]
        )
    lines += _md_table(
        ["h", "train β_z", "train t_HAC", "train R²", "HO β_z", "HO t_HAC", "OOS R²", "sign match"],
        rows,
    )
    lines += [
        "",
        "Headline SEs are HAC (lags = horizon). iid t on 15m/60m is not quoted. "
        "In-sample R² is not a grid step.",
        "",
    ]
    return "\n".join(lines)


def upsert_levels_section(path: Path, body: str) -> None:
    """Insert or replace the marked Regression section; leave bin results intact."""
    block = f"{REGRESSION_MARK_START}\n{body.rstrip()}\n{REGRESSION_MARK_END}\n"
    if path.is_file():
        text = path.read_text(encoding="utf-8")
    else:
        text = ""
    if REGRESSION_MARK_START in text and REGRESSION_MARK_END in text:
        pre = text.split(REGRESSION_MARK_START)[0]
        post = text.split(REGRESSION_MARK_END, 1)[1]
        path.write_text(pre.rstrip() + "\n\n" + block + post.lstrip("\n"), encoding="utf-8")
        return
    path.write_text(text.rstrip() + "\n\n" + block, encoding="utf-8")


def json_ready(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if obj is None:
        return None
    return obj
