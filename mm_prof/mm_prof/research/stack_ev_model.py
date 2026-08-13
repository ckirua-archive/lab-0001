"""Stage 2b: model-based stack-close EV study (tune window only).

Protocol
--------
* Load Stage 1 parquet with Polars; **never** use holdout rows for fit,
  margin selection, calibration, or reporting.
* Config: ``ratio_threshold=2.0``, ``min_stack_length=3``, then aggregate to
  one row per ``(bar_index, direction)`` keeping the stack with max
  ``ratio_max`` (keeps ~4.4k rows vs ~697k raw stacks / ~291 per bar).
* Standardize features on the **train fold only**; Ridge predicts gross
  ``fade_ret_1h``; optional L2 logistic predicts ``fade_net_1h_{cost}bps > 0``.
* Trade when ``predicted_gross > cost_frac + margin`` (ridge) or
  ``P(win) > p_threshold`` (logistic). Margin / threshold tuned on train
  only (last train segment with 2h embargo).
* Purged expanding walk-forward: 3 folds, **2h embargo** before each test
  window (covers 2h label overlap).

No pandas; no trees/boosting. sklearn Ridge / LogisticRegression + NumPy.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mm_prof.research.stack_ev_dataset import FEATURE_COLUMNS

US_HOUR = 3_600_000_000
EMBARGO_US = 2 * US_HOUR
LABEL_HORIZON_US = 2 * US_HOUR  # longest label path; matches embargo
# Absolute holdout cut (2026-07-11 UTC); same constant as Stage 2a.
HOLDOUT_CUT_US = 1_783_728_000_000_000

DEFAULT_RATIO_THRESHOLD = 2.0
DEFAULT_MIN_STACK_LENGTH = 3
DEFAULT_N_FOLDS = 3
DEFAULT_COSTS_BPS: tuple[float, ...] = (2.0, 4.0, 8.0)
PRIMARY_COST_BPS = 8.0
TARGET_GROSS = "fade_ret_1h"
HOLDING_HORIZON = "1h"

# Stationary / relative features only (drop absolute price levels).
MODEL_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    c
    for c in FEATURE_COLUMNS
    if c
    not in {
        "price_low",
        "price_high",
        "bar_low",
        "bar_high",
        "mid_close",
    }
)

# Margin grid in return units (bps → frac).
DEFAULT_MARGIN_BPS: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0)
DEFAULT_P_THRESHOLDS: tuple[float, ...] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
MIN_TRAIN_TRADES = 30
MIN_OOS_TRADES_REPORT = 5
RIDGE_ALPHA = 10.0
LOGISTIC_C = 0.1


@dataclass(frozen=True)
class FoldBounds:
    fold: int
    train_start_us: int
    train_end_us: int  # exclusive of embargo; last usable train event_ts < this
    test_start_us: int
    test_end_us: int


def load_tune_frame(
    path: Path | str,
    *,
    ratio_threshold: float = DEFAULT_RATIO_THRESHOLD,
    min_stack_length: int = DEFAULT_MIN_STACK_LENGTH,
    holdout_cut_us: int | None = None,
) -> dict[str, np.ndarray]:
    """Load parquet → NumPy columns; tune-only + config filter + bar aggregate."""
    import polars as pl

    path = Path(path)
    cols = list(
        dict.fromkeys(
            [
                "ratio_threshold",
                "min_stack_length",
                "is_holdout",
                "event_ts",
                "bar_index",
                *MODEL_FEATURE_COLUMNS,
                TARGET_GROSS,
                *(f"fade_net_{HOLDING_HORIZON}_{int(c)}bps" for c in DEFAULT_COSTS_BPS),
            ]
        )
    )
    df = pl.read_parquet(path, columns=cols)

    df = df.filter(
        (pl.col("ratio_threshold") == float(ratio_threshold))
        & (pl.col("min_stack_length") == int(min_stack_length))
        & (~pl.col("is_holdout"))
    )
    if holdout_cut_us is not None:
        df = df.filter(pl.col("event_ts") < int(holdout_cut_us))

    # Aggregate: max ratio_max per (bar_index, direction).
    df = df.sort("ratio_max", descending=True).unique(
        subset=["bar_index", "direction"], keep="first"
    )
    df = df.sort("event_ts")
    out: dict[str, np.ndarray] = {}
    for name in df.columns:
        s = df[name]
        if s.dtype == pl.Boolean:
            out[name] = s.to_numpy().astype(np.bool_)
        else:
            out[name] = s.to_numpy()
    return out


def purged_expanding_folds(
    event_ts: np.ndarray,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    embargo_us: int = EMBARGO_US,
) -> list[FoldBounds]:
    """Expanding purged folds: train = [t0, test_start - embargo), test = fold block.

    Tune span is split into ``n_folds + 1`` equal time blocks; fold ``i`` uses
    blocks ``0..i`` as the train pool (minus embargo) and block ``i+1`` as test.
    """
    ts = np.asarray(event_ts, dtype=np.int64)
    if ts.size == 0:
        return []
    t0 = int(ts.min())
    t1 = int(ts.max()) + 1
    n_blocks = int(n_folds) + 1
    # n_folds+1 blocks require n_folds+2 edges.
    edges = np.linspace(t0, t1, n_blocks + 1, dtype=np.int64)
    folds: list[FoldBounds] = []
    for i in range(n_folds):
        test_start = int(edges[i + 1])
        test_end = int(edges[i + 2])
        train_start = int(edges[0])
        train_end = test_start - int(embargo_us)  # exclusive upper for train
        if train_end <= train_start:
            continue
        if test_end <= test_start:
            continue
        folds.append(
            FoldBounds(
                fold=i,
                train_start_us=train_start,
                train_end_us=train_end,
                test_start_us=test_start,
                test_end_us=test_end,
            )
        )
    return folds


def fold_masks(
    event_ts: np.ndarray,
    fold: FoldBounds,
    *,
    label_horizon_us: int = LABEL_HORIZON_US,
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean train / test masks with purge: drop train rows whose label window
    overlaps the test start (``event_ts + label_horizon > test_start``).
    """
    ts = np.asarray(event_ts, dtype=np.int64)
    test = (ts >= fold.test_start_us) & (ts < fold.test_end_us)
    # Train: before embargo cut, and purge label overlap into test.
    train = (
        (ts >= fold.train_start_us)
        & (ts < fold.train_end_us)
        & (ts + int(label_horizon_us) <= fold.test_start_us)
    )
    return train, test


def _finite_rows(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.isfinite(X).all(axis=1) & np.isfinite(y)


class Standardizer:
    """Column-wise z-score; fit on train only. Never call fit on test."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.n_fit_: int = 0

    def fit(self, X: np.ndarray) -> Standardizer:
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        std = np.where(std < 1e-12, 1.0, std)
        self.std_ = std
        self.n_fit_ = int(X.shape[0])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer not fitted")
        X = np.asarray(X, dtype=np.float64)
        out = (X - self.mean_) / self.std_
        return np.where(np.isfinite(out), out, 0.0)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def fit_ridge(
    X: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float = RIDGE_ALPHA,
) -> Any:
    from sklearn.linear_model import Ridge

    model = Ridge(alpha=float(alpha), fit_intercept=True)
    model.fit(X, y)
    return model


def fit_logistic(
    X: np.ndarray,
    y_bin: np.ndarray,
    *,
    C: float = LOGISTIC_C,
) -> Any:
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(
        C=float(C),
        solver="lbfgs",
        max_iter=2000,
        fit_intercept=True,
    )
    model.fit(X, y_bin)
    return model


def _trade_stats(rets: np.ndarray) -> dict[str, float]:
    r = np.asarray(rets, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = int(r.size)
    if n == 0:
        return {
            "n_trades": 0,
            "mean_net": float("nan"),
            "total_pnl": 0.0,
            "std": float("nan"),
            "sharpe_like": float("nan"),
            "hit_rate": float("nan"),
        }
    mean = float(np.mean(r))
    std = float(np.std(r))
    sharpe = float(mean / std * np.sqrt(n)) if std > 1e-15 else float("nan")
    return {
        "n_trades": n,
        "mean_net": mean,
        "total_pnl": float(np.sum(r)),
        "std": std,
        "sharpe_like": sharpe,
        "hit_rate": float(np.mean(r > 0)),
    }


def select_margin_bps(
    pred_gross: np.ndarray,
    realized_net: np.ndarray,
    cost_bps: float,
    margin_grid_bps: Sequence[float],
    *,
    min_trades: int = MIN_TRAIN_TRADES,
) -> float:
    """Pick margin (bps) maximizing mean net EV on the selection set."""
    cost_frac = float(cost_bps) * 1e-4
    best_m = float(margin_grid_bps[0])
    best_score = -np.inf
    for m_bps in margin_grid_bps:
        thr = cost_frac + float(m_bps) * 1e-4
        take = pred_gross > thr
        n = int(take.sum())
        if n < min_trades:
            continue
        score = float(np.mean(realized_net[take]))
        if score > best_score:
            best_score = score
            best_m = float(m_bps)
    return best_m


def select_p_threshold(
    p_win: np.ndarray,
    realized_net: np.ndarray,
    thresholds: Sequence[float],
    *,
    min_trades: int = MIN_TRAIN_TRADES,
) -> float:
    best_p = float(thresholds[0])
    best_score = -np.inf
    for thr in thresholds:
        take = p_win >= float(thr)
        n = int(take.sum())
        if n < min_trades:
            continue
        score = float(np.mean(realized_net[take]))
        if score > best_score:
            best_score = score
            best_p = float(thr)
    return best_p


def calibration_bins(
    pred: np.ndarray,
    realized: np.ndarray,
    *,
    n_bins: int = 5,
) -> list[dict[str, float]]:
    """Equal-count bins of predicted vs mean realized (gross or net)."""
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(realized, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(r)
    p, r = p[m], r[m]
    if p.size < n_bins:
        return []
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(p, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf
    out: list[dict[str, float]] = []
    for i in range(n_bins):
        sel = (p > edges[i]) & (p <= edges[i + 1]) if i else (p <= edges[i + 1])
        if i == 0:
            sel = p <= edges[1]
        else:
            sel = (p > edges[i]) & (p <= edges[i + 1])
        if not np.any(sel):
            continue
        out.append(
            {
                "bin": i,
                "n": int(sel.sum()),
                "pred_mean": float(np.mean(p[sel])),
                "realized_mean": float(np.mean(r[sel])),
            }
        )
    return out


def _sel_split_for_margin(
    ts: np.ndarray,
    train_mask: np.ndarray,
    *,
    embargo_us: int = EMBARGO_US,
    frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Split train into fit / margin-selection with embargo between them."""
    idx = np.where(train_mask)[0]
    if idx.size < 40:
        return train_mask, train_mask
    ts_tr = ts[idx]
    cut = np.quantile(ts_tr.astype(np.float64), 1.0 - frac)
    cut_i = int(cut)
    fit = train_mask & (ts < cut_i - int(embargo_us))
    sel = train_mask & (ts >= cut_i)
    if fit.sum() < 20 or sel.sum() < 20:
        return train_mask, train_mask
    return fit, sel


def run_fold_ridge(
    cols: dict[str, np.ndarray],
    fold: FoldBounds,
    feature_names: Sequence[str],
    *,
    cost_bps: float = PRIMARY_COST_BPS,
    alpha: float = RIDGE_ALPHA,
    margin_grid_bps: Sequence[float] = DEFAULT_MARGIN_BPS,
) -> dict[str, Any]:
    ts = np.asarray(cols["event_ts"], dtype=np.int64)
    train_m, test_m = fold_masks(ts, fold)
    X_all = np.column_stack([np.asarray(cols[c], dtype=np.float64) for c in feature_names])
    y_gross = np.asarray(cols[TARGET_GROSS], dtype=np.float64)
    net_key = f"fade_net_{HOLDING_HORIZON}_{int(cost_bps)}bps"
    y_net = np.asarray(cols[net_key], dtype=np.float64)

    fit_m, sel_m = _sel_split_for_margin(ts, train_m)
    ok_fit = fit_m & _finite_rows(X_all, y_gross)
    scaler = Standardizer().fit(X_all[ok_fit])
    model = fit_ridge(scaler.transform(X_all[ok_fit]), y_gross[ok_fit], alpha=alpha)

    # Margin on selection segment (or full train if tiny).
    ok_sel = sel_m & _finite_rows(X_all, y_net)
    pred_sel = model.predict(scaler.transform(X_all[ok_sel]))
    margin_bps = select_margin_bps(
        pred_sel, y_net[ok_sel], cost_bps, margin_grid_bps
    )

    ok_te = test_m & _finite_rows(X_all, y_net)
    pred_te = model.predict(scaler.transform(X_all[ok_te]))
    thr = float(cost_bps) * 1e-4 + margin_bps * 1e-4
    take = pred_te > thr
    stats_by_cost: dict[str, Any] = {}
    for c in DEFAULT_COSTS_BPS:
        nk = f"fade_net_{HOLDING_HORIZON}_{int(c)}bps"
        rets = np.asarray(cols[nk], dtype=np.float64)[ok_te][take]
        stats_by_cost[f"{int(c)}bps"] = _trade_stats(rets)

    coef = {name: float(w) for name, w in zip(feature_names, model.coef_.ravel())}
    cal = calibration_bins(pred_te, y_gross[ok_te])
    return {
        "fold": fold.fold,
        "model_type": "ridge",
        "n_train_fit": int(ok_fit.sum()),
        "n_train_sel": int(ok_sel.sum()),
        "n_test": int(ok_te.sum()),
        "n_traded": int(take.sum()),
        "margin_bps": margin_bps,
        "threshold_frac": thr,
        "coefficients": coef,
        "intercept": float(model.intercept_),
        "oos_by_cost": stats_by_cost,
        "calibration": cal,
        "scaler_n_fit": scaler.n_fit_,
        "bounds": {
            "train_start_us": fold.train_start_us,
            "train_end_us": fold.train_end_us,
            "test_start_us": fold.test_start_us,
            "test_end_us": fold.test_end_us,
        },
    }


def run_fold_logistic(
    cols: dict[str, np.ndarray],
    fold: FoldBounds,
    feature_names: Sequence[str],
    *,
    cost_bps: float = PRIMARY_COST_BPS,
    C: float = LOGISTIC_C,
    p_grid: Sequence[float] = DEFAULT_P_THRESHOLDS,
) -> dict[str, Any]:
    ts = np.asarray(cols["event_ts"], dtype=np.int64)
    train_m, test_m = fold_masks(ts, fold)
    X_all = np.column_stack([np.asarray(cols[c], dtype=np.float64) for c in feature_names])
    net_key = f"fade_net_{HOLDING_HORIZON}_{int(cost_bps)}bps"
    y_net = np.asarray(cols[net_key], dtype=np.float64)
    y_bin = (y_net > 0.0).astype(np.int64)

    fit_m, sel_m = _sel_split_for_margin(ts, train_m)
    ok_fit = fit_m & _finite_rows(X_all, y_net)
    # Need both classes
    if np.unique(y_bin[ok_fit]).size < 2:
        return {
            "fold": fold.fold,
            "model_type": "logistic",
            "error": "single_class_train",
            "oos_by_cost": {
                f"{int(c)}bps": _trade_stats(np.array([])) for c in DEFAULT_COSTS_BPS
            },
            "n_traded": 0,
            "p_threshold": float(p_grid[0]),
            "coefficients": {},
            "calibration": [],
        }

    scaler = Standardizer().fit(X_all[ok_fit])
    model = fit_logistic(scaler.transform(X_all[ok_fit]), y_bin[ok_fit], C=C)

    ok_sel = sel_m & _finite_rows(X_all, y_net)
    p_sel = model.predict_proba(scaler.transform(X_all[ok_sel]))[:, 1]
    p_thr = select_p_threshold(p_sel, y_net[ok_sel], p_grid)

    ok_te = test_m & _finite_rows(X_all, y_net)
    p_te = model.predict_proba(scaler.transform(X_all[ok_te]))[:, 1]
    take = p_te >= p_thr
    stats_by_cost: dict[str, Any] = {}
    for c in DEFAULT_COSTS_BPS:
        nk = f"fade_net_{HOLDING_HORIZON}_{int(c)}bps"
        rets = np.asarray(cols[nk], dtype=np.float64)[ok_te][take]
        stats_by_cost[f"{int(c)}bps"] = _trade_stats(rets)

    coef = {name: float(w) for name, w in zip(feature_names, model.coef_.ravel())}
    cal = calibration_bins(p_te, y_net[ok_te])
    return {
        "fold": fold.fold,
        "model_type": "logistic",
        "n_train_fit": int(ok_fit.sum()),
        "n_train_sel": int(ok_sel.sum()),
        "n_test": int(ok_te.sum()),
        "n_traded": int(take.sum()),
        "p_threshold": p_thr,
        "coefficients": coef,
        "intercept": float(model.intercept_[0]),
        "oos_by_cost": stats_by_cost,
        "calibration": cal,
        "scaler_n_fit": scaler.n_fit_,
        "bounds": {
            "train_start_us": fold.train_start_us,
            "train_end_us": fold.train_end_us,
            "test_start_us": fold.test_start_us,
            "test_end_us": fold.test_end_us,
        },
    }


def _mean_oos_net(fold_results: list[dict[str, Any]], cost_key: str = "8bps") -> float:
    means = []
    for fr in fold_results:
        st = fr.get("oos_by_cost", {}).get(cost_key, {})
        m = st.get("mean_net")
        n = st.get("n_trades", 0)
        if m is not None and np.isfinite(m) and n >= MIN_OOS_TRADES_REPORT:
            means.append(float(m))
    if not means:
        return float("nan")
    return float(np.mean(means))


def freeze_candidate(
    ridge_folds: list[dict[str, Any]],
    logistic_folds: list[dict[str, Any]],
    feature_names: Sequence[str],
    *,
    cost_bps: float = PRIMARY_COST_BPS,
) -> dict[str, Any]:
    """Choose frozen spec on tune OOS folds only. Kill if 8bps mean net ≤ 0."""
    ridge_mean = _mean_oos_net(ridge_folds, "8bps")
    log_mean = _mean_oos_net(logistic_folds, "8bps")

    use_ridge = True
    if np.isfinite(log_mean) and (not np.isfinite(ridge_mean) or log_mean > ridge_mean):
        use_ridge = False

    chosen_folds = ridge_folds if use_ridge else logistic_folds
    chosen_mean = ridge_mean if use_ridge else log_mean
    per_fold = []
    for fr in chosen_folds:
        st = fr.get("oos_by_cost", {}).get("8bps", {})
        per_fold.append(
            {
                "fold": fr.get("fold"),
                "mean_net": st.get("mean_net"),
                "n_trades": st.get("n_trades"),
                "total_pnl": st.get("total_pnl"),
                "sharpe_like": st.get("sharpe_like"),
            }
        )

    all_nonpos = all(
        (st.get("mean_net") is None)
        or (not np.isfinite(st.get("mean_net", float("nan"))))
        or float(st["mean_net"]) <= 0.0
        or int(st.get("n_trades", 0)) < MIN_OOS_TRADES_REPORT
        for st in (fr.get("oos_by_cost", {}).get("8bps", {}) for fr in chosen_folds)
    )
    kill = (not np.isfinite(chosen_mean)) or chosen_mean <= 0.0 or all_nonpos

    if use_ridge:
        margins = [float(fr["margin_bps"]) for fr in ridge_folds if "margin_bps" in fr]
        threshold_param = {
            "margin_bps": float(np.median(margins)) if margins else 0.0,
            "rule": "pred_gross > cost_frac + margin",
        }
        model_type = "ridge"
    else:
        ps = [float(fr["p_threshold"]) for fr in logistic_folds if "p_threshold" in fr]
        threshold_param = {
            "p_threshold": float(np.median(ps)) if ps else 0.55,
            "rule": "P(fade_net>0) >= p_threshold",
        }
        model_type = "logistic"

    # Average absolute coefficients across folds for interpretability.
    coef_acc: dict[str, list[float]] = {n: [] for n in feature_names}
    for fr in chosen_folds:
        for n, v in fr.get("coefficients", {}).items():
            if n in coef_acc:
                coef_acc[n].append(float(v))
    coef_mean = {
        n: float(np.mean(vs)) if vs else 0.0 for n, vs in coef_acc.items()
    }

    return {
        "status": "kill_no_trade" if kill else "candidate",
        "model_type": model_type if not kill else "no_trade",
        "features": list(feature_names),
        "target_gross": TARGET_GROSS,
        "holding_horizon": HOLDING_HORIZON,
        "cost_assumption_bps": float(cost_bps),
        "sizing": "unit_notional_1",
        "aggregation": "max_ratio_max_per_bar_index_direction",
        "config": {
            "ratio_threshold": DEFAULT_RATIO_THRESHOLD,
            "min_stack_length": DEFAULT_MIN_STACK_LENGTH,
        },
        "threshold": threshold_param if not kill else {"rule": "no_trade"},
        "ridge_alpha": RIDGE_ALPHA,
        "logistic_C": LOGISTIC_C,
        "mean_oos_net_8bps": chosen_mean,
        "ridge_mean_oos_net_8bps": ridge_mean,
        "logistic_mean_oos_net_8bps": log_mean,
        "per_fold_oos_8bps": per_fold,
        "mean_coefficients": coef_mean if not kill else {},
        "rationale": (
            "OOS mean net EV at 8 bps ≤ 0 (or insufficient trades) across tune folds; "
            "freeze no-trade."
            if kill
            else (
                f"Selected {model_type} on tune OOS mean net at 8 bps "
                f"({chosen_mean:.6g}); margin/threshold = median of fold selections."
            )
        ),
    }


def run_study(
    cols: dict[str, np.ndarray],
    *,
    feature_names: Sequence[str] = MODEL_FEATURE_COLUMNS,
    n_folds: int = DEFAULT_N_FOLDS,
    embargo_us: int = EMBARGO_US,
    cost_bps: float = PRIMARY_COST_BPS,
) -> dict[str, Any]:
    ts = np.asarray(cols["event_ts"], dtype=np.int64)
    folds = purged_expanding_folds(ts, n_folds=n_folds, embargo_us=embargo_us)
    ridge_folds = [
        run_fold_ridge(cols, f, feature_names, cost_bps=cost_bps) for f in folds
    ]
    logistic_folds = [
        run_fold_logistic(cols, f, feature_names, cost_bps=cost_bps) for f in folds
    ]
    candidate = freeze_candidate(
        ridge_folds, logistic_folds, feature_names, cost_bps=cost_bps
    )

    # Aggregate calibration from ridge (primary reporting) last fold + all folds.
    return {
        "protocol": {
            "tune_only": True,
            "holdout_used": False,
            "holdout_cut_us": HOLDOUT_CUT_US,
            "n_folds": n_folds,
            "embargo_us": int(embargo_us),
            "embargo_hours": int(embargo_us // US_HOUR),
            "label_horizon_us": LABEL_HORIZON_US,
            "aggregation": "filter ratio_threshold=2.0 min_stack_length=3; "
            "then max ratio_max per (bar_index, direction)",
            "n_rows_after_agg": int(ts.size),
            "event_ts_min": int(ts.min()) if ts.size else None,
            "event_ts_max": int(ts.max()) if ts.size else None,
            "features": list(feature_names),
            "models": ["ridge", "logistic"],
            "primary_cost_bps": float(cost_bps),
        },
        "folds_ridge": ridge_folds,
        "folds_logistic": logistic_folds,
        "summary_oos_net_8bps": {
            "ridge_per_fold": [
                fr.get("oos_by_cost", {}).get("8bps", {}) for fr in ridge_folds
            ],
            "logistic_per_fold": [
                fr.get("oos_by_cost", {}).get("8bps", {}) for fr in logistic_folds
            ],
            "ridge_mean": _mean_oos_net(ridge_folds, "8bps"),
            "logistic_mean": _mean_oos_net(logistic_folds, "8bps"),
        },
        "frozen_candidate": candidate,
    }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not np.isfinite(v):
            return None
        return v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None:
        return None
    return obj


def write_study_json(result: dict[str, Any], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(result), indent=2, sort_keys=False) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2b: model-based stack EV study")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/research/stack_ev_dataset.parquet"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/research/stack_ev_model.json"),
    )
    parser.add_argument("--ratio-threshold", type=float, default=DEFAULT_RATIO_THRESHOLD)
    parser.add_argument("--min-stack-length", type=int, default=DEFAULT_MIN_STACK_LENGTH)
    parser.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    args = parser.parse_args(list(argv) if argv is not None else None)

    print(
        f"loading {args.dataset} (tune-only, ratio={args.ratio_threshold}, "
        f"min_stack={args.min_stack_length}, agg=max ratio_max / bar+dir)...",
        flush=True,
    )
    cols = load_tune_frame(
        args.dataset,
        ratio_threshold=args.ratio_threshold,
        min_stack_length=args.min_stack_length,
        holdout_cut_us=HOLDOUT_CUT_US,
    )
    if "is_holdout" in cols and np.any(cols["is_holdout"]):
        raise RuntimeError("holdout rows leaked into tune frame")
    if np.any(np.asarray(cols["event_ts"], dtype=np.int64) >= HOLDOUT_CUT_US):
        raise RuntimeError("holdout event_ts leaked into tune frame")
    print(f"rows after filter+agg: {cols['event_ts'].shape[0]}", flush=True)

    result = run_study(cols, n_folds=args.n_folds)
    out = write_study_json(result, args.out)
    cand = result["frozen_candidate"]
    print(f"wrote {out}")
    print(
        "OOS mean net @8bps: ridge="
        f"{result['summary_oos_net_8bps']['ridge_mean']!r} "
        f"logistic={result['summary_oos_net_8bps']['logistic_mean']!r}"
    )
    for i, st in enumerate(result["summary_oos_net_8bps"]["ridge_per_fold"]):
        print(
            f"  ridge fold{i}: n={st.get('n_trades')} "
            f"mean_net={st.get('mean_net')} sharpe_like={st.get('sharpe_like')}"
        )
    print(f"frozen status={cand['status']} model={cand['model_type']}")
    print(cand["rationale"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
