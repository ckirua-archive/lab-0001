"""Train-only preprocessing + closed-form ridge for causal MM signal bakeoff.

Research-only. Artifact schema is owned jointly with ``ridge_signal_model.py``
(sim consumer). Emit ``schema_version: 1`` packs that ``load_ridge_model`` accepts.

Preprocessing (train-frozen)::

    1. median impute NaNs
    2. clip to train 0.5% / 99.5%
    3. z = (x - mean) / std
    4. y_hat = intercept + z · coef
    5. clip y_hat to ±cap_bps

Panel ``missing_*`` / ``binance_stale`` columns already act as missing flags.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ridge_signal_model import SCHEMA_VERSION, model_from_dict

CLIP_QUANTILES = (0.005, 0.995)
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
CAPS_BPS = (0.25, 0.5, 1.0, 2.0)
HORIZONS_S = (1, 5)
TARGET_BY_HORIZON = {1: "y_ret_1s_bps", 5: "y_ret_5s_bps"}
SIGN_ACC_FLOOR = 0.50
EPS_STD = 1e-12

FAMILY_FEATURES: dict[str, tuple[str, ...]] = {
    "local": (
        "microprice_disp_bps",
        "l1_imbalance",
        "spread_bps",
        "ret_1s_bps",
        "ret_3s_bps",
        "ret_10s_bps",
        "rv_bps",
        "range_bps",
        "risk_score",
        "ewma_sigma",
        "missing_sizes",
    ),
    "cartea_flow": (
        "mo_alpha",
        "flow_imbalance",
        "trade_intensity_1s",
        "trade_intensity_3s",
        "trade_intensity_10s",
        "missing_trades",
    ),
    "binance_basis": (
        "basis_bps",
        "basis_ewma_resid_bps",
        "binance_age_s",
        "binance_stale",
        "missing_binance",
    ),
}
FAMILY_FEATURES["local_flow"] = FAMILY_FEATURES["local"] + FAMILY_FEATURES["cartea_flow"]
FAMILY_FEATURES["local_binance"] = FAMILY_FEATURES["local"] + FAMILY_FEATURES["binance_basis"]
# Keep panel FEATURE_COLUMNS order for the "all" family (consumer contract).
FAMILY_FEATURES["all"] = (
    "microprice_disp_bps",
    "l1_imbalance",
    "spread_bps",
    "basis_bps",
    "basis_ewma_resid_bps",
    "binance_age_s",
    "binance_stale",
    "mo_alpha",
    "flow_imbalance",
    "ret_1s_bps",
    "ret_3s_bps",
    "ret_10s_bps",
    "trade_intensity_1s",
    "trade_intensity_3s",
    "trade_intensity_10s",
    "rv_bps",
    "range_bps",
    "risk_score",
    "ewma_sigma",
    "missing_binance",
    "missing_sizes",
    "missing_trades",
)

SINGLE_FAMILIES = ("local", "cartea_flow", "binance_basis")
ABLATION_FAMILIES = (
    "local",
    "cartea_flow",
    "binance_basis",
    "local_flow",
    "local_binance",
    "all",
)


@dataclass
class TrainPreprocessor:
    feature_order: list[str]
    impute_median: np.ndarray
    clip_lo: np.ndarray
    clip_hi: np.ndarray
    scale_mean: np.ndarray
    scale_std: np.ndarray
    clip_quantiles: tuple[float, float] = CLIP_QUANTILES

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        feature_order: Sequence[str],
        *,
        clip_quantiles: tuple[float, float] = CLIP_QUANTILES,
    ) -> "TrainPreprocessor":
        order = list(feature_order)
        for c in order:
            if c not in df.columns:
                raise KeyError(f"missing panel column {c!r}")
        n = len(df)
        p = len(order)
        raw = np.column_stack(
            [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in order]
        ) if p else np.zeros((n, 0), dtype=float)

        med = np.zeros(p, dtype=float)
        lo = np.zeros(p, dtype=float)
        hi = np.zeros(p, dtype=float)
        for j in range(p):
            col = raw[:, j]
            finite = col[np.isfinite(col)]
            med[j] = float(np.median(finite)) if finite.size else 0.0
            filled = np.where(np.isfinite(col), col, med[j])
            if filled.size:
                q_lo, q_hi = np.quantile(filled, clip_quantiles)
            else:
                q_lo = q_hi = med[j]
            lo[j] = float(q_lo)
            hi[j] = float(max(q_hi, q_lo))

        filled = np.where(np.isfinite(raw), raw, med)
        clipped = np.minimum(np.maximum(filled, lo), hi)
        mean = clipped.mean(axis=0) if n else np.zeros(p)
        std = clipped.std(axis=0, ddof=0) if n else np.ones(p)
        std = np.where(std > EPS_STD, std, 1.0)
        return cls(
            feature_order=order,
            impute_median=med,
            clip_lo=lo,
            clip_hi=hi,
            scale_mean=mean.astype(float),
            scale_std=std.astype(float),
            clip_quantiles=clip_quantiles,
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        order = self.feature_order
        p = len(order)
        n = len(df)
        if p == 0:
            return np.zeros((n, 0), dtype=float)
        raw = np.column_stack(
            [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in order]
        )
        filled = np.where(np.isfinite(raw), raw, self.impute_median)
        clipped = np.minimum(np.maximum(filled, self.clip_lo), self.clip_hi)
        return (clipped - self.scale_mean) / self.scale_std

    def vectors(self) -> dict[str, list[float]]:
        return {
            "impute_median": [float(x) for x in self.impute_median],
            "clip_lo": [float(x) for x in self.clip_lo],
            "clip_hi": [float(x) for x in self.clip_hi],
            "scale_mean": [float(x) for x in self.scale_mean],
            "scale_std": [float(x) for x in self.scale_std],
        }


@dataclass
class RidgeModel:
    feature_order: list[str]
    coefficients: np.ndarray
    intercept: float
    alpha: float
    cap_bps: float
    horizon_s: int
    target: str
    family: str
    model_type: str = "ridge"
    preprocessor: TrainPreprocessor | None = None
    train_start_ms: int = 0
    train_end_ms: int = 0
    validation_start_ms: int | None = None
    validation_end_ms: int | None = None
    fit_ts_ms: int | None = None
    key: str = "ridge_all"

    def predict(self, X: np.ndarray, *, apply_cap: bool = True) -> np.ndarray:
        yhat = self.intercept + X @ self.coefficients
        if apply_cap:
            cap = abs(float(self.cap_bps))
            yhat = np.clip(yhat, -cap, cap)
        return yhat

    def predict_df(self, df: pd.DataFrame, *, apply_cap: bool = True) -> np.ndarray:
        if self.preprocessor is None:
            raise RuntimeError("preprocessor required")
        return self.predict(self.preprocessor.transform(df), apply_cap=apply_cap)

    def to_flat_dict(self) -> dict[str, Any]:
        if self.preprocessor is None:
            raise RuntimeError("preprocessor required")
        vec = self.preprocessor.vectors()
        return {
            "schema_version": SCHEMA_VERSION,
            "model_type": self.model_type,
            "feature_order": list(self.feature_order),
            "impute_median": vec["impute_median"],
            "clip_lo": vec["clip_lo"],
            "clip_hi": vec["clip_hi"],
            "scale_mean": vec["scale_mean"],
            "scale_std": vec["scale_std"],
            "coefficients": [float(c) for c in self.coefficients],
            "intercept": float(self.intercept),
            "horizon_s": float(self.horizon_s),
            "alpha": float(self.alpha),
            "cap_bps": float(self.cap_bps),
            "target": self.target,
            "family": self.family,
            "train_start_ms": int(self.train_start_ms),
            "train_end_ms": int(self.train_end_ms),
            "validation_start_ms": self.validation_start_ms,
            "validation_end_ms": self.validation_end_ms,
            "fit_ts_ms": self.fit_ts_ms,
            "key": self.key,
            "clip_quantiles": list(self.preprocessor.clip_quantiles),
        }


def fit_ridge(
    X: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float,
    fit_intercept: bool = True,
) -> tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    if n == 0 or p == 0:
        return np.zeros(p, dtype=float), float(np.mean(y)) if n and fit_intercept else 0.0
    if fit_intercept:
        x_mean = X.mean(axis=0)
        y_mean = float(y.mean())
        Xc = X - x_mean
        yc = y - y_mean
    else:
        x_mean = np.zeros(p)
        y_mean = 0.0
        Xc, yc = X, y
    xtx = Xc.T @ Xc
    a = float(max(0.0, alpha))
    xtx = xtx + (a if a > 0.0 else 1e-12) * np.eye(p)
    xty = Xc.T @ yc
    try:
        coef = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    intercept = y_mean - float(x_mean @ coef) if fit_intercept else 0.0
    return coef.astype(float), float(intercept)


def fit_equal_weight(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    n, p = X.shape
    intercept = float(np.mean(y)) if n else 0.0
    if p == 0:
        return np.zeros(0, dtype=float), intercept
    return np.full(p, 1.0 / float(p), dtype=float), intercept


def forecast_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[mask], yhat[mask]
    n = int(y.size)
    if n == 0:
        nan = float("nan")
        return {
            "n": 0.0,
            "mse": nan,
            "mae": nan,
            "rmse": nan,
            "qlike_sq": nan,
            "corr": nan,
            "r2": nan,
            "sign_acc": nan,
            "sign_acc_nonzero": nan,
            "bias": nan,
        }
    err = y - yhat
    mse = float(np.mean(err**2))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    if n >= 2 and float(np.std(y)) > 0 and float(np.std(yhat)) > 0:
        corr = float(np.corrcoef(y, yhat)[0, 1])
    else:
        corr = float("nan")
    sign_acc = float(np.mean(np.sign(y) == np.sign(yhat)))
    nz = y != 0.0
    sign_acc_nz = (
        float(np.mean(np.sign(y[nz]) == np.sign(yhat[nz]))) if np.any(nz) else float("nan")
    )
    return {
        "n": float(n),
        "mse": mse,
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(mse)),
        "qlike_sq": mse,
        "corr": corr,
        "r2": r2,
        "sign_acc": sign_acc,
        "sign_acc_nonzero": sign_acc_nz,
        "bias": float(np.mean(err)),
    }


def selection_key(metrics: Mapping[str, float]) -> tuple[float, float, float]:
    sign = float(metrics.get("sign_acc_nonzero", metrics.get("sign_acc", 0.0)))
    if not np.isfinite(sign):
        sign = 0.0
    mse = float(metrics.get("qlike_sq", metrics.get("mse", np.inf)))
    if not np.isfinite(mse):
        mse = float("inf")
    corr = float(metrics.get("corr", 0.0))
    if not np.isfinite(corr):
        corr = 0.0
    sign_penalty = 0.0 if sign >= SIGN_ACC_FLOOR else (SIGN_ACC_FLOOR - sign)
    return (sign_penalty, mse, -corr)


def _split_bounds(df: pd.DataFrame, split: str) -> tuple[int, int]:
    part = df[df["split"] == split]
    ts = part["feature_ts_ms"].to_numpy(dtype=np.int64)
    return int(ts.min()), int(ts.max())


def fit_family_model(
    df_train: pd.DataFrame,
    feature_order: Sequence[str],
    *,
    horizon_s: int,
    alpha: float,
    cap_bps: float,
    family: str,
    model_type: str = "ridge",
    train_start_ms: int = 0,
    train_end_ms: int = 0,
    validation_start_ms: int | None = None,
    validation_end_ms: int | None = None,
    fit_ts_ms: int | None = None,
    key: str = "ridge_all",
) -> RidgeModel:
    target = TARGET_BY_HORIZON[int(horizon_s)]
    pre = TrainPreprocessor.fit(df_train, feature_order)
    X = pre.transform(df_train)
    y = pd.to_numeric(df_train[target], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    if model_type == "equal_weight":
        coef, intercept = fit_equal_weight(X, y)
        alpha_out = 0.0
    else:
        coef, intercept = fit_ridge(X, y, alpha=float(alpha))
        alpha_out = 0.0 if model_type == "ols" else float(alpha)
    return RidgeModel(
        feature_order=list(pre.feature_order),
        coefficients=coef,
        intercept=intercept,
        alpha=alpha_out,
        cap_bps=float(cap_bps),
        horizon_s=int(horizon_s),
        target=target,
        family=family,
        model_type=model_type,
        preprocessor=pre,
        train_start_ms=train_start_ms,
        train_end_ms=train_end_ms,
        validation_start_ms=validation_start_ms,
        validation_end_ms=validation_end_ms,
        fit_ts_ms=fit_ts_ms,
        key=key,
    )


def evaluate_model(model: RidgeModel, df: pd.DataFrame, *, split_name: str) -> dict[str, Any]:
    y = pd.to_numeric(df[model.target], errors="coerce").to_numpy(dtype=float)
    yhat = model.predict_df(df, apply_cap=True)
    m = forecast_metrics(y, yhat)
    return {
        "split": split_name,
        "family": model.family,
        "model_type": model.model_type,
        "horizon_s": model.horizon_s,
        "target": model.target,
        "alpha": model.alpha,
        "cap_bps": model.cap_bps,
        **m,
    }


def run_bakeoff(
    df: pd.DataFrame,
    *,
    alphas: Sequence[float] = ALPHAS,
    caps_bps: Sequence[float] = CAPS_BPS,
    horizons_s: Sequence[int] = HORIZONS_S,
    families: Sequence[str] = ABLATION_FAMILIES,
) -> dict[str, Any]:
    splits = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "validation", "holdout")}
    for name, part in splits.items():
        if part.empty:
            raise RuntimeError(f"empty split {name!r}")

    train_start_ms, train_end_ms = _split_bounds(df, "train")
    val_start_ms, val_end_ms = _split_bounds(df, "validation")
    fit_ts_ms = int(train_end_ms)

    common_kw = dict(
        train_start_ms=train_start_ms,
        train_end_ms=train_end_ms,
        validation_start_ms=val_start_ms,
        validation_end_ms=val_end_ms,
        fit_ts_ms=fit_ts_ms,
    )

    candidates: list[dict[str, Any]] = []
    models: dict[str, RidgeModel] = {}

    def _register(model: RidgeModel, tag: str) -> None:
        val = evaluate_model(model, splits["validation"], split_name="validation")
        train_m = evaluate_model(model, splits["train"], split_name="train")
        candidates.append(
            {
                "tag": tag,
                "selection_key": list(selection_key(val)),
                "validation": val,
                "train": train_m,
            }
        )
        models[tag] = model

    for family in families:
        feats = FAMILY_FEATURES[family]
        for h in horizons_s:
            for alpha in alphas:
                for cap in caps_bps:
                    model = fit_family_model(
                        splits["train"],
                        feats,
                        horizon_s=int(h),
                        alpha=float(alpha),
                        cap_bps=float(cap),
                        family=family,
                        model_type="ridge",
                        key=f"ridge_{family}",
                        **common_kw,
                    )
                    _register(model, f"ridge|{family}|h{h}|a{alpha}|c{cap}")

    for h in horizons_s:
        for cap in caps_bps:
            ols = fit_family_model(
                splits["train"],
                FAMILY_FEATURES["all"],
                horizon_s=int(h),
                alpha=0.0,
                cap_bps=float(cap),
                family="all",
                model_type="ols",
                key="ols_all",
                **common_kw,
            )
            _register(ols, f"ols|all|h{h}|a0|c{cap}")
            ew = fit_family_model(
                splits["train"],
                FAMILY_FEATURES["all"],
                horizon_s=int(h),
                alpha=0.0,
                cap_bps=float(cap),
                family="all",
                model_type="equal_weight",
                key="equal_weight_all",
                **common_kw,
            )
            _register(ew, f"equal_weight|all|h{h}|a0|c{cap}")

    candidates.sort(key=lambda r: tuple(r["selection_key"]))

    # Primary selected = best ridge on family "all" (ridge_all arm); fall back to global best
    all_ridge = [
        c
        for c in candidates
        if c["validation"]["model_type"] == "ridge" and c["validation"]["family"] == "all"
    ]
    all_ridge.sort(key=lambda r: tuple(r["selection_key"]))
    if all_ridge:
        best_all = all_ridge[0]
    else:
        best_all = candidates[0]
    selected = models[best_all["tag"]]
    selected.key = "ridge_all"

    single = [
        c
        for c in candidates
        if c["validation"]["model_type"] == "ridge"
        and c["validation"]["family"] in SINGLE_FAMILIES
    ]
    single.sort(key=lambda r: tuple(r["selection_key"]))
    best_single_rec = single[0] if single else None
    best_single_model = models[best_single_rec["tag"]] if best_single_rec else None
    if best_single_model is not None:
        best_single_model.key = "best_single_family_ridge"

    # Best equal-weight / OLS on validation (for pack + report)
    def _best_type(mtype: str) -> tuple[dict[str, Any], RidgeModel] | None:
        pool = [c for c in candidates if c["validation"]["model_type"] == mtype]
        if not pool:
            return None
        pool.sort(key=lambda r: tuple(r["selection_key"]))
        return pool[0], models[pool[0]["tag"]]

    ew_best = _best_type("equal_weight")
    ols_best = _best_type("ols")
    if ew_best:
        ew_best[1].key = "equal_weight_all"

    def _with_holdout(tag: str, model: RidgeModel, rec: dict[str, Any]) -> dict[str, Any]:
        out = dict(rec)
        out["holdout"] = evaluate_model(model, splits["holdout"], split_name="holdout")
        out["tag"] = tag
        return out

    selected_rec = _with_holdout(best_all["tag"], selected, best_all)
    best_single_full = (
        _with_holdout(best_single_rec["tag"], best_single_model, best_single_rec)
        if best_single_rec and best_single_model is not None
        else None
    )
    ew_full = _with_holdout(ew_best[0]["tag"], ew_best[1], ew_best[0]) if ew_best else None
    ols_full = _with_holdout(ols_best[0]["tag"], ols_best[1], ols_best[0]) if ols_best else None

    family_winners: dict[str, Any] = {}
    for family in families:
        fam_cands = [
            c
            for c in candidates
            if c["validation"]["family"] == family and c["validation"]["model_type"] == "ridge"
        ]
        if not fam_cands:
            continue
        fam_cands.sort(key=lambda r: tuple(r["selection_key"]))
        w = fam_cands[0]
        family_winners[family] = {
            "tag": w["tag"],
            "validation": w["validation"],
            "train": w["train"],
            "holdout": evaluate_model(models[w["tag"]], splits["holdout"], split_name="holdout"),
        }

    coef_table = sorted(
        (
            {"feature": n, "coefficient": float(c)}
            for n, c in zip(selected.feature_order, selected.coefficients)
        ),
        key=lambda r: abs(r["coefficient"]),
        reverse=True,
    )

    # Multi-variant pack for sim consumer
    pack_models: dict[str, dict[str, Any]] = {
        "ridge_all": selected.to_flat_dict(),
    }
    if best_single_model is not None:
        pack_models["best_single_family_ridge"] = best_single_model.to_flat_dict()
    if ew_best is not None:
        pack_models["equal_weight_all"] = ew_best[1].to_flat_dict()

    # Global best (may differ from ridge_all) recorded in metrics; pack selected = ridge_all
    global_best = candidates[0]
    global_best_model = models[global_best["tag"]]

    model_artifact = {
        "schema_version": SCHEMA_VERSION,
        "selected": "ridge_all",
        "train_start_ms": train_start_ms,
        "train_end_ms": train_end_ms,
        "validation_start_ms": val_start_ms,
        "validation_end_ms": val_end_ms,
        "fit_ts_ms": fit_ts_ms,
        "models": pack_models,
        "selection": {
            "metric": "qlike_sq_subject_to_sign_acc",
            "sign_acc_floor": SIGN_ACC_FLOOR,
            "ridge_all_tag": best_all["tag"],
            "global_best_tag": global_best["tag"],
            "global_best_family": global_best["validation"]["family"],
            "global_best_model_type": global_best["validation"]["model_type"],
        },
    }

    # Validate pack against consumer
    model_from_dict(pack_models["ridge_all"], key="ridge_all")

    metrics_doc = {
        "schema_version": "ridge_signal_forecast_metrics.v1",
        "selection_rule": {
            "description": (
                "Minimize validation QLIKE-style squared loss (MSE on bps) "
                f"subject to nonzero sign accuracy >= {SIGN_ACC_FLOOR}; "
                "hyperparameters frozen before holdout. "
                "model.json selected variant is validation-best ridge on family=all "
                "(ridge_all); ablations / controls reported separately."
            ),
            "sign_acc_floor": SIGN_ACC_FLOOR,
            "alphas": list(alphas),
            "caps_bps": list(caps_bps),
            "horizons_s": list(horizons_s),
        },
        "panel_rows": {k: int(len(v)) for k, v in splits.items()},
        "selected": {
            "tag": selected_rec["tag"],
            "pack_key": "ridge_all",
            "family": selected.family,
            "model_type": selected.model_type,
            "horizon_s": selected.horizon_s,
            "alpha": selected.alpha,
            "cap_bps": selected.cap_bps,
            "target": selected.target,
            "intercept": selected.intercept,
            "n_features": len(selected.feature_order),
            "train": selected_rec["train"],
            "validation": selected_rec["validation"],
            "holdout": selected_rec["holdout"],
            "top_coefficients": coef_table[:15],
        },
        "global_best_validation": {
            "tag": global_best["tag"],
            "validation": global_best["validation"],
            "holdout": evaluate_model(
                global_best_model, splits["holdout"], split_name="holdout"
            ),
        },
        "best_single_family": best_single_full,
        "family_winners": family_winners,
        "controls": {
            "ols": ols_full,
            "equal_weight": ew_full,
        },
        "n_candidates": len(candidates),
        "candidate_leaderboard_validation": [
            {
                "tag": c["tag"],
                "selection_key": c["selection_key"],
                "mse": c["validation"]["mse"],
                "sign_acc_nonzero": c["validation"]["sign_acc_nonzero"],
                "corr": c["validation"]["corr"],
                "family": c["validation"]["family"],
                "model_type": c["validation"]["model_type"],
                "horizon_s": c["validation"]["horizon_s"],
                "alpha": c["validation"]["alpha"],
                "cap_bps": c["validation"]["cap_bps"],
            }
            for c in candidates[:40]
        ],
    }

    return {
        "model": selected,
        "model_artifact": model_artifact,
        "forecast_metrics": metrics_doc,
        "best_single_family_model": best_single_model,
    }


def write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    return path


__all__ = [
    "ALPHAS",
    "CAPS_BPS",
    "FAMILY_FEATURES",
    "HORIZONS_S",
    "SCHEMA_VERSION",
    "SIGN_ACC_FLOOR",
    "TARGET_BY_HORIZON",
    "RidgeModel",
    "TrainPreprocessor",
    "evaluate_model",
    "fit_equal_weight",
    "fit_family_model",
    "fit_ridge",
    "forecast_metrics",
    "run_bakeoff",
    "selection_key",
    "write_json",
]
