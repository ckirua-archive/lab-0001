"""Ridge fair-mid model artifact consumer (research / sim only).

Expected ``model.json`` schema (written by ``run_ridge_signal_bakeoff.py`` to
``research/out/ridge_signal_bakeoff/model.json``):

Flat selected model (minimum Wave-3 contract)::

    {
      "schema_version": 1,
      "model_type": "ridge",          # ridge | ols | equal_weight
      "feature_order": ["microprice_disp_bps", ...],
      "impute_median": [float, ...],  # train-only median per feature_order
      "clip_lo": [float, ...],        # train 0.5% percentile
      "clip_hi": [float, ...],        # train 99.5% percentile
      "scale_mean": [float, ...],     # post-impute/clip train mean
      "scale_std": [float, ...],      # post-impute/clip train std (>0)
      "coefficients": [float, ...],   # aligned to feature_order
      "intercept": 0.0,
      "horizon_s": 1.0,               # label horizon used at selection
      "alpha": 1.0,                   # ridge L2 strength (0 for OLS / EW)
      "cap_bps": 0.5,                 # abs clip on prediction (bps)
      "target": "y_ret_1s_bps",
      "family": "all",
      "train_start_ms": 1754471520000,
      "train_end_ms": 1754697599000,
      "validation_start_ms": 1754697600000,
      "validation_end_ms": 1754783999000,
      "fit_ts_ms": 1754784000000
    }

Optional multi-variant pack (same fields nested under ``models``)::

    {
      "schema_version": 1,
      "selected": "ridge_all",
      "models": {
        "ridge_all": { ... },
        "equal_weight_all": { ... },
        "best_single_family_ridge": { ... }
      },
      "train_start_ms": ...,
      "train_end_ms": ...,
      "validation_start_ms": ...,
      "validation_end_ms": ...
    }

Fair-mid override used by the carry / ridge bakeoff sim::

    fair_mid = mid * exp(clipped_prediction_bps * 1e-4)

Preprocessing (train-frozen, applied at predict)::

    1. median impute NaNs
    2. clip to [clip_lo, clip_hi]
    3. z = (x - scale_mean) / scale_std
    4. y_hat = intercept + z · coefficients
    5. clip y_hat to ±cap_bps
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

BP = 1e-4

SCHEMA_VERSION = 1

REQUIRED_VECTOR_KEYS = (
    "feature_order",
    "impute_median",
    "clip_lo",
    "clip_hi",
    "scale_mean",
    "scale_std",
    "coefficients",
)
REQUIRED_SCALAR_KEYS = (
    "intercept",
    "horizon_s",
    "alpha",
    "cap_bps",
    "train_start_ms",
    "train_end_ms",
)


@dataclass(frozen=True)
class RidgeSignalModel:
    """Frozen preprocessing + linear predictor for short-horizon mid return (bps)."""

    feature_order: tuple[str, ...]
    impute_median: np.ndarray
    clip_lo: np.ndarray
    clip_hi: np.ndarray
    scale_mean: np.ndarray
    scale_std: np.ndarray
    coefficients: np.ndarray
    intercept: float
    horizon_s: float
    alpha: float
    cap_bps: float
    model_type: str = "ridge"
    target: str = "y_ret_1s_bps"
    family: str = "all"
    train_start_ms: int = 0
    train_end_ms: int = 0
    validation_start_ms: int | None = None
    validation_end_ms: int | None = None
    fit_ts_ms: int | None = None
    key: str = "ridge_all"
    raw: dict[str, Any] | None = None

    @property
    def n_features(self) -> int:
        return len(self.feature_order)

    def transform(self, raw_features: Sequence[float] | np.ndarray | Mapping[str, float]) -> np.ndarray:
        x = self._as_vector(raw_features)
        med = self.impute_median
        x = np.where(np.isfinite(x), x, med)
        x = np.minimum(np.maximum(x, self.clip_lo), self.clip_hi)
        std = np.where(self.scale_std > 0.0, self.scale_std, 1.0)
        return (x - self.scale_mean) / std

    def predict_bps(
        self,
        raw_features: Sequence[float] | np.ndarray | Mapping[str, float],
        *,
        apply_cap: bool = True,
    ) -> float:
        z = self.transform(raw_features)
        y = float(self.intercept) + float(np.dot(z, self.coefficients))
        if not math.isfinite(y):
            return 0.0
        if apply_cap:
            cap = abs(float(self.cap_bps))
            if cap > 0.0:
                y = max(-cap, min(cap, y))
        return y

    def fair_mid(
        self,
        mid: float,
        raw_features: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        *,
        prediction_bps: float | None = None,
    ) -> float:
        """``mid * exp(clipped_pred_bps * 1e-4)``."""
        m = float(mid)
        if not (math.isfinite(m) and m > 0.0):
            return m
        if prediction_bps is None:
            if raw_features is None:
                raise ValueError("raw_features or prediction_bps required")
            prediction_bps = self.predict_bps(raw_features, apply_cap=True)
        return fair_mid_from_prediction_bps(m, float(prediction_bps))

    def _as_vector(
        self, raw_features: Sequence[float] | np.ndarray | Mapping[str, float]
    ) -> np.ndarray:
        if isinstance(raw_features, Mapping):
            return np.asarray(
                [float(raw_features.get(k, float("nan"))) for k in self.feature_order],
                dtype=float,
            )
        arr = np.asarray(raw_features, dtype=float).reshape(-1)
        if arr.shape[0] != self.n_features:
            raise ValueError(
                f"expected {self.n_features} features, got {arr.shape[0]}"
            )
        return arr


def fair_mid_from_prediction_bps(mid: float, prediction_bps: float) -> float:
    """Convert clipped mid-return prediction (bps) into a fair mid price."""
    m = float(mid)
    if not (math.isfinite(m) and m > 0.0):
        return m
    p = float(prediction_bps)
    if not math.isfinite(p):
        p = 0.0
    return m * math.exp(p * BP)


def _require_aligned_vectors(payload: Mapping[str, Any]) -> None:
    order = list(payload["feature_order"])
    n = len(order)
    if n < 1:
        raise ValueError("feature_order must be non-empty")
    for key in REQUIRED_VECTOR_KEYS:
        if key == "feature_order":
            continue
        vec = payload.get(key)
        if not isinstance(vec, (list, tuple)) or len(vec) != n:
            raise ValueError(f"{key} must be a list of length {n}")
    for key in REQUIRED_SCALAR_KEYS:
        if key not in payload:
            raise ValueError(f"missing required field {key!r}")


def model_from_dict(payload: Mapping[str, Any], *, key: str = "ridge_all") -> RidgeSignalModel:
    """Build a ``RidgeSignalModel`` from a flat model dict."""
    data = dict(payload)
    _require_aligned_vectors(data)
    std = np.asarray(data["scale_std"], dtype=float)
    if np.any(~np.isfinite(std)) or np.any(std <= 0.0):
        std = np.where(np.isfinite(std) & (std > 0.0), std, 1.0)
    return RidgeSignalModel(
        feature_order=tuple(str(x) for x in data["feature_order"]),
        impute_median=np.asarray(data["impute_median"], dtype=float),
        clip_lo=np.asarray(data["clip_lo"], dtype=float),
        clip_hi=np.asarray(data["clip_hi"], dtype=float),
        scale_mean=np.asarray(data["scale_mean"], dtype=float),
        scale_std=std,
        coefficients=np.asarray(data["coefficients"], dtype=float),
        intercept=float(data["intercept"]),
        horizon_s=float(data["horizon_s"]),
        alpha=float(data["alpha"]),
        cap_bps=float(data["cap_bps"]),
        model_type=str(data.get("model_type", "ridge")),
        target=str(data.get("target", "y_ret_1s_bps")),
        family=str(data.get("family", "all")),
        train_start_ms=int(data["train_start_ms"]),
        train_end_ms=int(data["train_end_ms"]),
        validation_start_ms=(
            int(data["validation_start_ms"])
            if data.get("validation_start_ms") is not None
            else None
        ),
        validation_end_ms=(
            int(data["validation_end_ms"])
            if data.get("validation_end_ms") is not None
            else None
        ),
        fit_ts_ms=int(data["fit_ts_ms"]) if data.get("fit_ts_ms") is not None else None,
        key=str(key),
        raw=dict(data),
    )


def load_ridge_model(
    path: str | Path,
    *,
    variant: str | None = None,
) -> RidgeSignalModel:
    """Load ``model.json`` (flat or multi-variant pack)."""
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("model.json root must be an object")

    if "models" in payload and isinstance(payload["models"], dict):
        models = payload["models"]
        sel = variant or payload.get("selected") or "ridge_all"
        if sel not in models:
            raise KeyError(f"variant {sel!r} not in model pack; have {sorted(models)}")
        flat = dict(models[sel])
        for k in (
            "train_start_ms",
            "train_end_ms",
            "validation_start_ms",
            "validation_end_ms",
            "fit_ts_ms",
            "schema_version",
        ):
            if k not in flat and k in payload:
                flat[k] = payload[k]
        return model_from_dict(flat, key=str(sel))

    if variant and variant not in (
        payload.get("family"),
        payload.get("model_type"),
        "ridge_all",
        str(payload.get("key", "ridge_all")),
    ):
        raise KeyError(f"flat model.json has no variant {variant!r}")
    return model_from_dict(
        payload, key=str(variant or payload.get("selected") or "ridge_all")
    )




def asof_feature_row(
    feature_ts_ms: np.ndarray,
    feature_matrix: np.ndarray,
    query_ts_ms: int,
) -> np.ndarray | None:
    """Last feature row at or before ``query_ts_ms`` (causal as-of)."""
    if feature_ts_ms is None or feature_matrix is None or len(feature_ts_ms) == 0:
        return None
    ts = np.asarray(feature_ts_ms, dtype=np.int64)
    i = int(np.searchsorted(ts, int(query_ts_ms), side="right") - 1)
    if i < 0:
        return None
    return np.asarray(feature_matrix[i], dtype=float)


def pack_feature_matrix(
    panel_rows: Sequence[Mapping[str, float]],
    feature_order: Sequence[str],
    *,
    ts_key: str = "feature_ts_ms",
) -> tuple[np.ndarray, np.ndarray]:
    """Build sorted (ts_ms, X) arrays from row dicts for as-of joins."""
    rows = sorted(panel_rows, key=lambda r: int(r[ts_key]))
    ts = np.asarray([int(r[ts_key]) for r in rows], dtype=np.int64)
    x = np.asarray(
        [[float(r.get(c, float("nan"))) for c in feature_order] for r in rows],
        dtype=float,
    )
    return ts, x


def schema_doc() -> str:
    """Human-readable schema blurb for Wave-3 / notebook docs."""
    return __doc__ or ""
