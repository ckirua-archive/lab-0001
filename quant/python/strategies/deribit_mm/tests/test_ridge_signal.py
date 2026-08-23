"""Unit tests for ridge signal preprocessing and closed-form fit."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))

from ridge_signal import (  # noqa: E402
    SCHEMA_VERSION,
    TrainPreprocessor,
    fit_equal_weight,
    fit_ridge,
    forecast_metrics,
    selection_key,
)
from ridge_signal_model import (  # noqa: E402
    fair_mid_from_prediction_bps,
    model_from_dict,
)


def _toy_frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x1 = x1.copy()
    x1[:5] = np.nan
    y = 0.3 * np.nan_to_num(x1, nan=0.0) - 0.2 * x2 + rng.normal(scale=0.05, size=n)
    return pd.DataFrame(
        {
            "microprice_disp_bps": x1,
            "l1_imbalance": x2,
            "missing_sizes": np.zeros(n),
            "y_ret_1s_bps": y,
            "feature_ts_ms": np.arange(n, dtype=np.int64),
            "split": ["train"] * (n // 2) + ["validation"] * (n - n // 2),
        }
    )


def test_preprocessor_train_only_stats() -> None:
    df = _toy_frame()
    train = df[df["split"] == "train"]
    val = df[df["split"] == "validation"]
    order = ["microprice_disp_bps", "l1_imbalance", "missing_sizes"]
    pre = TrainPreprocessor.fit(train, order)
    X_train = pre.transform(train)
    assert X_train.shape == (len(train), 3)
    # Continuous cols ~ N(0,1); constant missing_sizes stays 0 after scale (std forced to 1)
    assert abs(float(X_train[:, 0].mean())) < 0.05
    assert abs(float(X_train[:, 0].std(ddof=0)) - 1.0) < 0.05
    assert abs(float(X_train[:, 1].std(ddof=0)) - 1.0) < 0.05
    X_val = pre.transform(val)
    assert X_val.shape[0] == len(val)
    assert np.isfinite(X_val).all()


def test_preprocessor_clip_uses_train_quantiles() -> None:
    df = pd.DataFrame(
        {
            "microprice_disp_bps": np.concatenate(
                [np.linspace(-1, 1, 100), np.array([100.0])]
            ),
            "l1_imbalance": np.zeros(101),
        }
    )
    train = df.iloc[:100]
    pre = TrainPreprocessor.fit(train, ["microprice_disp_bps", "l1_imbalance"])
    assert pre.clip_hi[0] < 50.0
    X = pre.transform(df)
    assert np.isfinite(X[-1]).all()
    assert abs(float(X[-1, 0])) < 10.0


def test_closed_form_ridge_matches_normal_equations() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 3))
    true = np.array([1.0, -0.5, 0.25])
    y = X @ true + rng.normal(scale=0.01, size=80)
    alpha = 1.0
    coef, intercept = fit_ridge(X, y, alpha=alpha)
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    yc = y - y_mean
    expected = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(3), Xc.T @ yc)
    assert np.allclose(coef, expected, atol=1e-9)
    assert abs(intercept - (y_mean - float(x_mean @ coef))) < 1e-9


def test_equal_weight_and_metrics_selection() -> None:
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([1.0, -1.0, 0.0])
    coef, intercept = fit_equal_weight(X, y)
    assert np.allclose(coef, [0.5, 0.5])
    assert intercept == pytest.approx(float(y.mean()))
    m_good = forecast_metrics(y, y)
    m_bad = forecast_metrics(y, -y)
    assert m_good["mse"] == pytest.approx(0.0)
    assert selection_key(m_good) < selection_key(m_bad)


def test_flat_artifact_loads_in_consumer() -> None:
    df = _toy_frame()
    train = df[df["split"] == "train"].reset_index(drop=True)
    order = ["microprice_disp_bps", "l1_imbalance", "missing_sizes"]
    pre = TrainPreprocessor.fit(train, order)
    X = pre.transform(train)
    y = train["y_ret_1s_bps"].to_numpy(dtype=float)
    coef, intercept = fit_ridge(X, y, alpha=0.1)
    from ridge_signal import RidgeModel

    model = RidgeModel(
        feature_order=list(pre.feature_order),
        coefficients=coef,
        intercept=intercept,
        alpha=0.1,
        cap_bps=0.5,
        horizon_s=1,
        target="y_ret_1s_bps",
        family="local",
        model_type="ridge",
        preprocessor=pre,
        train_start_ms=0,
        train_end_ms=100,
        validation_start_ms=100,
        validation_end_ms=200,
        fit_ts_ms=100,
        key="ridge_all",
    )
    art = model.to_flat_dict()
    assert art["schema_version"] == SCHEMA_VERSION
    blob = json.loads(json.dumps(art))
    consumer = model_from_dict(blob, key="ridge_all")
    row = {
        "microprice_disp_bps": float(train.loc[10, "microprice_disp_bps"]),
        "l1_imbalance": float(train.loc[10, "l1_imbalance"]),
        "missing_sizes": 0.0,
    }
    # NaN-safe: use known finite row
    finite_idx = int(np.where(np.isfinite(train["microprice_disp_bps"].to_numpy()))[0][10])
    row = {
        c: float(train.loc[finite_idx, c]) for c in order
    }
    y_batch = float(model.predict_df(train.iloc[[finite_idx]])[0])
    y_cons = consumer.predict_bps(row)
    assert abs(y_batch - y_cons) < 1e-9
    assert abs(y_cons) <= 0.5 + 1e-12
    fm = fair_mid_from_prediction_bps(100.0, 1.0)
    assert fm == pytest.approx(100.0 * math.exp(1e-4))
