"""Causal design matrix, y-alignment, and train/holdout for ATR OLS."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from hype_mm.research.atr_ev_levels import (
    assemble_panel,
    forward_returns,
    time_split_mask,
)
from hype_mm.research.atr_ev_regression import (
    add_regression_features,
    design_matrix,
    ols_hac,
    oos_r2,
    ready_panel,
    run_regressions,
)


def _bars(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 50.0 + np.cumsum(rng.normal(0.0, 0.05, size=n))
    high = close + 0.08
    low = close - 0.08
    ts = 1_700_000_000_000 + np.arange(n) * 60_000
    return pd.DataFrame(
        {
            "ts_ms": ts,
            "open": close,
            "high": high,
            "low": low,
            "close": close,
        }
    )


def test_z_lag1_is_previous_bar_only() -> None:
    panel = add_regression_features(assemble_panel(_bars(60), hma_period=8, atr_period=5))
    z = panel["z"].to_numpy()
    lag = panel["z_lag1"].to_numpy()
    assert math.isnan(float(lag[0])) or not np.isfinite(z[0])
    m = np.isfinite(z[1:]) & np.isfinite(lag[1:])
    assert m.any()
    assert np.max(np.abs(lag[1:][m] - z[:-1][m])) < 1e-12


def test_signed_abs_z_equals_z() -> None:
    panel = add_regression_features(assemble_panel(_bars(60), hma_period=8, atr_period=5))
    z = panel["z"].to_numpy()
    s = panel["signed_abs_z"].to_numpy()
    m = np.isfinite(z)
    assert m.any()
    assert np.max(np.abs(z[m] - s[m])) < 1e-12


def test_design_matrix_is_causal_prefix() -> None:
    bars = _bars(90)
    full = add_regression_features(assemble_panel(bars, hma_period=8, atr_period=5, horizons=(5,)))
    prefix = add_regression_features(
        assemble_panel(bars.iloc[:60].copy(), hma_period=8, atr_period=5, horizons=(5,))
    )
    for col in ("z", "atr_pct", "abs_z", "sign_z", "signed_abs_z", "z_lag1"):
        a = full[col].to_numpy()[:60]
        b = prefix[col].to_numpy()
        m = np.isfinite(a) & np.isfinite(b)
        assert m.any(), col
        assert np.max(np.abs(a[m] - b[m])) < 1e-12


def test_future_close_does_not_change_past_design() -> None:
    bars = _bars(70)
    a = add_regression_features(assemble_panel(bars, hma_period=8, atr_period=5, horizons=(5,)))
    bars2 = bars.copy()
    bars2.loc[bars2.index[-1], "close"] = float(bars2["close"].iloc[-1]) + 25.0
    bars2.loc[bars2.index[-1], "high"] = float(bars2["high"].iloc[-1]) + 25.0
    b = add_regression_features(assemble_panel(bars2, hma_period=8, atr_period=5, horizons=(5,)))
    for col in ("z", "atr", "atr_pct", "z_lag1", "abs_z", "sign_z"):
        assert np.allclose(
            a[col].to_numpy()[:-1],
            b[col].to_numpy()[:-1],
            equal_nan=True,
        )


def test_forward_y_has_no_future_leak() -> None:
    close = np.array([100.0, 101.0, 102.0, 103.0, 110.0, 111.0, 90.0])
    high = close + 0.1
    low = close - 0.1
    fwd = forward_returns(high, low, close, horizons=(3,))
    # r_3[0] uses close[3] only, not close[4+]
    assert abs(float(fwd["r_3"].iloc[0]) - (103.0 / 100.0 - 1.0)) < 1e-12
    mutated = close.copy()
    mutated[-1] = 1.0
    fwd2 = forward_returns(high, low, mutated, horizons=(3,))
    # last close is t=6; r_3[t] uses close[t+3], so t<=2 must ignore t=6
    assert abs(float(fwd2["r_3"].iloc[0]) - float(fwd["r_3"].iloc[0])) < 1e-12
    assert abs(float(fwd2["r_3"].iloc[1]) - float(fwd["r_3"].iloc[1])) < 1e-12
    assert abs(float(fwd2["r_3"].iloc[2]) - float(fwd["r_3"].iloc[2])) < 1e-12
    # r_3[3] uses close[6]
    assert abs(float(fwd2["r_3"].iloc[3]) - (1.0 / 103.0 - 1.0)) < 1e-12
    assert math.isnan(float(fwd["r_3"].iloc[-1]))


def test_design_matrix_drops_nonfinite_and_respects_mask() -> None:
    panel = add_regression_features(assemble_panel(_bars(50), hma_period=8, atr_period=5, horizons=(5,)))
    n = len(panel)
    mask = np.zeros(n, dtype=bool)
    mask[:30] = True
    y, X, names, idx = design_matrix(panel, x_cols=("z", "atr_pct"), y_col="r_5", mask=mask)
    assert names == ["const", "z", "atr_pct"]
    assert X.shape[1] == 3
    assert X.shape[0] == y.shape[0] == idx.size
    assert np.all(idx < 30)
    assert np.isfinite(y).all()
    assert np.isfinite(X).all()
    # const column
    assert np.allclose(X[:, 0], 1.0)


def test_time_split_purge_matches_ev_memo() -> None:
    train, hold = time_split_mask(100, train_frac=0.7, purge_bars=15, max_horizon=15)
    assert int(train.sum()) == 70
    assert not bool(np.any(train & hold))
    last_train = int(np.where(train)[0][-1])
    first_hold = int(np.where(hold)[0][0])
    assert first_hold - last_train >= 15


def test_ready_panel_split_has_purge() -> None:
    work = ready_panel(_bars(200, seed=1), hma_period=8, atr_period=5, horizons=(5, 15))
    train, hold = time_split_mask(len(work), train_frac=0.7, purge_bars=15, max_horizon=15)
    assert int(train.sum()) >= 1 and int(hold.sum()) >= 1
    assert not bool(np.any(train & hold))
    # holdout outcomes do not overlap the last train bar's 15m window
    last_tr = int(np.where(train)[0][-1])
    first_ho = int(np.where(hold)[0][0])
    assert first_ho - last_tr >= 15


def test_ols_hac_recovers_beta_and_widens_se_on_overlap() -> None:
    rng = np.random.default_rng(2)
    n = 800
    h = 15
    shock = rng.normal(size=n + h)
    c = np.cumsum(np.concatenate([[0.0], shock]))
    r_h = (c[h:] - c[:-h])[:n]
    # Overlapping mean: HAC must inflate vs iid (the 15m/60m point).
    Xc = np.ones((n, 1))
    mean_fit = ols_hac(r_h, Xc, hac_lags=h, names=("const",))
    assert mean_fit["se_hac"]["const"] > mean_fit["se_iid"]["const"]
    # Persistent x so slope scores inherit the MA; recover beta.
    x = np.cumsum(rng.normal(size=n))
    x = (x - x.mean()) / x.std(ddof=1)
    y = 0.4 * x + r_h
    X = np.column_stack([np.ones(n), x])
    fit = ols_hac(y, X, hac_lags=h, names=("const", "z"))
    assert abs(fit["beta"]["z"] - 0.4) < 0.15
    assert fit["se_hac"]["z"] > fit["se_iid"]["z"]


def test_oos_r2_perfect_and_null() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert oos_r2(y, y) == pytest.approx(1.0)
    mu = np.full(4, float(np.mean(y)))
    assert oos_r2(y, mu) == pytest.approx(0.0)


def test_run_regressions_synthetic_has_expected_keys() -> None:
    payload = run_regressions(
        _bars(220, seed=3),
        hma_period=8,
        atr_period=5,
        horizons=(5, 15),
    )
    assert payload["tape"]["train_n"] + payload["tape"]["purge_bars"] + payload["tape"]["holdout_n"] == payload[
        "tape"
    ]["n_ready"]
    specs = {m["spec"] for m in payload["models"]}
    assert {"z", "z_atr", "abs_z", "signed_abs_z"} <= specs
    z5 = next(m for m in payload["models"] if m["horizon"] == 5 and m["spec"] == "z")
    assert z5["train"]["n"] >= 10
    assert z5["oos"]["n"] >= 5
    assert "t_hac" in z5["train"] and "t_iid" in z5["train"]
    assert "r2" in z5["oos"]
    assert "verdict" in payload
    # signed_abs_z β matches z β on the same split (construction identity)
    s5 = next(m for m in payload["models"] if m["horizon"] == 5 and m["spec"] == "signed_abs_z")
    assert abs(z5["train"]["beta"]["z"] - s5["train"]["beta"]["signed_abs_z"]) < 1e-10
