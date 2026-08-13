"""Stage 2b model study: purged CV, no holdout, scaler isolation, synthetic EV."""

from __future__ import annotations

import numpy as np

from mm_prof.research.stack_ev_model import (
    EMBARGO_US,
    LABEL_HORIZON_US,
    MODEL_FEATURE_COLUMNS,
    Standardizer,
    fold_masks,
    freeze_candidate,
    purged_expanding_folds,
    run_fold_ridge,
    run_study,
)

US_HOUR = 3_600_000_000


def _synthetic_positive_ev(n: int = 800, seed: int = 7) -> dict[str, np.ndarray]:
    """Linear positive-EV regime: fade_ret ≈ 0.003 * signal + noise; trade high signal."""
    rng = np.random.default_rng(seed)
    t0 = 1_700_000_000_000_000
    event_ts = t0 + np.arange(n, dtype=np.int64) * US_HOUR
    signal = rng.normal(size=n)
    noise = rng.normal(scale=0.0005, size=n)
    fade = 0.003 * signal + noise
    cols: dict[str, np.ndarray] = {
        "event_ts": event_ts,
        "bar_index": np.arange(n, dtype=np.int64),
        "is_holdout": np.zeros(n, dtype=np.bool_),
        "fade_ret_1h": fade.astype(np.float64),
    }
    for c in (2, 4, 8):
        cols[f"fade_net_1h_{c}bps"] = fade - c * 1e-4
    for name in MODEL_FEATURE_COLUMNS:
        if name == "direction":
            cols[name] = np.ones(n, dtype=np.float64)
        elif name == "ratio_max":
            cols[name] = (2.0 + signal).astype(np.float64)
        elif name == "ratio_min":
            cols[name] = (1.5 + 0.5 * signal).astype(np.float64)
        elif name == "ratio_median":
            cols[name] = (1.8 + 0.7 * signal).astype(np.float64)
        elif name == "stack_length":
            cols[name] = np.full(n, 3.0)
        elif name == "hour_utc":
            cols[name] = ((event_ts // US_HOUR) % 24).astype(np.float64)
        else:
            cols[name] = rng.normal(size=n)
    return cols


def test_purged_folds_embargo_excludes_boundary() -> None:
    n = 200
    t0 = 1_700_000_000_000_000
    ts = t0 + np.arange(n, dtype=np.int64) * US_HOUR
    folds = purged_expanding_folds(ts, n_folds=3, embargo_us=EMBARGO_US)
    assert len(folds) == 3
    for fold in folds:
        train, test = fold_masks(ts, fold, label_horizon_us=LABEL_HORIZON_US)
        assert train.sum() > 0
        assert test.sum() > 0
        assert not np.any(train & test)
        assert np.all(ts[train] + LABEL_HORIZON_US <= fold.test_start_us)
        in_embargo = (ts >= fold.train_end_us) & (ts < fold.test_start_us)
        assert not np.any(train & in_embargo)


def test_scaler_fit_never_sees_test() -> None:
    """Poison test-fold features; scaler mean/std must ignore them."""
    cols = _synthetic_positive_ev(400)
    ts = cols["event_ts"]
    folds = purged_expanding_folds(ts, n_folds=3)
    fold = folds[-1]
    train, test = fold_masks(ts, fold)
    X = np.column_stack([cols[c] for c in MODEL_FEATURE_COLUMNS])
    X_poison = X.copy()
    X_poison[test] = 1e9

    scaler = Standardizer().fit(X_poison[train])
    assert scaler.n_fit_ == int(train.sum())
    assert np.all(np.abs(scaler.mean_) < 50.0)

    poisoned = {k: np.asarray(v).copy() for k, v in cols.items()}
    for name in MODEL_FEATURE_COLUMNS:
        poisoned[name] = poisoned[name].astype(np.float64)
        poisoned[name][test] = 1e9
    out = run_fold_ridge(poisoned, fold, MODEL_FEATURE_COLUMNS, cost_bps=8.0)
    assert out["scaler_n_fit"] == out["n_train_fit"]
    assert all(np.isfinite(v) for v in out["coefficients"].values())


def test_holdout_never_used_in_study() -> None:
    cols = _synthetic_positive_ev(500)
    n = cols["event_ts"].shape[0]
    cut = int(n * 0.8)
    cols["is_holdout"] = np.zeros(n, dtype=np.bool_)
    cols["is_holdout"][cut:] = True
    hold = cols["is_holdout"]
    for name in MODEL_FEATURE_COLUMNS:
        cols[name] = cols[name].astype(np.float64)
        cols[name][hold] = 999.0
    cols["fade_ret_1h"] = cols["fade_ret_1h"].copy()
    cols["fade_ret_1h"][hold] = 1.0

    tune_idx = ~hold
    tune = {k: np.asarray(v)[tune_idx] for k, v in cols.items()}
    # Study must not see holdout timestamps
    assert tune["event_ts"].max() < cols["event_ts"][hold].min()
    result = run_study(tune, n_folds=3)
    assert result["protocol"]["holdout_used"] is False
    assert result["protocol"]["n_rows_after_agg"] == int(tune_idx.sum())
    hold_ts_min = int(cols["event_ts"][hold].min())
    for fr in result["folds_ridge"]:
        assert fr["bounds"]["test_end_us"] <= hold_ts_min


def test_synthetic_positive_ev_recovered_oos() -> None:
    cols = _synthetic_positive_ev(900, seed=11)
    result = run_study(cols, n_folds=3)
    oos = result["summary_oos_net_8bps"]["ridge_per_fold"]
    means = [
        st["mean_net"]
        for st in oos
        if st.get("n_trades", 0) >= 5 and st.get("mean_net") is not None
    ]
    assert means, "expected OOS trades in synthetic regime"
    assert float(np.mean(means)) > 0.0
    coefs = [fr["coefficients"].get("ratio_max", 0.0) for fr in result["folds_ridge"]]
    assert float(np.mean(coefs)) > 0.0


def test_freeze_kill_when_oos_nonpositive() -> None:
    ridge = [
        {
            "fold": i,
            "margin_bps": 0.0,
            "coefficients": {"a": 1.0},
            "oos_by_cost": {
                "8bps": {
                    "mean_net": -1e-4,
                    "n_trades": 50,
                    "total_pnl": -0.01,
                    "sharpe_like": -1.0,
                }
            },
        }
        for i in range(3)
    ]
    cand = freeze_candidate(ridge, [], ["a"], cost_bps=8.0)
    assert cand["status"] == "kill_no_trade"
    assert cand["model_type"] == "no_trade"
