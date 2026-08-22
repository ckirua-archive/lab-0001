"""Causal ATR/z and holdout EV+ rule for the HYPE ATR EV map."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hype_mm.research.atr_ev_levels import (
    N_FLOOR,
    TSTAT_MIN,
    compute_signals,
    fee_on_series,
    forward_returns,
    rolling_hma,
    round_trip_fee,
    strategy_pnl,
    survives_holdout_rule,
    time_split_mask,
    true_range,
    wilder_atr,
)


def test_wilder_atr_seed_and_recurse() -> None:
    high = [12.0, 12.0, 13.0]
    low = [10.0, 10.0, 10.0]
    close = [11.0, 11.0, 11.0]
    atr = wilder_atr(high, low, close, period=2)
    assert math.isnan(float(atr[0]))
    # TR0=2, TR1=max(2,1,1)=2 -> seed ATR=2. Then TR2=max(3,2,1)=3
    # ATR2 = (2*(2-1) + 3) / 2 = 2.5
    assert abs(float(atr[1]) - 2.0) < 1e-12
    assert abs(float(atr[2]) - 2.5) < 1e-12
    assert abs(true_range(12.0, 10.0, 10.0) - 2.0) < 1e-12


def test_atr_and_z_are_causal() -> None:
    rng = np.random.default_rng(0)
    n = 80
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.2, size=n))
    high = close + 0.3
    low = close - 0.3
    full = compute_signals(high, low, close, hma_period=8, atr_period=5)
    prefix = compute_signals(high[:50], low[:50], close[:50], hma_period=8, atr_period=5)
    for col in ("atr", "hma", "z"):
        a = full[col].to_numpy()[:50]
        b = prefix[col].to_numpy()
        m = np.isfinite(a) & np.isfinite(b)
        assert m.any()
        assert np.max(np.abs(a[m] - b[m])) < 1e-12


def test_future_bar_does_not_change_past_z() -> None:
    close = np.linspace(50.0, 55.0, 60)
    high = close + 0.2
    low = close - 0.2
    a = compute_signals(high, low, close, hma_period=8, atr_period=5)
    close2 = close.copy()
    close2[-1] = 80.0
    high2 = high.copy()
    high2[-1] = 81.0
    b = compute_signals(high2, low, close2, hma_period=8, atr_period=5)
    # Last bar may change; everything before must match.
    for col in ("atr", "hma", "z"):
        assert np.allclose(
            a[col].to_numpy()[:-1],
            b[col].to_numpy()[:-1],
            equal_nan=True,
        )


def test_forward_return_and_mae() -> None:
    close = np.array([100.0, 101.0, 102.0, 99.0, 100.0])
    high = np.array([100.0, 101.5, 103.0, 102.0, 100.5])
    low = np.array([100.0, 100.5, 101.0, 98.0, 99.5])
    fwd = forward_returns(high, low, close, horizons=(2,))
    assert abs(float(fwd["r_2"].iloc[0]) - (102.0 / 100.0 - 1.0)) < 1e-12
    # path lows at t=1,2 = 100.5, 101.0 -> mae = 100.5/100 - 1
    assert abs(float(fwd["long_mae_2"].iloc[0]) - (100.5 / 100.0 - 1.0)) < 1e-12
    # path highs 101.5, 103 -> short mae = 1 - 103/100
    assert abs(float(fwd["short_mae_2"].iloc[0]) - (1.0 - 103.0 / 100.0)) < 1e-12
    assert math.isnan(float(fwd["r_2"].iloc[-1]))


def test_strategy_pnl_reversion_vs_trend() -> None:
    z = np.array([2.0, -2.0, 0.1])
    r = np.array([0.01, 0.01, 0.01])
    rev = strategy_pnl(z, r, tau=1.0, view="reversion")
    tr = strategy_pnl(z, r, tau=1.0, view="trend")
    assert abs(float(rev[0]) - (-0.01)) < 1e-12  # fade +z
    assert abs(float(rev[1]) - 0.01) < 1e-12  # fade -z = long
    assert math.isnan(float(rev[2]))
    assert abs(float(tr[0]) - 0.01) < 1e-12
    assert abs(float(tr[1]) - (-0.01)) < 1e-12


def test_holdout_rule_requires_all_gates() -> None:
    kwargs = dict(
        train_fee_on_mean=0.001,
        holdout_fee_on_mean=0.002,
        holdout_tstat=2.5,
        holdout_n=100,
        n_floor=N_FLOOR,
        tstat_min=TSTAT_MIN,
    )
    assert survives_holdout_rule(**kwargs) is True
    assert survives_holdout_rule(**{**kwargs, "holdout_fee_on_mean": 0.0}) is False
    assert survives_holdout_rule(**{**kwargs, "holdout_tstat": 1.9}) is False
    assert survives_holdout_rule(**{**kwargs, "holdout_n": 79}) is False
    assert survives_holdout_rule(**{**kwargs, "train_fee_on_mean": -0.001}) is False
    # Best-in-sample is not an input — a huge train mean alone cannot pass.
    assert (
        survives_holdout_rule(
            train_fee_on_mean=9.9,
            holdout_fee_on_mean=-0.001,
            holdout_tstat=4.0,
            holdout_n=500,
        )
        is False
    )


def test_time_split_has_purge_gap() -> None:
    train, hold = time_split_mask(100, train_frac=0.7, purge_bars=10, max_horizon=10)
    assert int(train.sum()) == 70
    assert not bool(np.any(train & hold))
    last_train = int(np.where(train)[0][-1])
    first_hold = int(np.where(hold)[0][0])
    assert first_hold - last_train >= 10


def test_fee_on_is_round_trip() -> None:
    g = np.array([0.01, 0.01])
    on = fee_on_series(g, 3.5)
    assert on == pytest.approx(0.01 - 2.0 * 3.5e-4)
    assert round_trip_fee(1.5) == pytest.approx(3.0e-4)


def test_rolling_hma_warmup_nan() -> None:
    vals = [float(i) for i in range(1, 40)]
    arr = rolling_hma(vals, 8)
    assert all(math.isnan(float(x)) for x in arr[:7])
    assert math.isfinite(float(arr[-1]))
