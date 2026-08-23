from dataclasses import replace

import btc_hype_statarb_study as study

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from btc_hype_statarb_study import (
    MODELS,
    evaluate_fixed_folds,
    fixed_month_folds,
    gross_neutral_weights,
    rolling_signals,
    run_backtest,
)


BARS_PER_DAY = 24 * 12
LOOKBACK_BARS = 14 * BARS_PER_DAY


def _timestamps(count: int, start: datetime | None = None) -> list[datetime]:
    start = start or datetime(2025, 4, 1, tzinfo=timezone.utc)
    return [start + timedelta(minutes=5 * index) for index in range(count)]

def _minimal_fold_sample() -> list[datetime]:
    april_warmup = _timestamps(LOOKBACK_BARS)
    return april_warmup + [
        datetime(2025, 5, 1, tzinfo=timezone.utc),
        datetime(2025, 6, 1, tzinfo=timezone.utc),
        datetime(2025, 7, 1, tzinfo=timezone.utc),
    ]


def _prices(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic, non-degenerate log-price pair with a stable OLS relation."""
    index = np.arange(count, dtype=float)
    log_btc = np.log(60_000.0) + 0.0001 * index
    log_hype = np.log(20.0) + 0.82 * (log_btc - log_btc[0]) + 0.002 * np.sin(index / 9.0)
    return np.exp(log_btc), np.exp(log_hype)


def _shock_before_signal(signal_index: int, count: int) -> tuple[list[datetime], np.ndarray, np.ndarray]:
    timestamps = _timestamps(count)
    btc, hype = _prices(count)
    # A residual visible at signal_index only because it belongs to its past.
    hype[signal_index - 1] *= 1.35
    return timestamps, btc, hype


def test_signal_beta_and_zscore_at_a_row_are_strictly_past_only():
    signal_index = LOOKBACK_BARS + 9
    timestamps, btc, hype = _shock_before_signal(signal_index, signal_index + 3)

    baseline = rolling_signals(MODELS[0], timestamps, btc, hype)[signal_index]
    mutated_hype = hype.copy()
    mutated_hype[signal_index] *= 10.0
    mutated = rolling_signals(MODELS[0], timestamps, btc, mutated_hype)[signal_index]

    assert baseline["ready"] is True
    assert mutated["ready"] is True
    assert baseline["signal_index"] == mutated["signal_index"] == signal_index
    assert baseline["beta"] == pytest.approx(mutated["beta"], abs=1e-12)
    assert baseline["z_score"] == pytest.approx(mutated["z_score"], abs=1e-12)


def _completed_round_trip() -> tuple[list[datetime], dict]:
    signal_index = LOOKBACK_BARS + 9
    timestamps, btc, hype = _shock_before_signal(signal_index, signal_index + 6)
    result = run_backtest(
        MODELS[0],
        timestamps,
        btc,
        hype,
        start_index=signal_index,
        end_index=len(timestamps),
        fee_bps=20.0,
    )
    return timestamps, result


def test_entry_uses_the_next_five_minute_vwap_after_the_signal():
    timestamps, result = _completed_round_trip()
    trade = result["trades"][0]
    assert result["trade_count"] == 1
    assert trade["entry_signal_index"] == LOOKBACK_BARS + 9

    assert trade["entry_fill_index"] == trade["entry_signal_index"] + 1
    assert trade["entry_fill_timestamp"] == int(
        timestamps[trade["entry_fill_index"]].astimezone(timezone.utc).timestamp()
    )


def test_completed_round_trip_charges_four_half_gross_leg_fees():
    _, result = _completed_round_trip()
    trade = result["trades"][0]

    # Two normalized legs enter and two exit: 2 * 20 bps of gross = 40 bps.
    assert trade["cost"] == pytest.approx(0.004)
    assert trade["gross_return"] - trade["net_return"] == pytest.approx(0.004)
    assert result["total_cost"] == pytest.approx(0.004)
    assert result["turnover"] == pytest.approx(2.0)


def test_gross_neutral_weights_use_hype_unit_and_negative_beta_btc_leg():
    long_residual = gross_neutral_weights(beta=3.0, side=1)
    short_residual = gross_neutral_weights(beta=3.0, side=-1)

    assert long_residual["HYPE"] == pytest.approx(0.25)
    assert long_residual["BTC"] == pytest.approx(-0.75)
    assert sum(abs(weight) for weight in long_residual.values()) == pytest.approx(1.0)
    assert short_residual["HYPE"] == pytest.approx(-long_residual["HYPE"])
    assert short_residual["BTC"] == pytest.approx(-long_residual["BTC"])


def test_open_position_is_liquidated_at_the_terminal_vwap():
    signal_index = LOOKBACK_BARS + 5
    timestamps, btc, hype = _shock_before_signal(signal_index, signal_index + 2)
    result = run_backtest(
        MODELS[0],
        timestamps,
        btc,
        hype,
        start_index=signal_index,
        end_index=len(timestamps),
        fee_bps=20.0,
    )
    trade = result["trades"][0]
    assert result["trade_count"] == 1
    assert trade["entry_signal_index"] == signal_index

    assert trade["exit_reason"] == "terminal_liquidation"
    assert trade["exit_fill_index"] == len(timestamps) - 1
    assert trade["exit_fill_timestamp"] == int(timestamps[-1].astimezone(timezone.utc).timestamp())


def test_net_drawdown_marks_paid_entry_fee_before_terminal_exit(monkeypatch):
    signal_index = LOOKBACK_BARS + 9
    timestamps, btc, hype = _shock_before_signal(signal_index, signal_index + 4)
    entry_fill_index = signal_index + 1
    btc[entry_fill_index:] = btc[entry_fill_index]
    hype[entry_fill_index:] = hype[entry_fill_index]
    model = replace(MODELS[0], exit_z=-1.0, stop_z=float("inf"))

    captured_curves: list[tuple[float, ...]] = []
    original_maximum_drawdown = study._maximum_drawdown

    def capture_maximum_drawdown(equity_curve):
        captured_curves.append(tuple(equity_curve))
        return original_maximum_drawdown(equity_curve)

    monkeypatch.setattr(study, "_maximum_drawdown", capture_maximum_drawdown)
    result = run_backtest(
        model,
        timestamps,
        btc,
        hype,
        start_index=signal_index,
        end_index=len(timestamps),
        fee_bps=20.0,
    )

    entry_cost = 0.002
    net_curve = captured_curves[0]
    assert net_curve[1:-1] == pytest.approx([1.0 - entry_cost] * 3)
    assert original_maximum_drawdown(net_curve[:2]) == pytest.approx(-entry_cost)
    assert net_curve[-1] == pytest.approx(1.0 - 2.0 * entry_cost)
    assert result["max_drawdown"] == pytest.approx(-2.0 * entry_cost)
    assert result["net_return"] == pytest.approx(-2.0 * entry_cost)
    assert result["trades"][0]["gross_return"] == pytest.approx(0.0)
    assert result["trades"][0]["cost"] == result["total_cost"] == pytest.approx(2.0 * entry_cost)


def test_monthly_folds_are_fixed_chronological_disjoint_and_model_agnostic():
    timestamps = _timestamps(122 * BARS_PER_DAY)
    folds = fixed_month_folds(timestamps)

    assert tuple(folds) == ("April", "May", "June", "July")
    bounds = tuple(folds.values())
    assert all(start < end for start, end in bounds)
    assert all(left[1] <= right[0] for left, right in zip(bounds, bounds[1:]))
    assert len({index for start, end in bounds for index in range(start, end)}) == sum(
        end - start for start, end in bounds
    )
    assert len(MODELS) == 3
    assert len({model.name for model in MODELS}) == 3
    assert not any("select" in str(key).lower() or "best" in str(key).lower() for key in folds)
    evaluation_timestamps = _minimal_fold_sample()
    btc, hype = _prices(len(evaluation_timestamps))
    evaluated = evaluate_fixed_folds(evaluation_timestamps, btc, hype)
    model_names = {model.name for model in MODELS}
    assert set(evaluated) == model_names
    assert all(tuple(model_folds) == ("April", "May", "June", "July") for model_folds in evaluated.values())
    assert not any(
        "select" in str(key).lower() or "best" in str(key).lower()
        for model_folds in evaluated.values()
        for key in model_folds
    )
