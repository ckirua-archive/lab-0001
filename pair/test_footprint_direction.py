from datetime import datetime, timezone

import numpy as np
import pytest

from band_depth import BANDS, BandDepthSeries
from footprint300 import FootprintSeries
from footprint_direction import (
    CausalFeatureRows,
    DesignMatrix,
    DirectionStudyError,
    build_causal_feature_rows,
    build_causal_matrix,
    calculate_metrics,
    fit_fixed_logistic,
    fit_l2_logistic,
    fit_may_transform,
    model_document,
    predict_probabilities,
    roc_auc_with_ties,
    render_markdown,
    split_for_timestamp,
    transform_features,
)


def _milliseconds(value):
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp() * 1000)


def _footprints(
    end_ms,
    *,
    close=None,
    high=None,
    low=None,
    duration_ms=None,
    notional=None,
    delta=None,
    poc=None,
    mean_buy_size=None,
    mean_sell_size=None,
):
    end_ms = np.asarray(end_ms, dtype=np.int64)
    count = end_ms.size

    def values(value, default):
        if value is None:
            value = default
        if np.isscalar(value):
            value = np.full(count, value)
        return np.asarray(value, dtype=float)

    close = values(close, 100.0)
    high = values(high, close + 1.0)
    low = values(low, close - 1.0)
    duration_ms = values(duration_ms, 1_000.0).astype(np.int64)
    notional = values(notional, 30_000.0)
    delta = values(delta, 0.0)
    poc = values(poc, close)
    volume = notional / close
    buy_notional = (notional + delta) / 2.0
    sell_notional = (notional - delta) / 2.0
    duration_seconds = np.maximum(duration_ms, 1) / 1_000.0
    buy_count = np.full(count, 150, dtype=np.int64)
    sell_count = np.full(count, 150, dtype=np.int64)
    mean_size = volume / 300.0
    mean_buy_size = values(mean_buy_size, mean_size)
    mean_sell_size = values(mean_sell_size, mean_size)
    return FootprintSeries(
        end_ts=end_ms,
        open=close,
        high=high,
        low=low,
        close=close,
        vwap=close,
        volume=volume,
        buy_volume=volume / 2.0,
        sell_volume=volume / 2.0,
        delta=np.zeros(count),
        poc=poc,
        vah=close + 0.5,
        val=close - 0.5,
        sell_low=np.full(count, np.nan),
        buy_high=np.full(count, np.nan),
        largest_gap_low=np.full(count, np.nan),
        largest_gap_high=np.full(count, np.nan),
        largest_gap_ticks=np.zeros(count, dtype=np.int64),
        hour_utc=np.zeros(count, dtype=np.uint8),
        session_id=np.zeros(count, dtype=np.uint8),
        start_ms=end_ms - duration_ms,
        end_ms=end_ms,
        duration_ms=duration_ms,
        buy_count=buy_count,
        sell_count=sell_count,
        notional=notional,
        buy_notional=buy_notional,
        sell_notional=sell_notional,
        notional_delta=delta,
        mean_buy_size=mean_buy_size,
        mean_sell_size=mean_sell_size,
        max_buy_size=mean_buy_size,
        max_sell_size=mean_sell_size,
        trades_per_second=300.0 / duration_seconds,
        volume_per_second=volume / duration_seconds,
        notional_per_second=notional / duration_seconds,
    )


def _depth(timestamp_ms, *, bid_scale=None, ask_scale=None):
    timestamp_ms = np.asarray(timestamp_ms, dtype=np.int64)
    count = timestamp_ms.size
    bands = np.asarray(BANDS, dtype=float)
    cumulative = np.arange(1.0, len(BANDS) + 1.0)

    def scales(value):
        if value is None:
            value = np.ones(count)
        return np.asarray(value, dtype=float).reshape(count, 1)

    bid_depth = scales(bid_scale) * cumulative
    ask_depth = scales(ask_scale) * cumulative
    bid_average = 100.0 * (1.0 - bands / 200.0)
    ask_average = 100.0 * (1.0 + bands / 200.0)
    return BandDepthSeries(
        timestamp_ms=timestamp_ms,
        bid_depth=bid_depth,
        ask_depth=ask_depth,
        bid_notional=bid_depth * bid_average,
        ask_notional=ask_depth * ask_average,
    )


def _causal_rows(end_ms, *, flow=None, depth=None, close=None):
    end_ms = np.asarray(end_ms, dtype=np.int64)
    count = end_ms.size
    positions = np.arange(count, dtype=float)
    if flow is None:
        flow = np.column_stack(
            (
                np.sin(positions),
                np.cos(positions),
                (positions % 7.0) / 7.0,
                (positions % 5.0 - 2.0) / 5.0,
                (positions % 11.0) / 11.0,
            )
        )
    if depth is None:
        depth = np.column_stack(
            (
                np.sin(positions / 3.0),
                np.cos(positions / 4.0),
                np.sin(positions / 5.0),
                (positions % 13.0) / 13.0,
                np.cos(positions / 6.0),
                positions % 60.0,
            )
        )
    if close is None:
        close = 100.0 + ((np.arange(count) % 4) >= 2)
    close = np.asarray(close, dtype=float)
    target_end = np.full((count, 3), -1, dtype=np.int64)
    returns = np.full((count, 3), np.nan)
    targets = np.full((count, 3), np.nan)
    for column, horizon in enumerate((1, 3, 10)):
        available = count - horizon
        if available <= 0:
            continue
        target_end[:available, column] = end_ms[horizon:]
        values = (close[horizon:] / close[:available] - 1.0) * 10_000.0
        returns[:available, column] = values
        targets[:available, column] = values > 0.0
    return CausalFeatureRows(
        asset="BTC",
        index=np.arange(count),
        end_ms=end_ms,
        close=close,
        depth_timestamp_ms=end_ms,
        flow_features=flow,
        depth_features=depth,
        target_end_ms=target_end,
        forward_return_bps=returns,
        up_target=targets,
    )


def _may_matrix(x, y):
    x = np.asarray(x, dtype=float)
    return DesignMatrix(
        asset="BTC",
        horizon=1,
        model_name="flow_only",
        split="May",
        feature_names=(
            "normalized_notional_delta",
            "log_trade_speed_relative_median",
            "log_notional_speed_relative_median",
            "mean_trade_size_imbalance",
            "poc_migration_8_normalized",
        ),
        row_indices=np.arange(x.shape[0]),
        x=x,
        y=np.asarray(y, dtype=float),
        forward_return_bps=np.where(np.asarray(y), 1.0, -1.0),
    )

def test_rolling_references_are_strictly_prior_and_target_endpoints_follow_i():
    count = 312
    start = _milliseconds("2026-05-01T00:00:00")
    end_ms = start + np.arange(count, dtype=np.int64) * 1_000
    durations = np.full(count, 100_000)
    durations[:150] = 300_000
    durations[300] = 30_000
    pocs = np.full(count, 100.0)
    pocs[292] = 99.0
    pocs[300] = 101.0
    closes = np.full(count, 100.0)
    closes[301] = 101.0
    highs = closes + 1.0
    lows = closes - 1.0
    highs[300] = 1_000.0
    lows[300] = 1.0
    deltas = np.zeros(count)
    deltas[300] = 6_000.0
    mean_buys = np.ones(count)
    mean_sells = np.ones(count)
    mean_buys[300] = 2.0
    footprints = _footprints(
        end_ms,
        close=closes,
        high=highs,
        low=lows,
        duration_ms=durations,
        delta=deltas,
        poc=pocs,
        mean_buy_size=mean_buys,
        mean_sell_size=mean_sells,
    )
    bid_scale = np.full(count, 3.0)
    ask_scale = np.full(count, 3.0)
    bid_scale[:150] = 1.0
    ask_scale[:150] = 1.0
    bid_scale[300] = 9.0
    ask_scale[300] = 1.0
    depth = _depth(end_ms - 100, bid_scale=bid_scale, ask_scale=ask_scale)

    rows = build_causal_feature_rows(
        "BTC", footprints, depth, max_depth_staleness_ms=1_000_000
    )
    row = rows[300]
    assert row.normalized_notional_delta == pytest.approx(0.2)
    assert row.mean_trade_size_imbalance == pytest.approx(1.0 / 3.0)
    assert row.depth_imbalance_0_2pct == pytest.approx(0.8)
    assert row.depth_imbalance_1pct == pytest.approx(0.8)
    assert row.depth_imbalance_5pct == pytest.approx(0.8)
    assert row.depth_staleness_seconds == pytest.approx(0.1)

    assert row.log_trade_speed_relative_median == pytest.approx(np.log(5.0))
    assert row.log_notional_speed_relative_median == pytest.approx(np.log(5.0))
    assert row.poc_migration_8_normalized == pytest.approx(1.0)
    current_total = depth.bid_notional[300, 0] + depth.ask_notional[300, 0]
    prior_total = np.median(
        depth.bid_notional[:300, 0] + depth.ask_notional[:300, 0]
    )
    assert row.log_depth_notional_0_2pct_relative_median == pytest.approx(
        np.log(current_total / prior_total)
    )
    assert row.depth_imbalance_0_2pct_change == pytest.approx(
        row.depth_imbalance_0_2pct
    )
    assert row.target_end_ms[1] == int(end_ms[301])
    assert row.forward_close_return_bps[1] == pytest.approx(100.0)
    assert row.up_target[1] == 1
    assert rows[-1].target_end_ms[1] is None
    assert rows[-1].forward_close_return_bps[1] is None
    assert rows.flow_features.flags.writeable is False
    with pytest.raises(TypeError):
        row.up_target[1] = 0


def test_depth_alignment_never_uses_a_snapshot_after_footprint_completion():
    count = 304
    start = _milliseconds("2026-05-01T00:00:00")
    end_ms = start + np.arange(count, dtype=np.int64) * 1_000
    footprints = _footprints(end_ms)
    timestamps = end_ms - 100
    ordinary = _depth(timestamps)
    inserted_timestamps = np.insert(timestamps, 301, end_ms[300] + 1)
    scales = np.insert(np.ones(count), 301, 1_000.0)
    with_future = _depth(
        inserted_timestamps, bid_scale=scales, ask_scale=np.ones(count + 1)
    )

    original = build_causal_feature_rows(
        "BTC", footprints, ordinary, max_depth_staleness_ms=1_000_000
    )
    mutated = build_causal_feature_rows(
        "BTC", footprints, with_future, max_depth_staleness_ms=1_000_000
    )

    assert mutated.depth_timestamp_ms[300] == timestamps[300]
    assert mutated.depth_timestamp_ms[300] <= mutated.end_ms[300]
    assert mutated.depth_features[300] == pytest.approx(original.depth_features[300])


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        ("2026-04-30T23:59:59.999", "April"),
        ("2026-05-01T00:00:00", "May"),
        ("2026-05-31T23:59:59.999", "May"),
        ("2026-06-01T00:00:00", "June"),
        ("2026-07-01T00:00:00", "July"),
        ("2026-08-01T00:00:00", "Other"),
    ],
)
def test_calendar_split_boundaries_are_utc_half_open(timestamp, expected):
    assert split_for_timestamp(_milliseconds(timestamp)) == expected


def test_matrix_excludes_targets_that_cross_a_split_boundary():
    timestamps = [
        _milliseconds("2026-05-30T00:00:00"),
        _milliseconds("2026-05-31T23:59:59"),
        *[
            _milliseconds(f"2026-06-{day:02d}T00:00:00")
            for day in range(1, 12)
        ],
        _milliseconds("2026-06-30T23:59:59"),
        _milliseconds("2026-07-01T00:00:00"),
    ]
    rows = _causal_rows(timestamps)

    may = build_causal_matrix(rows, 1, "combined", "May")
    june = build_causal_matrix(rows, 1, "combined", "June")

    assert may.row_indices.tolist() == [0]
    assert 1 not in may.row_indices
    assert 13 not in june.row_indices


def test_required_missing_depth_excludes_depth_models_and_matched_flow():
    start = _milliseconds("2026-05-01T00:00:00")
    timestamps = start + np.arange(12, dtype=np.int64) * 60_000
    depth = np.zeros((12, 6), dtype=float)
    depth[2, 0] = np.nan
    rows = _causal_rows(timestamps, depth=depth)

    flow = build_causal_matrix(rows, 1, "flow_only", "May")
    flow_matched = build_causal_matrix(rows, 1, "flow_matched", "May")
    depth_only = build_causal_matrix(rows, 1, "depth_only", "May")
    combined = build_causal_matrix(rows, 1, "combined", "May")

    assert 2 in flow.row_indices
    assert 2 not in flow_matched.row_indices
    assert 2 not in depth_only.row_indices
    assert 2 not in combined.row_indices


@pytest.mark.parametrize(
    ("split", "start"),
    [
        ("May", "2026-05-01T00:00:00"),
        ("June", "2026-06-01T00:00:00"),
        ("July", "2026-07-01T00:00:00"),
    ],
)
def test_flow_matched_uses_combined_masks_and_targets_with_only_flow_columns(
    split, start
):
    timestamps = _milliseconds(start) + np.arange(24, dtype=np.int64) * 60_000
    original = _causal_rows(timestamps)
    mutated_depth = np.array(original.depth_features, copy=True)
    mutated_depth[2] = np.nan
    mutated_depth[7, 4] = np.nan
    mutated = _causal_rows(
        timestamps,
        flow=np.array(original.flow_features, copy=True),
        depth=mutated_depth,
        close=np.array(original.close, copy=True),
    )

    for horizon in (1, 3, 10):
        original_flow = build_causal_matrix(original, horizon, "flow_only", split)
        flow = build_causal_matrix(mutated, horizon, "flow_only", split)
        flow_matched = build_causal_matrix(
            mutated, horizon, "flow_matched", split
        )
        combined = build_causal_matrix(mutated, horizon, "combined", split)

        assert np.array_equal(flow.row_indices, original_flow.row_indices)
        assert len(flow) > len(flow_matched)
        assert np.array_equal(flow_matched.row_indices, combined.row_indices)
        assert np.array_equal(flow_matched.y, combined.y)
        assert np.array_equal(
            flow_matched.forward_return_bps, combined.forward_return_bps
        )
        assert np.array_equal(
            flow_matched.x, mutated.flow_features[combined.row_indices]
        )
        assert flow_matched.x.shape[1] == mutated.flow_features.shape[1]

    if split == "May":
        may_matched = build_causal_matrix(mutated, 1, "flow_matched", "May")
        may_combined = build_causal_matrix(mutated, 1, "combined", "May")
        document = model_document(fit_fixed_logistic(may_matched))

        assert document["model"] == "flow_matched"
        assert document["sample_scope"] == (
            "combined_flow_and_depth_complete_case_rows"
        )
        assert document["training_count"] == len(may_combined)
        assert document["feature_names"] == list(may_matched.feature_names)
        assert not {"model_selection", "selected_model", "selected"} & document.keys()
        metrics = calculate_metrics(
            may_matched.y,
            np.full(len(may_matched), 0.5),
            may_matched.forward_return_bps,
        )
        report = render_markdown(
            {
                "study_schema_version": 1,
                "results": [
                    {
                        "asset": "BTC",
                        "horizon_footprints": 1,
                        "model": "flow_matched",
                        "sample_scope": document["sample_scope"],
                        "may_frozen_model": document,
                        "June": metrics,
                        "July": metrics,
                    }
                ],
            }
        )
        assert "flow_matched (matched combined complete-case)" in report
        assert "`flow_matched` is the only valid incremental-depth comparator" in report


def test_may_only_fit_is_invariant_to_june_and_july_mutations():
    may_start = _milliseconds("2026-05-01T00:00:00")
    timestamps = may_start + np.arange(75, dtype=np.int64) * 86_400_000
    original = _causal_rows(timestamps)
    mutated_flow = np.array(original.flow_features, copy=True)
    mutated_depth = np.array(original.depth_features, copy=True)
    after_may = timestamps >= _milliseconds("2026-06-01T00:00:00")
    mutated_flow[after_may] = mutated_flow[after_may] * 10_000.0 + 777.0
    mutated_depth[after_may] = mutated_depth[after_may] * -9_000.0
    mutated = _causal_rows(
        timestamps,
        flow=mutated_flow,
        depth=mutated_depth,
        close=np.array(original.close, copy=True),
    )

    first = fit_fixed_logistic(
        build_causal_matrix(original, 1, "flow_only", "May")
    )
    second = fit_fixed_logistic(
        build_causal_matrix(mutated, 1, "flow_only", "May")
    )

    assert second.coefficients == pytest.approx(
        first.coefficients, rel=0.0, abs=0.0
    )
    assert second.transform.lower == pytest.approx(
        first.transform.lower, rel=0.0, abs=0.0
    )
    assert second.transform.upper == pytest.approx(
        first.transform.upper, rel=0.0, abs=0.0
    )
    assert second.transform.mean == pytest.approx(
        first.transform.mean, rel=0.0, abs=0.0
    )
    assert second.transform.scale == pytest.approx(
        first.transform.scale, rel=0.0, abs=0.0
    )


def test_may_winsorization_and_standardization_are_frozen_and_population_scaled():
    base = np.arange(100, dtype=float)
    x = np.column_stack((base, base**2, -base, base % 9.0, np.ones(100)))
    matrix = _may_matrix(x, np.arange(100) % 2)

    transform = fit_may_transform(matrix)
    expected_lower = np.quantile(x, 0.01, axis=0, method="linear")
    expected_upper = np.quantile(x, 0.99, axis=0, method="linear")
    clipped = np.clip(x, expected_lower, expected_upper)
    expected_scale = np.std(clipped, axis=0, ddof=0)
    expected_scale[expected_scale <= np.finfo(float).eps] = 1.0
    extreme = np.array([[-1e9, -1e9, 1e9, -1e9, 999.0]])
    transformed = transform_features(transform, extreme)

    assert transform.lower == pytest.approx(expected_lower)
    assert transform.upper == pytest.approx(expected_upper)
    assert transform.mean == pytest.approx(np.mean(clipped, axis=0))
    assert transform.scale == pytest.approx(expected_scale)
    expected_extreme = (
        np.clip(extreme[0], expected_lower, expected_upper) - transform.mean
    ) / transform.scale
    assert transformed[0] == pytest.approx(expected_extreme)
    assert transform.lower.flags.writeable is False
    assert transformed.flags.writeable is False


def test_tied_auc_uses_average_ranks():
    assert roc_auc_with_ties(
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.1, 0.5, 0.5, 0.9]),
    ) == pytest.approx(0.875)
    assert roc_auc_with_ties(np.ones(3), np.array([0.1, 0.2, 0.3])) is None


def test_logistic_solver_converges_deterministically_and_fixed_model_is_immutable():
    scalar = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
    target = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    first, first_iterations = fit_l2_logistic(scalar, target)
    second, second_iterations = fit_l2_logistic(scalar, target)
    x = np.column_stack((scalar[:, 0], scalar[:, 0] ** 2, scalar[:, 0] ** 3, scalar[:, 0] / 2.0, -scalar[:, 0]))
    matrix = _may_matrix(x, target)
    model = fit_fixed_logistic(matrix)
    before = np.array(model.coefficients, copy=True)
    probabilities = predict_probabilities(model, x)

    assert first_iterations == second_iterations
    assert first == pytest.approx(second, rel=0.0, abs=0.0)
    assert first[1] > 0.0
    assert model.converged is True
    assert model.training_split == "May"
    assert model.l2 == pytest.approx(1.0)
    assert model.coefficients.flags.writeable is False
    assert np.all((probabilities > 0.0) & (probabilities < 1.0))
    assert model.coefficients == pytest.approx(before, rel=0.0, abs=0.0)
    with pytest.raises(ValueError):
        model.coefficients[0] = 1.0


def test_fixed_fit_rejects_validation_or_test_matrices():
    x = np.arange(30, dtype=float).reshape(6, 5)
    may = _may_matrix(x, np.arange(6) % 2)
    for split in ("June", "July"):
        held_out = DesignMatrix(
            asset=may.asset,
            horizon=may.horizon,
            model_name=may.model_name,
            split=split,
            feature_names=may.feature_names,
            row_indices=may.row_indices,
            x=may.x,
            y=may.y,
            forward_return_bps=may.forward_return_bps,
        )
        with pytest.raises(DirectionStudyError, match="May"):
            fit_fixed_logistic(held_out)
