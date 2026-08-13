from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from edge_res.research import (
    chronological_walk_forward_folds,
    evaluate_walk_forward,
    quantile_bucket_summary,
)


UTC = timezone.utc


def _observations(count: int = 6) -> pl.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return pl.DataFrame(
        {
            "ts": [start + timedelta(minutes=index) for index in range(count)],
            "signal": [float(index) for index in range(count)],
            "future_return": [float(index) for index in range(count)],
        }
    )


def test_quantile_buckets_report_conditional_distribution_and_cost() -> None:
    frame = pl.DataFrame(
        {
            "ts": [
                datetime(2026, 1, 1, minute=minute, tzinfo=UTC)
                for minute in range(4)
            ],
            "signal": [4.0, 1.0, 3.0, 2.0],
            "future_return": [40.0, 10.0, 30.0, 20.0],
        }
    )

    actual = quantile_bucket_summary(
        frame,
        "ts",
        "signal",
        "future_return",
        quantile_count=2,
        cost_per_observation=2.0,
        lower_tail_quantile=0.25,
        upper_tail_quantile=0.75,
    )

    assert actual.get_column("count").to_list() == [2, 2]
    assert actual.get_column("mean").to_list() == [15.0, 35.0]
    assert actual.get_column("median").to_list() == [15.0, 35.0]
    assert actual.get_column("lower_tail").to_list() == [12.5, 32.5]
    assert actual.get_column("upper_tail").to_list() == [17.5, 37.5]
    assert actual.get_column("cost_adjusted_mean").to_list() == [13.0, 33.0]


def test_walk_forward_folds_are_chronological_and_threshold_rule_sees_tests_only() -> None:
    frame = _observations()
    folds = chronological_walk_forward_folds(frame, "ts", folds=2)

    assert [(fold.train.height, fold.test.height) for fold in folds] == [(2, 2), (4, 2)]
    for fold in folds:
        assert fold.train.get_column("ts").max() < fold.test.get_column("ts").min()

    rule_inputs: list[list[float]] = []

    def threshold_rule(signal: pl.Series) -> pl.Series:
        rule_inputs.append(signal.to_list())
        return signal >= 3.0

    actual = evaluate_walk_forward(
        frame,
        "ts",
        "signal",
        "future_return",
        threshold_rule,
        folds=2,
    )

    assert rule_inputs == [[2.0, 3.0], [4.0, 5.0]]
    assert actual.get_column("count").to_list() == [1, 2]
    assert actual.get_column("mean").to_list() == [3.0, 4.5]
    assert actual.get_column("lower_tail").to_list() == [3.0, 4.05]
    assert actual.get_column("upper_tail").to_list() == [3.0, 4.95]


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (
            lambda: quantile_bucket_summary(
                _observations(), "ts", "missing", "future_return"
            ),
            ValueError,
        ),
        (
            lambda: quantile_bucket_summary(
                _observations().with_columns(pl.lit("x").alias("signal")),
                "ts",
                "signal",
                "future_return",
            ),
            TypeError,
        ),
        (
            lambda: quantile_bucket_summary(
                _observations(), "ts", "signal", "future_return", quantile_count=1
            ),
            ValueError,
        ),
        (lambda: chronological_walk_forward_folds(_observations(), "ts", folds=0), ValueError),
        (
            lambda: quantile_bucket_summary(
                _observations(),
                "ts",
                "signal",
                "future_return",
                cost_per_observation=-0.01,
            ),
            ValueError,
        ),
    ],
)
def test_research_input_validation(call: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        call()  # type: ignore[operator]
