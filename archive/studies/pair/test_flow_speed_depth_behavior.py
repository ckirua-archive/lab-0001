import json

import numpy as np

import pytest

from flow_speed_depth_behavior import (
    ASSETS,
    BehaviorObservation,
    assign_behavior_bins,
    build_behavior_study,
    fixed_bin,
    render_markdown,
    utc_day_cluster_bootstrap,
)


@pytest.mark.parametrize(
    ("kind", "value", "expected"),
    [
        ("flow_delta", -0.1000001, "negative"),
        ("flow_delta", -0.1, "neutral"),
        ("flow_delta", 0.1, "neutral"),
        ("flow_delta", 0.1000001, "positive"),
        ("relative_trade_speed", 0.499999, "slow"),
        ("relative_trade_speed", 0.5, "typical"),
        ("relative_trade_speed", 2.0, "typical"),
        ("relative_trade_speed", 2.000001, "fast"),
        ("depth_imbalance_0_2pct", -0.200001, "negative"),
        ("depth_imbalance_0_2pct", -0.2, "neutral"),
        ("depth_imbalance_0_2pct", 0.2, "neutral"),
        ("depth_imbalance_0_2pct", 0.200001, "positive"),
    ],
)
def test_fixed_bins_use_predeclared_boundaries(kind, value, expected):
    assert fixed_bin(value, kind) == expected


def test_missing_or_nonfinite_values_are_not_silently_binned():
    assert fixed_bin(None, "flow_delta") is None
    assert fixed_bin(float("nan"), "relative_trade_speed") is None


@pytest.mark.parametrize(
    ("flow", "depth", "expected"),
    [
        (-0.100001, -0.100001, "negative_agreement"),
        (0.100001, 0.100001, "positive_agreement"),
        (0.100001, -0.100001, "flow_positive_depth_negative"),
        (-0.100001, 0.100001, "flow_negative_depth_positive"),
        (-0.1, -1.0, "neutral_or_one_sided"),
        (1.0, 0.1, "neutral_or_one_sided"),
    ],
)
def test_flow_depth_relation_uses_fixed_point_one_signs(flow, depth, expected):
    bins = assign_behavior_bins(flow, 1.0, depth)
    assert bins["flow_depth_relation"] == expected


def test_day_cluster_bootstrap_is_deterministic_and_resamples_whole_days():
    observations = [
        BehaviorObservation("2026-06-01", 10.0, True),
        BehaviorObservation("2026-06-01", 14.0, True),
        BehaviorObservation("2026-06-02", -20.0, False),
        BehaviorObservation("2026-06-02", -24.0, False),
        BehaviorObservation("2026-06-03", 2.0, True),
        BehaviorObservation("2026-06-03", 4.0, False),
    ]

    first = utc_day_cluster_bootstrap(observations, replicates=256, seed=917)
    second = utc_day_cluster_bootstrap(observations, replicates=256, seed=917)
    another_seed = utc_day_cluster_bootstrap(observations, replicates=256, seed=918)

    assert first == second
    assert first != another_seed


def test_cluster_bootstrap_draws_complete_utc_day_clusters():
    observations = [
        BehaviorObservation("2026-06-01", 0.0, False),
        BehaviorObservation("2026-06-01", 10.0, True),
        BehaviorObservation("2026-06-02", 100.0, True),
    ]
    seed = 23
    chosen_days = np.random.default_rng(seed).integers(0, 2, size=2)
    clusters = (
        [(0.0, 0.0), (10.0, 1.0)],
        [(100.0, 1.0)],
    )
    sampled = [
        outcome
        for chosen_day in chosen_days
        for outcome in clusters[int(chosen_day)]
    ]
    expected_return = np.mean([item[0] for item in sampled])
    expected_up = np.mean([item[1] for item in sampled])

    result = utc_day_cluster_bootstrap(observations, replicates=1, seed=seed)

    assert result["successful_replicates"] == 1
    assert result["mean_forward_close_return_bps"][
        "percentile_95_interval"
    ] == pytest.approx([expected_return, expected_return])
    assert result["up_rate"]["percentile_95_interval"] == pytest.approx(
        [expected_up, expected_up]
    )


def test_cluster_bootstrap_degenerate_days_have_zero_uncertainty():
    observations = [
        BehaviorObservation("2026-06-01", 7.0, True),
        BehaviorObservation("2026-06-01", 7.0, True),
        BehaviorObservation("2026-06-02", 7.0, True),
    ]

    result = utc_day_cluster_bootstrap(observations, replicates=32, seed=4)

    mean_result = result["mean_forward_close_return_bps"]
    up_result = result["up_rate"]
    assert mean_result["point_estimate"] == pytest.approx(7.0)
    assert mean_result["bootstrap_standard_error"] == pytest.approx(0.0)
    assert mean_result["percentile_95_interval"] == pytest.approx([7.0, 7.0])
    assert up_result["point_estimate"] == pytest.approx(1.0)
    assert up_result["bootstrap_standard_error"] == pytest.approx(0.0)
    assert up_result["percentile_95_interval"] == pytest.approx([1.0, 1.0])


def test_serialized_protocol_and_markdown_use_close_to_close_target_timing():
    study = build_behavior_study(
        {asset: [] for asset in ASSETS},
        bootstrap_replicates=0,
    )
    protocol = study["protocol"]
    serialized_protocol = json.dumps(protocol, sort_keys=True)
    markdown = render_markdown(study)

    assert protocol["decision_time"] == (
        "features and decision are known at footprint close[i]"
    )
    assert "forward return starts at close[i]" in protocol["causality"]
    assert "ends strictly after i at close[i+h]" in protocol["causality"]
    assert "from close[i] to close[i+h]" in protocol["outcome"]
    assert "close[i+h] is strictly after i" in protocol["outcome"]
    assert (
        "features and decision are known at footprint `close[i]`" in markdown
    )
    assert (
        "forward return interval starts at `close[i]` and ends strictly after "
        "*i* at `close[i+h]`"
    ) in markdown

    for rendered_protocol in (serialized_protocol, markdown):
        lowered = rendered_protocol.lower()
        assert "outcomes start after" not in lowered
        assert "target starts after" not in lowered
        assert "target begins strictly after" not in lowered
        assert "return starts strictly after" not in lowered
