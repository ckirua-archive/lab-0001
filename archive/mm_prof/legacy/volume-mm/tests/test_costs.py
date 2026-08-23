from __future__ import annotations

import numpy as np
import pytest

from volume_mm.constants import MarketType
from volume_mm.costs import (
    ExecutionCostModel,
    MarketIdentity,
    MissingDepthPolicy,
    compare_inventory_baseline,
    evaluate_two_sided_quotes,
    execution_costs,
    markout_outcomes,
)


MARKET = MarketIdentity("binance", MarketType.UM, "BTCUSDT")


def test_execution_costs_charge_each_nonzero_side_in_explicit_bps() -> None:
    costs = execution_costs(
        MARKET,
        [1_000, 2_000, 3_000],
        [1.0, -2.0, 0.0],
        depth_sizes=[10.0, 20.0, np.nan],
        model=ExecutionCostModel(half_spread_bps=1.0, fee_bps=2.0, impact_bps_at_full_depth=10.0),
    )

    np.testing.assert_allclose(costs.half_spread_bps, [1.0, 1.0, 0.0])
    np.testing.assert_allclose(costs.fee_bps, [2.0, 2.0, 0.0])
    np.testing.assert_allclose(costs.impact_bps, [1.0, 1.0, 0.0])
    np.testing.assert_allclose(costs.total_bps, [4.0, 4.0, 0.0])
    np.testing.assert_allclose(costs.total_return, [0.0004, 0.0004, 0.0])
    assert costs.available.tolist() == [True, True, True]
    assert not costs.total_bps.flags.writeable


def test_missing_depth_is_never_silently_treated_as_liquidity() -> None:
    model = ExecutionCostModel(impact_bps_at_full_depth=5.0)
    with pytest.raises(ValueError, match="requires finite positive depth"):
        execution_costs(MARKET, [1_000], [1.0], model=model)

    unavailable = execution_costs(
        MARKET,
        [1_000, 2_000],
        [1.0, 0.0],
        depth_sizes=[np.nan, np.nan],
        model=ExecutionCostModel(
            impact_bps_at_full_depth=5.0,
            missing_depth_policy=MissingDepthPolicy.UNAVAILABLE,
        ),
    )
    assert unavailable.available.tolist() == [False, True]
    assert np.isnan(unavailable.total_bps[0])
    assert unavailable.total_bps[1] == 0.0


def test_markout_reports_directional_signs_cost_and_adverse_selection() -> None:
    result = markout_outcomes(
        MARKET,
        [1_000, 2_000],
        [1_500, 2_500],
        [100.0, 100.0],
        [101.0, 101.0],
        [1.0, -1.0],
        model=ExecutionCostModel(half_spread_bps=2.0, fee_bps=1.0),
    )

    np.testing.assert_allclose(result.gross_return, [0.01, -0.01])
    np.testing.assert_allclose(result.cost_bps, [3.0, 3.0])
    np.testing.assert_allclose(result.net_return, [0.0097, -0.0103])
    assert result.adverse_selection.tolist() == [False, True]
    assert not result.net_return.flags.writeable


def test_two_sided_quotes_apply_costs_to_both_bid_and_ask_fills() -> None:
    result = evaluate_two_sided_quotes(
        MARKET,
        [1_000],
        [2_000],
        [100.0],
        [101.0],
        bid_order_sizes=[2.0],
        ask_order_sizes=[2.0],
        model=ExecutionCostModel(half_spread_bps=1.0),
    )

    np.testing.assert_allclose(result.bid.cost_bps, [1.0])
    np.testing.assert_allclose(result.ask.cost_bps, [1.0])
    np.testing.assert_allclose(result.bid.net_return, [0.0099])
    np.testing.assert_allclose(result.ask.net_return, [-0.0101])
    np.testing.assert_allclose(result.gross_return, [0.0])
    np.testing.assert_allclose(result.cost_bps, [1.0])
    np.testing.assert_allclose(result.net_return, [-0.0001])


def test_candidate_can_beat_inventory_baseline_under_identical_costs() -> None:
    comparison = compare_inventory_baseline(
        MARKET,
        [1_000, 2_000],
        [1_500, 2_500],
        [100.0, 100.0],
        [101.0, 99.0],
        candidate_signed_order_sizes=[1.0, -1.0],
        inventory_sizes=[5.0, -5.0],
        model=ExecutionCostModel(half_spread_bps=2.0, fee_bps=1.0),
    )

    np.testing.assert_allclose(comparison.baseline_signed_order_sizes, [-1.0, 1.0])
    np.testing.assert_allclose(comparison.candidate.cost_bps, comparison.baseline.cost_bps)
    np.testing.assert_allclose(comparison.excess_net_return, [0.02, 0.02])
    assert comparison.beats_baseline.tolist() == [True, True]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: execution_costs(MARKET, [2_000, 1_000], [1.0, 1.0]),
            "nondecreasing",
        ),
        (
            lambda: execution_costs(MARKET, [1_000], [float("nan")]),
            "finite",
        ),
        (
            lambda: execution_costs(MARKET, [1_000], [1.0, 2.0]),
            "matching lengths",
        ),
        (
            lambda: markout_outcomes(MARKET, [1_000], [1_000], [100.0], [101.0], [1.0]),
            "strictly later",
        ),
        (
            lambda: evaluate_two_sided_quotes(
                MARKET, [1_000], [2_000], [100.0], [101.0], [-1.0], [1.0]
            ),
            "non-negative",
        ),
        (
            lambda: execution_costs("binance:um:BTCUSDT", [1_000], [1.0]),  # type: ignore[arg-type]
            "mixed-market",
        ),
    ],
)
def test_cost_inputs_fail_fast(call: object, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        call()  # type: ignore[operator]
