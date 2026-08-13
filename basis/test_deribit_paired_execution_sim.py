from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest


SPEC = importlib.util.spec_from_file_location(
    "deribit_paired_execution_sim", Path(__file__).with_name("deribit_paired_execution_sim.py")
)
assert SPEC is not None and SPEC.loader is not None
sim = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sim
SPEC.loader.exec_module(sim)

A = "future:BTC_USDC-A"
B = "future:BTC_USDC-B"


def resting_order(*, queue: float = 0.0, size: float = 1.0) -> sim.RestingOrder:
    return sim.RestingOrder(
        instrument=A,
        side="bid",
        price=100.0,
        size_native=size,
        placed_ms=1_000,
        cancel_requested_ms=1_900,
        cancel_effective_ms=2_000,
        displayed_size_native=10.0,
        queue_ahead_native=queue,
    )


def tape(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"instrument": A, "trade_id": str(index), **row}
        for index, row in enumerate(rows)
    ])


def book_frame(instrument: str, rows: list[tuple[int, list[tuple[float, float]], list[tuple[float, float]]]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"instrument": instrument, "ts_ms": ts_ms, "sequence": index, "bids": bids, "asks": asks}
        for index, (ts_ms, bids, asks) in enumerate(rows)
    ])


def opportunity(placed_ms: int) -> sim.Opportunity:
    return sim.Opportunity(
        placed_ms=placed_ms,
        first_instrument=A,
        second_instrument=B,
        first_side="bid",
        first_price=100.0,
        displayed_first_size=1.0,
        first_mid=100.5,
        second_mid=110.5,
        second_bid=110.0,
        second_ask=111.0,
        calendar_spread_bps=950.0,
        residual_bps=5.0,
        first_liquidity_native=1.0,
        second_liquidity_native=2.0,
    )


def verified_specs() -> dict[str, sim.InstrumentSpec]:
    return {
        key: sim.InstrumentSpec(key, 1.0, 0.0, 0.0, 0, "synthetic verified sizing")
        for key in (A, B)
    }


def test_first_leg_uses_only_strictly_later_prints() -> None:
    prints = tape([
        {"ts_ms": 999, "price": 100.0, "size": 5.0, "side": "sell"},
        {"ts_ms": 1_000, "price": 100.0, "size": 5.0, "side": "sell"},
        {"ts_ms": 1_001, "price": 100.0, "size": 1.0, "side": "sell"},
    ])

    fill = sim.model_first_leg_fill(resting_order(), prints)

    assert fill is not None
    assert fill.fill_ms == 1_001
    assert fill.cumulative_print_volume_native == 1.0


def test_queue_threshold_requires_queue_ahead_plus_full_order() -> None:
    prints = tape([
        {"ts_ms": 1_100, "price": 100.0, "size": 5.9, "side": "sell"},
        {"ts_ms": 1_200, "price": 100.0, "size": 0.1, "side": "sell"},
    ])

    fill = sim.model_first_leg_fill(resting_order(queue=5.0, size=1.0), prints)

    assert fill is not None
    assert fill.fill_ms == 1_200
    assert fill.cumulative_print_volume_native == pytest.approx(6.0)


def test_cancel_race_is_labeled_and_print_at_effectiveness_is_rejected() -> None:
    race = sim.model_first_leg_fill(
        resting_order(),
        tape([{"ts_ms": 1_950, "price": 100.0, "size": 1.0, "side": "sell"}]),
    )
    too_late = sim.model_first_leg_fill(
        resting_order(),
        tape([{"ts_ms": 2_000, "price": 100.0, "size": 1.0, "side": "sell"}]),
    )

    assert race is not None and race.cancel_race
    assert too_late is None


def test_hedge_uses_first_book_strictly_after_latency_threshold() -> None:
    fill = sim.FirstLegFill(1_500, 100.0, 1.0, 1.0, 0.0, False)
    books = book_frame(B, [
        (1_500, [(109.0, 1.0)], [(110.0, 1.0)]),
        (1_600, [(108.0, 1.0)], [(111.0, 1.0)]),
        (1_601, [(107.0, 1.0)], [(112.0, 1.0)]),
        (1_700, [(106.0, 1.0)], [(113.0, 1.0)]),
    ])

    hedge = sim.execute_hedge(
        fill,
        first_side="ask",
        hedge_books=books,
        hedge_amount_native=1.0,
        latency_ms=100,
        max_wait_ms=100,
    )

    assert hedge.book_ms == 1_601
    assert hedge.depth.vwap == 112.0


def test_depth_insufficiency_returns_partial_not_a_complete_hedge() -> None:
    partial = sim.cross_depth(
        {"bids": [(99.0, 0.25)], "asks": [(101.0, 0.25), (102.0, 0.5)]},
        "buy",
        1.0,
    )
    failed = sim.cross_depth({"bids": [(99.0, 1.0)], "asks": []}, "buy", 1.0)

    assert partial.status == "partial"
    assert partial.executed_native == pytest.approx(0.75)
    assert partial.vwap == pytest.approx((101.0 * 0.25 + 102.0 * 0.5) / 0.75)
    assert failed.status == "failed"
    assert failed.executed_native == 0.0
    assert failed.vwap is None


def test_partial_and_failed_hedges_remain_explicit() -> None:
    fill = sim.FirstLegFill(1_000, 100.0, 1.0, 1.0, 0.0, False)
    partial_books = book_frame(B, [(1_001, [(110.0, 0.4)], [(111.0, 1.0)])])
    empty_books = partial_books.iloc[0:0]

    partial = sim.execute_hedge(
        fill, first_side="bid", hedge_books=partial_books,
        hedge_amount_native=1.0, latency_ms=0, max_wait_ms=10,
    )
    unavailable = sim.execute_hedge(
        fill, first_side="bid", hedge_books=empty_books,
        hedge_amount_native=1.0, latency_ms=0, max_wait_ms=10,
    )

    assert partial.status == "partial"
    assert partial.depth.executed_native == pytest.approx(0.4)
    assert partial.depth.requested_native - partial.depth.executed_native == pytest.approx(0.6)
    assert unavailable.status == "unavailable_book"
    assert unavailable.depth.executed_native == 0.0


def test_residual_inventory_delta_cap_blocks_next_first_leg() -> None:
    books = pd.concat([
        book_frame(A, [
            (1_000, [(100.0, 1.0)], [(101.0, 1.0)]),
            (2_000, [(100.0, 1.0)], [(101.0, 1.0)]),
        ]),
        # No post-fill B book within the 100 ms hedge wait, so the first fill remains inventory.
        book_frame(B, [(500, [(110.0, 1.0)], [(111.0, 1.0)])]),
    ], ignore_index=True)
    prints = tape([
        {"ts_ms": 1_100, "price": 100.0, "size": 1.0, "side": "sell"},
        {"ts_ms": 2_100, "price": 100.0, "size": 1.0, "side": "sell"},
    ])

    result = sim.run_scenario(
        [opportunity(1_000), opportunity(2_000)],
        books,
        prints,
        verified_specs(),
        queue_ahead_fraction=0.0,
        latency_ms=0,
        order_size_native=1.0,
        delta_cap_btc=1.0,
        native_order_cap=2.0,
        max_hedge_wait_ms=100,
    )

    assert result["summary"]["modeled_first_leg_fills"] == 1
    assert result["summary"]["hedges_unavailable_book"] == 1
    assert result["summary"]["final_residual_inventory_btc"] == 1.0
    assert result["summary"]["delta_cap_blocks"] == 1


def test_complete_verified_pair_has_executable_fee_and_pnl_components() -> None:
    opportunity_row = opportunity(1_000)
    fill = sim.FirstLegFill(1_100, 100.0, 1.0, 1.0, 0.0, False)
    hedge = sim.HedgeExecution(
        "complete", 1_100, 1_101, "sell",
        sim.DepthFill("complete", 1.0, 1.0, 110.0, 110.0, 1),
    )
    first_books = book_frame(A, [(6_102, [(102.0, 1.0)], [(103.0, 1.0)])])
    second_books = book_frame(B, [(6_102, [(112.0, 1.0)], [(113.0, 1.0)])])
    fee_specs = {
        A: sim.InstrumentSpec(A, 1.0, 0.001, 0.002, 0, "synthetic"),
        B: sim.InstrumentSpec(B, 1.0, 0.001, 0.002, 0, "synthetic"),
    }

    markout = sim.executable_pair_markout(
        opportunity=opportunity_row,
        first_fill=fill,
        hedge=hedge,
        first_books=first_books,
        second_books=second_books,
        first_spec=fee_specs[A],
        second_spec=fee_specs[B],
        hedge_amount_native=1.0,
        horizon_ms=5_000,
        max_wait_ms=10,
    )

    assert markout["status"] == "available"
    assert markout["gross_pnl_usdc"] == pytest.approx(-1.0)
    assert markout["entry_fees_usdc"] == pytest.approx(0.1 + 0.22)
    assert markout["exit_fees_usdc"] == pytest.approx(0.204 + 0.226)
    assert markout["net_pnl_usdc"] == pytest.approx(-1.75)


def test_maker_leg_selection_compares_only_executable_candidate_sides() -> None:
    books = pd.concat([
        book_frame(A, [
            (1_000, [(99.0, 10.0)], [(101.0, 0.1)]),
            (2_000, [(99.0, 10.0)], [(101.0, 0.1)]),
        ]),
        book_frame(B, [
            (1_000, [(109.0, 2.0)], [(111.0, 1.0)]),
            (2_000, [(119.0, 2.0)], [(121.0, 1.0)]),
        ]),
    ], ignore_index=True)

    opportunities = sim.build_calendar_opportunities(
        books,
        candidate_family=(A, B),
        cadence_ms=1_000,
        max_book_age_ms=0,
        signal_threshold_bps=1.0,
        lookback=1,
        min_periods=1,
    )

    assert len(opportunities) == 1
    selected = opportunities[0]
    assert selected.residual_bps > 0
    assert selected.first_instrument == B
    assert selected.first_side == "ask"
    assert selected.displayed_first_size == 1.0
    assert selected.first_liquidity_native == 1.0
    assert selected.second_liquidity_native == 10.0


def test_new_order_is_allowed_exactly_at_prior_cancel_effectiveness() -> None:
    books = pd.concat([
        book_frame(A, [(0, [(100.0, 1.0)], [(101.0, 1.0)])]),
        book_frame(B, [(0, [(110.0, 1.0)], [(111.0, 1.0)])]),
    ], ignore_index=True)
    prints = tape([
        {"ts_ms": 500, "price": 100.0, "size": 1.0, "side": "sell"},
    ])

    result = sim.run_scenario(
        [opportunity(1_000), opportunity(11_000)],
        books,
        prints,
        verified_specs(),
        queue_ahead_fraction=0.0,
        latency_ms=0,
        order_size_native=1.0,
        delta_cap_btc=2.0,
        native_order_cap=2.0,
    )

    assert result["summary"]["orders_rested"] == 2
    assert result["summary"]["modeled_first_leg_fills"] == 0


def test_missing_native_to_btc_conversion_keeps_residual_summaries_unavailable() -> None:
    books = pd.concat([
        book_frame(A, [(1_000, [(100.0, 1.0)], [(101.0, 1.0)])]),
        book_frame(B, [(500, [(110.0, 1.0)], [(111.0, 1.0)])]),
    ], ignore_index=True)
    specs = {
        A: sim.InstrumentSpec(A, None, 0.0, 0.0, 0, "conversion unavailable"),
        B: sim.InstrumentSpec(B, 1.0, 0.0, 0.0, 0, "synthetic verified sizing"),
    }

    result = sim.run_scenario(
        [opportunity(1_000)],
        books,
        tape([{"ts_ms": 1_100, "price": 100.0, "size": 1.0, "side": "sell"}]),
        specs,
        queue_ahead_fraction=0.0,
        latency_ms=0,
        order_size_native=1.0,
        delta_cap_btc=2.0,
        native_order_cap=2.0,
        max_hedge_wait_ms=100,
    )

    assert result["summary"]["modeled_first_leg_fills"] == 1
    assert result["summary"]["hedges_unavailable_book"] == 1
    detail_sizing = result["modeled_first_leg_fills"][0]["sizing"]
    assert detail_sizing["residual_btc_after"] is None
    assert detail_sizing["residual_btc_under_current_snapshot_assumption"] is None
    assert result["summary"]["final_residual_inventory_btc"] is None
    assert result["summary"]["max_abs_inventory_btc"] is None
    assert result["summary"]["final_residual_btc_under_current_snapshot_assumption"] is None
    assert result["summary"]["max_abs_inventory_btc_under_current_snapshot_assumption"] is None
