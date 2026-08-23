from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from volume_mm.stacked_strategy import (
    StackedStrategyGrid,
    evaluate_stacked_imbalance_strategy,
    generate_stacked_imbalance_events,
    mark_stacked_imbalance_events,
)


def _footprint_database(path: Path, *, include_exit_bar: bool = True) -> None:
    with duckdb.connect(str(path)) as connection:
        connection.execute("""
            CREATE TABLE footprint_bar_definitions (
                source_run_id VARCHAR,
                symbol VARCHAR,
                bar_definition_id VARCHAR
            );
            CREATE TABLE footprint_bars (
                source_run_id VARCHAR,
                symbol VARCHAR,
                bar_definition_id VARCHAR,
                bar_sequence BIGINT,
                bar_end_time_ms BIGINT
            );
            CREATE TABLE footprint_cells (
                source_run_id VARCHAR,
                symbol VARCHAR,
                bar_definition_id VARCHAR,
                bar_sequence BIGINT,
                price_tick BIGINT,
                price DOUBLE,
                buy_base_volume DOUBLE,
                sell_base_volume DOUBLE
            );
            CREATE TABLE footprint_cell_sources (
                source_run_id VARCHAR,
                source_key INTEGER,
                symbol VARCHAR,
                bar_definition_id VARCHAR,
                bar_sequence BIGINT,
                price_tick BIGINT
            );
        """)
        connection.execute("INSERT INTO footprint_bar_definitions VALUES ('run-1', 'BTCUSDT', 'five-minute')")
        connection.execute("INSERT INTO footprint_bars VALUES ('run-1', 'BTCUSDT', 'five-minute', 0, 300000)")
        # The upper two cells form a buy stack.  Their lower edge is far enough
        # above bar VWAP to be a short stall/reversal fact.
        connection.execute("""
            INSERT INTO footprint_cells VALUES
                ('run-1', 'BTCUSDT', 'five-minute', 0, 100, 100, 2, 2),
                ('run-1', 'BTCUSDT', 'five-minute', 0, 105, 105, 6, 1),
                ('run-1', 'BTCUSDT', 'five-minute', 0, 106, 106, 7, 1)
        """)
        connection.execute("""
            INSERT INTO footprint_cell_sources VALUES
                ('run-1', 3, 'BTCUSDT', 'five-minute', 0, 105),
                ('run-1', 4, 'BTCUSDT', 'five-minute', 0, 106)
        """)
        if include_exit_bar:
            connection.execute("INSERT INTO footprint_bars VALUES ('run-1', 'BTCUSDT', 'five-minute', 1, 600000)")
            connection.execute("""
                INSERT INTO footprint_cells VALUES
                    ('run-1', 'BTCUSDT', 'five-minute', 1, 100, 100, 2, 2),
                    ('run-1', 'BTCUSDT', 'five-minute', 1, 101, 101, 2, 2)
            """)
            connection.execute("""
                INSERT INTO footprint_cell_sources VALUES
                    ('run-1', 5, 'BTCUSDT', 'five-minute', 1, 100),
                    ('run-1', 5, 'BTCUSDT', 'five-minute', 1, 101)
            """)


def _grid() -> StackedStrategyGrid:
    return StackedStrategyGrid(
        bar_definition_ids=("five-minute",),
        imbalance_ratios=(3.0,),
        stack_lengths=(2,),
        vwap_context_bps=(25.0,),
        holding_horizon_bars=(1,),
        round_trip_cost_bps=(10.0,),
    )


def test_emits_compact_causal_stack_facts_with_exact_source_keys(tmp_path: Path) -> None:
    database = tmp_path / "footprints.duckdb"
    _footprint_database(database)

    events = generate_stacked_imbalance_events(database, "run-1", _grid())

    assert len(events) == 1
    event = events[0]
    assert event.source_run_id == "run-1"
    assert event.source_keys == (3, 4)
    assert event.symbol == "BTCUSDT"
    assert event.parameters.bar_definition_id == "five-minute"
    assert event.bar_sequence == 0
    assert event.event_time_ms == 300000
    assert event.side == -1
    assert (event.stack_low_price, event.stack_high_price, event.stack_length) == (105.0, 106.0, 2)
    assert event.minimum_imbalance_ratio == pytest.approx(6.0)
    assert event.entry_vwap == pytest.approx((100 * 4 + 105 * 7 + 106 * 8) / 19)
    assert event.value_context_bps >= 25.0


def test_markout_uses_later_cell_vwap_only_after_the_event(tmp_path: Path) -> None:
    database = tmp_path / "footprints.duckdb"
    _footprint_database(database)

    events = generate_stacked_imbalance_events(database, "run-1", _grid())
    markouts = mark_stacked_imbalance_events(database, events)

    assert len(markouts) == 1
    markout = markouts[0]
    assert markout.event is events[0]
    assert markout.exit_time_ms == 600000
    assert markout.exit_vwap == pytest.approx(100.5)
    assert markout.gross_return == pytest.approx(-(100.5 / events[0].entry_vwap - 1.0))
    assert markout.cost_return == pytest.approx(0.001)
    assert markout.net_return == pytest.approx(markout.gross_return - 0.001)
    assert evaluate_stacked_imbalance_strategy(database, "run-1", _grid()) == markouts


def test_event_generation_does_not_depend_on_future_bar_cells(tmp_path: Path) -> None:
    completed_database = tmp_path / "completed.duckdb"
    entry_only_database = tmp_path / "entry-only.duckdb"
    _footprint_database(completed_database, include_exit_bar=True)
    _footprint_database(entry_only_database, include_exit_bar=False)

    completed_events = generate_stacked_imbalance_events(completed_database, "run-1", _grid())
    entry_only_events = generate_stacked_imbalance_events(entry_only_database, "run-1", _grid())

    assert completed_events == entry_only_events
    assert mark_stacked_imbalance_events(entry_only_database, entry_only_events) == ()


def test_grid_is_immutable_complete_and_rejects_data_dependent_duplicates() -> None:
    grid = StackedStrategyGrid(
        bar_definition_ids=("time-300000ms", "tick-1000-trades"),
        imbalance_ratios=(2.0, 3.0),
        stack_lengths=(2,),
        vwap_context_bps=(0.0, 25.0),
        holding_horizon_bars=(1,),
        round_trip_cost_bps=(8.0,),
    )

    parameters = grid.parameters()

    assert grid.parameter_count == 8
    assert len(parameters) == 8
    assert len({parameter.signal_id for parameter in parameters}) == 8
    with pytest.raises(ValueError, match="duplicate"):
        StackedStrategyGrid(
            bar_definition_ids=("time-300000ms", "time-300000ms"),
            imbalance_ratios=(3.0,),
            stack_lengths=(2,),
            vwap_context_bps=(0.0,),
            holding_horizon_bars=(1,),
            round_trip_cost_bps=(8.0,),
        )
