from __future__ import annotations

from pathlib import Path

import duckdb

from volume_mm.stacked_event_store import materialize_stacked_candidate_events
from volume_mm.stacked_strategy import StackedStrategyGrid
from volume_mm.stacked_strategy import evaluate_stacked_imbalance_strategy
from volume_mm.stacked_strategy import generate_stacked_imbalance_events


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


def test_materializes_only_realized_causal_stacked_markouts_and_preserves_other_strategies(tmp_path: Path) -> None:
    database = tmp_path / "footprints.duckdb"
    _footprint_database(database)
    with duckdb.connect(str(database)) as connection:
        connection.execute("""CREATE TABLE footprint_candidate_events (
            source_run_id VARCHAR, candidate_id VARCHAR, decision_time_ms BIGINT, entry_time_ms BIGINT,
            markout_time_ms BIGINT, side DOUBLE, entry_price DOUBLE, markout_price DOUBLE
        )""")
        connection.execute("""INSERT INTO footprint_candidate_events VALUES
            ('run-1', 'profile:existing', 1, 1, 2, 1, 1, 1),
            ('run-1', 'stacked-imbalance-stall-reversal:stale', 1, 1, 2, 1, 1, 1),
            ('other-run', 'stacked-imbalance-stall-reversal:other', 1, 1, 2, 1, 1, 1)
        """)

    inserted = materialize_stacked_candidate_events(database, "run-1", _grid())

    assert inserted == 1
    with duckdb.connect(str(database), read_only=True) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info('footprint_candidate_events')").fetchall()}
        assert {
            "source_run_id", "candidate_id", "decision_time_ms", "entry_time_ms", "markout_time_ms",
            "side", "entry_price", "markout_price",
        } <= columns
        rows = connection.execute("""
            SELECT source_run_id, candidate_id, decision_time_ms, entry_time_ms, markout_time_ms,
                   side, entry_price, markout_price
            FROM footprint_candidate_events
            ORDER BY source_run_id, candidate_id
        """).fetchall()

    assert len(rows) == 3
    materialized = next(row for row in rows if row[0] == "run-1" and row[1].startswith("stacked-imbalance"))
    assert materialized[2:6] == (300000, 300000, 600000, -1.0)
    assert materialized[2] <= materialized[3] < materialized[4]
    assert materialized[6] > 0.0
    assert materialized[7] > 0.0
    assert ("run-1", "profile:existing", 1, 1, 2, 1.0, 1.0, 1.0) in rows
    assert ("other-run", "stacked-imbalance-stall-reversal:other", 1, 1, 2, 1.0, 1.0, 1.0) in rows


def test_omits_unrealized_stacked_events_and_replaces_prior_stacked_rows(tmp_path: Path) -> None:
    database = tmp_path / "footprints.duckdb"
    _footprint_database(database, include_exit_bar=False)
    with duckdb.connect(str(database)) as connection:
        connection.execute("""CREATE TABLE footprint_candidate_events (
            source_run_id VARCHAR, candidate_id VARCHAR, decision_time_ms BIGINT, entry_time_ms BIGINT,
            markout_time_ms BIGINT, side DOUBLE, entry_price DOUBLE, markout_price DOUBLE
        )""")
        connection.execute("""INSERT INTO footprint_candidate_events VALUES
            ('run-1', 'stacked-imbalance-stall-reversal:stale', 1, 1, 2, 1, 1, 1),
            ('run-1', 'profile:existing', 1, 1, 2, 1, 1, 1)
        """)

    assert materialize_stacked_candidate_events(database, "run-1", _grid()) == 0
    with duckdb.connect(str(database), read_only=True) as connection:
        rows = connection.execute("SELECT candidate_id FROM footprint_candidate_events ORDER BY candidate_id").fetchall()

    assert rows == [("profile:existing",)]


def test_set_based_materialization_matches_the_complete_parameter_grid(tmp_path: Path) -> None:
    database = tmp_path / "footprints.duckdb"
    _footprint_database(database)
    grid = StackedStrategyGrid(
        bar_definition_ids=("five-minute",),
        imbalance_ratios=(2.0, 3.0),
        stack_lengths=(2, 3),
        vwap_context_bps=(0.0, 25.0),
        holding_horizon_bars=(1,),
        round_trip_cost_bps=(0.0, 10.0),
    )
    expected = sorted(
        (
            markout.event.parameters.signal_id,
            markout.event.event_time_ms,
            markout.event.event_time_ms,
            markout.exit_time_ms,
            float(markout.event.side),
            markout.event.entry_vwap,
            markout.exit_vwap,
        )
        for markout in evaluate_stacked_imbalance_strategy(database, "run-1", grid)
    )

    assert materialize_stacked_candidate_events(database, "run-1", grid) == len(expected)
    with duckdb.connect(str(database), read_only=True) as connection:
        actual = connection.execute("""
            SELECT candidate_id, decision_time_ms, entry_time_ms, markout_time_ms,
                   side, entry_price, markout_price
            FROM footprint_candidate_events
            WHERE source_run_id = 'run-1'
            ORDER BY candidate_id, decision_time_ms, markout_time_ms, side
        """).fetchall()

    assert actual == expected



def test_collapses_qualifying_stacks_to_one_directional_decision_per_candidate_bar(tmp_path: Path) -> None:
    database = tmp_path / "footprints.duckdb"
    _footprint_database(database)
    with duckdb.connect(str(database)) as connection:
        connection.execute("""
            UPDATE footprint_cells
            SET buy_base_volume = 200, sell_base_volume = 200
            WHERE source_run_id = 'run-1' AND bar_sequence = 0 AND price_tick = 100
        """)
        connection.execute("""
            INSERT INTO footprint_cells VALUES
                ('run-1', 'BTCUSDT', 'five-minute', 0, 107, 107, 6, 1),
                ('run-1', 'BTCUSDT', 'five-minute', 0, 110, 110, 20, 1),
                ('run-1', 'BTCUSDT', 'five-minute', 0, 111, 111, 20, 1),
                ('run-1', 'BTCUSDT', 'five-minute', 0, 115, 115, 6, 1),
                ('run-1', 'BTCUSDT', 'five-minute', 0, 116, 116, 6, 1),
                ('run-1', 'BTCUSDT', 'five-minute', 0, 117, 117, 6, 1)
        """)

    grid = _grid()
    events = generate_stacked_imbalance_events(database, "run-1", grid)

    assert len(events) == 1
    assert (events[0].side, events[0].stack_low_price, events[0].stack_high_price, events[0].stack_length) == (
        -1, 105.0, 107.0, 3,
    )
    assert materialize_stacked_candidate_events(database, "run-1", grid) == 1
    with duckdb.connect(str(database), read_only=True) as connection:
        rows = connection.execute("""
            SELECT candidate_id, decision_time_ms, entry_time_ms, markout_time_ms, side, count(*) AS decisions
            FROM footprint_candidate_events
            WHERE source_run_id = 'run-1'
            GROUP BY candidate_id, decision_time_ms, entry_time_ms, markout_time_ms, side
        """).fetchall()

    assert rows == [(grid.parameters()[0].signal_id, 300000, 300000, 600000, -1.0, 1)]
    assert sum(row[-1] for row in rows) <= grid.parameter_count * 1 * 2