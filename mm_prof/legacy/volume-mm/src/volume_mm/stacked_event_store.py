"""Tournament-event materialization for predeclared stacked-imbalance candidates.

The stored rows contain only facts available once the entry footprint bar closes and
markouts from a strictly later completed bar.  Candidate selection is deliberately
outside this module.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from .stacked_strategy import StackedStrategyGrid

_EVENT_TABLE = "footprint_candidate_events"
_REQUIRED_COLUMNS = frozenset((
    "source_run_id",
    "candidate_id",
    "decision_time_ms",
    "entry_time_ms",
    "markout_time_ms",
    "side",
    "entry_price",
    "markout_price",
))


def _source_run_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("source_run_id must be a non-empty string")
    return value.strip()


def _event_table(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS {_EVENT_TABLE} (
            source_run_id VARCHAR NOT NULL,
            candidate_id VARCHAR NOT NULL,
            decision_time_ms BIGINT NOT NULL,
            entry_time_ms BIGINT NOT NULL,
            markout_time_ms BIGINT NOT NULL,
            side DOUBLE NOT NULL,
            entry_price DOUBLE NOT NULL,
            markout_price DOUBLE NOT NULL
        )
    """)
    columns = {str(row[1]) for row in connection.execute(f"PRAGMA table_info('{_EVENT_TABLE}')").fetchall()}
    missing = sorted(_REQUIRED_COLUMNS - columns)
    if missing:
        raise ValueError(f"candidate-event table lacks required columns: {', '.join(missing)}")


def _strategy_prefix(grid: StackedStrategyGrid) -> str:
    signal_id = grid.parameters()[0].signal_id
    prefix, separator, _ = signal_id.partition(":bar=")
    if not separator:
        raise ValueError("stacked strategy signal identity lacks its bar definition")
    return f"{prefix}:"


def _stored_symbols(
    connection: duckdb.DuckDBPyConnection, source_run_id: str, grid: StackedStrategyGrid,
) -> dict[str, str]:
    """Resolve the same stored identities as the event generator, once per bar."""

    symbols: dict[str, str] = {}
    for definition in grid.bar_definition_ids:
        row = connection.execute(
            "SELECT symbol FROM footprint_bar_definitions WHERE source_run_id = ? AND bar_definition_id = ?",
            [source_run_id, definition],
        ).fetchone()
        if row is None:
            raise ValueError("source_run_id and bar_definition_id do not identify a stored footprint grid")
        symbol = row[0]
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("stored symbol must be a non-empty string")
        symbols[definition] = symbol.strip()
    return symbols


def _prepare_events(
    connection: duckdb.DuckDBPyConnection, source_run_id: str, grid: StackedStrategyGrid,
) -> int:
    """Build all grid candidates from reusable compact DuckDB intermediates.

    The old path evaluated every Cartesian parameter combination independently.
    Here cells and bar VWAPs are read once, then only the distinct imbalance
    thresholds expand the cell stream for the parameter-dependent run logic.
    """

    symbols = _stored_symbols(connection, source_run_id, grid)
    parameters = grid.parameters()
    connection.execute("""
        CREATE TEMP TABLE _stacked_parameters (
            candidate_id VARCHAR,
            bar_definition_id VARCHAR,
            symbol VARCHAR,
            imbalance_ratio DOUBLE,
            stack_length INTEGER,
            vwap_context_bps DOUBLE,
            holding_horizon_bars INTEGER
        )
    """)
    connection.executemany(
        "INSERT INTO _stacked_parameters VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                parameter.signal_id,
                parameter.bar_definition_id,
                symbols[parameter.bar_definition_id],
                parameter.imbalance_ratio,
                parameter.stack_length,
                parameter.vwap_context_bps,
                parameter.holding_horizon_bars,
            )
            for parameter in parameters
        ],
    )
    connection.execute("""
        CREATE TEMP TABLE _stacked_requested_definitions AS
        SELECT DISTINCT bar_definition_id, symbol FROM _stacked_parameters
    """)
    connection.execute("""
        CREATE TEMP TABLE _stacked_cells AS
        SELECT c.bar_definition_id, c.symbol, c.bar_sequence, c.price_tick, c.price,
               cast(c.buy_base_volume + c.sell_base_volume AS DOUBLE) AS total_volume,
               CASE
                   WHEN c.buy_base_volume > c.sell_base_volume THEN 'buy'
                   WHEN c.sell_base_volume > c.buy_base_volume THEN 'sell'
               END AS raw_imbalance_side,
               CASE
                   WHEN c.buy_base_volume > c.sell_base_volume
                   THEN CASE WHEN c.sell_base_volume = 0 THEN 1e308
                             ELSE cast(c.buy_base_volume AS DOUBLE) / c.sell_base_volume END
                   WHEN c.sell_base_volume > c.buy_base_volume
                   THEN CASE WHEN c.buy_base_volume = 0 THEN 1e308
                             ELSE cast(c.sell_base_volume AS DOUBLE) / c.buy_base_volume END
               END AS raw_imbalance_ratio
        FROM footprint_cells AS c
        JOIN _stacked_requested_definitions AS requested
          ON requested.bar_definition_id = c.bar_definition_id AND requested.symbol = c.symbol
        WHERE c.source_run_id = ?
    """, [source_run_id])
    connection.execute("""
        CREATE TEMP TABLE _stacked_bars AS
        SELECT c.bar_definition_id, c.symbol, c.bar_sequence, b.bar_end_time_ms,
               sum(c.price * c.total_volume) / sum(c.total_volume) AS vwap
        FROM _stacked_cells AS c
        JOIN footprint_bars AS b
          ON b.source_run_id = ? AND b.symbol = c.symbol
         AND b.bar_definition_id = c.bar_definition_id AND b.bar_sequence = c.bar_sequence
        GROUP BY c.bar_definition_id, c.symbol, c.bar_sequence, b.bar_end_time_ms
    """, [source_run_id])
    connection.execute("""
        CREATE TEMP TABLE _stacked_source_bars AS
        SELECT DISTINCT sources.bar_definition_id, sources.symbol, sources.bar_sequence
        FROM footprint_cell_sources AS sources
        JOIN _stacked_requested_definitions AS requested
          ON requested.bar_definition_id = sources.bar_definition_id AND requested.symbol = sources.symbol
        WHERE sources.source_run_id = ?
    """, [source_run_id])
    connection.execute("""
        CREATE TEMP TABLE _stacked_mark_bars AS
        SELECT horizons.bar_definition_id, horizons.symbol, horizons.holding_horizon_bars,
               bars.bar_sequence,
               lead(bars.bar_end_time_ms, horizons.holding_horizon_bars) OVER bar_order AS markout_time_ms,
               lead(bars.vwap, horizons.holding_horizon_bars) OVER bar_order AS markout_price
        FROM _stacked_bars AS bars
        JOIN (
            SELECT DISTINCT bar_definition_id, symbol, holding_horizon_bars
            FROM _stacked_parameters
        ) AS horizons
          ON horizons.bar_definition_id = bars.bar_definition_id AND horizons.symbol = bars.symbol
        WINDOW bar_order AS (
            PARTITION BY horizons.bar_definition_id, horizons.symbol, horizons.holding_horizon_bars
            ORDER BY bars.bar_sequence
        )
    """)
    connection.execute("""
        CREATE TEMP TABLE _stacked_events AS
        WITH thresholds AS (
            SELECT DISTINCT bar_definition_id, symbol, imbalance_ratio
            FROM _stacked_parameters
        ), thresholded AS (
            SELECT cells.*, thresholds.imbalance_ratio,
                   CASE WHEN cells.raw_imbalance_ratio >= thresholds.imbalance_ratio
                        THEN cells.raw_imbalance_side END AS imbalance_side
            FROM _stacked_cells AS cells
            JOIN thresholds
              ON thresholds.bar_definition_id = cells.bar_definition_id
             AND thresholds.symbol = cells.symbol
        ), with_previous AS (
            SELECT *, lag(price_tick) OVER bar_order AS previous_tick,
                      lag(imbalance_side) OVER bar_order AS previous_side
            FROM thresholded
            WINDOW bar_order AS (
                PARTITION BY bar_definition_id, symbol, imbalance_ratio, bar_sequence
                ORDER BY price_tick
            )
        ), runs AS (
            SELECT *,
                   sum(CASE WHEN imbalance_side IS NULL OR imbalance_side != previous_side
                                 OR price_tick != previous_tick + 1 THEN 1 ELSE 0 END)
                     OVER (
                         PARTITION BY bar_definition_id, symbol, imbalance_ratio, bar_sequence
                         ORDER BY price_tick ROWS UNBOUNDED PRECEDING
                     ) AS run_id
            FROM with_previous
        ), stacks AS (
            SELECT bar_definition_id, symbol, imbalance_ratio, bar_sequence, imbalance_side, run_id,
                   min(price) AS stack_low_price, max(price) AS stack_high_price,
                   count(*)::INTEGER AS observed_stack_length,
                   min(raw_imbalance_ratio) AS minimum_imbalance_ratio
            FROM runs
            WHERE imbalance_side IS NOT NULL
            GROUP BY bar_definition_id, symbol, imbalance_ratio, bar_sequence, imbalance_side, run_id
        ), qualifying AS (
            SELECT parameters.candidate_id,
                   bars.bar_end_time_ms AS decision_time_ms,
                   bars.bar_end_time_ms AS entry_time_ms,
                   marks.markout_time_ms,
                   CASE WHEN stacks.imbalance_side = 'buy' THEN -1.0 ELSE 1.0 END AS side,
                   bars.vwap AS entry_price,
                   marks.markout_price,
                   stacks.observed_stack_length,
                   stacks.minimum_imbalance_ratio,
                   stacks.stack_low_price,
                   stacks.stack_high_price
            FROM stacks
            JOIN _stacked_parameters AS parameters
              ON parameters.bar_definition_id = stacks.bar_definition_id
             AND parameters.symbol = stacks.symbol
             AND parameters.imbalance_ratio = stacks.imbalance_ratio
             AND stacks.observed_stack_length >= parameters.stack_length
            JOIN _stacked_bars AS bars
              ON bars.bar_definition_id = stacks.bar_definition_id AND bars.symbol = stacks.symbol
             AND bars.bar_sequence = stacks.bar_sequence
            JOIN _stacked_source_bars AS source_bars
              ON source_bars.bar_definition_id = stacks.bar_definition_id AND source_bars.symbol = stacks.symbol
             AND source_bars.bar_sequence = stacks.bar_sequence
            JOIN _stacked_mark_bars AS marks
              ON marks.bar_definition_id = parameters.bar_definition_id AND marks.symbol = parameters.symbol
             AND marks.holding_horizon_bars = parameters.holding_horizon_bars
             AND marks.bar_sequence = stacks.bar_sequence
            WHERE marks.markout_time_ms IS NOT NULL
              AND CASE WHEN stacks.imbalance_side = 'buy'
                       THEN (stacks.stack_low_price / bars.vwap - 1.0) * 10000.0
                       ELSE (bars.vwap / stacks.stack_high_price - 1.0) * 10000.0
                  END >= parameters.vwap_context_bps
        ), ranked AS (
            SELECT *,
                   row_number() OVER (
                       PARTITION BY candidate_id, decision_time_ms, side
                       ORDER BY observed_stack_length DESC, minimum_imbalance_ratio DESC,
                                stack_low_price ASC, stack_high_price ASC
                   ) AS decision_rank
            FROM qualifying
        )
        SELECT candidate_id, decision_time_ms, entry_time_ms, markout_time_ms,
               side, entry_price, markout_price
        FROM ranked
        WHERE decision_rank = 1
    """)
    invalid = connection.execute("""
        SELECT 1
        FROM _stacked_events
        WHERE decision_time_ms <= 0 OR entry_time_ms < decision_time_ms
           OR markout_time_ms <= entry_time_ms OR side NOT IN (-1.0, 1.0)
           OR entry_price <= 0.0 OR markout_price <= 0.0
        LIMIT 1
    """).fetchone()
    if invalid is not None:
        raise ValueError("stacked markouts do not satisfy the tournament event contract")
    duplicate = connection.execute("""
        SELECT 1
        FROM _stacked_events
        GROUP BY candidate_id, decision_time_ms, side
        HAVING count(*) > 1
        LIMIT 1
    """).fetchone()
    if duplicate is not None:
        raise ValueError("stacked candidate events must be unique per decision direction")
    return int(connection.execute("SELECT count(*) FROM _stacked_events").fetchone()[0])


def materialize_stacked_candidate_events(
    database_path: Path | str, source_run_id: str, grid: StackedStrategyGrid,
) -> int:
    """Replace one source run's stacked grid markouts in the tournament event table.

    Each row's decision and entry time is the completed entry bar's close.  Rows
    without a fully realized, strictly later markout are omitted, so tournament
    consumers cannot observe an unrealized or temporally invalid event.
    """

    if not isinstance(grid, StackedStrategyGrid):
        raise TypeError("grid must be a StackedStrategyGrid")
    source_run_id = _source_run_id(source_run_id)
    path = Path(database_path)
    if not path.is_file():
        raise ValueError(f"database_path does not exist: {path}")
    prefix = _strategy_prefix(grid)
    try:
        connection = duckdb.connect(str(path))
    except duckdb.Error as error:
        raise ValueError(f"cannot open footprint database: {database_path}") from error
    try:
        try:
            row_count = _prepare_events(connection, source_run_id, grid)
        except duckdb.Error as error:
            raise ValueError("footprint database is missing required compact cell tables") from error
        connection.execute("BEGIN TRANSACTION")
        _event_table(connection)
        connection.execute(
            f"DELETE FROM {_EVENT_TABLE} WHERE source_run_id = ? AND candidate_id LIKE ?",
            [source_run_id, f"{prefix}%"],
        )
        connection.execute(f"""
            INSERT INTO {_EVENT_TABLE} (
                source_run_id, candidate_id, decision_time_ms, entry_time_ms,
                markout_time_ms, side, entry_price, markout_price
            )
            SELECT ?, candidate_id, decision_time_ms, entry_time_ms,
                   markout_time_ms, side, entry_price, markout_price
            FROM _stacked_events
        """, [source_run_id])
        connection.execute("COMMIT")
        return row_count
    except duckdb.Error as error:
        connection.execute("ROLLBACK")
        raise ValueError("candidate-event table cannot be materialized") from error
    finally:
        connection.close()


__all__ = ["materialize_stacked_candidate_events"]
