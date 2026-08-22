"""Native DuckDB reduction of verified Binance Vision UM trade archives.

The reducer deliberately never materializes :class:`~volume_mm.models.Trade` objects.
Each verified ZIP is extracted under a byte bound, copied into a temporary DuckDB
relation, and reduced with SQL.  The resulting database keeps both compact
footprint cells and sufficient per-archive reconciliation facts to audit every
source volume and trade count.
"""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterator, Mapping, Sequence

import duckdb

from .um_trades import UM_TRADES_HEADER, UM_TRADES_SNAKE_CASE_HEADER
from .vision import UnsafeArchiveError, checksum_url, daily_trades_url, open_zip_csv, sha256_file

_MAX_CSV_BYTES = 4 * 1024 * 1024 * 1024


class FootprintStoreError(RuntimeError):
    """The verified-archive footprint reduction cannot safely complete."""


class FootprintStoreQualityError(FootprintStoreError):
    """Archive lineage or raw-to-cell reconciliation violated the contract."""


@dataclass(frozen=True, slots=True)
class FootprintGrid:
    """One predeclared footprint grid persisted under ``definition_id``.

    ``kind`` is intentionally limited to the two grids that can be allocated
    without interpreting a trade: epoch-aligned milliseconds and chronological
    trade counts.  ``tick_size`` is the price-cell increment, not an inferred
    exchange constraint; prices are deterministically rounded to its nearest
    integer tick.
    """

    definition_id: str
    kind: str
    size: int
    tick_size: float

    def __post_init__(self) -> None:
        if not isinstance(self.definition_id, str) or not self.definition_id.strip():
            raise ValueError("definition_id must be a non-empty string")
        normalized = self.kind.strip().lower().replace("-", "_") if isinstance(self.kind, str) else ""
        if normalized in {"tick", "ticks"}:
            normalized = "tick_count"
        if normalized not in {"time", "tick_count"}:
            raise ValueError("kind must be 'time' or 'tick_count'")
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size <= 0:
            raise ValueError("size must be a positive integer")
        if isinstance(self.tick_size, bool) or not isinstance(self.tick_size, (int, float)) or not isfinite(float(self.tick_size)) or self.tick_size <= 0.0:
            raise ValueError("tick_size must be a finite number greater than zero")
        object.__setattr__(self, "definition_id", self.definition_id.strip())
        object.__setattr__(self, "kind", normalized)
        object.__setattr__(self, "tick_size", float(self.tick_size))


@dataclass(frozen=True, slots=True)
class FootprintStoreConfig:
    """Inputs for one immutable source run of compact UM footprint facts."""

    source_manifest: Path | str | Mapping[str, object]
    database_path: Path | str
    source_run_id: str
    grids: Sequence[FootprintGrid]
    imbalance_ratio: float = 3.0
    minimum_stack_length: int = 3
    temporary_dir: Path | str | None = None
    max_csv_bytes: int = _MAX_CSV_BYTES

    def __post_init__(self) -> None:
        if not isinstance(self.source_run_id, str) or not self.source_run_id.strip():
            raise ValueError("source_run_id must be a non-empty string")
        grids = tuple(self.grids)
        if not grids or not all(isinstance(grid, FootprintGrid) for grid in grids):
            raise ValueError("grids must contain at least one FootprintGrid")
        if len({grid.definition_id for grid in grids}) != len(grids):
            raise ValueError("grid definition_id values must be unique")
        if isinstance(self.imbalance_ratio, bool) or not isinstance(self.imbalance_ratio, (int, float)) or not isfinite(float(self.imbalance_ratio)) or self.imbalance_ratio < 1.0:
            raise ValueError("imbalance_ratio must be finite and at least one")
        if isinstance(self.minimum_stack_length, bool) or not isinstance(self.minimum_stack_length, int) or self.minimum_stack_length <= 0:
            raise ValueError("minimum_stack_length must be a positive integer")
        if isinstance(self.max_csv_bytes, bool) or not isinstance(self.max_csv_bytes, int) or self.max_csv_bytes <= 0:
            raise ValueError("max_csv_bytes must be a positive integer")
        object.__setattr__(self, "source_run_id", self.source_run_id.strip())
        object.__setattr__(self, "grids", grids)
        object.__setattr__(self, "database_path", Path(self.database_path))
        object.__setattr__(self, "temporary_dir", None if self.temporary_dir is None else Path(self.temporary_dir))


@dataclass(frozen=True, slots=True)
class FootprintStoreRun:
    """Committed compact-footprint output for one source run."""

    database_path: Path
    source_run_id: str
    symbol: str
    source_count: int
    trade_count: int
    base_volume: float


@dataclass(frozen=True, slots=True)
class _Source:
    source_key: int
    trading_date: date
    archive_path: Path
    archive_url: str
    checksum: str
    source_json: str


def _day_interval(day: date) -> tuple[int, int]:
    start = int(datetime.combine(day, time.min, tzinfo=timezone.utc).timestamp() * 1_000)
    return start, start + 86_400_000


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FootprintStoreQualityError(f"{name} must be a non-empty string")
    return value.strip()


def _require_digest(value: object, name: str) -> str:
    digest = _require_text(value, name).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise FootprintStoreQualityError(f"{name} must be a SHA-256 digest")
    return digest


def _load_manifest(value: Path | str | Mapping[str, object]) -> tuple[Mapping[str, object], Path | None]:
    if isinstance(value, Mapping):
        return value, None
    path = Path(value)
    try:
        decoded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise FootprintStoreQualityError(f"cannot read source manifest: {path}") from error
    if not isinstance(decoded, Mapping):
        raise FootprintStoreQualityError("source manifest root must be an object")
    return decoded, path.parent


def _sources(config: FootprintStoreConfig) -> tuple[str, tuple[_Source, ...]]:
    manifest, manifest_parent = _load_manifest(config.source_manifest)
    if manifest.get("status") != "completed" or manifest.get("market") != "um":
        raise FootprintStoreQualityError("source manifest must be a completed UM manifest")
    symbol = _require_text(manifest.get("symbol"), "manifest symbol")
    raw_sources = manifest.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise FootprintStoreQualityError("source manifest must contain non-empty sources")
    expected_start = manifest.get("start_date")
    expected_end = manifest.get("end_date")
    if not isinstance(expected_start, str) or not isinstance(expected_end, str):
        raise FootprintStoreQualityError("source manifest must declare start_date and end_date")
    try:
        first_day, last_day = date.fromisoformat(expected_start), date.fromisoformat(expected_end)
    except ValueError as error:
        raise FootprintStoreQualityError("source manifest dates must be ISO calendar dates") from error

    sources: list[_Source] = []
    previous_day: date | None = None
    for source_key, raw in enumerate(raw_sources):
        if not isinstance(raw, Mapping):
            raise FootprintStoreQualityError("source manifest entries must be objects")
        if raw.get("availability") != "available" or raw.get("checksum_verified") is not True:
            raise FootprintStoreQualityError(f"source {source_key} is not a verified available archive")
        try:
            day = date.fromisoformat(_require_text(raw.get("date"), "source date"))
        except ValueError as error:
            raise FootprintStoreQualityError(f"source {source_key}: invalid date") from error
        if previous_day is not None and day != date.fromordinal(previous_day.toordinal() + 1):
            raise FootprintStoreQualityError("source manifest coverage must be contiguous and ordered")
        previous_day = day
        archive_url = _require_text(raw.get("archive_url"), "archive_url")
        expected_url = daily_trades_url(symbol, day)
        if archive_url != expected_url or raw.get("checksum_url") != checksum_url(archive_url):
            raise FootprintStoreQualityError(f"{day}: source URLs are not canonical Binance Vision trade URLs")
        local_path = Path(_require_text(raw.get("local_path"), "local_path"))
        if not local_path.is_absolute() and manifest_parent is not None:
            local_path = manifest_parent / local_path
        if local_path.name != Path(archive_url).name:
            raise FootprintStoreQualityError(f"{day}: local archive filename does not match archive URL")
        sources.append(_Source(source_key, day, local_path, archive_url, _require_digest(raw.get("checksum_sha256"), "checksum_sha256"), json.dumps(raw, sort_keys=True, separators=(",", ":"))))
    if sources[0].trading_date != first_day or sources[-1].trading_date != last_day:
        raise FootprintStoreQualityError("manifest sources do not cover declared start_date through end_date")
    return symbol, tuple(sources)


def _verify_source(source: _Source) -> None:
    if not source.archive_path.is_file():
        raise FootprintStoreQualityError(f"{source.trading_date}: cached archive is missing")
    if sha256_file(source.archive_path) != source.checksum:
        raise FootprintStoreQualityError(f"{source.trading_date}: cached archive checksum does not match manifest")


def _validated_header(source: _Source, max_csv_bytes: int) -> tuple[str, ...]:
    try:
        with open_zip_csv(source.archive_path, max_csv_bytes=max_csv_bytes) as stream:
            try:
                header = tuple(next(csv.reader(stream)))
            except StopIteration as error:
                raise FootprintStoreQualityError(f"{source.trading_date}: CSV has no header") from error
    except UnsafeArchiveError as error:
        raise FootprintStoreQualityError(f"{source.trading_date}: unsafe archive: {error}") from error
    if header not in (UM_TRADES_HEADER, UM_TRADES_SNAKE_CASE_HEADER):
        raise FootprintStoreQualityError(f"{source.trading_date}: unexpected UM trades CSV header")
    return header


@contextmanager
def _extracted_csv(source: _Source, config: FootprintStoreConfig) -> Iterator[Path]:
    directory = config.temporary_dir or config.database_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=directory, prefix=f".{source.archive_path.stem}.", suffix=".csv.tmp", delete=False) as output:
            temporary = Path(output.name)
            written = 0
            try:
                with open_zip_csv(source.archive_path, max_csv_bytes=config.max_csv_bytes) as stream:
                    while chunk := stream.read(1024 * 1024):
                        written += len(chunk.encode("utf-8"))
                        if written > config.max_csv_bytes:
                            raise FootprintStoreQualityError(f"{source.trading_date}: extracted CSV exceeds configured size limit")
                        output.write(chunk)
            except UnsafeArchiveError as error:
                raise FootprintStoreQualityError(f"{source.trading_date}: unsafe archive: {error}") from error
        yield temporary
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _create_schema(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS footprint_runs (
            source_run_id VARCHAR PRIMARY KEY,
            market_type VARCHAR NOT NULL CHECK (market_type = 'um'),
            symbol VARCHAR NOT NULL,
            imbalance_ratio DOUBLE NOT NULL CHECK (imbalance_ratio >= 1.0),
            minimum_stack_length INTEGER NOT NULL CHECK (minimum_stack_length > 0),
            source_manifest_json VARCHAR NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT current_timestamp
        );
        CREATE TABLE IF NOT EXISTS footprint_source_manifest (
            source_run_id VARCHAR NOT NULL,
            source_key INTEGER NOT NULL,
            trading_date DATE NOT NULL,
            archive_url VARCHAR NOT NULL,
            checksum_url VARCHAR NOT NULL,
            source_file VARCHAR NOT NULL,
            source_sha256 VARCHAR NOT NULL,
            source_json VARCHAR NOT NULL,
            raw_trade_count BIGINT NOT NULL,
            raw_base_volume DECIMAL(38, 18) NOT NULL,
            PRIMARY KEY (source_run_id, source_key)
        );
        CREATE TABLE IF NOT EXISTS footprint_bar_definitions (
            source_run_id VARCHAR NOT NULL,
            symbol VARCHAR NOT NULL,
            bar_definition_id VARCHAR NOT NULL,
            bar_kind VARCHAR NOT NULL CHECK (bar_kind IN ('time', 'tick_count')),
            bar_size BIGINT NOT NULL,
            price_tick_size DOUBLE NOT NULL,
            PRIMARY KEY (source_run_id, symbol, bar_definition_id)
        );
        CREATE TABLE IF NOT EXISTS footprint_bars (
            source_run_id VARCHAR NOT NULL,
            symbol VARCHAR NOT NULL,
            bar_definition_id VARCHAR NOT NULL,
            bar_sequence BIGINT NOT NULL,
            bar_start_time_ms BIGINT NOT NULL,
            bar_end_time_ms BIGINT NOT NULL,
            trade_count BIGINT NOT NULL,
            base_volume DECIMAL(38, 18) NOT NULL,
            buy_base_volume DECIMAL(38, 18) NOT NULL,
            sell_base_volume DECIMAL(38, 18) NOT NULL,
            delta DECIMAL(38, 18) NOT NULL,
            cumulative_delta DECIMAL(38, 18) NOT NULL,
            buy_imbalance_levels BIGINT NOT NULL,
            sell_imbalance_levels BIGINT NOT NULL,
            stacked_imbalance_levels BIGINT NOT NULL,
            PRIMARY KEY (source_run_id, symbol, bar_definition_id, bar_sequence)
        );
        CREATE TABLE IF NOT EXISTS footprint_cells (
            source_run_id VARCHAR NOT NULL,
            symbol VARCHAR NOT NULL,
            bar_definition_id VARCHAR NOT NULL,
            bar_sequence BIGINT NOT NULL,
            bar_start_time_ms BIGINT NOT NULL,
            price_tick BIGINT NOT NULL,
            price DOUBLE NOT NULL,
            buy_trade_count BIGINT NOT NULL,
            sell_trade_count BIGINT NOT NULL,
            buy_base_volume DECIMAL(38, 18) NOT NULL,
            sell_base_volume DECIMAL(38, 18) NOT NULL,
            delta DECIMAL(38, 18) NOT NULL,
            imbalance_side VARCHAR CHECK (imbalance_side IN ('buy', 'sell')),
            imbalance_ratio DOUBLE,
            stack_length INTEGER NOT NULL,
            stacked_imbalance BOOLEAN NOT NULL,
            PRIMARY KEY (source_run_id, symbol, bar_definition_id, bar_sequence, price_tick)
        );
        CREATE TABLE IF NOT EXISTS footprint_cell_sources (
            source_run_id VARCHAR NOT NULL,
            source_key INTEGER NOT NULL,
            symbol VARCHAR NOT NULL,
            bar_definition_id VARCHAR NOT NULL,
            bar_sequence BIGINT NOT NULL,
            price_tick BIGINT NOT NULL,
            trade_count BIGINT NOT NULL,
            base_volume DECIMAL(38, 18) NOT NULL,
            buy_trade_count BIGINT NOT NULL,
            sell_trade_count BIGINT NOT NULL,
            buy_base_volume DECIMAL(38, 18) NOT NULL,
            sell_base_volume DECIMAL(38, 18) NOT NULL,
            PRIMARY KEY (source_run_id, source_key, symbol, bar_definition_id, bar_sequence, price_tick)
        );
        CREATE TABLE IF NOT EXISTS footprint_source_reconciliation (
            source_run_id VARCHAR NOT NULL,
            source_key INTEGER NOT NULL,
            symbol VARCHAR NOT NULL,
            bar_definition_id VARCHAR NOT NULL,
            raw_trade_count BIGINT NOT NULL,
            raw_base_volume DECIMAL(38, 18) NOT NULL,
            cell_trade_count BIGINT NOT NULL,
            cell_base_volume DECIMAL(38, 18) NOT NULL,
            PRIMARY KEY (source_run_id, source_key, symbol, bar_definition_id)
        );
        CREATE INDEX IF NOT EXISTS footprint_bars_start_idx
            ON footprint_bars (source_run_id, symbol, bar_definition_id, bar_start_time_ms);
        CREATE INDEX IF NOT EXISTS footprint_cells_start_idx
            ON footprint_cells (source_run_id, symbol, bar_definition_id, bar_start_time_ms, price_tick);
    """)


def _copy_source(
    connection: duckdb.DuckDBPyConnection, source: _Source, config: FootprintStoreConfig
) -> tuple[int, Decimal]:
    with _extracted_csv(source, config) as csv_path:
        connection.execute("DROP TABLE IF EXISTS _footprint_csv")
        connection.execute("CREATE TEMP TABLE _footprint_csv (c0 VARCHAR, c1 VARCHAR, c2 VARCHAR, c3 VARCHAR, c4 VARCHAR, c5 VARCHAR)")
        escaped = str(csv_path).replace("'", "''")
        connection.execute("COPY _footprint_csv FROM '" + escaped + "' (HEADER TRUE, AUTO_DETECT FALSE, DELIMITER ',', QUOTE '\"', ESCAPE '\"', NULLSTR '\\0', STRICT_MODE TRUE)")
        start, end = _day_interval(source.trading_date)
        facts = connection.execute("""
            WITH typed AS (
                SELECT rowid AS source_row, c0, c1, c2, c3, c4, c5,
                       try_cast(c0 AS UBIGINT) AS trade_id,
                       try_cast(c1 AS DOUBLE) AS price,
                       try_cast(c2 AS DECIMAL(38, 18)) AS base_qty,
                       try_cast(c3 AS DOUBLE) AS quote_qty,
                       try_cast(c4 AS BIGINT) AS event_time_ms
                FROM _footprint_csv
            ), ordered AS (
                SELECT *, lag(trade_id) OVER (ORDER BY source_row) AS previous_trade_id,
                       lag(event_time_ms) OVER (ORDER BY source_row) AS previous_event_time_ms
                FROM typed
            )
            SELECT count(*), coalesce(sum(base_qty), 0.0),
                   count(*) FILTER (WHERE c0 IS NULL OR NOT regexp_full_match(c0, '[0-9]+') OR trade_id IS NULL),
                   count(*) FILTER (WHERE c1 IS NULL OR price IS NULL OR NOT isfinite(price) OR price <= 0),
                   count(*) FILTER (WHERE c2 IS NULL OR base_qty IS NULL OR NOT isfinite(base_qty) OR base_qty <= 0),
                   count(*) FILTER (WHERE c3 IS NULL OR quote_qty IS NULL OR NOT isfinite(quote_qty) OR quote_qty <= 0),
                   count(*) FILTER (WHERE c4 IS NULL OR NOT regexp_full_match(c4, '[0-9]+') OR event_time_ms IS NULL OR event_time_ms < ? OR event_time_ms >= ?),
                   count(*) FILTER (WHERE c5 IS NULL OR c5 NOT IN ('true', 'false')),
                   count(*) FILTER (WHERE previous_trade_id IS NOT NULL AND trade_id <= previous_trade_id),
                   count(*) FILTER (WHERE previous_event_time_ms IS NOT NULL AND event_time_ms < previous_event_time_ms),
                   count(*) - count(DISTINCT trade_id),
                   count(*) FILTER (WHERE price IS NOT NULL AND base_qty IS NOT NULL AND quote_qty IS NOT NULL
                                    AND abs(quote_qty - price * base_qty) > greatest(1e-8, abs(price * base_qty) * 1e-8))
            FROM ordered
        """, [start, end]).fetchone()
        assert facts is not None
        labels = (
            "id", "price", "base quantity", "quote quantity", "event time", "buyer-maker flag",
            "non-monotonic id", "non-monotonic time", "duplicate id", "quote quantity",
        )
        failures = [label for label, count in zip(labels, facts[2:], strict=True) if int(count) != 0]
        if failures:
            raise FootprintStoreQualityError(f"{source.trading_date}: invalid source fields: {', '.join(failures)}")
        count = int(facts[0])
        if count == 0:
            raise FootprintStoreQualityError(f"{source.trading_date}: archive has no trades")
        connection.execute("""
            INSERT INTO _footprint_raw
            SELECT ?, rowid, cast(try_cast(c4 AS BIGINT) AS BIGINT), try_cast(c1 AS DOUBLE),
                   try_cast(c2 AS DECIMAL(38, 18)), c5 = 'true'
            FROM _footprint_csv
        """, [source.source_key])
    return count, Decimal(str(facts[1]))


def _reduce_grid(connection: duckdb.DuckDBPyConnection, config: FootprintStoreConfig, symbol: str, grid: FootprintGrid) -> None:
    # A global ordered ordinal intentionally lets tick-count bars cross archive
    # boundaries.  footprint_cell_sources retains each archive's exact share.
    if grid.kind == "time":
        assignment_sql = """
            CREATE OR REPLACE TEMP TABLE _footprint_assigned AS
            SELECT *, cast(floor(event_time_ms / ?) AS BIGINT) AS bar_sequence,
                   cast(floor(event_time_ms / ?) * ? AS BIGINT) AS bar_start_time_ms
            FROM _footprint_raw
        """
        connection.execute(assignment_sql, [grid.size, grid.size, grid.size])
    else:
        connection.execute("""
            CREATE OR REPLACE TEMP TABLE _footprint_assigned AS
            WITH ordered AS (
                SELECT *, row_number() OVER (ORDER BY source_key, source_row) - 1 AS ordinal
                FROM _footprint_raw
            )
            SELECT *, cast(floor(ordinal / ?) AS BIGINT) AS bar_sequence,
                   min(event_time_ms) OVER (PARTITION BY cast(floor(ordinal / ?) AS BIGINT)) AS bar_start_time_ms
            FROM ordered
        """, [grid.size, grid.size])
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE _footprint_source_cells AS
        SELECT source_key, bar_sequence, bar_start_time_ms,
               cast(round(price / ?) AS BIGINT) AS price_tick,
               count(*) AS trade_count,
               count(*) FILTER (WHERE NOT is_buyer_maker) AS buy_trade_count,
               count(*) FILTER (WHERE is_buyer_maker) AS sell_trade_count,
               sum(base_qty) AS base_volume,
               coalesce(sum(base_qty) FILTER (WHERE NOT is_buyer_maker), 0.0) AS buy_base_volume,
               coalesce(sum(base_qty) FILTER (WHERE is_buyer_maker), 0.0) AS sell_base_volume
        FROM _footprint_assigned
        GROUP BY source_key, bar_sequence, bar_start_time_ms, price_tick
    """, [grid.tick_size])
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE _footprint_cells_base AS
        SELECT bar_sequence, bar_start_time_ms, price_tick,
               sum(trade_count) AS trade_count,
               sum(buy_trade_count) AS buy_trade_count,
               sum(sell_trade_count) AS sell_trade_count,
               sum(base_volume) AS base_volume,
               sum(buy_base_volume) AS buy_base_volume,
               sum(sell_base_volume) AS sell_base_volume
        FROM _footprint_source_cells
        GROUP BY bar_sequence, bar_start_time_ms, price_tick
    """)
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE _footprint_cells_flagged AS
        WITH directed AS (
            SELECT *, buy_base_volume - sell_base_volume AS delta,
                   CASE WHEN buy_base_volume > sell_base_volume AND
                             (sell_base_volume = 0 OR buy_base_volume / sell_base_volume >= ?)
                        THEN 'buy'
                        WHEN sell_base_volume > buy_base_volume AND
                             (buy_base_volume = 0 OR sell_base_volume / buy_base_volume >= ?)
                        THEN 'sell'
                   END AS imbalance_side
            FROM _footprint_cells_base
        ), grouped AS (
            SELECT *, row_number() OVER (PARTITION BY bar_sequence ORDER BY price_tick)
                       - row_number() OVER (PARTITION BY bar_sequence, imbalance_side ORDER BY price_tick) AS stack_group
            FROM directed
        ), stacked AS (
            SELECT *, CASE WHEN imbalance_side IS NULL THEN 0
                            ELSE cast(count(*) OVER (PARTITION BY bar_sequence, imbalance_side, stack_group ORDER BY price_tick ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS INTEGER)
                       END AS stack_length
            FROM grouped
        )
        SELECT *, CASE WHEN imbalance_side = 'buy' THEN buy_base_volume / nullif(sell_base_volume, 0.0)
                       WHEN imbalance_side = 'sell' THEN sell_base_volume / nullif(buy_base_volume, 0.0)
                  END AS imbalance_ratio,
                  stack_length >= ? AND imbalance_side IS NOT NULL AS stacked_imbalance
        FROM stacked
    """, [config.imbalance_ratio, config.imbalance_ratio, config.minimum_stack_length])
    if grid.kind == "time":
        connection.execute("""
            CREATE OR REPLACE TEMP TABLE _footprint_bar_times AS
            SELECT bar_sequence, min(bar_start_time_ms) AS bar_start_time_ms,
                   min(bar_start_time_ms) + ? AS bar_end_time_ms
            FROM _footprint_assigned GROUP BY bar_sequence
        """, [grid.size])
    else:
        connection.execute("""
            CREATE OR REPLACE TEMP TABLE _footprint_bar_times AS
            SELECT bar_sequence, min(event_time_ms) AS bar_start_time_ms, max(event_time_ms) + 1 AS bar_end_time_ms
            FROM _footprint_assigned GROUP BY bar_sequence
        """)
    connection.execute("""
        INSERT INTO footprint_cell_sources
        SELECT ?, source_key, ?, ?, bar_sequence, price_tick, trade_count, base_volume,
               buy_trade_count, sell_trade_count, buy_base_volume, sell_base_volume
        FROM _footprint_source_cells
    """, [config.source_run_id, symbol, grid.definition_id])
    connection.execute("""
        INSERT INTO footprint_cells
        SELECT ?, ?, ?, c.bar_sequence, c.bar_start_time_ms, c.price_tick, c.price_tick * ?,
               c.buy_trade_count, c.sell_trade_count, c.buy_base_volume, c.sell_base_volume,
               c.delta, c.imbalance_side, c.imbalance_ratio, c.stack_length, c.stacked_imbalance
        FROM _footprint_cells_flagged c
    """, [config.source_run_id, symbol, grid.definition_id, grid.tick_size])
    connection.execute("""
        INSERT INTO footprint_bars
        SELECT ?, ?, ?, c.bar_sequence, b.bar_start_time_ms, b.bar_end_time_ms,
               sum(c.trade_count), sum(c.base_volume), sum(c.buy_base_volume), sum(c.sell_base_volume),
               sum(c.delta), sum(sum(c.delta)) OVER (ORDER BY c.bar_sequence ROWS UNBOUNDED PRECEDING),
               count(*) FILTER (WHERE c.imbalance_side = 'buy'),
               count(*) FILTER (WHERE c.imbalance_side = 'sell'),
               count(*) FILTER (WHERE c.stacked_imbalance)
        FROM _footprint_cells_flagged c
        JOIN _footprint_bar_times b USING (bar_sequence)
        GROUP BY c.bar_sequence, b.bar_start_time_ms, b.bar_end_time_ms
    """, [config.source_run_id, symbol, grid.definition_id])
    connection.execute("""
        INSERT INTO footprint_source_reconciliation
        SELECT m.source_run_id, m.source_key, ?, ?, m.raw_trade_count, m.raw_base_volume,
               coalesce(sum(c.trade_count), 0), coalesce(sum(c.base_volume), 0.0)
        FROM footprint_source_manifest m
        LEFT JOIN footprint_cell_sources c
          ON c.source_run_id = m.source_run_id AND c.source_key = m.source_key
             AND c.bar_definition_id = ?
        WHERE m.source_run_id = ?
        GROUP BY m.source_run_id, m.source_key, m.raw_trade_count, m.raw_base_volume
    """, [symbol, grid.definition_id, grid.definition_id, config.source_run_id])
    mismatch = connection.execute("""
        SELECT source_key FROM footprint_source_reconciliation
        WHERE source_run_id = ? AND bar_definition_id = ?
          AND (raw_trade_count <> cell_trade_count
               OR raw_base_volume <> cell_base_volume)
        LIMIT 1
    """, [config.source_run_id, grid.definition_id]).fetchone()
    if mismatch is not None:
        raise FootprintStoreQualityError(f"{grid.definition_id}: source {mismatch[0]} raw-to-cell reconciliation failed")
    mismatch = connection.execute("""
        WITH source_totals AS (
            SELECT coalesce(sum(raw_trade_count), 0) AS raw_trade_count,
                   coalesce(sum(raw_base_volume), 0.0) AS raw_base_volume,
                   coalesce(sum(cell_trade_count), 0) AS source_cell_trade_count,
                   coalesce(sum(cell_base_volume), 0.0) AS source_cell_base_volume
            FROM footprint_source_reconciliation
            WHERE source_run_id = ? AND symbol = ? AND bar_definition_id = ?
        ), bar_totals AS (
            SELECT coalesce(sum(trade_count), 0) AS bar_trade_count,
                   coalesce(sum(base_volume), 0.0) AS bar_base_volume
            FROM footprint_bars
            WHERE source_run_id = ? AND symbol = ? AND bar_definition_id = ?
        ), cell_totals AS (
            SELECT coalesce(sum(buy_trade_count + sell_trade_count), 0) AS cell_trade_count,
                   coalesce(sum(buy_base_volume + sell_base_volume), 0.0) AS cell_base_volume
            FROM footprint_cells
            WHERE source_run_id = ? AND symbol = ? AND bar_definition_id = ?
        )
        SELECT 1
        FROM source_totals, bar_totals, cell_totals
        WHERE raw_trade_count <> source_cell_trade_count
           OR raw_trade_count <> bar_trade_count
           OR raw_trade_count <> cell_trade_count
           OR raw_base_volume <> source_cell_base_volume
           OR raw_base_volume <> bar_base_volume
           OR raw_base_volume <> cell_base_volume
        LIMIT 1
    """, [
        config.source_run_id, symbol, grid.definition_id,
        config.source_run_id, symbol, grid.definition_id,
        config.source_run_id, symbol, grid.definition_id,
    ]).fetchone()
    if mismatch is not None:
        raise FootprintStoreQualityError(
            f"{grid.definition_id}: archive, bar, and cell reconciliation failed"
        )


def reduce_verified_um_footprints(config: FootprintStoreConfig) -> FootprintStoreRun:
    """Reduce all manifest archives into queryable, source-auditable DuckDB tables.

    The operation is all-or-nothing for ``source_run_id``.  A run id is immutable:
    reusing one raises before any archive is processed.
    """
    symbol, sources = _sources(config)
    config.database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(config.database_path))
    try:
        _create_schema(connection)
        if connection.execute("SELECT 1 FROM footprint_runs WHERE source_run_id = ?", [config.source_run_id]).fetchone() is not None:
            raise FootprintStoreError(f"source_run_id already exists: {config.source_run_id}")
        connection.execute("BEGIN TRANSACTION")
        manifest, _ = _load_manifest(config.source_manifest)
        connection.execute("""
            INSERT INTO footprint_runs (source_run_id, market_type, symbol, imbalance_ratio, minimum_stack_length, source_manifest_json)
            VALUES (?, 'um', ?, ?, ?, ?)
        """, [config.source_run_id, symbol, config.imbalance_ratio, config.minimum_stack_length, json.dumps(manifest, sort_keys=True, separators=(",", ":"))])
        for grid in config.grids:
            connection.execute("""
                INSERT INTO footprint_bar_definitions
                VALUES (?, ?, ?, ?, ?, ?)
            """, [config.source_run_id, symbol, grid.definition_id, grid.kind, grid.size, grid.tick_size])
        connection.execute("""
            CREATE TEMP TABLE _footprint_raw (
                source_key INTEGER NOT NULL, source_row BIGINT NOT NULL, event_time_ms BIGINT NOT NULL,
                price DOUBLE NOT NULL, base_qty DECIMAL(38, 18) NOT NULL, is_buyer_maker BOOLEAN NOT NULL
            )
        """)
        total_count, total_volume = 0, Decimal()
        for source in sources:
            _verify_source(source)
            _validated_header(source, config.max_csv_bytes)
            count, volume = _copy_source(connection, source, config)
            total_count += count
            total_volume += volume
            connection.execute("""
                INSERT INTO footprint_source_manifest
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [config.source_run_id, source.source_key, source.trading_date, source.archive_url, checksum_url(source.archive_url), source.archive_path.name, source.checksum, source.source_json, count, volume])
        for grid in config.grids:
            _reduce_grid(connection, config, symbol, grid)
        connection.execute("DROP TABLE _footprint_raw")
        connection.execute("COMMIT")
        return FootprintStoreRun(
            config.database_path, config.source_run_id, symbol, len(sources), total_count,
            float(total_volume),
        )
    except Exception:
        try:
            connection.execute("ROLLBACK")
        except duckdb.Error:
            pass
        raise
    finally:
        connection.close()


__all__ = [
    "FootprintGrid",
    "FootprintStoreConfig",
    "FootprintStoreError",
    "FootprintStoreQualityError",
    "FootprintStoreRun",
    "reduce_verified_um_footprints",
]
