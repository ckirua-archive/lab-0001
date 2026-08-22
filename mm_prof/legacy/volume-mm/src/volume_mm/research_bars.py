"""Deterministic one-minute strategy bars from Binance Vision trade sources.

The legacy reducer reads a normalized ``vision_trades`` table.  The direct
archive reducer safely expands one verified daily ZIP into a bounded temporary
CSV, lets DuckDB parse and aggregate it, and commits only its minute bars plus
per-archive provenance.  It never persists a tick table in compact mode.
"""

from __future__ import annotations

import csv
import hashlib
import re
import shutil
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Final, Sequence

import duckdb
import numpy as np

from .constants import MarketType

from .um_trades import UM_TRADES_HEADER, UM_TRADES_SNAKE_CASE_HEADER
from .vision import daily_trades_url, open_zip_csv, sha256_file


_MINUTE_MS: Final = 60_000
_DAY_MS: Final = 86_400_000


class ResearchBarError(RuntimeError):
    """The materialized trade stream cannot safely produce strategy bars."""


@dataclass(frozen=True, slots=True)
class ResearchBarRunConfig:
    """Identity and optional half-open source window for one bar reduction."""

    duckdb_path: str | Path
    run_id: str
    market: MarketType | str
    symbol: str
    start_time_ms: int | None = None
    end_time_ms: int | None = None

    def __post_init__(self) -> None:
        try:
            market = self.market if isinstance(self.market, MarketType) else MarketType(self.market)
        except (TypeError, ValueError) as error:
            raise ValueError("market must be 'um' or 'cm'") from error
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        for name in ("start_time_ms", "end_time_ms"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0):
                raise ValueError(f"{name} must be a non-negative UTC epoch-millisecond integer or None")
        if self.start_time_ms is not None and self.end_time_ms is not None and self.end_time_ms <= self.start_time_ms:
            raise ValueError("end_time_ms must be greater than start_time_ms")
        object.__setattr__(self, "duckdb_path", Path(self.duckdb_path))
        object.__setattr__(self, "market", market)
        object.__setattr__(self, "start_time_ms", None if self.start_time_ms is None else int(self.start_time_ms))
        object.__setattr__(self, "end_time_ms", None if self.end_time_ms is None else int(self.end_time_ms))



@dataclass(frozen=True, slots=True)
class VisionTradeArchive:
    """A verified local Binance Vision daily USDⓈ-M trade ZIP."""

    path: str | Path
    archive_url: str
    checksum_sha256: str
    trading_date: date | str

    def __post_init__(self) -> None:
        path = Path(self.path)
        if not isinstance(self.archive_url, str) or not self.archive_url.startswith(("https://", "http://")):
            raise ValueError("archive_url must be an HTTP(S) URL")
        if (
            not isinstance(self.checksum_sha256, str)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", self.checksum_sha256)
        ):
            raise ValueError("checksum_sha256 must be a 64-character hexadecimal SHA-256 digest")
        if isinstance(self.trading_date, datetime):
            raise TypeError("trading_date must be a date or YYYY-MM-DD string")
        if isinstance(self.trading_date, str):
            try:
                trading_date = date.fromisoformat(self.trading_date)
            except ValueError as error:
                raise ValueError("trading_date must be YYYY-MM-DD") from error
        elif isinstance(self.trading_date, date):
            trading_date = self.trading_date
        else:
            raise TypeError("trading_date must be a date or YYYY-MM-DD string")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "checksum_sha256", self.checksum_sha256.lower())
        object.__setattr__(self, "trading_date", trading_date)


@dataclass(frozen=True, slots=True)
class ResearchBarArchiveRunConfig:
    """A compact, resumable direct reduction of verified Vision daily trade ZIPs."""

    duckdb_path: str | Path
    run_id: str
    market: MarketType | str
    symbol: str
    archives: Sequence[VisionTradeArchive]
    ingest_version: str = "vision-direct-bars-v1"
    compact_research_mode: bool = True

    def __post_init__(self) -> None:
        try:
            market = self.market if isinstance(self.market, MarketType) else MarketType(self.market)
        except (TypeError, ValueError) as error:
            raise ValueError("market must be 'um' or 'cm'") from error
        if market is not MarketType.UM:
            raise ValueError("direct daily archive reduction currently supports USDⓈ-M trades only")
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        if not isinstance(self.ingest_version, str) or not self.ingest_version.strip():
            raise ValueError("ingest_version must be a non-empty string")
        if not isinstance(self.compact_research_mode, bool) or not self.compact_research_mode:
            raise ValueError("direct archive reduction requires compact_research_mode=True")
        archives = tuple(self.archives)
        if not archives or any(not isinstance(archive, VisionTradeArchive) for archive in archives):
            raise ValueError("archives must contain at least one VisionTradeArchive")
        archive_days = [archive.trading_date for archive in archives]
        if len(set(archive_days)) != len(archive_days):
            raise ValueError("archives must contain at most one source for each UTC day")
        for archive in archives:
            expected_url = daily_trades_url(self.symbol, archive.trading_date, market_type=market)
            if archive.archive_url != expected_url:
                raise ValueError("archive_url must be the canonical requested daily Vision trade URL")
            if archive.path.name != expected_url.rsplit("/", maxsplit=1)[-1]:
                raise ValueError("archive path filename must match the canonical daily Vision archive")
        object.__setattr__(self, "duckdb_path", Path(self.duckdb_path))
        object.__setattr__(self, "market", market)
        object.__setattr__(self, "archives", tuple(sorted(archives, key=lambda archive: archive.trading_date)))

@dataclass(frozen=True, slots=True)
class ResearchBar:
    """A source-lineage-preserving UTC one-minute bar."""

    run_id: str
    market: MarketType
    symbol: str
    minute_start_time_ms: int
    open: float
    high: float
    low: float
    close: float
    vwap: float
    buy_volume: float
    sell_volume: float
    total_volume: float
    trade_count: int
    venue: str
    source_file: str
    source_sha256: str
    ingest_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValueError("run_id must be a non-empty string")
        if not isinstance(self.market, MarketType):
            raise TypeError("market must be a MarketType")
        for name in ("symbol", "venue", "source_file", "source_sha256", "ingest_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.minute_start_time_ms, bool) or not isinstance(self.minute_start_time_ms, (int, np.integer)):
            raise ValueError("minute_start_time_ms must be an integer")
        if int(self.minute_start_time_ms) < 0 or int(self.minute_start_time_ms) % _MINUTE_MS:
            raise ValueError("minute_start_time_ms must be a UTC minute boundary")
        if isinstance(self.trade_count, bool) or not isinstance(self.trade_count, (int, np.integer)) or self.trade_count <= 0:
            raise ValueError("trade_count must be a positive integer")
        for name in ("open", "high", "low", "close", "vwap", "buy_volume", "sell_volume", "total_volume"):
            value = float(getattr(self, name))
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
        if min(self.open, self.high, self.low, self.close, self.vwap) <= 0.0:
            raise ValueError("prices and vwap must be positive")
        if self.high < max(self.open, self.low, self.close) or self.low > min(self.open, self.high, self.close):
            raise ValueError("OHLC values are inconsistent")
        if min(self.buy_volume, self.sell_volume, self.total_volume) < 0.0:
            raise ValueError("volumes must be non-negative")
        if not np.isclose(self.buy_volume + self.sell_volume, self.total_volume, rtol=1e-12, atol=1e-9):
            raise ValueError("buy and sell volume must reconcile to total_volume")


@dataclass(frozen=True, slots=True)
class ResearchBarRun:
    """Auditable facts for one atomically persisted reduction."""

    duckdb_path: Path
    run_id: str
    market: MarketType
    symbol: str
    trade_count: int
    bar_count: int
    total_volume: float
    first_event_time_ms: int
    last_event_time_ms: int


_CREATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS research_bar_runs (
    run_id VARCHAR PRIMARY KEY,
    market_type VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    window_start_time_ms BIGINT,
    window_end_time_ms BIGINT,
    trade_count BIGINT NOT NULL,
    bar_count BIGINT NOT NULL,
    total_volume DOUBLE NOT NULL,
    first_event_time_ms BIGINT NOT NULL,
    last_event_time_ms BIGINT NOT NULL,
    CHECK (trade_count > 0 AND bar_count > 0 AND total_volume > 0.0),
    CHECK (first_event_time_ms <= last_event_time_ms)
);
CREATE TABLE IF NOT EXISTS research_bars (
    run_id VARCHAR NOT NULL,
    market_type VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    minute_start_time_ms BIGINT NOT NULL,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,
    vwap DOUBLE NOT NULL,
    buy_volume DOUBLE NOT NULL,
    sell_volume DOUBLE NOT NULL,
    total_volume DOUBLE NOT NULL,
    trade_count BIGINT NOT NULL,
    venue VARCHAR NOT NULL,
    source_file VARCHAR NOT NULL,
    source_sha256 VARCHAR NOT NULL,
    ingest_version VARCHAR NOT NULL,
    PRIMARY KEY (run_id, market_type, symbol, minute_start_time_ms),
    CHECK (minute_start_time_ms % 60000 = 0),
    CHECK (open > 0.0 AND high > 0.0 AND low > 0.0 AND close > 0.0 AND vwap > 0.0),
    CHECK (buy_volume >= 0.0 AND sell_volume >= 0.0 AND total_volume > 0.0 AND trade_count > 0)
);
CREATE INDEX IF NOT EXISTS research_bars_run_time_idx
    ON research_bars (run_id, market_type, symbol, minute_start_time_ms);
CREATE TABLE IF NOT EXISTS research_bar_archive_runs (
    run_id VARCHAR PRIMARY KEY,
    market_type VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    ingest_version VARCHAR NOT NULL,
    source_set_sha256 VARCHAR NOT NULL,
    completed BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE TABLE IF NOT EXISTS research_bar_archive_manifest (
    run_id VARCHAR NOT NULL,
    archive_url VARCHAR NOT NULL,
    source_file VARCHAR NOT NULL,
    source_sha256 VARCHAR NOT NULL,
    trading_date DATE NOT NULL,
    local_path VARCHAR NOT NULL,
    raw_trade_count BIGINT NOT NULL,
    raw_total_volume DOUBLE NOT NULL,
    bar_count BIGINT NOT NULL,
    bar_total_volume DOUBLE NOT NULL,
    first_event_time_ms BIGINT NOT NULL,
    last_event_time_ms BIGINT NOT NULL,
    PRIMARY KEY (run_id, archive_url),
    UNIQUE (run_id, trading_date),
    CHECK (raw_trade_count > 0 AND bar_count > 0 AND raw_total_volume > 0.0 AND bar_total_volume > 0.0),
    CHECK (first_event_time_ms <= last_event_time_ms)
);
CREATE INDEX IF NOT EXISTS research_bar_archive_manifest_run_idx
    ON research_bar_archive_manifest (run_id, trading_date);
"""


def _source_where(config: ResearchBarRunConfig) -> tuple[str, list[object]]:
    conditions = ["market_type = ?", "symbol = ?"]
    values: list[object] = [config.market.value, config.symbol]
    if config.start_time_ms is not None:
        conditions.append("event_time_ms >= ?")
        values.append(config.start_time_ms)
    if config.end_time_ms is not None:
        conditions.append("event_time_ms < ?")
        values.append(config.end_time_ms)
    return " AND ".join(conditions), values


def _validate_raw_stream(connection: duckdb.DuckDBPyConnection, config: ResearchBarRunConfig, where: str, values: list[object]) -> tuple[int, float, int, int]:
    """Check the SQL-visible invariants needed for an auditable reduction."""
    try:
        row = connection.execute(
            f"""SELECT count(*), sum(base_qty), min(event_time_ms), max(event_time_ms)
                 FROM vision_trades WHERE {where}""",
            values,
        ).fetchone()
    except duckdb.CatalogException as error:
        raise ResearchBarError("materialized vision_trades table is required") from error
    assert row is not None
    count, volume, first_time, last_time = row
    if count == 0:
        raise ResearchBarError("no materialized trades match the requested market, symbol, and window")
    if volume is None or not isfinite(float(volume)) or float(volume) <= 0.0:
        raise ResearchBarError("source base volume must be finite and positive")
    invalid = connection.execute(
        f"""SELECT count(*) FROM vision_trades WHERE {where}
              AND (base_qty IS NULL OR NOT isfinite(base_qty) OR base_qty <= 0.0
                   OR NOT isfinite(price) OR price <= 0.0
                   OR try_cast(trade_id AS HUGEINT) IS NULL)""",
        values,
    ).fetchone()[0]
    if invalid:
        raise ResearchBarError("source trades must have positive finite price/base volume and integer trade ids")
    duplicate = connection.execute(
        f"""SELECT trade_id FROM vision_trades WHERE {where}
              GROUP BY trade_id HAVING count(*) > 1 LIMIT 1""",
        values,
    ).fetchone()
    if duplicate is not None:
        raise ResearchBarError("source trades contain duplicate trade ids")
    mixed_source = connection.execute(
        f"""SELECT 1 FROM (
                    SELECT floor(event_time_ms / {_DAY_MS}) AS utc_day,
                           count(DISTINCT venue) AS venue_count,
                           count(DISTINCT source_file) AS file_count,
                           count(DISTINCT source_sha256) AS checksum_count,
                           count(DISTINCT ingest_version) AS version_count
                    FROM vision_trades WHERE {where}
                    GROUP BY utc_day
                 ) sources
                 WHERE venue_count <> 1 OR file_count <> 1 OR checksum_count <> 1 OR version_count <> 1
                 LIMIT 1""",
        values,
    ).fetchone()
    if mixed_source is not None:
        raise ResearchBarError("a UTC source day cannot mix venue or source lineage identities")
    return int(count), float(volume), int(first_time), int(last_time)


def _stage_bars(connection: duckdb.DuckDBPyConnection, where: str, values: list[object]) -> None:
    connection.execute("DROP TABLE IF EXISTS _research_bar_stage")
    connection.execute(
        f"""
        CREATE TEMP TABLE _research_bar_stage AS
        SELECT
            (event_time_ms // {_MINUTE_MS}) * {_MINUTE_MS} AS minute_start_time_ms,
            first(price ORDER BY event_time_ms, try_cast(trade_id AS HUGEINT)) AS open,
            max(price) AS high,
            min(price) AS low,
            last(price ORDER BY event_time_ms, try_cast(trade_id AS HUGEINT)) AS close,
            sum(price * base_qty) / sum(base_qty) AS vwap,
            sum(CASE WHEN is_buyer_maker THEN 0.0 ELSE base_qty END) AS buy_volume,
            sum(CASE WHEN is_buyer_maker THEN base_qty ELSE 0.0 END) AS sell_volume,
            sum(base_qty) AS total_volume,
            count(*) AS trade_count,
            min(venue) AS venue,
            min(source_file) AS source_file,
            min(source_sha256) AS source_sha256,
            min(ingest_version) AS ingest_version
        FROM vision_trades
        WHERE {where}
        GROUP BY minute_start_time_ms
        ORDER BY minute_start_time_ms
        """,
        values,
    )
    mixed_bar = connection.execute(
        f"""SELECT 1 FROM vision_trades WHERE {where}
              GROUP BY (event_time_ms // {_MINUTE_MS}) * {_MINUTE_MS}
              HAVING count(DISTINCT venue) <> 1
                  OR count(DISTINCT source_file) <> 1
                  OR count(DISTINCT source_sha256) <> 1
                  OR count(DISTINCT ingest_version) <> 1
              LIMIT 1""",
        values,
    ).fetchone()
    if mixed_bar is not None:
        raise ResearchBarError("a research minute cannot mix source lineage identities")


def _reconcile_daily_volumes(connection: duckdb.DuckDBPyConnection, where: str, values: list[object]) -> None:
    source_days = connection.execute(
        f"""SELECT floor(event_time_ms / {_DAY_MS}) AS utc_day,
                   count(*) AS trade_count, sum(base_qty) AS total_volume
            FROM vision_trades WHERE {where}
            GROUP BY utc_day ORDER BY utc_day""",
        values,
    ).fetchall()
    bar_days = connection.execute(
        f"""SELECT floor(minute_start_time_ms / {_DAY_MS}) AS utc_day,
                   sum(trade_count) AS trade_count, sum(total_volume) AS total_volume,
                   sum(buy_volume + sell_volume) AS classified_volume
            FROM _research_bar_stage
            GROUP BY utc_day ORDER BY utc_day"""
    ).fetchall()
    if len(source_days) != len(bar_days):
        raise ResearchBarError("bar source days do not match materialized trade source days")
    for source, bars in zip(source_days, bar_days, strict=True):
        if int(source[0]) != int(bars[0]) or int(source[1]) != int(bars[1]):
            raise ResearchBarError("per-day research bar trade counts do not reconcile to source trades")
        source_volume = float(source[2])
        bar_volume = float(bars[2])
        classified_volume = float(bars[3])
        if not np.isclose(source_volume, bar_volume, rtol=1e-12, atol=1e-9):
            raise ResearchBarError("per-day research bar volume does not reconcile to source trades")
        if not np.isclose(bar_volume, classified_volume, rtol=1e-12, atol=1e-9):
            raise ResearchBarError("per-day buy and sell volume does not reconcile to total volume")


def reduce_vision_trades_to_research_bars(config: ResearchBarRunConfig) -> ResearchBarRun:
    """Reduce one normalized Vision stream into atomically persisted minute bars.

    ``run_id`` is stable configuration identity.  A retry with the identical
    identity/window replaces that run atomically; attempting to reuse it for a
    different source selection is rejected.
    """
    config.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(config.duckdb_path))
    where, values = _source_where(config)
    try:
        connection.execute("BEGIN TRANSACTION")
        connection.execute(_CREATE_SCHEMA)
        existing = connection.execute(
            """SELECT market_type, symbol, window_start_time_ms, window_end_time_ms
                 FROM research_bar_runs WHERE run_id = ?""",
            [config.run_id],
        ).fetchone()
        expected_identity = (config.market.value, config.symbol, config.start_time_ms, config.end_time_ms)
        if existing is not None and tuple(existing) != expected_identity:
            raise ResearchBarError("run_id already belongs to a different market, symbol, or source window")
        trade_count, total_volume, first_time, last_time = _validate_raw_stream(connection, config, where, values)
        _stage_bars(connection, where, values)
        _reconcile_daily_volumes(connection, where, values)
        bar_count = int(connection.execute("SELECT count(*) FROM _research_bar_stage").fetchone()[0])
        staged_total = float(connection.execute("SELECT sum(total_volume) FROM _research_bar_stage").fetchone()[0])
        if bar_count == 0 or not np.isclose(total_volume, staged_total, rtol=1e-12, atol=1e-9):
            raise ResearchBarError("research bar totals do not reconcile to source trades")
        connection.execute("DELETE FROM research_bars WHERE run_id = ?", [config.run_id])
        connection.execute(
            """INSERT INTO research_bars
                SELECT ?, ?, ?, minute_start_time_ms, open, high, low, close, vwap,
                       buy_volume, sell_volume, total_volume, trade_count, venue,
                       source_file, source_sha256, ingest_version
                FROM _research_bar_stage ORDER BY minute_start_time_ms""",
            [config.run_id, config.market.value, config.symbol],
        )
        connection.execute("DELETE FROM research_bar_runs WHERE run_id = ?", [config.run_id])
        connection.execute(
            """INSERT INTO research_bar_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [config.run_id, config.market.value, config.symbol, config.start_time_ms, config.end_time_ms,
             trade_count, bar_count, total_volume, first_time, last_time],
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return ResearchBarRun(config.duckdb_path, config.run_id, config.market, config.symbol, trade_count, bar_count, total_volume, first_time, last_time)



_DECIMAL_SQL_PATTERN: Final = r"^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
_INTEGER_SQL_PATTERN: Final = r"^[0-9]+$"


def _source_set_digest(archives: Sequence[VisionTradeArchive]) -> str:
    """Return a stable identity for the requested immutable archive set."""

    identity = "\n".join(
        f"{archive.trading_date.isoformat()}\t{archive.archive_url}\t{archive.checksum_sha256}"
        for archive in archives
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _copy_verified_archive_csv(archive: VisionTradeArchive) -> tuple[Path, tuple[str, ...]]:
    """Expand one safe ZIP to one short-lived CSV after validating its checksum/header."""

    if not archive.path.is_file():
        raise ResearchBarError(f"archive does not exist: {archive.path}")
    if sha256_file(archive.path) != archive.checksum_sha256:
        raise ResearchBarError(f"archive checksum does not match verified source: {archive.path.name}")
    try:
        with open_zip_csv(archive.path) as source:
            reader = csv.reader(source)
            header = tuple(next(reader))
    except StopIteration as error:
        raise ResearchBarError(f"archive CSV is missing its header: {archive.path.name}") from error
    if header not in (UM_TRADES_HEADER, UM_TRADES_SNAKE_CASE_HEADER):
        raise ResearchBarError(
            "unexpected UM trades CSV header; expected one of "
            + ",".join(UM_TRADES_HEADER)
            + " or "
            + ",".join(UM_TRADES_SNAKE_CASE_HEADER)
        )
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(suffix=".csv", mode="w", encoding="utf-8", newline="", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            with open_zip_csv(archive.path) as source:
                shutil.copyfileobj(source, temporary, length=1024 * 1024)
        if sha256_file(archive.path) != archive.checksum_sha256:
            raise ResearchBarError(f"archive changed while being read: {archive.path.name}")
        return temporary_path, header
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _load_direct_archive_csv(
    connection: duckdb.DuckDBPyConnection, csv_path: Path, header: tuple[str, ...]
) -> None:
    """Have DuckDB strictly parse the bounded temporary CSV into one temporary relation."""

    quote_column = "quoteQty" if header == UM_TRADES_HEADER else "quote_qty"
    maker_column = "isBuyerMaker" if header == UM_TRADES_HEADER else "is_buyer_maker"
    columns = "{" + ", ".join(
        f"'{name}': 'VARCHAR'"
        for name in ("id", "price", "qty", quote_column, "time", maker_column)
    ) + "}"
    connection.execute("DROP TABLE IF EXISTS _direct_archive_raw")
    connection.execute(
        f"""CREATE TEMP TABLE _direct_archive_raw AS
            SELECT row_number() OVER () AS source_row_number,
                   id, price, qty, "{quote_column}" AS quote_qty,
                   "time" AS event_time, "{maker_column}" AS is_buyer_maker
            FROM read_csv(?, header = true, columns = {columns},
                          strict_mode = true, null_padding = false)""",
        [str(csv_path)],
    )


def _validate_direct_archive_raw(
    connection: duckdb.DuckDBPyConnection, archive: VisionTradeArchive
) -> tuple[int, float, int, int]:
    """Validate all source fields in SQL before any aggregate is persisted."""

    day_start = int(datetime.combine(archive.trading_date, time.min, tzinfo=timezone.utc).timestamp() * 1_000)
    day_end = day_start + _DAY_MS
    invalid = connection.execute(
        """SELECT count(*) FROM _direct_archive_raw
           WHERE id IS NULL OR NOT regexp_full_match(id, ?)
              OR try_cast(id AS HUGEINT) IS NULL
              OR price IS NULL OR NOT regexp_full_match(price, ?)
              OR qty IS NULL OR NOT regexp_full_match(qty, ?)
              OR quote_qty IS NULL OR NOT regexp_full_match(quote_qty, ?)
              OR event_time IS NULL OR NOT regexp_full_match(event_time, ?)
              OR try_cast(event_time AS BIGINT) IS NULL
              OR is_buyer_maker NOT IN ('true', 'false')""",
        [_INTEGER_SQL_PATTERN, _DECIMAL_SQL_PATTERN, _DECIMAL_SQL_PATTERN,
         _DECIMAL_SQL_PATTERN, _INTEGER_SQL_PATTERN],
    ).fetchone()[0]
    if invalid:
        raise ResearchBarError("archive contains invalid trade fields")
    invalid_numeric = connection.execute(
        """SELECT count(*) FROM _direct_archive_raw
           WHERE NOT isfinite(try_cast(price AS DOUBLE)) OR try_cast(price AS DOUBLE) <= 0.0
              OR NOT isfinite(try_cast(qty AS DOUBLE)) OR try_cast(qty AS DOUBLE) <= 0.0
              OR NOT isfinite(try_cast(quote_qty AS DOUBLE)) OR try_cast(quote_qty AS DOUBLE) <= 0.0
              OR try_cast(event_time AS BIGINT) < ? OR try_cast(event_time AS BIGINT) >= ?
              OR abs(try_cast(quote_qty AS DOUBLE) - try_cast(price AS DOUBLE) * try_cast(qty AS DOUBLE))
                 > greatest(1e-8, abs(try_cast(price AS DOUBLE) * try_cast(qty AS DOUBLE)) * 1e-8)""",
        [day_start, day_end],
    ).fetchone()[0]
    if invalid_numeric:
        raise ResearchBarError("archive has invalid volume, quote, or daily event-time coverage")
    unordered = connection.execute(
        """SELECT 1 FROM (
               SELECT try_cast(id AS HUGEINT) AS trade_id,
                      try_cast(event_time AS BIGINT) AS event_time_ms,
                      lag(try_cast(id AS HUGEINT)) OVER (ORDER BY source_row_number) AS previous_id,
                      lag(try_cast(event_time AS BIGINT)) OVER (ORDER BY source_row_number) AS previous_time
               FROM _direct_archive_raw
           ) trades
           WHERE trade_id <= previous_id OR event_time_ms < previous_time
           LIMIT 1"""
    ).fetchone()
    if unordered is not None:
        raise ResearchBarError("archive trade ids must increase and event times must not decrease")
    row = connection.execute(
        """SELECT count(*), sum(try_cast(qty AS DECIMAL(38, 18))),
                  min(try_cast(event_time AS BIGINT)), max(try_cast(event_time AS BIGINT))
           FROM _direct_archive_raw"""
    ).fetchone()
    assert row is not None
    count, volume, first_time, last_time = row
    if count == 0:
        raise ResearchBarError("archive has no trade rows")
    if volume is None or not isfinite(float(volume)) or float(volume) <= 0.0:
        raise ResearchBarError("archive base volume must be finite and positive")
    return int(count), volume, int(first_time), int(last_time)


def _stage_direct_archive_bars(connection: duckdb.DuckDBPyConnection) -> None:
    """Aggregate one validated archive natively in DuckDB."""

    connection.execute("DROP TABLE IF EXISTS _direct_archive_bars")
    connection.execute(
        f"""CREATE TEMP TABLE _direct_archive_bars AS
            WITH typed AS (
                SELECT source_row_number, try_cast(price AS DOUBLE) AS price,
                       try_cast(qty AS DECIMAL(38, 18)) AS base_qty,
                       try_cast(event_time AS BIGINT) AS event_time_ms,
                       is_buyer_maker = 'true' AS is_buyer_maker
                FROM _direct_archive_raw
            )
            SELECT (event_time_ms // {_MINUTE_MS}) * {_MINUTE_MS} AS minute_start_time_ms,
                   first(price ORDER BY source_row_number) AS open,
                   max(price) AS high,
                   min(price) AS low,
                   last(price ORDER BY source_row_number) AS close,
                   sum(price * base_qty) / sum(base_qty) AS vwap,
                   sum(CASE WHEN is_buyer_maker THEN CAST(0 AS DECIMAL(38, 18)) ELSE base_qty END) AS buy_volume,
                   sum(CASE WHEN is_buyer_maker THEN base_qty ELSE CAST(0 AS DECIMAL(38, 18)) END) AS sell_volume,
                   sum(base_qty) AS total_volume,
                   count(*) AS trade_count
            FROM typed
            GROUP BY minute_start_time_ms
            ORDER BY minute_start_time_ms"""
    )


def _validate_direct_archive_bars(
    connection: duckdb.DuckDBPyConnection, raw_count: int, raw_volume: object
) -> tuple[int, object]:
    """Reconcile a daily source's exact SQL raw facts with its SQL minute facts."""

    row = connection.execute(
        """SELECT count(*), sum(trade_count), sum(total_volume), sum(buy_volume + sell_volume)
           FROM _direct_archive_bars"""
    ).fetchone()
    assert row is not None
    bar_count, bar_trade_count, bar_volume, classified_volume = row
    if (
        int(bar_count) == 0
        or int(bar_trade_count) != raw_count
        or bar_volume != raw_volume
        or classified_volume != bar_volume
    ):
        raise ResearchBarError("minute bars do not reconcile to the archive raw trade count and volume")
    return int(bar_count), bar_volume


def _check_resumed_archive(
    connection: duckdb.DuckDBPyConnection, config: ResearchBarArchiveRunConfig, archive: VisionTradeArchive
) -> bool:
    """Return whether a completed archive can safely be skipped on a resume."""

    row = connection.execute(
        """SELECT source_file, source_sha256, trading_date, raw_trade_count, raw_total_volume,
                  bar_count, bar_total_volume
           FROM research_bar_archive_manifest WHERE run_id = ? AND archive_url = ?""",
        [config.run_id, archive.archive_url],
    ).fetchone()
    if row is None:
        return False
    if (row[0], row[1], row[2]) != (archive.path.name, archive.checksum_sha256, archive.trading_date):
        raise ResearchBarError("resumed archive does not match its persisted source provenance")
    persisted = connection.execute(
        """SELECT count(*), sum(trade_count), sum(total_volume)
           FROM research_bars
           WHERE run_id = ? AND market_type = ? AND symbol = ? AND source_sha256 = ?""",
        [config.run_id, config.market.value, config.symbol, archive.checksum_sha256],
    ).fetchone()
    assert persisted is not None
    if (
        int(persisted[0]) != int(row[5])
        or int(persisted[1]) != int(row[3])
        or not np.isclose(float(persisted[2]), float(row[4]), rtol=1e-12, atol=1e-9)
        or not np.isclose(float(row[4]), float(row[6]), rtol=1e-12, atol=1e-9)
    ):
        raise ResearchBarError("persisted source bars do not reconcile to their archive manifest")
    return True

def _load_committed_direct_archive_run(config: ResearchBarArchiveRunConfig) -> ResearchBarRun:
    """Verify and load the completed direct reduction from its caller-owned database."""

    database_path = config.duckdb_path.resolve()
    expected_manifest = tuple(
        (archive.archive_url, archive.path.name, archive.checksum_sha256, archive.trading_date)
        for archive in config.archives
    )
    connection = duckdb.connect(str(database_path), read_only=True)
    try:
        archive_run = connection.execute(
            """SELECT completed FROM research_bar_archive_runs WHERE run_id = ?""",
            [config.run_id],
        ).fetchone()
        run = connection.execute(
            """SELECT market_type, symbol, window_start_time_ms, window_end_time_ms, trade_count,
                      bar_count, total_volume, first_event_time_ms, last_event_time_ms
               FROM research_bar_runs WHERE run_id = ?""",
            [config.run_id],
        ).fetchone()
        manifest = tuple(
            connection.execute(
                """SELECT archive_url, source_file, source_sha256, trading_date
                   FROM research_bar_archive_manifest WHERE run_id = ?
                   ORDER BY trading_date""",
                [config.run_id],
            ).fetchall()
        )
        manifest_totals = connection.execute(
            """SELECT count(*), sum(raw_trade_count), sum(raw_total_volume), sum(bar_count),
                      sum(bar_total_volume), min(first_event_time_ms), max(last_event_time_ms)
               FROM research_bar_archive_manifest WHERE run_id = ?""",
            [config.run_id],
        ).fetchone()
        bar_totals = connection.execute(
            """SELECT count(*), sum(trade_count), sum(total_volume), min(minute_start_time_ms),
                      max(minute_start_time_ms)
               FROM research_bars
               WHERE run_id = ? AND market_type = ? AND symbol = ?""",
            [config.run_id, config.market.value, config.symbol],
        ).fetchone()
    except duckdb.CatalogException as error:
        raise ResearchBarError(
            f"direct archive reduction is not queryable in {database_path}"
        ) from error
    finally:
        connection.close()

    if archive_run is None or not bool(archive_run[0]):
        raise ResearchBarError("direct archive reduction is not marked completed")
    if run is None:
        raise ResearchBarError("direct archive reduction has no committed run record")
    if tuple(run[:4]) != (config.market.value, config.symbol, None, None):
        raise ResearchBarError("committed direct archive run has a different identity")
    if manifest != expected_manifest:
        raise ResearchBarError("committed direct archive manifest does not match requested sources")
    assert manifest_totals is not None
    manifest_count, manifest_trade_count, manifest_total_volume, manifest_bar_count, manifest_bar_volume, manifest_first_time, manifest_last_time = manifest_totals
    assert bar_totals is not None
    persisted_bar_count, persisted_trade_count, persisted_total_volume, _, _ = bar_totals
    trade_count, bar_count, total_volume, first_time, last_time = run[4:]
    if (
        int(manifest_count) != len(config.archives)
        or int(manifest_trade_count) != int(trade_count)
        or int(manifest_bar_count) != int(bar_count)
        or not np.isclose(float(manifest_total_volume), float(total_volume), rtol=1e-12, atol=1e-9)
        or not np.isclose(float(manifest_bar_volume), float(total_volume), rtol=1e-12, atol=1e-9)
        or int(manifest_first_time) != int(first_time)
        or int(manifest_last_time) != int(last_time)
        or int(bar_count) == 0
        or int(persisted_bar_count) != int(bar_count)
        or int(persisted_trade_count) != int(trade_count)
        or not np.isclose(float(persisted_total_volume), float(total_volume), rtol=1e-12, atol=1e-9)
    ):
        raise ResearchBarError("committed direct archive run totals do not reconcile to persisted bars")
    return ResearchBarRun(
        database_path,
        config.run_id,
        config.market,
        config.symbol,
        int(trade_count),
        int(bar_count),
        float(total_volume),
        int(first_time),
        int(last_time),
    )


def reduce_vision_archives_to_research_bars(config: ResearchBarArchiveRunConfig) -> ResearchBarRun:
    """Reduce verified daily Vision ZIPs without Python trade objects or a tick table.

    Each archive is committed independently after SQL reconciliation.  A later
    invocation with the same immutable archive set resumes only absent days; the
    final run record is committed after every manifest source is present.
    """

    config.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    source_set_sha256 = _source_set_digest(config.archives)
    connection = duckdb.connect(str(config.duckdb_path))
    try:
        connection.execute(_CREATE_SCHEMA)
        archive_run = connection.execute(
            """SELECT market_type, symbol, ingest_version, source_set_sha256
               FROM research_bar_archive_runs WHERE run_id = ?""",
            [config.run_id],
        ).fetchone()
        if archive_run is None:
            ordinary_run = connection.execute(
                "SELECT 1 FROM research_bar_runs WHERE run_id = ?", [config.run_id]
            ).fetchone()
            if ordinary_run is not None:
                raise ResearchBarError("run_id already belongs to a non-direct research-bar reduction")
            connection.execute(
                """INSERT INTO research_bar_archive_runs
                   VALUES (?, ?, ?, ?, ?, FALSE)""",
                [config.run_id, config.market.value, config.symbol, config.ingest_version, source_set_sha256],
            )
        elif tuple(archive_run) != (
            config.market.value, config.symbol, config.ingest_version, source_set_sha256
        ):
            raise ResearchBarError("run_id already belongs to a different direct archive source set")

        for archive in config.archives:
            if _check_resumed_archive(connection, config, archive):
                continue
            csv_path, header = _copy_verified_archive_csv(archive)
            try:
                connection.execute("BEGIN TRANSACTION")
                _load_direct_archive_csv(connection, csv_path, header)
                raw_count, raw_volume, first_time, last_time = _validate_direct_archive_raw(connection, archive)
                _stage_direct_archive_bars(connection)
                bar_count, bar_volume = _validate_direct_archive_bars(connection, raw_count, raw_volume)
                connection.execute(
                    """INSERT INTO research_bars
                       SELECT ?, ?, ?, minute_start_time_ms, open, high, low, close, vwap,
                              buy_volume, sell_volume, total_volume, trade_count, 'binance', ?, ?, ?
                       FROM _direct_archive_bars""",
                    [config.run_id, config.market.value, config.symbol, archive.path.name,
                     archive.checksum_sha256, config.ingest_version],
                )
                connection.execute(
                    """INSERT INTO research_bar_archive_manifest
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [config.run_id, archive.archive_url, archive.path.name, archive.checksum_sha256,
                     archive.trading_date, str(archive.path), raw_count, raw_volume, bar_count,
                     bar_volume, first_time, last_time],
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
            finally:
                connection.execute("DROP TABLE IF EXISTS _direct_archive_bars")
                connection.execute("DROP TABLE IF EXISTS _direct_archive_raw")
                csv_path.unlink(missing_ok=True)

        aggregate = connection.execute(
            """SELECT count(*), sum(raw_trade_count), sum(raw_total_volume),
                      min(first_event_time_ms), max(last_event_time_ms)
               FROM research_bar_archive_manifest WHERE run_id = ?""",
            [config.run_id],
        ).fetchone()
        assert aggregate is not None
        source_count, trade_count, total_volume, first_time, last_time = aggregate
        if int(source_count) != len(config.archives):
            raise ResearchBarError("direct archive manifest does not cover every requested source day")
        bars = connection.execute(
            """SELECT count(*), sum(total_volume) FROM research_bars
               WHERE run_id = ? AND market_type = ? AND symbol = ?""",
            [config.run_id, config.market.value, config.symbol],
        ).fetchone()
        assert bars is not None
        bar_count, bar_total_volume = bars
        if (
            int(bar_count) == 0
            or not np.isclose(float(total_volume), float(bar_total_volume), rtol=1e-12, atol=1e-9)
        ):
            raise ResearchBarError("direct archive run totals do not reconcile to persisted bars")
        connection.execute("BEGIN TRANSACTION")
        connection.execute("DELETE FROM research_bar_runs WHERE run_id = ?", [config.run_id])
        connection.execute(
            """INSERT INTO research_bar_runs VALUES (?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?)""",
            [config.run_id, config.market.value, config.symbol, int(trade_count), int(bar_count),
             float(total_volume), int(first_time), int(last_time)],
        )
        connection.execute(
            "UPDATE research_bar_archive_runs SET completed = TRUE WHERE run_id = ?",
            [config.run_id],
        )
        connection.execute("COMMIT")
    except Exception:
        try:
            connection.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        connection.close()
    return _load_committed_direct_archive_run(config)

def load_research_bars(duckdb_path: str | Path, run_id: str) -> tuple[ResearchBar, ...]:
    """Load one persisted run in deterministic UTC-minute order."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    connection = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        rows = connection.execute(
            """SELECT run_id, market_type, symbol, minute_start_time_ms, open, high, low, close,
                      vwap, buy_volume, sell_volume, total_volume, trade_count, venue,
                      source_file, source_sha256, ingest_version
                 FROM research_bars WHERE run_id = ?
                 ORDER BY minute_start_time_ms""",
            [run_id],
        ).fetchall()
    except duckdb.CatalogException as error:
        raise ResearchBarError("research bars have not been materialized") from error
    finally:
        connection.close()
    return tuple(ResearchBar(row[0], MarketType(row[1]), *row[2:]) for row in rows)


__all__ = [
    "ResearchBar",
    "ResearchBarArchiveRunConfig",
    "ResearchBarError",
    "ResearchBarRun",
    "ResearchBarRunConfig",
    "VisionTradeArchive",
    "load_research_bars",
    "reduce_vision_archives_to_research_bars",
    "reduce_vision_trades_to_research_bars",
]
