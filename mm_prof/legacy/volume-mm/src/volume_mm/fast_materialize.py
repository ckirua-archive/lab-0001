"""Resumable native DuckDB materialization of verified Binance Vision UM trades.

This path deliberately keeps Python out of the trade-row hot path.  Python verifies
source identity, checks the single CSV header, and safely extracts one bounded CSV;
DuckDB's CSV reader then parses, validates, and inserts that day atomically.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from math import isclose, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import duckdb

from .constants import MarketType
from .um_trades import UM_TRADES_HEADER, UM_TRADES_SNAKE_CASE_HEADER
from .vision import (
    ChecksumError,
    UnsafeArchiveError,
    checksum_url,
    daily_trades_url,
    open_zip_csv,
    parse_checksum_sidecar,
    sha256_file,
)

_INGEST_VERSION = "vision-trades-fast-v1"
_MANIFEST_VERSION = 1
_DEFAULT_MAX_CSV_BYTES = 4 * 1024 * 1024 * 1024


class FastMaterializeError(RuntimeError):
    """The native Vision materialization could not finish safely."""


class FastMaterializeQualityError(FastMaterializeError):
    """A cached source or its normalized trade facts violate the contract."""


@dataclass(frozen=True, slots=True)
class FastMaterializeConfig:
    """Inputs for a cache-only, resumable USDⓈ-M daily-trade materialization."""

    symbol: str
    start_date: date | str
    end_date: date | str
    archive_dir: str | Path
    duckdb_path: str | Path
    source_manifest: str | Path | Mapping[str, object] | None = None
    manifest_path: str | Path | None = None
    ingest_version: str = _INGEST_VERSION
    temporary_dir: str | Path | None = None
    max_csv_bytes: int = _DEFAULT_MAX_CSV_BYTES

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("symbol must be a non-empty string")
        start = _as_date(self.start_date, "start_date")
        end = _as_date(self.end_date, "end_date")
        if end < start:
            raise ValueError("end_date cannot precede start_date")
        if not isinstance(self.ingest_version, str) or not self.ingest_version:
            raise ValueError("ingest_version must be a non-empty string")
        if not isinstance(self.max_csv_bytes, int) or self.max_csv_bytes <= 0:
            raise ValueError("max_csv_bytes must be a positive integer")
        archive_dir = Path(self.archive_dir)
        database = Path(self.duckdb_path)
        manifest = Path(self.manifest_path) if self.manifest_path is not None else database.with_suffix(
            f"{database.suffix}.fast-manifest.json"
        )
        temporary_dir = Path(self.temporary_dir) if self.temporary_dir is not None else archive_dir
        if self.source_manifest is not None and not isinstance(self.source_manifest, (str, Path, Mapping)):
            raise TypeError("source_manifest must be a JSON path, mapping, or None")
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(self, "archive_dir", archive_dir)
        object.__setattr__(self, "duckdb_path", database)
        object.__setattr__(self, "manifest_path", manifest)
        object.__setattr__(self, "temporary_dir", temporary_dir)


@dataclass(frozen=True, slots=True)
class FastMaterializeRun:
    """The durable result of a fully completed native materialization."""

    duckdb_path: Path
    manifest_path: Path
    row_count: int
    completed_days: int


@dataclass(frozen=True, slots=True)
class _Source:
    trading_date: date
    archive_path: Path
    archive_url: str
    checksum_sha256: str

    @property
    def checksum_url(self) -> str:
        return checksum_url(self.archive_url)


@dataclass(frozen=True, slots=True)
class _DayFacts:
    row_count: int
    total_base_qty: float
    first_trade_id: str | None
    last_trade_id: str | None
    first_event_time_ms: int | None
    last_event_time_ms: int | None


def _as_date(value: date | str, name: str) -> date:
    if isinstance(value, datetime):
        raise TypeError(f"{name} must be an ISO date, not a datetime")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as error:
            raise ValueError(f"{name} must be YYYY-MM-DD") from error
    raise TypeError(f"{name} must be a date or YYYY-MM-DD string")


def _days_inclusive(start: date, end: date) -> Iterator[date]:
    current = start
    while current <= end:
        yield current
        current = date.fromordinal(current.toordinal() + 1)


def _day_interval(trading_date: date) -> tuple[int, int]:
    start = int(datetime.combine(trading_date, time.min, tzinfo=timezone.utc).timestamp() * 1_000)
    return start, start + 86_400_000


def _archive_name(symbol: str, trading_date: date) -> str:
    return f"{symbol}-trades-{trading_date.isoformat()}.zip"


def _require_digest(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(character not in "0123456789abcdefABCDEF" for character in value):
        raise FastMaterializeQualityError(f"{name} must be a SHA-256 digest")
    return value.lower()


def _load_source_manifest(value: str | Path | Mapping[str, object]) -> tuple[Mapping[str, object], Path | None]:
    if isinstance(value, Mapping):
        return value, None
    path = Path(value)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise FastMaterializeQualityError("source_manifest must reference readable JSON") from error
    if not isinstance(payload, Mapping):
        raise FastMaterializeQualityError("source_manifest JSON must be an object")
    return payload, path.parent


def _source_from_manifest(
    entry: Mapping[str, object], *, config: FastMaterializeConfig, manifest_parent: Path | None
) -> _Source:
    day_value = entry.get("date")
    if not isinstance(day_value, str):
        raise FastMaterializeQualityError("each source manifest entry must have a date")
    trading_date = _as_date(day_value, "source date")
    expected_url = daily_trades_url(config.symbol, trading_date, market_type=MarketType.UM)
    archive_url = entry.get("archive_url", entry.get("url"))
    if archive_url != expected_url:
        raise FastMaterializeQualityError("source manifest archive URL is not the requested UM daily trade archive")
    if entry.get("checksum_verified") is False:
        raise FastMaterializeQualityError("source manifest marks an archive checksum unverified")
    digest = _require_digest(entry.get("checksum_sha256", entry.get("sha256")), "source manifest checksum_sha256")
    archive_name = _archive_name(config.symbol, trading_date)
    local_path = entry.get("local_path")
    if local_path is None:
        archive_path = config.archive_dir / archive_name
    elif isinstance(local_path, str) and local_path:
        archive_path = Path(local_path)
        if not archive_path.is_absolute() and manifest_parent is not None:
            archive_path = manifest_parent / archive_path
    else:
        raise FastMaterializeQualityError("source manifest local_path must be a non-empty string when supplied")
    if archive_path.name != archive_name:
        raise FastMaterializeQualityError("source manifest local_path does not name its requested archive")
    return _Source(trading_date, archive_path, archive_url, digest)


def _sources(config: FastMaterializeConfig) -> tuple[_Source, ...]:
    requested = tuple(_days_inclusive(config.start_date, config.end_date))
    if config.source_manifest is None:
        values: list[_Source] = []
        for trading_date in requested:
            archive_path = config.archive_dir / _archive_name(config.symbol, trading_date)
            sidecar = archive_path.with_name(f"{archive_path.name}.CHECKSUM")
            try:
                digest = parse_checksum_sidecar(sidecar.read_bytes(), archive_name=archive_path.name)
            except (OSError, ChecksumError) as error:
                raise FastMaterializeQualityError(f"{trading_date}: missing or invalid cached checksum sidecar") from error
            values.append(
                _Source(
                    trading_date,
                    archive_path,
                    daily_trades_url(config.symbol, trading_date, market_type=MarketType.UM),
                    digest,
                )
            )
        return tuple(values)

    payload, manifest_parent = _load_source_manifest(config.source_manifest)
    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, Sequence) or isinstance(raw_sources, (str, bytes)):
        raise FastMaterializeQualityError("source_manifest must contain a sources list")
    mapped: dict[date, _Source] = {}
    for entry in raw_sources:
        if not isinstance(entry, Mapping):
            raise FastMaterializeQualityError("source manifest sources must be objects")
        source = _source_from_manifest(entry, config=config, manifest_parent=manifest_parent)
        if source.trading_date in mapped:
            raise FastMaterializeQualityError("source manifest has duplicate daily entries")
        mapped[source.trading_date] = source
    missing = [trading_date.isoformat() for trading_date in requested if trading_date not in mapped]
    if missing:
        raise FastMaterializeQualityError("source manifest is missing requested dates: " + ", ".join(missing))
    return tuple(mapped[trading_date] for trading_date in requested)


def _verify_source(source: _Source) -> None:
    try:
        actual = sha256_file(source.archive_path)
    except OSError as error:
        raise FastMaterializeQualityError(f"{source.trading_date}: cached archive is unavailable") from error
    if actual != source.checksum_sha256:
        raise FastMaterializeQualityError(f"{source.trading_date}: cached archive checksum does not match provenance")


def _validated_header(source: _Source, config: FastMaterializeConfig) -> tuple[str, ...]:
    try:
        with open_zip_csv(source.archive_path, max_csv_bytes=config.max_csv_bytes) as csv_file:
            try:
                header = tuple(next(csv.reader(csv_file)))
            except StopIteration as error:
                raise FastMaterializeQualityError(f"{source.trading_date}: trades CSV is missing its header") from error
    except UnsafeArchiveError as error:
        raise FastMaterializeQualityError(f"{source.trading_date}: unsafe ZIP archive: {error}") from error
    if header not in (UM_TRADES_HEADER, UM_TRADES_SNAKE_CASE_HEADER):
        raise FastMaterializeQualityError(
            f"{source.trading_date}: unexpected UM trades CSV header; expected exactly "
            + ",".join(UM_TRADES_HEADER)
            + " or "
            + ",".join(UM_TRADES_SNAKE_CASE_HEADER)
        )
    return header


@contextmanager
def _extracted_csv(source: _Source, config: FastMaterializeConfig) -> Iterator[Path]:
    """Extract exactly one pre-bounded CSV and unlink it regardless of SQL outcome."""

    config.temporary_dir.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=config.temporary_dir,
            prefix=f".{source.archive_path.stem}.", suffix=".csv.tmp", delete=False,
        ) as destination:
            temporary_path = Path(destination.name)
            written = 0
            try:
                with open_zip_csv(source.archive_path, max_csv_bytes=config.max_csv_bytes) as csv_file:
                    while chunk := csv_file.read(1024 * 1024):
                        encoded = chunk.encode("utf-8")
                        written += len(encoded)
                        if written > config.max_csv_bytes:
                            raise FastMaterializeQualityError(f"{source.trading_date}: extracted CSV exceeds configured size limit")
                        destination.write(chunk)
            except UnsafeArchiveError as error:
                raise FastMaterializeQualityError(f"{source.trading_date}: unsafe ZIP archive: {error}") from error
        yield temporary_path
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _create_schema(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS vision_trades (
            market_type VARCHAR NOT NULL,
            symbol VARCHAR NOT NULL,
            trade_id VARCHAR NOT NULL,
            event_time_ms BIGINT NOT NULL,
            price DOUBLE NOT NULL,
            is_buyer_maker BOOLEAN NOT NULL,
            contracts_qty DOUBLE,
            base_qty DOUBLE,
            quote_qty DOUBLE,
            venue VARCHAR NOT NULL,
            source_file VARCHAR NOT NULL,
            source_sha256 VARCHAR NOT NULL,
            ingest_version VARCHAR NOT NULL,
            PRIMARY KEY (market_type, symbol, trade_id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS fast_materialize_days (
            market_type VARCHAR NOT NULL,
            symbol VARCHAR NOT NULL,
            trading_date DATE NOT NULL,
            archive_url VARCHAR NOT NULL,
            checksum_url VARCHAR NOT NULL,
            source_file VARCHAR NOT NULL,
            source_sha256 VARCHAR NOT NULL,
            ingest_version VARCHAR NOT NULL,
            source_header VARCHAR NOT NULL,
            row_count BIGINT NOT NULL,
            total_base_qty DOUBLE NOT NULL,
            first_trade_id VARCHAR,
            last_trade_id VARCHAR,
            first_event_time_ms BIGINT,
            last_event_time_ms BIGINT,
            completed_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
            PRIMARY KEY (market_type, symbol, trading_date)
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS vision_trades_market_time_idx "
        "ON vision_trades (market_type, symbol, event_time_ms)"
    )


def _copy_csv(connection: duckdb.DuckDBPyConnection, csv_path: Path) -> None:
    connection.execute("DROP TABLE IF EXISTS _fast_materialize_csv")
    connection.execute(
        "CREATE TEMP TABLE _fast_materialize_csv "
        "(c0 VARCHAR, c1 VARCHAR, c2 VARCHAR, c3 VARCHAR, c4 VARCHAR, c5 VARCHAR)"
    )
    escaped_path = str(csv_path).replace("'", "''")
    connection.execute(
        "COPY _fast_materialize_csv FROM '" + escaped_path + "' "
        "(HEADER TRUE, AUTO_DETECT FALSE, DELIMITER ',', QUOTE '\"', ESCAPE '\"', NULLSTR '\\0', STRICT_MODE TRUE)"
    )


_VALIDATION_SQL = r"""
WITH typed AS (
    SELECT rowid AS source_row, c0, c1, c2, c3, c4, c5,
           try_cast(c0 AS UBIGINT) AS trade_id,
           try_cast(c1 AS DOUBLE) AS price,
           try_cast(c2 AS DOUBLE) AS base_qty,
           try_cast(c3 AS DOUBLE) AS quote_qty,
           try_cast(c4 AS BIGINT) AS event_time_ms
    FROM _fast_materialize_csv
), ordered AS (
    SELECT *,
           lag(trade_id) OVER (ORDER BY source_row) AS previous_trade_id,
           lag(event_time_ms) OVER (ORDER BY source_row) AS previous_event_time_ms
    FROM typed
)
SELECT count(*) AS row_count,
       count(*) FILTER (WHERE c0 IS NULL OR NOT regexp_full_match(c0, '[0-9]+') OR trade_id IS NULL) AS invalid_id_count,
       count(*) FILTER (WHERE c1 IS NULL OR NOT regexp_full_match(c1, '([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?') OR price IS NULL OR NOT isfinite(price) OR price <= 0) AS invalid_price_count,
       count(*) FILTER (WHERE c2 IS NULL OR NOT regexp_full_match(c2, '([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?') OR base_qty IS NULL OR NOT isfinite(base_qty) OR base_qty <= 0) AS invalid_base_qty_count,
       count(*) FILTER (WHERE c3 IS NULL OR NOT regexp_full_match(c3, '([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?') OR quote_qty IS NULL OR NOT isfinite(quote_qty) OR quote_qty <= 0) AS invalid_quote_qty_count,
       count(*) FILTER (WHERE c4 IS NULL OR NOT regexp_full_match(c4, '[0-9]+') OR event_time_ms IS NULL OR event_time_ms <= 0) AS invalid_time_count,
       count(*) FILTER (WHERE c5 IS NULL OR c5 NOT IN ('true', 'false')) AS invalid_boolean_count,
       count(*) FILTER (WHERE previous_trade_id IS NOT NULL AND trade_id <= previous_trade_id) AS nonmonotonic_id_count,
       count(*) FILTER (WHERE previous_event_time_ms IS NOT NULL AND event_time_ms < previous_event_time_ms) AS nonmonotonic_time_count,
       count(*) - count(DISTINCT trade_id) AS duplicate_id_count,
       count(*) FILTER (WHERE event_time_ms < ? OR event_time_ms >= ?) AS outside_day_count,
       count(*) FILTER (WHERE price IS NOT NULL AND base_qty IS NOT NULL AND quote_qty IS NOT NULL
                         AND abs(quote_qty - price * base_qty) > greatest(1e-8, abs(price * base_qty) * 1e-8)) AS inconsistent_quote_count
FROM ordered
"""


def _validate_csv_facts(connection: duckdb.DuckDBPyConnection, source: _Source) -> _DayFacts:
    start_ms, end_ms = _day_interval(source.trading_date)
    row = connection.execute(_VALIDATION_SQL, [start_ms, end_ms]).fetchone()
    assert row is not None
    names = (
        "invalid id", "invalid price", "invalid base quantity", "invalid quote quantity", "invalid time",
        "invalid buyer-maker flag", "non-monotonic id", "non-monotonic time", "duplicate id",
        "timestamp outside requested day", "inconsistent quote quantity",
    )
    failures = [name for name, count in zip(names, row[1:], strict=True) if int(count) != 0]
    if failures:
        raise FastMaterializeQualityError(f"{source.trading_date}: SQL validation failed: " + ", ".join(failures))
    summary = connection.execute(
        """
        SELECT count(*), coalesce(sum(try_cast(c2 AS DOUBLE)), 0.0),
               min(try_cast(c4 AS BIGINT)), max(try_cast(c4 AS BIGINT))
        FROM _fast_materialize_csv
        """
    ).fetchone()
    assert summary is not None
    first = connection.execute(
        "SELECT cast(try_cast(c0 AS UBIGINT) AS VARCHAR), try_cast(c4 AS BIGINT) "
        "FROM _fast_materialize_csv ORDER BY rowid LIMIT 1"
    ).fetchone()
    last = connection.execute(
        "SELECT cast(try_cast(c0 AS UBIGINT) AS VARCHAR), try_cast(c4 AS BIGINT) "
        "FROM _fast_materialize_csv ORDER BY rowid DESC LIMIT 1"
    ).fetchone()
    return _DayFacts(
        int(summary[0]), float(summary[1]), None if first is None else str(first[0]), None if last is None else str(last[0]),
        None if summary[2] is None else int(summary[2]), None if summary[3] is None else int(summary[3]),
    )


def _insert_day(connection: duckdb.DuckDBPyConnection, source: _Source, config: FastMaterializeConfig, header: tuple[str, ...], facts: _DayFacts) -> None:
    connection.execute(
        """
        INSERT INTO vision_trades (
            market_type, symbol, trade_id, event_time_ms, price, is_buyer_maker,
            contracts_qty, base_qty, quote_qty, venue, source_file, source_sha256, ingest_version
        )
        SELECT 'um', ?, cast(try_cast(c0 AS UBIGINT) AS VARCHAR), try_cast(c4 AS BIGINT),
               try_cast(c1 AS DOUBLE), c5 = 'true', NULL, try_cast(c2 AS DOUBLE), try_cast(c3 AS DOUBLE),
               'binance', ?, ?, ?
        FROM _fast_materialize_csv
        """,
        [config.symbol, source.archive_path.name, source.checksum_sha256, config.ingest_version],
    )
    connection.execute(
        """
        INSERT INTO fast_materialize_days (
            market_type, symbol, trading_date, archive_url, checksum_url, source_file, source_sha256,
            ingest_version, source_header, row_count, total_base_qty, first_trade_id, last_trade_id,
            first_event_time_ms, last_event_time_ms
        ) VALUES ('um', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            config.symbol, source.trading_date, source.archive_url, source.checksum_url, source.archive_path.name,
            source.checksum_sha256, config.ingest_version, ",".join(header), facts.row_count, facts.total_base_qty,
            facts.first_trade_id, facts.last_trade_id, facts.first_event_time_ms, facts.last_event_time_ms,
        ],
    )


def _completed_day(connection: duckdb.DuckDBPyConnection, source: _Source, config: FastMaterializeConfig, header: tuple[str, ...]) -> _DayFacts | None:
    row = connection.execute(
        """
        SELECT archive_url, checksum_url, source_file, source_sha256, ingest_version, source_header,
               row_count, total_base_qty, first_trade_id, last_trade_id, first_event_time_ms, last_event_time_ms
        FROM fast_materialize_days
        WHERE market_type = 'um' AND symbol = ? AND trading_date = ?
        """,
        [config.symbol, source.trading_date],
    ).fetchone()
    if row is None:
        return None
    expected = (source.archive_url, source.checksum_url, source.archive_path.name, source.checksum_sha256, config.ingest_version, ",".join(header))
    if tuple(row[:6]) != expected:
        raise FastMaterializeQualityError(f"{source.trading_date}: committed provenance does not match cached source")
    facts = _DayFacts(int(row[6]), float(row[7]), row[8], row[9], row[10], row[11])
    actual = connection.execute(
        """
        SELECT count(*), coalesce(sum(base_qty), 0.0), min(event_time_ms), max(event_time_ms),
               count(*) - count(DISTINCT trade_id),
               count(*) FILTER (WHERE base_qty IS NULL OR NOT isfinite(base_qty) OR base_qty <= 0),
               count(*) FILTER (WHERE quote_qty IS NULL OR NOT isfinite(quote_qty) OR quote_qty <= 0),
               count(*) FILTER (WHERE price IS NULL OR NOT isfinite(price) OR price <= 0),
               count(*) FILTER (WHERE event_time_ms < ? OR event_time_ms >= ?)
        FROM vision_trades
        WHERE market_type = 'um' AND symbol = ? AND source_sha256 = ?
        """,
        [*_day_interval(source.trading_date), config.symbol, source.checksum_sha256],
    ).fetchone()
    assert actual is not None
    if (
        int(actual[0]) != facts.row_count or not isclose(float(actual[1]), facts.total_base_qty, rel_tol=1e-12, abs_tol=1e-12)
        or actual[2] != facts.first_event_time_ms or actual[3] != facts.last_event_time_ms
        or any(int(value) != 0 for value in actual[4:])
    ):
        raise FastMaterializeQualityError(f"{source.trading_date}: committed rows no longer match daily provenance")
    return facts


def _ensure_no_unprovenanced_rows(connection: duckdb.DuckDBPyConnection, source: _Source, config: FastMaterializeConfig) -> None:
    count = connection.execute(
        """
        SELECT count(*) FROM vision_trades
        WHERE market_type = 'um' AND symbol = ? AND event_time_ms >= ? AND event_time_ms < ?
        """,
        [config.symbol, *_day_interval(source.trading_date)],
    ).fetchone()[0]
    if int(count) != 0:
        raise FastMaterializeQualityError(f"{source.trading_date}: target day has rows without committed fast provenance")


def _load_day(connection: duckdb.DuckDBPyConnection, source: _Source, config: FastMaterializeConfig) -> _DayFacts:
    _verify_source(source)
    header = _validated_header(source, config)
    completed = _completed_day(connection, source, config, header)
    if completed is not None:
        return completed
    _ensure_no_unprovenanced_rows(connection, source, config)
    with _extracted_csv(source, config) as csv_path:
        try:
            connection.execute("BEGIN TRANSACTION")
            _copy_csv(connection, csv_path)
            facts = _validate_csv_facts(connection, source)
            _insert_day(connection, source, config, header, facts)
            connection.execute("COMMIT")
            return facts
        except Exception:
            connection.execute("ROLLBACK")
            raise


def _write_final_manifest(path: Path, config: FastMaterializeConfig, sources: Sequence[_Source], facts: Sequence[_DayFacts]) -> None:
    payload: dict[str, Any] = {
        "manifest_version": _MANIFEST_VERSION,
        "status": "completed",
        "configuration": {
            "market": "um", "symbol": config.symbol, "start_date": config.start_date.isoformat(),
            "end_date": config.end_date.isoformat(), "archive_dir": str(config.archive_dir),
            "duckdb_path": str(config.duckdb_path), "ingest_version": config.ingest_version,
        },
        "row_count": sum(day.row_count for day in facts),
        "sources": [
            {
                "date": source.trading_date.isoformat(), "archive_url": source.archive_url,
                "checksum_url": source.checksum_url, "checksum_sha256": source.checksum_sha256,
                "local_path": str(source.archive_path), "row_count": day.row_count,
                "total_base_qty": day.total_base_qty, "first_trade_id": day.first_trade_id,
                "last_trade_id": day.last_trade_id, "first_event_time_ms": day.first_event_time_ms,
                "last_event_time_ms": day.last_event_time_ms,
            }
            for source, day in zip(sources, facts, strict=True)
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        temporary.replace(path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_fast_vision_materialization(config: FastMaterializeConfig) -> FastMaterializeRun:
    """Bulk-load every requested verified UM archive, committing exactly one day at a time.

    No final manifest is written until every daily transaction has committed.  A later
    invocation validates and reuses matching daily provenance rather than reloading it.
    """

    if not isinstance(config, FastMaterializeConfig):
        raise TypeError("config must be a FastMaterializeConfig")
    sources = _sources(config)
    config.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(config.duckdb_path))
    try:
        _create_schema(connection)
        facts = tuple(_load_day(connection, source, config) for source in sources)
    finally:
        connection.close()
    _write_final_manifest(config.manifest_path, config, sources, facts)
    return FastMaterializeRun(config.duckdb_path, config.manifest_path, sum(day.row_count for day in facts), len(facts))


__all__ = [
    "FastMaterializeConfig",
    "FastMaterializeError",
    "FastMaterializeQualityError",
    "FastMaterializeRun",
    "run_fast_vision_materialization",
]
