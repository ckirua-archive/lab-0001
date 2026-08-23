"""Reproducible Binance Vision trade materialization.

This module deliberately accepts only the archives requested by the caller.  It
never fills a missing Vision day from another product, interval, or provider.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from math import isclose, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypeAlias, Protocol

import duckdb

from .cm_trades import CM_TRADES_HEADER
from .cm_trades import TradeSourceLineage as CmTradeSourceLineage
from .constants import MarketType
from .um_trades import UM_TRADES_HEADER, UM_TRADES_SNAKE_CASE_HEADER
from .um_trades import TradeSourceLineage as UmTradeSourceLineage
from .vision import (
    ArchiveDownload,
    ArchiveStatus,
    VisionArchiveClient,
    VisionError,
    checksum_url,
    daily_trades_url,
    open_zip_csv,
)

_MANIFEST_VERSION = 1
_INGEST_VERSION = "vision-trades-v1"
_INSERT_BATCH_SIZE = 100_000


class RealDataRunError(RuntimeError):
    """A requested real-data run could not be completed."""


class ArchiveUnavailableError(RealDataRunError):
    """One or more explicitly requested Vision archives were unavailable."""


class RealDataQualityError(RealDataRunError):
    """Downloaded data violated the normalization or quality contract."""


class _TradeArchiveClient(Protocol):
    def fetch_daily_trades(
        self, symbol: str, trading_date: date | str, *, market_type: MarketType = MarketType.UM
    ) -> ArchiveDownload: ...


@dataclass(frozen=True, slots=True)
class RealDataRunConfig:
    """The complete input contract for one daily Vision trade run."""

    symbol: str
    start_date: date | str
    end_date: date | str
    data_dir: str | Path
    duckdb_path: str | Path
    market: MarketType | str = MarketType.UM
    manifest_path: str | Path | None = None
    ingest_version: str = _INGEST_VERSION

    def __post_init__(self) -> None:
        try:
            market = self.market if isinstance(self.market, MarketType) else MarketType(self.market)
        except (TypeError, ValueError) as error:
            raise ValueError("market must be 'um' or 'cm'") from error
        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("symbol must be a non-empty string")
        start = _as_date(self.start_date, "start_date")
        end = _as_date(self.end_date, "end_date")
        if end < start:
            raise ValueError("end_date cannot precede start_date")
        if not isinstance(self.ingest_version, str) or not self.ingest_version:
            raise ValueError("ingest_version must be a non-empty string")
        data_dir = Path(self.data_dir)
        duckdb_path = Path(self.duckdb_path)
        manifest_path = (
            Path(self.manifest_path)
            if self.manifest_path is not None
            else duckdb_path.with_suffix(f"{duckdb_path.suffix}.manifest.json")
        )
        object.__setattr__(self, "market", market)
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(self, "data_dir", data_dir)
        object.__setattr__(self, "duckdb_path", duckdb_path)
        object.__setattr__(self, "manifest_path", manifest_path)


@dataclass(frozen=True, slots=True)
class RealDataRun:
    """Locations and count produced by a completed materialization run."""

    duckdb_path: Path
    manifest_path: Path
    row_count: int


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


def _coverage_manifest(download: ArchiveDownload, trading_date: date) -> dict[str, Any]:
    coverage = download.coverage
    return {
        "checksum_url": checksum_url(coverage.archive_url),
        "date": trading_date.isoformat(),
        "archive_url": coverage.archive_url,
        "checksum_sha256": download.checksum_sha256,
        "checksum_verified": download.checksum_verified,
        "downloaded": download.downloaded,
        "local_path": str(download.path) if download.path is not None else None,
        "coverage": {
            "source": coverage.source,
            "symbol": coverage.symbol,
            "requested_start_ms": coverage.requested_start_ms,
            "requested_end_ms": coverage.requested_end_ms,
            "status": coverage.status.value,
            "availability_reason": coverage.availability_reason,
        },
        "row_count": 0,
    }


def _day_interval(trading_date: date) -> tuple[int, int]:
    start = int(datetime.combine(trading_date, time.min, tzinfo=timezone.utc).timestamp() * 1_000)
    return start, start + 86_400_000


def _validate_download_identity(download: ArchiveDownload, config: RealDataRunConfig, trading_date: date) -> None:
    coverage = download.coverage
    expected_start, expected_end = _day_interval(trading_date)
    if coverage.source != "trades":
        raise RealDataQualityError("archive coverage source must be trades")
    if coverage.symbol != config.symbol:
        raise RealDataQualityError("archive coverage symbol does not match requested symbol")
    if coverage.archive_url != daily_trades_url(config.symbol, trading_date, market_type=config.market):
        raise RealDataQualityError("archive URL does not match the requested Binance Vision daily trade archive")
    if (coverage.requested_start_ms, coverage.requested_end_ms) != (expected_start, expected_end):
        raise RealDataQualityError("archive coverage does not match the requested UTC day")


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", mode="w", encoding="utf-8", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
        temporary_path.replace(path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _record_failure(manifest: dict[str, Any], kind: str, message: str, *, trading_date: date | None = None) -> None:
    failure: dict[str, str] = {"kind": kind, "message": message}
    if trading_date is not None:
        failure["date"] = trading_date.isoformat()
    manifest["quality_failures"].append(failure)


_INTEGER = re.compile(r"\d+\Z")
_DECIMAL = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
_TradeBatch: TypeAlias = list[list[object]]


def _parse_integer(value: str, field_name: str, row_number: int) -> int:
    if not _INTEGER.fullmatch(value):
        raise ValueError(f"row {row_number}: {field_name} must be an unsigned integer")
    return int(value)


def _parse_positive_decimal(value: str, field_name: str, row_number: int) -> float:
    if not _DECIMAL.fullmatch(value):
        raise ValueError(f"row {row_number}: {field_name} must be a finite positive decimal")
    parsed = float(value)
    if not isfinite(parsed) or parsed <= 0:
        raise ValueError(f"row {row_number}: {field_name} must be a finite positive decimal")
    return parsed


def _parse_boolean(value: str, row_number: int) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError(f"row {row_number}: isBuyerMaker must be the literal true or false")


def _empty_batch() -> _TradeBatch:
    return [[] for _ in range(13)]


def _append_trade(
    batch: _TradeBatch,
    *,
    market: MarketType,
    symbol: str,
    trade_id: int,
    event_time_ms: int,
    price: float,
    is_buyer_maker: bool,
    contracts_qty: float | None,
    base_qty: float | None,
    quote_qty: float | None,
    source_file: str,
    source_sha256: str,
    ingest_version: str,
) -> None:
    values = (
        market.value,
        symbol,
        str(trade_id),
        event_time_ms,
        price,
        is_buyer_maker,
        contracts_qty,
        base_qty,
        quote_qty,
        "binance",
        source_file,
        source_sha256,
        ingest_version,
    )
    for column, value in zip(batch, values, strict=True):
        column.append(value)


def _validate_trade(
    *,
    market: MarketType,
    trade_id: int,
    event_time_ms: int,
    price: float,
    contracts_qty: float | None,
    base_qty: float | None,
    quote_qty: float | None,
    previous_id: int | None,
    previous_time: int | None,
) -> tuple[int, int]:
    if previous_id is not None and trade_id <= previous_id:
        raise RealDataQualityError("duplicate or non-monotonic trade id across requested archives")
    if previous_time is not None and event_time_ms < previous_time:
        raise RealDataQualityError("trade timestamps decrease across requested archives")
    quantities = (contracts_qty, base_qty, quote_qty)
    if any(value is not None and (not isfinite(value) or value <= 0.0) for value in quantities):
        raise RealDataQualityError("trade volume must be finite and strictly positive")
    if market is MarketType.UM:
        if contracts_qty is not None or base_qty is None or quote_qty is None:
            raise RealDataQualityError("UM trades require base and quote volume only")
        expected_quote = price * base_qty
        if not isclose(quote_qty, expected_quote, rel_tol=1e-8, abs_tol=1e-8):
            raise RealDataQualityError("UM quote volume is inconsistent with price and base volume")
    elif contracts_qty is None or base_qty is None or quote_qty is not None:
        raise RealDataQualityError("CM trades require contract and base volume only")
    return trade_id, event_time_ms


def _stream_archive_batches(download: ArchiveDownload, config: RealDataRunConfig) -> Iterator[_TradeBatch]:
    """Parse one verified archive into bounded, column-oriented DuckDB batches."""

    if download.path is None or download.checksum_sha256 is None:
        raise RealDataQualityError("available archive lacks a verified local path and checksum")
    source_file = download.path.name
    source_sha256 = download.checksum_sha256
    if config.market is MarketType.UM:
        UmTradeSourceLineage(
            venue="binance",
            symbol=config.symbol,
            source_file=source_file,
            source_sha256=source_sha256,
            ingest_version=config.ingest_version,
        )
    else:
        CmTradeSourceLineage(
            venue="binance",
            symbol=config.symbol,
            source_file=source_file,
            source_sha256=source_sha256,
            ingest_version=config.ingest_version,
        )

    with open_zip_csv(download.path) as csv_file:
        rows = csv.reader(csv_file)
        try:
            header = tuple(next(rows))
        except StopIteration as error:
            message = "UM trades CSV is missing its header" if config.market is MarketType.UM else "CM trades CSV is missing its header"
            raise ValueError(message) from error
        if config.market is MarketType.UM:
            if header not in (UM_TRADES_HEADER, UM_TRADES_SNAKE_CASE_HEADER):
                raise ValueError(
                    "unexpected UM trades CSV header; expected one of "
                    + ",".join(UM_TRADES_HEADER)
                    + " or "
                    + ",".join(UM_TRADES_SNAKE_CASE_HEADER)
                )
        elif header != CM_TRADES_HEADER:
            raise ValueError("unexpected CM trades CSV header; expected " + ",".join(CM_TRADES_HEADER))

        batch = _empty_batch()
        source_previous_id: int | None = None
        source_previous_time: int | None = None
        for row_number, row in enumerate(rows, start=2):
            if len(row) != 6:
                raise ValueError(f"row {row_number}: expected 6 columns")
            trade_id = _parse_integer(row[0], "id", row_number)
            price = _parse_positive_decimal(row[1], "price", row_number)
            if config.market is MarketType.UM:
                contracts_qty = None
                base_qty = _parse_positive_decimal(row[2], "qty", row_number)
                quote_qty = _parse_positive_decimal(row[3], "quoteQty", row_number)
            else:
                contracts_qty = _parse_positive_decimal(row[2], "qty", row_number)
                base_qty = _parse_positive_decimal(row[3], "baseQty", row_number)
                quote_qty = None
            event_time_ms = _parse_integer(row[4], "time", row_number)
            if event_time_ms <= 0:
                raise ValueError(f"row {row_number}: time must be a positive UTC epoch-millisecond integer")
            is_buyer_maker = _parse_boolean(row[5], row_number)
            if source_previous_id is not None and trade_id <= source_previous_id:
                raise ValueError(f"row {row_number}: id must strictly increase within a source")
            if source_previous_time is not None and event_time_ms < source_previous_time:
                raise ValueError(f"row {row_number}: time must not decrease within a source")
            _append_trade(
                batch,
                market=config.market,
                symbol=config.symbol,
                trade_id=trade_id,
                event_time_ms=event_time_ms,
                price=price,
                is_buyer_maker=is_buyer_maker,
                contracts_qty=contracts_qty,
                base_qty=base_qty,
                quote_qty=quote_qty,
                source_file=source_file,
                source_sha256=source_sha256,
                ingest_version=config.ingest_version,
            )
            source_previous_id = trade_id
            source_previous_time = event_time_ms
            if len(batch[0]) == _INSERT_BATCH_SIZE:
                yield batch
                batch = _empty_batch()
        if batch[0]:
            yield batch


def _create_trade_table(connection: duckdb.DuckDBPyConnection) -> None:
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
        "CREATE INDEX IF NOT EXISTS vision_trades_market_time_idx "
        "ON vision_trades (market_type, symbol, event_time_ms)"
    )

_INSERT_BATCH_SQL = """
    INSERT INTO vision_trades (
        market_type, symbol, trade_id, event_time_ms, price, is_buyer_maker,
        contracts_qty, base_qty, quote_qty, venue, source_file, source_sha256, ingest_version
    )
    SELECT
        unnest(?), unnest(?), unnest(?), unnest(?), unnest(?), unnest(?),
        unnest(?), unnest(?), unnest(?), unnest(?), unnest(?), unnest(?), unnest(?)
"""


def _insert_batch(connection: duckdb.DuckDBPyConnection, batch: _TradeBatch) -> None:
    """Insert one aligned column batch without per-row Python/DuckDB calls."""

    connection.execute(_INSERT_BATCH_SQL, batch)


def _materialize(downloads: Sequence[tuple[date, ArchiveDownload, dict[str, Any]]], config: RealDataRunConfig) -> int:
    config.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(config.duckdb_path))
    row_count = 0
    previous_id: int | None = None
    previous_time: int | None = None
    start_ms = int(datetime.combine(config.start_date, time.min, tzinfo=timezone.utc).timestamp() * 1_000)
    end_ms = int(
        datetime.combine(date.fromordinal(config.end_date.toordinal() + 1), time.min, tzinfo=timezone.utc).timestamp()
        * 1_000
    )
    try:
        connection.execute("BEGIN TRANSACTION")
        _create_trade_table(connection)
        connection.execute(
            "DELETE FROM vision_trades WHERE market_type = ? AND symbol = ? "
            "AND event_time_ms >= ? AND event_time_ms < ?",
            [config.market.value, config.symbol, start_ms, end_ms],
        )
        for _trading_date, download, source_manifest in downloads:
            archive_row_count = 0
            coverage = download.coverage
            for batch in _stream_archive_batches(download, config):
                for trade_id, event_time_ms, price, contracts_qty, base_qty, quote_qty in zip(
                    batch[2], batch[3], batch[4], batch[6], batch[7], batch[8], strict=True
                ):
                    previous_id, previous_time = _validate_trade(
                        market=config.market,
                        trade_id=trade_id,
                        event_time_ms=event_time_ms,
                        price=price,
                        contracts_qty=contracts_qty,
                        base_qty=base_qty,
                        quote_qty=quote_qty,
                        previous_id=previous_id,
                        previous_time=previous_time,
                    )
                    if not coverage.requested_start_ms <= event_time_ms < coverage.requested_end_ms:
                        raise RealDataQualityError("trade timestamp lies outside its requested archive coverage")
                _insert_batch(connection, batch)
                archive_row_count += len(batch[0])
            source_manifest["row_count"] = archive_row_count
            row_count += archive_row_count
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return row_count


def run_vision_trade_materialization(
    config: RealDataRunConfig, *, client: _TradeArchiveClient | None = None
) -> RealDataRun:
    """Download, verify, normalize, validate, and persist one inclusive daily range.

    A JSON manifest is atomically written for both successful and failed runs.  Missing
    archives are reported as :class:`ArchiveUnavailableError`; no alternate archive or
    synthetic observation is used.
    """

    if not isinstance(config, RealDataRunConfig):
        raise TypeError("config must be a RealDataRunConfig")
    archive_client = client or VisionArchiveClient(config.data_dir / config.market.value)
    manifest: dict[str, Any] = {
        "manifest_version": _MANIFEST_VERSION,
        "status": "failed",
        "configuration": {
            "market": config.market.value,
            "symbol": config.symbol,
            "start_date": config.start_date.isoformat(),
            "end_date": config.end_date.isoformat(),
            "data_dir": str(config.data_dir),
            "duckdb_path": str(config.duckdb_path),
            "ingest_version": config.ingest_version,
        },
        "sources": [],
        "row_count": 0,
        "quality_failures": [],
    }
    downloads: list[tuple[date, ArchiveDownload, dict[str, Any]]] = []
    try:
        for trading_date in _days_inclusive(config.start_date, config.end_date):
            try:
                download = archive_client.fetch_daily_trades(
                    config.symbol, trading_date, market_type=config.market
                )
            except VisionError as error:
                _record_failure(manifest, "vision_download", str(error), trading_date=trading_date)
                raise RealDataRunError(f"Vision download failed for {trading_date}: {error}") from error
            source_manifest = _coverage_manifest(download, trading_date)
            manifest["sources"].append(source_manifest)
            try:
                _validate_download_identity(download, config, trading_date)
            except RealDataQualityError as error:
                _record_failure(manifest, "source_identity", str(error), trading_date=trading_date)
                raise
            downloads.append((trading_date, download, source_manifest))
            if download.coverage.status is ArchiveStatus.UNAVAILABLE:
                _record_failure(
                    manifest,
                    "archive_unavailable",
                    download.coverage.availability_reason or "archive unavailable",
                    trading_date=trading_date,
                )
            elif not download.checksum_verified or download.checksum_sha256 is None:
                _record_failure(
                    manifest,
                    "unverified_archive",
                    "Vision archive did not provide a verified SHA-256 checksum",
                    trading_date=trading_date,
                )
        unavailable = [day.isoformat() for day, download, _ in downloads if not download.coverage.is_available]
        if unavailable:
            raise ArchiveUnavailableError("Vision archives unavailable for: " + ", ".join(unavailable))
        if manifest["quality_failures"]:
            raise RealDataQualityError("Vision archive verification failed")
        try:
            manifest["row_count"] = _materialize(downloads, config)
        except Exception as error:
            _record_failure(manifest, "normalization_or_materialization", str(error))
            if isinstance(error, RealDataRunError):
                raise
            raise RealDataRunError(f"could not materialize normalized trades: {error}") from error
        manifest["status"] = "completed"
        return RealDataRun(config.duckdb_path, config.manifest_path, int(manifest["row_count"]))
    finally:
        _write_manifest(config.manifest_path, manifest)


__all__ = [
    "ArchiveUnavailableError",
    "RealDataQualityError",
    "RealDataRun",
    "RealDataRunConfig",
    "RealDataRunError",
    "run_vision_trade_materialization",
]
