"""Materialize checksum-verified Binance Vision UM ancillary caches into DuckDB.

The command deliberately stores source coverage separately from observations.  In
particular, an unpublished liquidation or metrics day is a persisted
``unavailable`` interval, not an empty event series or a zero-valued feature.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime, time, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import duckdb

from .ancillary_features import AncillaryFeatureStore
from .constants import MarketType
from .um_depth import DepthSourceLineage
from .um_liquidations import ingest_um_liquidation_snapshot
from .vision import UnsafeArchiveError, open_zip_csv, sha256_file

_ANCILLARY_SCHEMA: Final = "binance_vision_um_ancillary_archive_catalog"
_METRICS_SCHEMA: Final = "binance_vision_um_metrics_funding_archive_catalog"
_INGEST_VERSION: Final = "ancillary-cli/v1"
_DAY_MS: Final = 86_400_000

_BOOK_DEPTH_HEADER: Final = "timestamp,percentage,depth,notional"
_EPOCH_MILLISECONDS: Final = re.compile(r"[1-9][0-9]{12}\Z")
_UTC_SECONDS: Final = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\Z")
_UTC_EPOCH: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)

_DATA_KINDS: Final = {
    "bookDepth": "sampled_aggregate_depth",
    "liquidationSnapshot": "liquidation_orders",
    "metrics": "open_interest_metrics",
    "fundingRate": "funding_rate",
}
_MONTHLY_FAMILY: Final = "fundingRate"



class AncillaryCliError(RuntimeError):
    """The requested ancillary materialization is not source-auditable."""


def _book_depth_timestamp_ms(value: str, *, source: Path, row_number: int) -> int:
    if _EPOCH_MILLISECONDS.fullmatch(value):
        return int(value)
    if not _UTC_SECONDS.fullmatch(value):
        raise AncillaryCliError(
            f"bookDepth timestamp must be a 13-digit UTC epoch-millisecond integer "
            f"or UTC YYYY-MM-DD HH:MM:SS: {source} row {row_number}"
        )
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError as error:
        raise AncillaryCliError(
            f"bookDepth timestamp must be a valid UTC YYYY-MM-DD HH:MM:SS: {source} row {row_number}"
        ) from error
    elapsed = parsed - _UTC_EPOCH
    timestamp_ms = (elapsed.days * 86_400 + elapsed.seconds) * 1_000
    if timestamp_ms <= 0:
        raise AncillaryCliError(f"bookDepth timestamp must be after the UTC epoch: {source} row {row_number}")
    return timestamp_ms


def _normalized_book_depth_rows(text: Iterable[str], *, source: Path) -> Iterator[str]:
    rows = iter(text)
    try:
        header = next(rows)
    except StopIteration as error:
        raise AncillaryCliError(f"bookDepth archive is empty: {source}") from error
    if header.rstrip("\r\n") != _BOOK_DEPTH_HEADER:
        raise AncillaryCliError(f"unexpected bookDepth archive header: {source}")
    yield _BOOK_DEPTH_HEADER + "\n"
    for row_number, row in enumerate(rows, start=2):
        timestamp, separator, remainder = row.partition(",")
        if not separator:
            raise AncillaryCliError(f"malformed bookDepth archive row: {source} row {row_number}")
        yield f"{_book_depth_timestamp_ms(timestamp, source=source, row_number=row_number)},{remainder}"


def _project_local_path(value: Path, *, label: str) -> Path:
    root = Path.cwd().resolve()
    path = value.resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise AncillaryCliError(f"{label} must be project-local: {value}") from error
    return path


def _catalog(path: Path, *, schema: str) -> tuple[dict[str, object], str, str]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, json.JSONDecodeError) as error:
        raise AncillaryCliError(f"cannot read catalog: {path}") from error
    if not isinstance(value, dict):
        raise AncillaryCliError(f"catalog must be a JSON object: {path}")
    if value.get("schema") != schema or value.get("schema_version") != 1:
        raise AncillaryCliError(f"unexpected catalog schema: {path}")
    if value.get("market") != MarketType.UM.value:
        raise AncillaryCliError(f"catalog must describe the Binance UM market: {path}")
    symbol = value.get("symbol")
    if not isinstance(symbol, str) or not symbol:
        raise AncillaryCliError(f"catalog has no symbol: {path}")
    _range(value, label="catalog")
    return value, sha256(raw).hexdigest(), symbol



def _range(catalog: Mapping[str, object], *, label: str) -> tuple[date, date]:
    start, end = catalog.get("start_date"), catalog.get("end_date")
    if not isinstance(start, str) or not isinstance(end, str):
        raise AncillaryCliError(f"{label} has no ISO date range")
    try:
        start_day, end_day = date.fromisoformat(start), date.fromisoformat(end)
    except ValueError as error:
        raise AncillaryCliError(f"{label} has an invalid ISO date range") from error
    if end_day < start_day:
        raise AncillaryCliError(f"{label} end date precedes its start date")
    return start_day, end_day


def _families(catalog: Mapping[str, object]) -> Mapping[str, object]:
    families = catalog.get("families")
    if not isinstance(families, Mapping):
        raise AncillaryCliError("catalog families must be an object")
    return families


def _archive_rows(catalog: Mapping[str, object], family: str) -> tuple[Mapping[str, object], ...]:
    data = _families(catalog).get(family)
    if (
        not isinstance(data, Mapping)
        or data.get("source") != family
        or data.get("data_kind") != _DATA_KINDS[family]
    ):
        raise AncillaryCliError(f"catalog has no valid {family} family")
    rows = data.get("archives")
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise AncillaryCliError(f"catalog {family} archives must be an array")
    return tuple(rows)


def _expected_daily_rows(
    catalog: Mapping[str, object], family: str
) -> tuple[Mapping[str, object], ...]:
    start, end = _range(catalog, label=family)
    rows = _archive_rows(catalog, family)
    expected = [date.fromordinal(start.toordinal() + offset).isoformat() for offset in range(end.toordinal() - start.toordinal() + 1)]
    actual = [row.get("trading_date") for row in rows]
    if actual != expected:
        raise AncillaryCliError(f"catalog {family} must contain one ordered row for every requested day")
    return rows


def _expected_monthly_rows(catalog: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    start, end = _range(catalog, label=_MONTHLY_FAMILY)
    expected: list[str] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        expected.append(f"{year:04d}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    rows = _archive_rows(catalog, _MONTHLY_FAMILY)
    if [row.get("trading_month") for row in rows] != expected:
        raise AncillaryCliError("catalog fundingRate must contain one ordered row for every requested month")
    return rows


def _availability(row: Mapping[str, object], *, family: str) -> bool:
    value = row.get("availability")
    if value == "unavailable":
        if row.get("sha256") is not None or row.get("archive_path") is not None:
            raise AncillaryCliError(f"unavailable {family} archive must not claim a local digest or path")
        return False
    if value != "available":
        raise AncillaryCliError(f"catalog {family} archive has invalid availability")
    if row.get("checksum_verified") is not True or row.get("downloaded") is not True:
        raise AncillaryCliError(f"available {family} archive lacks verified checksum evidence")
    digest = row.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest.lower()):
        raise AncillaryCliError(f"available {family} archive has invalid SHA-256")
    if not isinstance(row.get("archive_path"), str) or not row["archive_path"]:
        raise AncillaryCliError(f"available {family} archive has no local path")
    return True


def _archive_path(row: Mapping[str, object], *, root: Path, family: str) -> Path:
    value = row.get("archive_path")
    assert isinstance(value, str)  # checked by _availability
    path = (root / value).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise AncillaryCliError(f"catalog {family} archive path must be project-local: {value}") from error
    digest = row["sha256"]
    assert isinstance(digest, str)
    try:
        actual = sha256_file(path)
    except OSError as error:
        raise AncillaryCliError(f"cached {family} archive is missing: {path}") from error
    if actual != digest:
        raise AncillaryCliError(f"cached {family} archive checksum mismatch: {path}")
    return path


def _day_interval(day: str) -> tuple[int, int]:
    parsed = date.fromisoformat(day)
    start = int(datetime.combine(parsed, time.min, tzinfo=timezone.utc).timestamp() * 1_000)
    return start, start + _DAY_MS


def _coverage_row(
    *,
    catalog_sha256: str,
    catalog_path: Path,
    family: str,
    row: Mapping[str, object],
    start_time_ms: int,
    end_time_ms: int,
    record_count: int,
) -> tuple[object, ...]:
    available = _availability(row, family=family)
    archive_url = row.get("archive_url")
    if not isinstance(archive_url, str) or not archive_url:
        raise AncillaryCliError(f"catalog {family} archive has no source URL")
    return (
        catalog_sha256,
        str(catalog_path),
        family,
        start_time_ms,
        end_time_ms,
        "available" if available else "unavailable",
        row.get("unavailable_reason") if not available else None,
        archive_url,
        row.get("archive_path"),
        row.get("sha256"),
        record_count,
    )


def _create_auxiliary_schema(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS ancillary_catalogs (
            catalog_sha256 VARCHAR PRIMARY KEY,
            catalog_path VARCHAR NOT NULL,
            catalog_schema VARCHAR NOT NULL,
            catalog_json VARCHAR NOT NULL
        );
        CREATE TABLE IF NOT EXISTS ancillary_catalog_coverage (
            catalog_sha256 VARCHAR NOT NULL,
            catalog_path VARCHAR NOT NULL,
            source_family VARCHAR NOT NULL,
            start_time_ms BIGINT NOT NULL,
            end_time_ms BIGINT NOT NULL,
            availability VARCHAR NOT NULL,
            unavailable_reason VARCHAR,
            archive_url VARCHAR NOT NULL,
            archive_path VARCHAR,
            archive_sha256 VARCHAR,
            record_count BIGINT NOT NULL,
            CHECK (end_time_ms > start_time_ms),
            CHECK (availability IN ('available', 'unavailable')),
            CHECK ((availability = 'available' AND archive_path IS NOT NULL AND archive_sha256 IS NOT NULL)
                OR (availability = 'unavailable' AND archive_path IS NULL AND archive_sha256 IS NULL)),
            PRIMARY KEY (catalog_sha256, source_family, start_time_ms, end_time_ms, archive_url)
        );
        CREATE TABLE IF NOT EXISTS ancillary_open_interest_funding (
            market_type VARCHAR NOT NULL,
            symbol VARCHAR NOT NULL,
            event_time_ms BIGINT NOT NULL,
            open_interest_contracts_qty DOUBLE,
            open_interest_base_qty DOUBLE,
            open_interest_quote_qty DOUBLE,
            funding_rate DOUBLE,
            funding_time_ms BIGINT,
            venue VARCHAR NOT NULL,
            source_file VARCHAR NOT NULL,
            source_sha256 VARCHAR NOT NULL,
            ingest_version VARCHAR NOT NULL,
            PRIMARY KEY (market_type, symbol, event_time_ms, source_sha256)
        );
        """
    )


_METRICS_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "create_time",
    "symbol",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)
_FUNDING_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "calc_time",
    "funding_interval_hours",
    "last_funding_rate",
)
_NUMERIC_RE: Final = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


@contextmanager
def _temporary_csv(source: Path) -> Iterator[Path]:
    """Copy one safely streamed CSV payload for DuckDB's native CSV scanner."""

    with TemporaryDirectory(prefix="volume-mm-ancillary-") as directory:
        payload = Path(directory) / "payload.csv"
        with open_zip_csv(source) as text, payload.open("w", encoding="utf-8", newline="") as output:
            shutil.copyfileobj(text, output, length=1 << 20)
        yield payload


def _expected_raw_header(row: Mapping[str, object], *, family: str) -> tuple[str, ...]:
    expected = _METRICS_CSV_COLUMNS if family == "metrics" else _FUNDING_CSV_COLUMNS
    raw_header = row.get("raw_header")
    if not isinstance(raw_header, list) or not all(isinstance(field, str) for field in raw_header):
        raise AncillaryCliError(f"available {family} catalog entry is incomplete")
    if tuple(raw_header) != expected:
        raise AncillaryCliError(f"catalog schema does not match {family} archive header")
    return expected


def _ingest_oi_funding_archive(
    connection: duckdb.DuckDBPyConnection,
    *,
    source: Path,
    source_sha256: str,
    family: str,
    symbol: str,
    expected_columns: tuple[str, ...],
) -> int:
    """Bulk-load one verified native-cadence archive in its own transaction."""

    table = "_ancillary_oi_funding_csv"
    timestamp_column = "create_time" if family == "metrics" else "calc_time"
    timestamp_expression = (
        f"""CASE
                WHEN regexp_full_match({timestamp_column}, '[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}} [0-9]{{2}}:[0-9]{{2}}:[0-9]{{2}}')
                    THEN epoch_ms(try_strptime({timestamp_column}, '%Y-%m-%d %H:%M:%S'))
            END"""
        if family == "metrics"
        else f"CASE WHEN regexp_full_match({timestamp_column}, '[1-9][0-9]{{12}}') THEN try_cast({timestamp_column} AS BIGINT) END"
    )
    try:
        with _temporary_csv(source) as payload:
            connection.execute(
                f"""CREATE OR REPLACE TEMP TABLE {table} AS
                    SELECT * FROM read_csv(?, header = true, all_varchar = true, strict_mode = true)""",
                [str(payload)],
            )
        columns = tuple(row[1] for row in connection.execute(f"PRAGMA table_info('{table}')").fetchall())
        if columns != expected_columns:
            raise AncillaryCliError(f"{family} archive header changed after cataloguing: {source}")
        numeric_columns = (
            ("sum_open_interest", "sum_open_interest_value")
            if family == "metrics"
            else ("last_funding_rate",)
        )
        invalid_numeric = " OR ".join(
            f"""(
                    nullif(trim({column}), '') IS NOT NULL
                AND (regexp_full_match({column}, '{_NUMERIC_RE}') IS NOT TRUE
                     OR try_cast({column} AS DOUBLE) IS NULL
                     OR isfinite(try_cast({column} AS DOUBLE)) IS NOT TRUE)
                )"""
            for column in numeric_columns
        )
        missing_measurement = (
            "nullif(trim(sum_open_interest), '') IS NULL"
            if family == "metrics"
            else "nullif(trim(last_funding_rate), '') IS NULL"
        )
        invalid = connection.execute(
            f"""
            WITH converted AS (
                SELECT *, {timestamp_expression} AS event_time_ms
                FROM {table}
            )
            SELECT EXISTS (
                SELECT 1 FROM converted
                WHERE event_time_ms IS NULL OR event_time_ms <= 0
                   OR {invalid_numeric}
                   OR {missing_measurement}
                   {"OR symbol IS DISTINCT FROM ?" if family == "metrics" else ""}
            )
            """,
            [symbol] if family == "metrics" else [],
        ).fetchone()
        if invalid is not None and invalid[0]:
            raise AncillaryCliError(
                f"{family} archive has invalid native timestamp, numeric value, required measurement, or symbol: {source}"
            )
        count = connection.execute(f"SELECT count(*) FROM {table}").fetchone()
        connection.execute("BEGIN TRANSACTION")
        try:
            if family == "metrics":
                connection.execute(
                    f"""
                    INSERT OR IGNORE INTO ancillary_open_interest_funding
                    SELECT ?, ?, {timestamp_expression}, NULL,
                           cast(sum_open_interest AS DOUBLE), cast(sum_open_interest_value AS DOUBLE),
                           NULL, NULL, 'binance', ?, ?, ?
                    FROM {table}
                    """,
                    [MarketType.UM.value, symbol, str(source), source_sha256, _INGEST_VERSION],
                )
            else:
                connection.execute(
                    f"""
                    INSERT OR IGNORE INTO ancillary_open_interest_funding
                    SELECT ?, ?, {timestamp_expression}, NULL, NULL, NULL,
                           cast(last_funding_rate AS DOUBLE), {timestamp_expression},
                           'binance', ?, ?, ?
                    FROM {table}
                    """,
                    [MarketType.UM.value, symbol, str(source), source_sha256, _INGEST_VERSION],
                )
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        return int(count[0]) if count is not None else 0
    finally:
        connection.execute(f"DROP TABLE IF EXISTS {table}")


def _write_auxiliary_tables(
    *,
    database_path: Path,
    catalogs: tuple[tuple[Path, str, Mapping[str, object]], ...],
    coverage: Iterable[tuple[object, ...]],
) -> None:
    connection = duckdb.connect(str(database_path))
    try:
        _create_auxiliary_schema(connection)
        connection.execute("BEGIN TRANSACTION")
        try:
            for path, digest, catalog in catalogs:
                connection.execute(
                    "INSERT OR IGNORE INTO ancillary_catalogs VALUES (?, ?, ?, ?)",
                    [digest, str(path), str(catalog["schema"]), json.dumps(catalog, sort_keys=True, separators=(",", ":"))],
                )
            coverage_rows = tuple(coverage)
            if coverage_rows:
                connection.executemany(
                    """INSERT OR IGNORE INTO ancillary_catalog_coverage
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    coverage_rows,
                )
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
    finally:
        connection.close()


def materialize_ancillary_archives(
    *,
    ancillary_catalog_path: str | Path,
    metrics_funding_catalog_path: str | Path,
    database_path: str | Path,
) -> dict[str, object]:
    """Load one complete, matched UM catalog pair into source-lineaged feature tables."""

    ancillary_path = _project_local_path(Path(ancillary_catalog_path), label="ancillary catalog")
    metrics_path = _project_local_path(Path(metrics_funding_catalog_path), label="metrics/funding catalog")
    output_path = _project_local_path(Path(database_path), label="DuckDB path")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ancillary, ancillary_digest, symbol = _catalog(ancillary_path, schema=_ANCILLARY_SCHEMA)
    metrics, metrics_digest, metrics_symbol = _catalog(metrics_path, schema=_METRICS_SCHEMA)
    if metrics_symbol != symbol or _range(metrics, label="metrics/funding catalog") != _range(ancillary, label="ancillary catalog"):
        raise AncillaryCliError("ancillary and metrics/funding catalogs must have matching symbol and date range")

    root = Path.cwd().resolve()
    depth_rows = _expected_daily_rows(ancillary, "bookDepth")
    liquidation_rows = _expected_daily_rows(ancillary, "liquidationSnapshot")
    metrics_rows = _expected_daily_rows(metrics, "metrics")
    funding_rows = _expected_monthly_rows(metrics)

    coverage: list[tuple[object, ...]] = []
    depth_count = 0
    liquidation_count = 0
    with AncillaryFeatureStore(output_path) as store:
        for row in depth_rows:
            day = row["trading_date"]
            assert isinstance(day, str)
            sample_count = 0
            if _availability(row, family="bookDepth"):
                source = _archive_path(row, root=root, family="bookDepth")
                with _temporary_csv(source) as payload:
                    sample_count = store.add_depth_csv(
                        payload,
                        lineage=DepthSourceLineage(
                            venue="binance",
                            symbol=symbol,
                            source_file=str(row["archive_path"]),
                            source_sha256=str(row["sha256"]),
                            ingest_version=_INGEST_VERSION,
                        ),
                    )
                depth_count += sample_count
            start, end = _day_interval(day)
            coverage.append(
                _coverage_row(
                    catalog_sha256=ancillary_digest,
                    catalog_path=ancillary_path,
                    family="bookDepth",
                    row=row,
                    start_time_ms=start,
                    end_time_ms=end,
                    record_count=sample_count,
                )
            )

        for row in liquidation_rows:
            day = row["trading_date"]
            assert isinstance(day, str)
            start, end = _day_interval(day)
            available = _availability(row, family="liquidationSnapshot")
            source_file = str(row["archive_path"]) if available else str(row["archive_url"])
            if available:
                source = _archive_path(row, root=root, family="liquidationSnapshot")
                with open_zip_csv(source) as text:
                    snapshot = ingest_um_liquidation_snapshot(
                        text,
                        start_time_ms=start,
                        end_time_ms=end,
                        source_file=source_file,
                        source_sha256=str(row["sha256"]),
                        ingest_version=_INGEST_VERSION,
                        available=True,
                    )
            else:
                snapshot = ingest_um_liquidation_snapshot(
                    None,
                    start_time_ms=start,
                    end_time_ms=end,
                    source_file=source_file,
                    source_sha256=None,
                    ingest_version=_INGEST_VERSION,
                    available=False,
                )
            store.add_liquidation_snapshot(snapshot, market_type=MarketType.UM, symbol=symbol)
            liquidation_count += len(snapshot.records)
            coverage.append(
                _coverage_row(
                    catalog_sha256=ancillary_digest,
                    catalog_path=ancillary_path,
                    family="liquidationSnapshot",
                    row=row,
                    start_time_ms=start,
                    end_time_ms=end,
                    record_count=len(snapshot.records),
                )
            )

    records_by_archive: dict[str, int] = {}
    connection = duckdb.connect(str(output_path))
    try:
        _create_auxiliary_schema(connection)
        for family, rows in (("metrics", metrics_rows), ("fundingRate", funding_rows)):
            for row in rows:
                if not _availability(row, family=family):
                    continue
                source = _archive_path(row, root=root, family=family)
                count = _ingest_oi_funding_archive(
                    connection,
                    source=source,
                    source_sha256=str(row["sha256"]),
                    family=family,
                    symbol=symbol,
                    expected_columns=_expected_raw_header(row, family=family),
                )
                records_by_archive[str(row["archive_path"])] = count
    finally:
        connection.close()

    for row in metrics_rows:
        day = row["trading_date"]
        assert isinstance(day, str)
        start, end = _day_interval(day)
        coverage.append(
            _coverage_row(
                catalog_sha256=metrics_digest,
                catalog_path=metrics_path,
                family="metrics",
                row=row,
                start_time_ms=start,
                end_time_ms=end,
                record_count=records_by_archive.get(str(row.get("archive_path")), 0),
            )
        )
    for row in funding_rows:
        month = row["trading_month"]
        assert isinstance(month, str)
        start = int(datetime.fromisoformat(month + "-01").replace(tzinfo=timezone.utc).timestamp() * 1_000)
        year, month_number = map(int, month.split("-"))
        following = date(year + 1, 1, 1) if month_number == 12 else date(year, month_number + 1, 1)
        end = int(datetime.combine(following, time.min, tzinfo=timezone.utc).timestamp() * 1_000)
        coverage.append(
            _coverage_row(
                catalog_sha256=metrics_digest,
                catalog_path=metrics_path,
                family="fundingRate",
                row=row,
                start_time_ms=start,
                end_time_ms=end,
                record_count=records_by_archive.get(str(row.get("archive_path")), 0),
            )
        )

    _write_auxiliary_tables(
        database_path=output_path,
        catalogs=((ancillary_path, ancillary_digest, ancillary), (metrics_path, metrics_digest, metrics)),
        coverage=coverage,
    )
    availability: dict[str, dict[str, int]] = {}
    for family in ("bookDepth", "liquidationSnapshot", "metrics", "fundingRate"):
        rows = depth_rows if family == "bookDepth" else liquidation_rows if family == "liquidationSnapshot" else metrics_rows if family == "metrics" else funding_rows
        availability[family] = {
            "available": sum(_availability(row, family=family) for row in rows),
            "unavailable": sum(not _availability(row, family=family) for row in rows),
        }
    return {
        "database": str(output_path),
        "symbol": symbol,
        "start_date": ancillary["start_date"],
        "end_date": ancillary["end_date"],
        "depth_samples": depth_count,
        "liquidation_events": liquidation_count,
        "open_interest_funding_observations": sum(records_by_archive.values()),
        "coverage": availability,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Materialize verified cached Binance Vision UM ancillary archives into causal DuckDB feature tables."
    )
    parser.add_argument("--ancillary-catalog", required=True, type=Path, help="project-local bookDepth/liquidation catalog")
    parser.add_argument("--metrics-funding-catalog", required=True, type=Path, help="project-local metrics/funding catalog")
    parser.add_argument("--duckdb", required=True, type=Path, help="project-local DuckDB output path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Materialize and print the read-back auditable source summary."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        summary = materialize_ancillary_archives(
            ancillary_catalog_path=arguments.ancillary_catalog,
            metrics_funding_catalog_path=arguments.metrics_funding_catalog,
            database_path=arguments.duckdb,
        )
    except (AncillaryCliError, UnsafeArchiveError, ValueError, OSError, duckdb.Error) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["AncillaryCliError", "main", "materialize_ancillary_archives"]
