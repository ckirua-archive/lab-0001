from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import duckdb
import pytest

from volume_mm import ancillary_cli
from volume_mm import metrics_funding_cache
from volume_mm.ancillary_features import AncillaryFeatureError, AncillaryFeatureStore
from volume_mm.um_depth import DepthSourceLineage


def test_ancillary_timestamp_normalization_accepts_documented_units_only(tmp_path: Path) -> None:
    source = tmp_path / "BTCUSDT-bookDepth-2026-08-08.zip"
    assert ancillary_cli._book_depth_timestamp_ms(
        "2026-08-08 00:00:01", source=source, row_number=2
    ) == 1786147201000
    assert ancillary_cli._book_depth_timestamp_ms(
        "1786147201000", source=source, row_number=2
    ) == 1786147201000
    with pytest.raises(ancillary_cli.AncillaryCliError, match="13-digit UTC epoch-millisecond"):
        ancillary_cli._book_depth_timestamp_ms("1786147200", source=source, row_number=2)
    with pytest.raises(ancillary_cli.AncillaryCliError, match="13-digit UTC epoch-millisecond"):
        ancillary_cli._book_depth_timestamp_ms("1786147201000.5", source=source, row_number=2)
    with pytest.raises(ancillary_cli.AncillaryCliError, match="13-digit UTC epoch-millisecond"):
        ancillary_cli._book_depth_timestamp_ms("2026-08-08T00:00:01", source=source, row_number=2)
    with pytest.raises(metrics_funding_cache.MetricsFundingCacheError, match="13-digit UTC epoch-millisecond"):
        metrics_funding_cache._funding_timestamp_ms("1786147201000.5", row_number=2)



def test_native_depth_ingest_commits_each_verified_archive_independently(tmp_path: Path) -> None:
    database = tmp_path / "ancillary.duckdb"
    first = tmp_path / "first.csv"
    first.write_text("timestamp,percentage,depth,notional\n1785542399000,-0.1,12.5,525000\n")
    invalid = tmp_path / "invalid.csv"
    invalid.write_text(
        "timestamp,percentage,depth,notional\n1785542400000,0.1,12.5,525000\n1785542399000,0.1,12.5,525000\n"
    )
    lineage = DepthSourceLineage(
        venue="binance",
        symbol="BTCUSDT",
        source_file="cache/first.zip",
        source_sha256="a" * 64,
        ingest_version="test",
    )

    with AncillaryFeatureStore(database) as store:
        assert store.add_depth_csv(first, lineage=lineage) == 1
        with pytest.raises(AncillaryFeatureError, match="must not decrease"):
            store.add_depth_csv(invalid, lineage=lineage)

    connection = duckdb.connect(str(database), read_only=True)
    try:
        assert connection.execute(
            "SELECT event_time_ms, percentage FROM ancillary_depth_samples"
        ).fetchall() == [(1785542399000, -0.1)]
    finally:
        connection.close()

def _zip_csv(path: Path, name: str, text: str) -> str:
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(name, text)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _available(path: Path, digest: str, **period: str) -> dict[str, object]:
    return {
        **period,
        "archive_url": f"https://data.binance.vision/{path.name}",
        "checksum_url": f"https://data.binance.vision/{path.name}.CHECKSUM",
        "availability": "available",
        "unavailable_reason": None,
        "archive_path": str(path.relative_to(path.parents[1])),
        "checksum_path": f"{path.name}.CHECKSUM",
        "sha256": digest,
        "byte_size": path.stat().st_size,
        "checksum_byte_size": 99,
        "checksum_verified": True,
        "downloaded": True,
    }


def _unavailable(**period: str) -> dict[str, object]:
    return {
        **period,
        "archive_url": "https://data.binance.vision/missing.zip",
        "checksum_url": "https://data.binance.vision/missing.zip.CHECKSUM",
        "availability": "unavailable",
        "unavailable_reason": "archive_not_found",
        "archive_path": None,
        "checksum_path": None,
        "sha256": None,
        "byte_size": None,
        "checksum_byte_size": None,
        "checksum_verified": False,
        "downloaded": False,
    }


@pytest.mark.parametrize(
    ("family", "expected_columns", "csv_text"),
    [
        pytest.param(
            "metrics",
            (
                "create_time",
                "symbol",
                "sum_open_interest",
                "sum_open_interest_value",
                "count_toptrader_long_short_ratio",
                "sum_toptrader_long_short_ratio",
                "count_long_short_ratio",
                "sum_taker_long_short_vol_ratio",
            ),
            "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
            "2026-07-31 23:55:00,BTCUSDT,,1100.5,1,1,1,1\n",
            id="quote-only-open-interest",
        ),
        pytest.param(
            "fundingRate",
            ("calc_time", "funding_interval_hours", "last_funding_rate"),
            "calc_time,funding_interval_hours,last_funding_rate\n1785542400000,8,\n",
            id="funding-without-rate",
        ),
    ],
)
def test_native_oi_funding_ingest_rejects_missing_base_oi_or_funding_rate(
    tmp_path: Path, family: str, expected_columns: tuple[str, ...], csv_text: str
) -> None:
    source = tmp_path / f"BTCUSDT-{family}.zip"
    _zip_csv(source, source.with_suffix(".csv").name, csv_text)
    connection = duckdb.connect(str(tmp_path / "ancillary.duckdb"))
    try:
        ancillary_cli._create_auxiliary_schema(connection)

        with pytest.raises(ancillary_cli.AncillaryCliError, match="required measurement"):
            ancillary_cli._ingest_oi_funding_archive(
                connection,
                source=source,
                source_sha256="a" * 64,
                family=family,
                symbol="BTCUSDT",
                expected_columns=expected_columns,
            )

        assert connection.execute("SELECT count(*) FROM ancillary_open_interest_funding").fetchone() == (0,)
    finally:
        connection.close()


def test_native_metrics_ingest_requires_finite_base_open_interest(tmp_path: Path) -> None:
    source = tmp_path / "BTCUSDT-metrics.zip"
    expected_columns = (
        "create_time",
        "symbol",
        "sum_open_interest",
        "sum_open_interest_value",
        "count_toptrader_long_short_ratio",
        "sum_toptrader_long_short_ratio",
        "count_long_short_ratio",
        "sum_taker_long_short_vol_ratio",
    )
    _zip_csv(
        source,
        source.with_suffix(".csv").name,
        "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2026-07-31 23:55:00,BTCUSDT,1e999,,1,1,1,1\n",
    )
    connection = duckdb.connect(str(tmp_path / "ancillary.duckdb"))
    try:
        ancillary_cli._create_auxiliary_schema(connection)

        with pytest.raises(ancillary_cli.AncillaryCliError, match="numeric value"):
            ancillary_cli._ingest_oi_funding_archive(
                connection,
                source=source,
                source_sha256="a" * 64,
                family="metrics",
                symbol="BTCUSDT",
                expected_columns=expected_columns,
            )

        assert connection.execute("SELECT count(*) FROM ancillary_open_interest_funding").fetchone() == (0,)
    finally:
        connection.close()

def test_cli_materializes_verified_archives_and_persists_unavailable_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    depth = cache / "BTCUSDT-bookDepth-2026-07-31.zip"
    liquidation = cache / "BTCUSDT-liquidationSnapshot-2026-07-31.zip"
    metrics = cache / "BTCUSDT-metrics-2026-07-31.zip"
    funding = cache / "BTCUSDT-fundingRate-2026-07.zip"
    depth_digest = _zip_csv(depth, depth.stem + ".csv", "timestamp,percentage,depth,notional\n2026-07-31 23:59:59,-0.1,12.5,525000\n")
    liquidation_digest = _zip_csv(
        liquidation,
        liquidation.stem + ".csv",
        "symbol,side,order_type,time_in_force,original_quantity,price,average_price,order_status,last_filled_quantity,accumulated_filled_quantity,order_trade_time\n"
        "BTCUSDT,SELL,LIMIT,GTC,0.75,42010,42005.5,FILLED,0.75,0.75,1785542399000\n",
    )
    metrics_digest = _zip_csv(
        metrics,
        metrics.stem + ".csv",
        "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2026-07-31 23:55:00,BTCUSDT,100.25,,1.1,1.2,1.3,1.4\n",
    )
    funding_digest = _zip_csv(
        funding,
        funding.stem + ".csv",
        "calc_time,funding_interval_hours,last_funding_rate\n1785542400000,8,0.0001\n",
    )
    depth_row = _available(depth, depth_digest, trading_date="2026-07-31")
    liquidation_row = _available(liquidation, liquidation_digest, trading_date="2026-07-31")
    metrics_row = _available(metrics, metrics_digest, trading_date="2026-07-31")
    metrics_row.update({
        "raw_header": ["create_time", "symbol", "sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"],
        "native_timestamp_field": "create_time",
        "row_count": 1,
    })
    funding_row = _available(funding, funding_digest, trading_month="2026-07")
    funding_row.update({"raw_header": ["calc_time", "funding_interval_hours", "last_funding_rate"], "native_timestamp_field": "calc_time", "row_count": 1})
    ancillary_catalog = {
        "schema": "binance_vision_um_ancillary_archive_catalog",
        "schema_version": 1,
        "market": "um",
        "symbol": "BTCUSDT",
        "start_date": "2026-07-31",
        "end_date": "2026-07-31",
        "families": {
            "bookDepth": {"source": "bookDepth", "data_kind": "sampled_aggregate_depth", "archives": [depth_row]},
            "liquidationSnapshot": {"source": "liquidationSnapshot", "data_kind": "liquidation_orders", "archives": [liquidation_row]},
        },
    }
    metrics_catalog = {
        "schema": "binance_vision_um_metrics_funding_archive_catalog",
        "schema_version": 1,
        "market": "um",
        "symbol": "BTCUSDT",
        "start_date": "2026-07-31",
        "end_date": "2026-07-31",
        "families": {
            "metrics": {"source": "metrics", "data_kind": "open_interest_metrics", "archives": [metrics_row]},
            "fundingRate": {"source": "fundingRate", "data_kind": "funding_rate", "archives": [funding_row]},
        },
    }
    (tmp_path / "ancillary.json").write_text(json.dumps(ancillary_catalog))
    (tmp_path / "metrics.json").write_text(json.dumps(metrics_catalog))

    assert ancillary_cli.main([
        "--ancillary-catalog", "ancillary.json",
        "--metrics-funding-catalog", "metrics.json",
        "--duckdb", "results/ancillary.duckdb",
    ]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["depth_samples"] == 1
    assert summary["liquidation_events"] == 1
    assert summary["open_interest_funding_observations"] == 2
    assert summary["coverage"]["liquidationSnapshot"] == {"available": 1, "unavailable": 0}

    connection = duckdb.connect(str(tmp_path / "results" / "ancillary.duckdb"), read_only=True)
    try:
        assert connection.execute("SELECT count(*) FROM ancillary_depth_samples").fetchone() == (1,)
        assert connection.execute("SELECT count(*) FROM ancillary_liquidations").fetchone() == (1,)
        assert connection.execute("SELECT count(*) FROM ancillary_open_interest_funding").fetchone() == (2,)
        assert connection.execute(
            """SELECT open_interest_base_qty, open_interest_quote_qty
            FROM ancillary_open_interest_funding
            WHERE funding_rate IS NULL"""
        ).fetchone() == (100.25, None)
        assert connection.execute(
            """SELECT open_interest_base_qty, open_interest_quote_qty, funding_rate, funding_time_ms
            FROM ancillary_open_interest_funding
            WHERE funding_rate IS NOT NULL"""
        ).fetchone() == (None, None, 0.0001, 1785542400000)
        assert connection.execute(
            "SELECT event_time_ms FROM ancillary_depth_samples"
        ).fetchone() == (1785542399000,)
        assert connection.execute("SELECT percentage FROM ancillary_depth_samples").fetchone() == (-0.1,)
        assert connection.execute("SELECT source_family, availability, record_count FROM ancillary_catalog_coverage ORDER BY source_family").fetchall() == [
            ("bookDepth", "available", 1),
            ("fundingRate", "available", 1),
            ("liquidationSnapshot", "available", 1),
            ("metrics", "available", 1),
        ]
    finally:
        connection.close()


def test_cli_persists_unavailable_liquidation_day_without_zero_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    depth = cache / "BTCUSDT-bookDepth-2026-07-31.zip"
    metrics = cache / "BTCUSDT-metrics-2026-07-31.zip"
    funding = cache / "BTCUSDT-fundingRate-2026-07.zip"
    depth_digest = _zip_csv(depth, depth.stem + ".csv", "timestamp,percentage,depth,notional\n1785542399000,0.1,12.5,525000\n")
    metrics_digest = _zip_csv(metrics, metrics.stem + ".csv", "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n2026-07-31 23:55:00,BTCUSDT,100,1100,1,1,1,1\n")
    funding_digest = _zip_csv(funding, funding.stem + ".csv", "calc_time,funding_interval_hours,last_funding_rate\n1785542400000,8,0.0001\n")
    metrics_row = _available(metrics, metrics_digest, trading_date="2026-07-31")
    metrics_row.update({"raw_header": ["create_time", "symbol", "sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"], "native_timestamp_field": "create_time", "row_count": 1})
    funding_row = _available(funding, funding_digest, trading_month="2026-07")
    funding_row.update({"raw_header": ["calc_time", "funding_interval_hours", "last_funding_rate"], "native_timestamp_field": "calc_time", "row_count": 1})
    ancillary = {"schema": "binance_vision_um_ancillary_archive_catalog", "schema_version": 1, "market": "um", "symbol": "BTCUSDT", "start_date": "2026-07-31", "end_date": "2026-07-31", "families": {"bookDepth": {"source": "bookDepth", "data_kind": "sampled_aggregate_depth", "archives": [_available(depth, depth_digest, trading_date="2026-07-31")]}, "liquidationSnapshot": {"source": "liquidationSnapshot", "data_kind": "liquidation_orders", "archives": [_unavailable(trading_date="2026-07-31")]}}}
    metrics_catalog = {"schema": "binance_vision_um_metrics_funding_archive_catalog", "schema_version": 1, "market": "um", "symbol": "BTCUSDT", "start_date": "2026-07-31", "end_date": "2026-07-31", "families": {"metrics": {"source": "metrics", "data_kind": "open_interest_metrics", "archives": [metrics_row]}, "fundingRate": {"source": "fundingRate", "data_kind": "funding_rate", "archives": [funding_row]}}}
    (tmp_path / "ancillary.json").write_text(json.dumps(ancillary))
    (tmp_path / "metrics.json").write_text(json.dumps(metrics_catalog))

    ancillary_cli.materialize_ancillary_archives(ancillary_catalog_path="ancillary.json", metrics_funding_catalog_path="metrics.json", database_path="ancillary.duckdb")

    connection = duckdb.connect(str(tmp_path / "ancillary.duckdb"), read_only=True)
    try:
        assert connection.execute("SELECT coverage_state, record_count FROM ancillary_liquidation_coverage").fetchall() == [("unavailable", 0)]
        assert connection.execute("SELECT availability, unavailable_reason, record_count FROM ancillary_catalog_coverage WHERE source_family = 'liquidationSnapshot'").fetchall() == [("unavailable", "archive_not_found", 0)]
        assert connection.execute("SELECT count(*) FROM ancillary_liquidations").fetchone() == (0,)
    finally:
        connection.close()
