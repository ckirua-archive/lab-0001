from datetime import datetime, timedelta, timezone
import json

import polars as pl
import pytest

from edge_res.storage import RAW_TRADE_SCHEMA
from edge_res.um_lineage import (
    build_um_lineage_manifest,
    validate_um_lineage_manifest,
    write_um_lineage_manifest,
)
from edge_res.um_storage import UM_DEPTH_SCHEMA

UTC = timezone.utc
START = datetime(2025, 1, 2, tzinfo=UTC)
END = START + timedelta(minutes=2)
SYMBOL = "BTCUSDT"


def _raw(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=RAW_TRADE_SCHEMA, strict=True)


def _depth(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=UM_DEPTH_SCHEMA, strict=True)


def _raw_row(trade_id: int, ts: datetime = START) -> dict[str, object]:
    return {
        "symbol": SYMBOL,
        "trade_id": trade_id,
        "ts": ts,
        "price": 100.0,
        "quantity": 1.0,
        "is_buyer_maker": False,
        "best_bid": 99.0,
        "best_ask": 101.0,
    }


def _depth_row(ts: datetime, percentage: float) -> dict[str, object]:
    return {
        "symbol": SYMBOL,
        "ts": ts,
        "percentage": percentage,
        "depth": 1.0,
        "notional": 100.0,
    }


def _footprint() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": [SYMBOL],
            "bar_start": [START],
            "bar_end": [START + timedelta(minutes=1)],
            "price": [100.0],
            "buy_volume": [1.0],
            "sell_volume": [0.0],
            "total_volume": [1.0],
            "delta": [1.0],
        },
        schema={
            "symbol": pl.String,
            "bar_start": pl.Datetime("us", "UTC"),
            "bar_end": pl.Datetime("us", "UTC"),
            "price": pl.Float64,
            "buy_volume": pl.Float64,
            "sell_volume": pl.Float64,
            "total_volume": pl.Float64,
            "delta": pl.Float64,
        },
        strict=True,
    )


def _sources(tmp_path, names: list[str]) -> dict[str, list[str]]:
    source = tmp_path / "archive.zip"
    source.write_bytes(b"real local UM archive bytes")
    return {name: [str(source)] for name in names}


def _build(tmp_path, *, raw=None, depth=None, liquidation=None, available=False, reason="archive unavailable"):
    raw = _raw([_raw_row(1)]) if raw is None else raw
    depth = _depth([_depth_row(START, -1.0), _depth_row(START, 1.0)]) if depth is None else depth
    materialized = {"footprint_levels": _footprint()}
    names = ["raw", "depth", "footprint_levels"]
    if liquidation is not None:
        names.append("liquidation")
    return build_um_lineage_manifest(
        requested_start=START,
        requested_end=END,
        symbol=SYMBOL,
        raw=raw,
        depth=depth,
        liquidation=liquidation,
        liquidation_available=available,
        liquidation_reason=None if available else reason,
        materialized=materialized,
        source_files=_sources(tmp_path, names),
    ), raw, depth, materialized, _sources(tmp_path, names)


def test_valid_manifest_is_json_and_proves_sources(tmp_path) -> None:
    manifest, raw, depth, materialized, sources = _build(tmp_path)
    output = tmp_path / "run" / "lineage.json"

    write_um_lineage_manifest(
        output,
        manifest,
        raw=raw,
        depth=depth,
        liquidation=None,
        materialized=materialized,
        source_files=sources,
    )

    persisted = json.loads(output.read_text(encoding="utf-8"))
    assert persisted["requested_coverage"] == {
        "start": "2025-01-02T00:00:00Z",
        "end": "2025-01-02T00:02:00Z",
    }
    assert persisted["tables"]["raw"]["null_bbo_rows"] == {"best_ask": 0, "best_bid": 0}
    assert persisted["tables"]["depth"]["depth_level_completeness"]["complete"] is True
    assert persisted["tables"]["raw"]["sources"][0]["sha256"]


def test_manifest_rejects_claimed_coverage_outside_frame_range(tmp_path) -> None:
    manifest, raw, depth, materialized, sources = _build(tmp_path)
    manifest["requested_coverage"] = {
        "start": "2025-01-02T00:00:00Z",
        "end": "2025-01-02T00:00:30Z",
    }

    with pytest.raises(ValueError, match="outside requested interval"):
        validate_um_lineage_manifest(
            manifest,
            raw=raw,
            depth=depth,
            liquidation=None,
            materialized=materialized,
            source_files=sources,
        )


def test_manifest_counts_duplicate_trade_ids(tmp_path) -> None:
    raw = _raw([_raw_row(7), _raw_row(7, START + timedelta(seconds=1))])
    manifest, *_ = _build(tmp_path, raw=raw)

    assert manifest["tables"]["raw"]["duplicate_key_rows"] == 1


def test_manifest_reports_partial_depth_snapshots(tmp_path) -> None:
    depth = _depth(
        [
            _depth_row(START, -1.0),
            _depth_row(START, 1.0),
            _depth_row(START + timedelta(seconds=1), -1.0),
        ]
    )
    manifest, *_ = _build(tmp_path, depth=depth)

    assert manifest["tables"]["depth"]["depth_level_completeness"] == {
        "snapshot_count": 2,
        "expected_levels_per_snapshot": 2,
        "incomplete_snapshot_count": 1,
        "complete": False,
    }


def test_missing_liquidation_requires_explicit_unavailable_state(tmp_path) -> None:
    manifest, *_ = _build(tmp_path)
    assert manifest["liquidation"] == {
        "availability": "unavailable",
        "reason": "archive unavailable",
        "table": None,
    }

    with pytest.raises(ValueError, match="explicit non-empty reason"):
        _build(tmp_path, reason="")
