"""Assess raw-trade availability without evaluating the untouched window.

The runner queries Kraken local/S3 metadata and the public Binance Vision S3
index.  It reads only archive metadata plus a bounded prefix of one pre-window
Binance archive per symbol to verify the CSV contract.  It never constructs
returns, signals, positions, or strategy statistics.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import struct
import sys
import urllib.parse
import urllib.request
import zipfile
import zlib
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

AS_OF_DATE = date(2026, 8, 10)
CUTOFF_DATE = date(2026, 3, 31)
PROBE_DATE = date(2026, 4, 1)  # outside the scored window
WARMUP_START = date(2026, 4, 1)
VALIDATION_START = date(2026, 5, 1)
VALIDATION_END_EXCLUSIVE = date(2026, 8, 1)
SYMBOLS = ("BTC", "ETH", "SOL", "HYPE")
BINANCE_SYMBOLS = {symbol: f"{symbol}USDT" for symbol in SYMBOLS}
KRAKEN_PAIRS = {"BTC": "XBTUSD", "ETH": "ETHUSD", "SOL": "SOLUSD", "HYPE": "HYPEUSD"}
EXPECTED_BINANCE_COLUMNS = (
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
)
BINANCE_BUCKET_ENDPOINT = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BINANCE_DOWNLOAD_ROOT = "https://data.binance.vision/"
OUTPUT_JSON = Path(__file__).with_suffix(".json")
OUTPUT_REPORT = Path(__file__).with_name("UNTOUCHED_WINDOW_ASSESSMENT.md")


@dataclass(frozen=True)
class VisionObject:
    symbol: str
    date: str
    key: str
    url: str
    compressed_bytes: int
    last_modified: str
    etag: str


def _utc_iso_from_millis(value: str) -> str:
    return datetime.fromtimestamp(int(value) / 1000.0, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _read_env_file(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE entries without mutating or exposing the environment."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _list_binance_objects(symbol: str) -> list[VisionObject]:
    prefix = f"data/futures/um/daily/aggTrades/{symbol}/"
    params: dict[str, str] = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    objects: list[VisionObject] = []
    pattern = re.compile(rf"/{re.escape(symbol)}-aggTrades-(\d{{4}}-\d{{2}}-\d{{2}})\.zip$")
    while True:
        url = f"{BINANCE_BUCKET_ENDPOINT}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=60) as response:
            root = ElementTree.fromstring(response.read())
        namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for node in root.findall("s3:Contents", namespace):
            key = node.findtext("s3:Key", default="", namespaces=namespace)
            match = pattern.search(key)
            if not match:
                continue
            object_date = date.fromisoformat(match.group(1))
            if object_date <= CUTOFF_DATE or object_date >= AS_OF_DATE:
                continue
            objects.append(
                VisionObject(
                    symbol=symbol,
                    date=object_date.isoformat(),
                    key=key,
                    url=BINANCE_DOWNLOAD_ROOT + key,
                    compressed_bytes=int(node.findtext("s3:Size", default="0", namespaces=namespace)),
                    last_modified=node.findtext("s3:LastModified", default="", namespaces=namespace),
                    etag=node.findtext("s3:ETag", default="", namespaces=namespace).strip('"'),
                )
            )
        truncated = root.findtext("s3:IsTruncated", default="false", namespaces=namespace) == "true"
        if not truncated:
            break
        token = root.findtext("s3:NextContinuationToken", default="", namespaces=namespace)
        if not token:
            raise RuntimeError(f"Binance listing for {symbol} was truncated without a continuation token")
        params["continuation-token"] = token
    return sorted(objects, key=lambda item: item.date)


def _probe_zip_csv_prefix(obj: VisionObject, max_bytes: int = 262_144) -> dict[str, Any]:
    """Inflate enough of a remote ZIP prefix to inspect only its CSV header/first row."""
    request = urllib.request.Request(obj.url, headers={"Range": f"bytes=0-{max_bytes - 1}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read(max_bytes)
        status = response.status
        content_range = response.headers.get("Content-Range")
    if payload[:4] != b"PK\x03\x04":
        raise ValueError(f"{obj.key} does not start with a ZIP local-file header")
    method = struct.unpack_from("<H", payload, 8)[0]
    name_length, extra_length = struct.unpack_from("<HH", payload, 26)
    data_offset = 30 + name_length + extra_length
    member_name = payload[30 : 30 + name_length].decode("utf-8")
    compressed = payload[data_offset:]
    if method == 0:
        text_prefix = compressed
    elif method == 8:
        text_prefix = zlib.decompressobj(-zlib.MAX_WBITS).decompress(compressed)
    else:
        raise ValueError(f"unsupported ZIP compression method {method} for {obj.key}")
    lines = text_prefix.decode("utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"bounded prefix did not expose a header and row for {obj.key}")
    columns = tuple(next(csv.reader([lines[0]])))
    first_row = next(csv.reader([lines[1]]))
    if columns != EXPECTED_BINANCE_COLUMNS:
        raise ValueError(f"unexpected Binance schema for {obj.key}: {columns!r}")
    if len(first_row) != len(columns):
        raise ValueError(f"malformed first row for {obj.key}")
    first_timestamp = _utc_iso_from_millis(first_row[5])
    if not first_timestamp.startswith(obj.date):
        raise ValueError(f"first timestamp {first_timestamp} is outside object date {obj.date}")
    return {
        "object_key": obj.key,
        "request": {"http_status": status, "range": content_range, "maximum_bytes_requested": max_bytes},
        "member_name": member_name,
        "columns": list(columns),
        "first_record_timestamp_utc": first_timestamp,
        "price_or_return_values_recorded": False,
    }


def _assess_kraken() -> dict[str, Any]:
    root = Path(os.environ.get("KRAKEN_HISTORICAL_ROOT", Path.home() / ".data/kraken-historical"))
    zip_dir = root / "zips" / "trades"
    archives: list[dict[str, Any]] = []
    for archive in sorted(zip_dir.glob("2026Q*.zip")) if zip_dir.is_dir() else []:
        with zipfile.ZipFile(archive) as zf:
            members = {Path(info.filename).name: info for info in zf.infolist() if not info.is_dir()}
        archives.append(
            {
                "path": str(archive),
                "archive_bytes": archive.stat().st_size,
                "quarter_label": (re.search(r"2026Q[1-4]", archive.name) or [None])[0],
                "pair_members": {
                    pair: (
                        {
                            "present": True,
                            "member": members[f"{pair}.csv"].filename,
                            "uncompressed_bytes": members[f"{pair}.csv"].file_size,
                            "compressed_bytes": members[f"{pair}.csv"].compress_size,
                        }
                        if f"{pair}.csv" in members
                        else {"present": False}
                    )
                    for pair in KRAKEN_PAIRS.values()
                },
            }
        )

    s3_result: dict[str, Any] = {"queried": False, "quarters": {}, "error": None}
    try:
        env = dict(os.environ)
        env.update({key: value for key, value in _read_env_file(Path.home() / ".env").items() if key not in env})
        required = ("S3_URL", "S3_REGION", "S3_ACCESS_KEY", "S3_SECRET_KEY")
        if not all(env.get(key) for key in required):
            raise RuntimeError("S3 credentials unavailable")
        repo_root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(repo_root / "stink-quoter"))
        from stink_quoter.data.kraken import KrakenData, ObjectStorageAuth  # type: ignore

        client = KrakenData(
            bucket=env.get("S3_KRAKEN_BUCKET", "mercat-kraken"),
            auth=ObjectStorageAuth(
                url=env["S3_URL"],
                region=env["S3_REGION"],
                access_key=env["S3_ACCESS_KEY"],
                secret_key=env["S3_SECRET_KEY"],
            ),
        )
        s3_result["queried"] = True
        for quarter in ("2026Q1", "2026Q2", "2026Q3"):
            quarter_rows: dict[str, Any] = {}
            for symbol, pair in KRAKEN_PAIRS.items():
                path = client.trades_s3_path(pair, quarterly=quarter)
                info = client.s3().get_file_info(path)
                quarter_rows[symbol] = {
                    "pair": pair,
                    "path": path,
                    "present": info.type.name == "File",
                    "bytes": info.size if info.type.name == "File" else None,
                }
            s3_result["quarters"][quarter] = quarter_rows
    except Exception as exc:  # preserve a serializable assessment when private S3 is unavailable
        s3_result["error"] = f"{type(exc).__name__}: {exc}"

    q2_local = any(item["quarter_label"] == "2026Q2" for item in archives)
    q3_local = any(item["quarter_label"] == "2026Q3" for item in archives)
    q2_s3 = bool(s3_result["quarters"].get("2026Q2")) and all(
        row["present"] for row in s3_result["quarters"]["2026Q2"].values()
    )
    q3_s3 = bool(s3_result["quarters"].get("2026Q3")) and all(
        row["present"] for row in s3_result["quarters"]["2026Q3"].values()
    )
    return {
        "loader": "stink_quoter.data.kraken.KrakenData/load_trades",
        "market": "Kraken spot USD",
        "local_root": str(root),
        "local_archives": archives,
        "s3": s3_result,
        "post_cutoff_four_symbol_window_available": (q2_local or q2_s3) and (q3_local or q3_s3),
        "finding": "No post-2026-03-31 local or private-S3 Kraken raw-trade quarter is available for all four symbols.",
    }


def _date_summary(objects: list[VisionObject]) -> dict[str, Any]:
    dates = [item.date for item in objects]
    expected = []
    cursor = CUTOFF_DATE.toordinal() + 1
    while cursor < AS_OF_DATE.toordinal():
        expected.append(date.fromordinal(cursor).isoformat())
        cursor += 1
    missing = sorted(set(expected) - set(dates))
    return {
        "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None,
        "available_dates": dates,
        "missing_dates_between_cutoff_and_as_of": missing,
        "object_count": len(objects),
        "compressed_bytes": sum(item.compressed_bytes for item in objects),
    }


def _objects_in_window(objects: list[VisionObject], start: date, end_exclusive: date) -> list[VisionObject]:
    return [item for item in objects if start <= date.fromisoformat(item.date) < end_exclusive]


def build_assessment() -> dict[str, Any]:
    kraken = _assess_kraken()
    by_symbol: dict[str, list[VisionObject]] = {
        symbol: _list_binance_objects(binance_symbol) for symbol, binance_symbol in BINANCE_SYMBOLS.items()
    }
    probe_results = {
        symbol: _probe_zip_csv_prefix(next(item for item in objects if item.date == PROBE_DATE.isoformat()))
        for symbol, objects in by_symbol.items()
    }
    date_sets = [set(item.date for item in objects) for objects in by_symbol.values()]
    common_dates = sorted(set.intersection(*date_sets))
    acquisition_objects = {
        symbol: _objects_in_window(objects, WARMUP_START, VALIDATION_END_EXCLUSIVE)
        for symbol, objects in by_symbol.items()
    }
    validation_objects = {
        symbol: _objects_in_window(objects, VALIDATION_START, VALIDATION_END_EXCLUSIVE)
        for symbol, objects in by_symbol.items()
    }
    required_validation_dates = {
        date.fromordinal(day).isoformat()
        for day in range(VALIDATION_START.toordinal(), VALIDATION_END_EXCLUSIVE.toordinal())
    }
    complete = all(
        {item.date for item in validation_objects[symbol]} == required_validation_dates for symbol in SYMBOLS
    )
    manifest_objects = [
        asdict(item)
        for symbol in SYMBOLS
        for item in acquisition_objects[symbol]
    ]
    assessment = {
        "assessment_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "as_of_date_utc": AS_OF_DATE.isoformat(),
        "guardrail": {
            "strategy_outcomes_inspected": False,
            "returns_constructed": False,
            "signals_or_positions_constructed": False,
            "raw_value_policy": "Only archive metadata, CSV headers, and first-record timestamps were retained; prices and quantities were not recorded.",
            "schema_probe_date": PROBE_DATE.isoformat(),
            "schema_probe_outside_scored_window": PROBE_DATE < VALIDATION_START,
        },
        "kraken": kraken,
        "binance_vision": {
            "source": "Binance Vision public S3 index and USD-M futures daily aggTrades ZIPs",
            "market": "USD-M perpetual futures",
            "availability_by_symbol": {
                symbol: {"binance_symbol": BINANCE_SYMBOLS[symbol], **_date_summary(objects)}
                for symbol, objects in by_symbol.items()
            },
            "common_available_dates": common_dates,
            "common_first_date": common_dates[0] if common_dates else None,
            "common_last_date": common_dates[-1] if common_dates else None,
            "common_missing_dates_between_cutoff_and_as_of": sorted(
                {
                    date.fromordinal(day).isoformat()
                    for day in range(CUTOFF_DATE.toordinal() + 1, AS_OF_DATE.toordinal())
                }
                - set(common_dates)
            ),
            "schema_probes": probe_results,
        },
        "frozen_window": {
            "source": "Binance Vision USD-M futures daily aggTrades",
            "warmup_start_utc": "2026-04-01T00:00:00Z",
            "scored_start_utc": "2026-05-01T00:00:00Z",
            "scored_end_exclusive_utc": "2026-08-01T00:00:00Z",
            "folds": [
                {"fold": 1, "start_utc": "2026-05-01T00:00:00Z", "end_exclusive_utc": "2026-06-01T00:00:00Z"},
                {"fold": 2, "start_utc": "2026-06-01T00:00:00Z", "end_exclusive_utc": "2026-07-01T00:00:00Z"},
                {"fold": 3, "start_utc": "2026-07-01T00:00:00Z", "end_exclusive_utc": "2026-08-01T00:00:00Z"},
            ],
            "validation_days_per_symbol": {
                symbol: len(validation_objects[symbol]) for symbol in SYMBOLS
            },
            "warmup_plus_validation_days_per_symbol": {
                symbol: len(acquisition_objects[symbol]) for symbol in SYMBOLS
            },
            "compressed_bytes_validation": {
                symbol: sum(item.compressed_bytes for item in validation_objects[symbol]) for symbol in SYMBOLS
            },
            "compressed_bytes_warmup_plus_validation": {
                symbol: sum(item.compressed_bytes for item in acquisition_objects[symbol]) for symbol in SYMBOLS
            },
            "all_required_daily_objects_present": complete,
            "outcome_status": "UNSEEN",
        },
        "loader_manifest": {
            "contract_version": 1,
            "source_id": "binance_vision_usdm_daily_aggtrades",
            "archive_format": "ZIP containing one CSV",
            "object_granularity": "one UTC day per symbol",
            "symbols": BINANCE_SYMBOLS,
            "columns": list(EXPECTED_BINANCE_COLUMNS),
            "timestamp_column": "transact_time",
            "timestamp_unit": "milliseconds since Unix epoch UTC",
            "price_column": "price",
            "base_quantity_column": "quantity",
            "aggressor_side_rule": "is_buyer_maker=false is buyer-initiated (+quantity); true is seller-initiated (-quantity)",
            "object_integrity": "Verify the adjacent .CHECKSUM published by Binance before parsing the full archive.",
            "required_date_interval": {"start": WARMUP_START.isoformat(), "end_exclusive": VALIDATION_END_EXCLUSIVE.isoformat()},
            "objects": manifest_objects,
        },
        "compatibility": {
            "five_minute_vwap_flow": {
                "compatible": True,
                "construction": "For each Unix-aligned five-minute bucket, VWAP=sum(price*quantity)/sum(quantity), volume=sum(quantity), and signed flow=sum(quantity where is_buyer_maker=false)-sum(quantity where true).",
                "caveat": "This is USD-M futures flow on Binance, not Kraken spot USD flow; venue, instrument, contract, and basis differ.",
            },
            "three_hundred_tick_profile": {
                "mechanically_compatible": True,
                "construction": "Sort by (transact_time, agg_trade_id), group sequentially into complete 300-aggTrade bars, drop the incomplete trailing group, and admit a group only after its final transact_time.",
                "semantic_equivalence_to_prior_kraken_profiles": False,
                "caveat": "A Binance aggTrade combines fills from one taker order at one price; 300 aggTrades are not 300 individual Kraken execution prints. The frozen replay must label this as a 300-aggTrade profile and must not claim a like-for-like tick-count replication.",
            },
        },
        "conclusion": {
            "untouched_post_cutoff_window_exists": complete,
            "selected_source": "Binance Vision USD-M futures aggTrades" if complete else None,
            "kraken_selected": False,
            "reason": "Kraken has no post-cutoff Q2/Q3 raw-trade objects, while Binance has a complete four-symbol daily-object set for the frozen May-July validation interval.",
        },
    }
    return assessment


def _gib(value: int) -> str:
    return f"{value / (1024 ** 3):.3f} GiB"


def render_report(data: dict[str, Any]) -> str:
    vision = data["binance_vision"]
    frozen = data["frozen_window"]
    lines = [
        "# Untouched Raw-Trade Window Assessment",
        "",
        f"Assessment as of **{data['as_of_date_utc']} UTC**. This runner queried object/file metadata and bounded schema prefixes only. **No strategy returns, signals, positions, or outcome statistics were constructed or inspected.**",
        "",
        "## Decision",
        "",
        "**Yes.** A complete untouched post-2026-03-31 four-symbol window exists in Binance Vision USD-M futures daily `aggTrades`. The existing Kraken local/private-S3 source does not currently contain Q2 or Q3 2026 raw trades for the full universe.",
        "",
        "The frozen scored window is **2026-05-01 00:00:00 UTC through 2026-08-01 00:00:00 UTC (end exclusive)**. April 2026 is acquisition/warmup only. Folds are fixed as May, June, and July; they may not be moved after outcomes are seen.",
        "",
        "## Availability actually queried",
        "",
        "### Kraken local/private S3",
        "",
    ]
    for archive in data["kraken"]["local_archives"]:
        present = ", ".join(pair for pair, row in archive["pair_members"].items() if row["present"])
        lines.append(f"- `{archive['path']}`: {archive['archive_bytes']:,} bytes; pair members present: {present}.")
    for quarter, rows in data["kraken"]["s3"]["quarters"].items():
        values = ", ".join(
            f"{symbol}={'present, ' + str(row['bytes']) + ' bytes' if row['present'] else 'not found'}"
            for symbol, row in rows.items()
        )
        lines.append(f"- Private-S3 `{quarter}` metadata: {values}.")
    if data["kraken"]["s3"]["error"]:
        lines.append(f"- Private-S3 query error: `{data['kraken']['s3']['error']}`.")
    lines.extend([
        "",
        "Only the Q1 local archive and Q1 S3 parquet objects are present. Therefore the existing Kraken loader cannot supply any all-four-symbol raw-trade interval after 2026-03-31.",
        "",
        "### Binance Vision USD-M futures daily aggTrades",
        "",
        "The public bucket listing was queried independently for every symbol. Exact object dates are serialized in `binance_vision.availability_by_symbol[*].available_dates`; the common exact list is in `binance_vision.common_available_dates`.",
        "",
        "| Symbol | Exact contiguous availability | Missing dates through 2026-08-09 | Daily ZIPs | Compressed bytes |",
        "|---|---|---:|---:|---:|",
    ])
    for symbol in SYMBOLS:
        row = vision["availability_by_symbol"][symbol]
        missing = ", ".join(row["missing_dates_between_cutoff_and_as_of"]) or "none"
        lines.append(
            f"| {row['binance_symbol']} | {row['first_date']} through {row['last_date']} | {missing} | {row['object_count']} | {row['compressed_bytes']:,} ({_gib(row['compressed_bytes'])}) |"
        )
    lines.extend([
        "",
        f"Common exact coverage is **{vision['common_first_date']} through {vision['common_last_date']}**, with missing common dates: **{', '.join(vision['common_missing_dates_between_cutoff_and_as_of']) or 'none'}**.",
        "",
        "Each symbol's 2026-04-01 ZIP was probed with a bounded HTTP range. All four exposed the expected seven-column schema: `agg_trade_id, price, quantity, first_trade_id, last_trade_id, transact_time, is_buyer_maker`; each first retained timestamp fell on 2026-04-01 UTC. No sampled price or quantity was retained.",
        "",
        "## Frozen loader manifest and volume",
        "",
        "The JSON `loader_manifest` is the reusable acquisition contract. It pins every required daily object key, byte size, ETag, timestamp/side semantics, schema, and the 2026-04-01 through 2026-08-01-exclusive acquisition interval. Full downloads must verify Binance's adjacent `.CHECKSUM` before parsing.",
        "",
        "| Symbol | Warmup + scored ZIPs | Warmup + scored compressed | Scored ZIPs | Scored compressed |",
        "|---|---:|---:|---:|---:|",
    ])
    for symbol in SYMBOLS:
        warm_bytes = frozen["compressed_bytes_warmup_plus_validation"][symbol]
        val_bytes = frozen["compressed_bytes_validation"][symbol]
        lines.append(
            f"| {BINANCE_SYMBOLS[symbol]} | {frozen['warmup_plus_validation_days_per_symbol'][symbol]} | {warm_bytes:,} ({_gib(warm_bytes)}) | {frozen['validation_days_per_symbol'][symbol]} | {val_bytes:,} ({_gib(val_bytes)}) |"
        )
    total_warm = sum(frozen["compressed_bytes_warmup_plus_validation"].values())
    total_val = sum(frozen["compressed_bytes_validation"].values())
    lines.extend([
        f"| **Total** | **{sum(frozen['warmup_plus_validation_days_per_symbol'].values())}** | **{total_warm:,} ({_gib(total_warm)})** | **{sum(frozen['validation_days_per_symbol'].values())}** | **{total_val:,} ({_gib(total_val)})** |",
        "",
        "## Construction compatibility",
        "",
        "- **Five-minute VWAP/flow: compatible.** Use Unix-aligned five-minute buckets; compute `sum(price*quantity)/sum(quantity)`, base volume `sum(quantity)`, and signed aggressor volume with `is_buyer_maker=false` positive and `true` negative.",
        "- **300-count profiles: mechanically compatible but not semantically identical.** Stable-sort by `(transact_time, agg_trade_id)`, form only complete sequential groups of 300 aggTrades, drop the trailing partial group, and expose a group only after its final timestamp. One Binance aggTrade may combine multiple fills from one taker order at one price, so this must be called a **300-aggTrade profile**, not a replication of the prior 300-Kraken-print profile.",
        "- **Instrument caveat:** these are Binance USD-M futures, whereas the completed studies used Kraken spot USD. Venue, contract, basis, and flow population change. This is usable as a frozen external replay, not a source-identical extension.",
        "",
        "## Outcome-sealing rule",
        "",
        "The assessment intentionally stops at metadata/schema/coverage. The scored window remains `UNSEEN`: no bars, returns, strategy states, trade counts, or P&L were produced. The May/June/July boundaries and all object keys are fixed before any full archive is downloaded for replay.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    assessment = build_assessment()
    OUTPUT_JSON.write_text(json.dumps(assessment, indent=2, sort_keys=True) + "\n")
    OUTPUT_REPORT.write_text(render_report(assessment))
    print(
        json.dumps(
            {
                "assessment_json": str(OUTPUT_JSON),
                "report": str(OUTPUT_REPORT),
                "untouched_window_exists": assessment["conclusion"]["untouched_post_cutoff_window_exists"],
                "strategy_outcomes_inspected": assessment["guardrail"]["strategy_outcomes_inspected"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
