#!/usr/bin/env python3
"""Snapshot and conservatively normalize public Deribit BTC instrument metadata.

The generated artifact deliberately keeps current API metadata separate from the
historical instrument-name inventory.  It never treats today's economics as
historical facts and never sends an order or mutates an external system.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import requests

API_URL = "https://www.deribit.com/api/v2/public/get_instruments"
DATABASE = "deribit_btc"
DEFAULT_OUTPUT = Path("basis/out/deribit_instrument_specs.json")
OFFICIAL_SOURCES = {
    "instrument_metadata": "https://docs.deribit.com/api-reference/market-data/public-get_instruments",
    "order_amount_semantics": "https://docs.deribit.com/api-reference/trading/private-buy",
}

# These fields are retained verbatim in addition to the complete raw record.
ECONOMIC_FIELDS = (
    "instrument_type",
    "future_type",
    "base_currency",
    "quote_currency",
    "counter_currency",
    "settlement_currency",
    "contract_size",
    "lot_size",
    "min_trade_amount",
    "qty_tick_size",
    "tick_size",
    "tick_size_steps",
    "settlement_period",
    "creation_timestamp",
    "expiration_timestamp",
    "price_index",
    "state",
    "is_active",
    "maker_commission",
    "taker_commission",
    "block_trade_commission",
    "delivery_commission",
    "settlement_commission",
    "max_liquidation_commission",
    "is_csr",
)


def load_env(path: Path | None = None) -> None:
    """Load missing ClickHouse variables without overwriting the environment."""
    env_path = path or Path.home() / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if value == value else None


def _iso_ms(value: Any) -> str | None:
    numeric = _as_float(value)
    if numeric is None:
        return None
    try:
        return datetime.fromtimestamp(numeric / 1000, tz=UTC).isoformat().replace("+00:00", "Z")
    except (OverflowError, OSError, ValueError):
        return None


def is_relevant_btc_instrument(raw: Mapping[str, Any]) -> bool:
    """Select BTC spot and futures whose economic quote/counter is USD or USDC."""
    if raw.get("base_currency") != "BTC" or raw.get("kind") not in {"spot", "future"}:
        return False
    return raw.get("quote_currency") in {"USD", "USDC"} and raw.get("counter_currency") in {
        None,
        "USD",
        "USDC",
    }


def _amount_unit(raw: Mapping[str, Any]) -> tuple[str | None, str]:
    """Return a source-supported order amount unit, otherwise fail closed."""
    kind = raw.get("kind")
    instrument_type = raw.get("instrument_type")
    base = raw.get("base_currency")
    quote = raw.get("quote_currency")
    counter = raw.get("counter_currency")
    if kind == "future" and instrument_type == "linear" and isinstance(base, str):
        return base, "official_order_amount_semantics:linear_future_base_currency"
    if (
        kind == "future"
        and instrument_type == "reversed"
        and isinstance(quote, str)
        and counter == quote
    ):
        return quote, "official_order_amount_semantics:inverse_future_usd_units"
    return None, "unavailable:instrument_kind_or_type_not_explicitly_source_verified"


def normalize_instrument(raw: Mapping[str, Any], captured_at: str) -> dict[str, Any]:
    """Normalize one raw current record without reconstructing missing fields."""
    base = raw.get("base_currency")
    quote = raw.get("quote_currency")
    amount_unit, amount_unit_source = _amount_unit(raw)
    kind = raw.get("kind")
    period = raw.get("settlement_period")
    normalized_type = "perpetual" if kind == "future" and period == "perpetual" else kind
    if kind == "future" and period != "perpetual":
        normalized_type = "dated_future"
    price_unit = f"{quote}_per_{base}" if isinstance(base, str) and isinstance(quote, str) else None
    economic = {key: raw.get(key) for key in ECONOMIC_FIELDS}
    return {
        "instrument_name": raw.get("instrument_name"),
        "instrument_id": raw.get("instrument_id"),
        "instrument_type": normalized_type,
        "contract_orientation": raw.get("instrument_type"),
        "base_currency": base,
        "quote_currency": quote,
        "counter_currency": raw.get("counter_currency"),
        "settlement_currency": raw.get("settlement_currency"),
        "contract_size": raw.get("contract_size"),
        "contract_size_unit": amount_unit,
        "amount_unit": amount_unit,
        "quantity_unit": amount_unit,
        "amount_unit_source": amount_unit_source,
        "price_unit": price_unit,
        "tick_rules": {
            "minimum_tick_size": raw.get("tick_size"),
            "tick_size_steps": raw.get("tick_size_steps"),
            "block_trade_tick_size": raw.get("block_trade_tick_size"),
        },
        "quantity_rules": {
            "quantity_tick_size": raw.get("qty_tick_size"),
            "minimum_trade_amount": raw.get("min_trade_amount"),
            "lot_size_for_fee_counting": raw.get("lot_size"),
            "block_trade_minimum_amount": raw.get("block_trade_min_trade_amount"),
        },
        "creation_timestamp_ms": raw.get("creation_timestamp"),
        "creation_time": _iso_ms(raw.get("creation_timestamp")),
        "expiration_timestamp_ms": raw.get("expiration_timestamp"),
        "expiration_time": _iso_ms(raw.get("expiration_timestamp")),
        "settlement_period": period,
        "price_index": raw.get("price_index"),
        "state": raw.get("state"),
        "is_active": raw.get("is_active"),
        "fees": {
            "maker_commission": raw.get("maker_commission"),
            "taker_commission": raw.get("taker_commission"),
            "block_trade_commission": raw.get("block_trade_commission"),
            "delivery_commission": raw.get("delivery_commission"),
            "settlement_commission": raw.get("settlement_commission"),
            "max_liquidation_commission": raw.get("max_liquidation_commission"),
        },
        "is_csr": raw.get("is_csr"),
        "raw_economic_fields": economic,
        "provenance": {
            "scope": "current_metadata_snapshot",
            "captured_at": captured_at,
            "source": "official_deribit_public/get_instruments",
            "historical_validity": "not_asserted",
        },
    }


def normalize_price(spec: Mapping[str, Any], price: Any) -> float | None:
    """Return quote-per-base price only when the metadata defines that unit."""
    numeric = _as_float(price)
    base, quote = spec.get("base_currency"), spec.get("quote_currency")
    expected = f"{quote}_per_{base}" if isinstance(base, str) and isinstance(quote, str) else None
    if numeric is None or numeric <= 0 or not expected or spec.get("price_unit") != expected:
        return None
    return numeric


def normalize_amount(
    spec: Mapping[str, Any], amount: Any, *, price: Any
) -> dict[str, float | str] | None:
    """Convert a Deribit amount to base quantity and quote notional.

    Unknown amount units return ``None`` rather than relying on symbol spelling
    or contract orientation guesses.
    """
    numeric_amount = _as_float(amount)
    numeric_price = normalize_price(spec, price)
    base, quote, unit = spec.get("base_currency"), spec.get("quote_currency"), spec.get("amount_unit")
    if (
        numeric_amount is None
        or numeric_amount < 0
        or numeric_price is None
        or not isinstance(base, str)
        or not isinstance(quote, str)
    ):
        return None
    if unit == base:
        base_quantity = numeric_amount
        quote_notional = numeric_amount * numeric_price
    elif unit == quote:
        quote_notional = numeric_amount
        base_quantity = numeric_amount / numeric_price
    else:
        return None
    return {
        "base_quantity": base_quantity,
        "base_unit": base,
        "quote_notional": quote_notional,
        "quote_unit": quote,
    }


def fetch_current_instruments(
    *, session: requests.Session | None = None
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Fetch one server-cached public snapshot and return its relevant records."""
    client = session or requests.Session()
    response = client.get(
        API_URL,
        params={"currency": "any", "expired": "false"},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("result"), list):
        raise ValueError("Deribit get_instruments response has no result array")
    captured_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    relevant = [dict(row) for row in payload["result"] if is_relevant_btc_instrument(row)]
    relevant.sort(key=lambda row: (str(row.get("kind")), str(row.get("instrument_name"))))
    return captured_at, payload, relevant


def fetch_historical_instruments() -> list[dict[str, Any]]:
    """Read only the historical inventory; do not attach current economics."""
    load_env()
    host = os.environ["CLICKHOUSE_HOST"]
    sql = f"""
        SELECT DISTINCT instrument_name, market_kind, quote
        FROM {DATABASE}.instruments
        WHERE startsWith(instrument_name, 'BTC')
          AND market_kind IN ('spot', 'future')
          AND quote IN ('USD', 'USDC')
        ORDER BY market_kind, instrument_name
        FORMAT JSON
    """
    response = requests.post(
        f"http://{host}:8123/",
        params={"query": sql},
        auth=(os.environ.get("CLICKHOUSE_USER", "default"), os.environ.get("CLICKHOUSE_PASSWORD", "")),
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("ClickHouse historical inventory response has no data array")
    return [dict(row) for row in payload["data"]]


def historical_cross_reference(
    current: Iterable[Mapping[str, Any]], historical: Iterable[Mapping[str, Any]]
) -> dict[str, Any]:
    """Compare names only, explicitly withholding current economics from history."""
    current_names = {str(row["instrument_name"]) for row in current if row.get("instrument_name")}
    historical_names = {str(row["instrument_name"]) for row in historical if row.get("instrument_name")}
    return {
        "comparison_key": "instrument_name",
        "matched_names": sorted(current_names & historical_names),
        "current_names_unmatched_in_history": sorted(current_names - historical_names),
        "historical_names_unmatched_in_current_snapshot": sorted(historical_names - current_names),
        "historical_name_count": len(historical_names),
        "current_name_count": len(current_names),
        "provenance": {
            "historical_source": f"ClickHouse {DATABASE}.instruments",
            "historical_fields_used": ["instrument_name", "market_kind", "quote"],
            "current_economics_backfilled_to_history": False,
            "note": "A name match is identity coverage only, not evidence that current specifications applied historically.",
        },
    }


def build_report(
    raw_current: Iterable[Mapping[str, Any]],
    historical: Iterable[Mapping[str, Any]],
    *,
    captured_at: str,
    api_envelope: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    raw_rows = [dict(row) for row in raw_current]
    specs = [normalize_instrument(row, captured_at) for row in raw_rows]
    cross_reference = historical_cross_reference(raw_rows, historical)
    unknown_units = [row["instrument_name"] for row in specs if row["amount_unit"] is None]
    return {
        "method": {
            "description": "One current public/get_instruments(currency=any, expired=false) snapshot, filtered by explicit API fields; name-only comparison with ClickHouse history.",
            "captured_at": captured_at,
            "official_sources": OFFICIAL_SOURCES,
            "read_only": True,
        },
        "coverage": {
            "scope": "Currently discoverable BTC spot/future/perpetual instruments with USD or USDC quote fields.",
            "instrument_count": len(specs),
            "by_normalized_type": {
                key: sum(row["instrument_type"] == key for row in specs)
                for key in ("spot", "dated_future", "perpetual")
            },
            "unknown_amount_unit_names": unknown_units,
            "historical_cross_reference": cross_reference,
        },
        "summary": {
            "active_count": sum(row["is_active"] is True for row in specs),
            "linear_count": sum(row["contract_orientation"] == "linear" for row in specs),
            "reversed_count": sum(row["contract_orientation"] == "reversed" for row in specs),
            "consumer_functions": ["normalize_price", "normalize_amount"],
        },
        "limitations": [
            "This is current metadata captured at one instant, not reconstructed historical specifications.",
            "Historical cross-reference establishes name coverage only; no current economic field is backfilled into history.",
            "Amount units are assigned only for source-documented linear or reversed futures; unsupported or ambiguous records fail closed.",
            "Missing API fields, including qty_tick_size, is_csr, or delivery/settlement commission, remain null and are not inferred.",
            "The artifact excludes recently expired instruments because expired=false is the defined current-discoverability scope.",
        ],
        "normalized_instruments": specs,
        "raw_current_snapshot": {
            "captured_at": captured_at,
            "request": {"method": "public/get_instruments", "params": {"currency": "any", "expired": False}},
            "jsonrpc": api_envelope.get("jsonrpc") if api_envelope else None,
            "response_id": api_envelope.get("id") if api_envelope else None,
            "records": raw_rows,
        },
    }


def write_snapshot(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    captured_at, envelope, raw_current = fetch_current_instruments()
    historical = fetch_historical_instruments()
    report = build_report(
        raw_current,
        historical,
        captured_at=captured_at,
        api_envelope=envelope,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = write_snapshot(args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "captured_at": report["method"]["captured_at"],
                "instrument_count": report["coverage"]["instrument_count"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
