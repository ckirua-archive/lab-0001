from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "deribit_instrument_specs",
    Path(__file__).with_name("deribit_instrument_specs.py"),
)
assert SPEC and SPEC.loader
specs = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = specs
SPEC.loader.exec_module(specs)

CAPTURED_AT = "2026-08-10T12:00:00Z"


def future_payload(name: str, orientation: str) -> dict[str, object]:
    linear = orientation == "linear"
    return {
        "instrument_name": name,
        "instrument_id": 123,
        "kind": "future",
        "instrument_type": orientation,
        "future_type": orientation,
        "base_currency": "BTC",
        "quote_currency": "USDC" if linear else "USD",
        "counter_currency": "USDC" if linear else "USD",
        "settlement_currency": "USDC" if linear else "BTC",
        "contract_size": 0.0001 if linear else 10,
        "lot_size": 0.0001 if linear else 10,
        "min_trade_amount": 0.0001 if linear else 10,
        "tick_size": 0.5,
        "tick_size_steps": [],
        "settlement_period": "perpetual",
        "creation_timestamp": 1_700_000_000_000,
        "expiration_timestamp": 32_503_708_800_000,
        "price_index": "btc_usdc" if linear else "btc_usd",
        "state": "open",
        "is_active": True,
        "maker_commission": 0.0001,
        "taker_commission": 0.0005,
        "max_liquidation_commission": 0.0075,
    }


def test_linear_amount_normalizes_from_base_to_quote() -> None:
    normalized = specs.normalize_instrument(
        future_payload("BTC_USDC-PERPETUAL", "linear"), CAPTURED_AT
    )

    assert normalized["contract_orientation"] == "linear"
    assert normalized["amount_unit"] == "BTC"
    assert normalized["contract_size_unit"] == "BTC"
    assert specs.normalize_price(normalized, 60_000) == 60_000
    amount = specs.normalize_amount(normalized, 0.25, price=60_000)
    assert amount == {
        "base_quantity": 0.25,
        "base_unit": "BTC",
        "quote_notional": 15_000,
        "quote_unit": "USDC",
    }


def test_reversed_amount_normalizes_from_quote_to_base() -> None:
    normalized = specs.normalize_instrument(
        future_payload("BTC-PERPETUAL", "reversed"), CAPTURED_AT
    )

    assert normalized["contract_orientation"] == "reversed"
    assert normalized["amount_unit"] == "USD"
    assert normalized["settlement_currency"] == "BTC"
    amount = specs.normalize_amount(normalized, 12_000, price=60_000)
    assert amount is not None
    assert amount["base_quantity"] == pytest.approx(0.2)
    assert amount["quote_notional"] == 12_000
    assert amount["quote_unit"] == "USD"


def test_unknown_amount_units_fail_closed_without_using_symbol_name() -> None:
    payload = future_payload("BTC_USDC-NAME-LOOKS-LINEAR", "mystery")
    normalized = specs.normalize_instrument(payload, CAPTURED_AT)

    assert normalized["amount_unit"] is None
    assert normalized["quantity_unit"] is None
    assert normalized["contract_size_unit"] is None
    assert specs.normalize_amount(normalized, 1, price=60_000) is None


def test_current_metadata_is_not_backfilled_into_historical_inventory() -> None:
    current = [future_payload("BTC-PERPETUAL", "reversed")]
    historical = [
        {"instrument_name": "BTC-PERPETUAL", "market_kind": "future", "quote": "USD"},
        {"instrument_name": "BTC-30JUN23", "market_kind": "future", "quote": "USD"},
    ]

    report = specs.build_report(
        current,
        historical,
        captured_at=CAPTURED_AT,
        api_envelope={"jsonrpc": "2.0", "id": 7},
    )
    cross_reference = report["coverage"]["historical_cross_reference"]

    assert cross_reference["matched_names"] == ["BTC-PERPETUAL"]
    assert cross_reference["historical_names_unmatched_in_current_snapshot"] == [
        "BTC-30JUN23"
    ]
    assert cross_reference["provenance"]["current_economics_backfilled_to_history"] is False
    assert "contract_size" not in cross_reference
    assert report["normalized_instruments"][0]["provenance"] == {
        "scope": "current_metadata_snapshot",
        "captured_at": CAPTURED_AT,
        "source": "official_deribit_public/get_instruments",
        "historical_validity": "not_asserted",
    }
    assert report["raw_current_snapshot"]["records"] == current
