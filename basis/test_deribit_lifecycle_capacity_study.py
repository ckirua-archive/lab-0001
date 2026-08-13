from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "lifecycle_capacity", Path(__file__).with_name("deribit_lifecycle_capacity_study.py")
)
assert SPEC and SPEC.loader
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)


def test_lifecycle_classification_uses_selected_book_observation_precedence() -> None:
    future = "future:BTC_USDC-28AUG26"
    expiry = study.load_research_module().expiry_ms(future)
    assert expiry is not None
    active = {"instrument_key": future, "instrument_name": "BTC_USDC-28AUG26", "market_kind": "future", "delisted": False}
    delivered_at_selected_book = {"BTC_USDC-28AUG26": {"state": "delivered", "received_at_ms": 109}}

    assert study.lifecycle_classification(
        active, reference_ms=100, states=delivered_at_selected_book, paired_pre_expiry_buckets=5, spot_coverage_buckets=5
    ) == "contract-unit-unverified"
    assert study.lifecycle_classification(
        active, reference_ms=109, states=delivered_at_selected_book, paired_pre_expiry_buckets=5, spot_coverage_buckets=5
    ) == "expired/delivered"
    assert study.lifecycle_classification(
        active, reference_ms=expiry, states={}, paired_pre_expiry_buckets=5, spot_coverage_buckets=5
    ) == "expired/delivered"
    assert study.lifecycle_classification(
        {"instrument_key": "future:BTC_USDC-PERPETUAL", "market_kind": "future"},
        reference_ms=expiry - 1, states={}, paired_pre_expiry_buckets=5, spot_coverage_buckets=5,
    ) == "perpetual funding-required"
    assert study.lifecycle_classification(
        {"instrument_key": "future:BTC-28AUG26", "market_kind": "future"},
        reference_ms=expiry - 1, states={}, paired_pre_expiry_buckets=5, spot_coverage_buckets=5,
    ) == "cross-quote/spec-required"

def test_build_report_uses_final_selected_book_time_for_lifecycle() -> None:
    future = "future:BTC_USDC-28AUG26"

    def levels(price: float, size: float) -> str:
        return json.dumps([{"price": str(price), "size": str(size)}])

    class Research:
        DATABASE = "audit"

        def __init__(self) -> None:
            self.state_query = ""

        def expiry_ms(self, instrument_key: str) -> int | None:
            return 1_000 if instrument_key == future else None

        def fetch_quotes(self, *, bucket_ms: int) -> pd.DataFrame:
            assert bucket_ms == study.BUCKET_MS
            return pd.DataFrame([
                {"ts_ms": 100, "instrument_key": study.SPOT_KEY},
                {"ts_ms": 100, "instrument_key": future},
            ])

        def ch(self, sql: str) -> list[dict[str, object]]:
            if ".instruments" in sql:
                return [
                    {"instrument_key": study.SPOT_KEY, "market_kind": "spot", "instrument_name": "BTC_USDC",
                     "quote": "USDC", "tradeable": True, "delisted": False},
                    {"instrument_key": future, "market_kind": "future", "instrument_name": "BTC_USDC-28AUG26",
                     "quote": "USDC", "tradeable": True, "delisted": False},
                ]
            if ".instrument_states" in sql:
                self.state_query = sql
                return [{"instrument_name": "BTC_USDC-28AUG26", "state": "delivered", "latest_received_at_ms": 109}]
            if ".book_snapshots" in sql:
                return [
                    {"ts_ms": 100, "instrument_key": study.SPOT_KEY, "selected_received_at_ms": 108,
                     "bids_json": "[]", "asks_json": levels(100, 1)},
                    {"ts_ms": 100, "instrument_key": future, "selected_received_at_ms": 109,
                     "bids_json": levels(110, 1), "asks_json": "[]"},
                ]
            raise AssertionError(sql)

    research = Research()
    report = study.build_report(research)
    future_report = next(item for item in report["coverage"]["per_instrument"] if item["instrument_key"] == future)

    assert "received_at_ms <= 109" in research.state_query
    assert report["coverage"]["selected_book_observation_horizon_ms"] == 109
    assert future_report["lifecycle_state_at_selected_book_observation"] == "delivered"
    assert future_report["classification"] == "expired/delivered"

def test_one_level_pairing_never_converts_unknown_future_size_units() -> None:
    def levels(price: float, size: float) -> str:
        return json.dumps([{"price": str(price), "size": str(size)}])

    spot = pd.DataFrame([
        {"ts_ms": 100, "received_at_ms": 109, "asks_json": levels(100, 2)},
        {"ts_ms": 200, "received_at_ms": 209, "asks_json": levels(100, .5)},
        {"ts_ms": 300, "received_at_ms": 309, "asks_json": levels(100, 10)},
    ])
    future = pd.DataFrame([
        {"ts_ms": 100, "received_at_ms": 108, "bids_json": levels(110, 1)},
        {"ts_ms": 200, "received_at_ms": 208, "bids_json": levels(101, 1)},
        {"ts_ms": 400, "received_at_ms": 408, "bids_json": levels(120, 10)},
    ])

    paired_levels = study.one_level_paired_rows(spot, future, expiry_ms=300)
    assert paired_levels.ts_ms.tolist() == [100, 200]
    assert paired_levels.spot_ask_size_btc.tolist() == pytest.approx([2.0, .5])
    assert paired_levels.future_bid_size_raw.tolist() == pytest.approx([1.0, 1.0])
    assert "capacity_btc" not in paired_levels
    assert "capacity_usdc" not in paired_levels
    assert paired_levels.entry_basis_bps.tolist() == pytest.approx([1000.0, 100.0])

    summary = study.paired_depth_summary(paired_levels)
    assert summary["future_contract_unit_status"]["availability"] == "unavailable"
    assert summary["spot_one_level_size_btc"]["max"] == pytest.approx(2.0)
    assert summary["future_one_level_displayed_size_raw"]["max"] == pytest.approx(1.0)
    diagnostics = study.notional_diagnostics(paired_levels, notionals=(75.0, 125.0))
    assert all(item["availability"] == "unavailable" for item in diagnostics)
    assert all(item["fully_executable_observations"] is None for item in diagnostics)
    assert all(item["spot_buy_one_level_vwap"] is None for item in diagnostics)
