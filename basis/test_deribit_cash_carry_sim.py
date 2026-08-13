from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "deribit_cash_carry_sim", Path(__file__).with_name("deribit_cash_carry_sim.py")
)
assert SPEC and SPEC.loader
sim = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sim
SPEC.loader.exec_module(sim)


def levels(*values: tuple[float, float]) -> str:
    return json.dumps([{"price": str(price), "size": str(size)} for price, size in values])


def verified_spec(*, creation: int = 100, expiry: int = 10_000) -> dict[str, object]:
    return {
        "instrument_type": "dated_future",
        "contract_orientation": "linear",
        "amount_unit": "BTC",
        "quantity_unit": "BTC",
        "contract_size": 0.0001,
        "contract_size_unit": "BTC",
        "quote_currency": "USDC",
        "settlement_currency": "USDC",
        "is_active": True,
        "state": "open",
        "creation_timestamp_ms": creation,
        "expiration_timestamp_ms": expiry,
        "provenance": {
            "scope": "current_metadata_snapshot",
            "source": "official_deribit_public/get_instruments",
        },
    }


def test_depth_vwap_walks_full_book_and_fails_closed_on_partial_fill() -> None:
    asks = levels((100, 0.25), (101, 0.50), (105, 1.0))
    buy = sim.depth_vwap(asks, 0.50, "buy")
    assert buy["full_fill"] is True
    assert buy["filled_size"] == pytest.approx(0.50)
    assert buy["vwap"] == pytest.approx(100.5)
    assert buy["worst_price"] == 101
    assert buy["levels_used"] == 2

    bids = levels((99, 0.10), (98, 0.15))
    sell = sim.depth_vwap(bids, 0.30, "sell")
    assert sell["full_fill"] is False
    assert sell["filled_size"] == pytest.approx(0.25)
    assert sell["vwap"] is None
    assert sell["partial_vwap"] == pytest.approx(98.4)


def test_fee_math_reports_each_leg_rebate_and_slippage() -> None:
    costs = sim.cost_breakdown(
        size=2,
        spot_entry=100,
        future_entry=110,
        spot_exit=105,
        future_exit=102,
        spot_rate_entry=0.001,
        future_rate_entry=-0.0001,
        spot_rate_exit=0.001,
        future_rate_exit=0.0005,
        slippage_bps=2,
    )
    assert costs["spot_entry_fee"] == pytest.approx(0.2)
    assert costs["future_entry_fee"] == pytest.approx(-0.022)
    assert costs["spot_exit_fee"] == pytest.approx(0.21)
    assert costs["future_exit_fee"] == pytest.approx(0.102)
    assert costs["commission_total"] == pytest.approx(0.49)
    assert costs["extra_slippage"] == pytest.approx((200 + 220 + 210 + 204) * 2 / 10_000)
    assert costs["total"] == pytest.approx(0.6568)


def test_lifecycle_and_expiry_gates_fail_closed() -> None:
    spec = verified_spec(creation=1_000, expiry=100_000)

    allowed, reasons = sim.lifecycle_gate(spec, 2_000, metadata_capture_ms=3_000, min_entry_to_expiry_ms=1_000)
    assert allowed is False
    assert "before_current_metadata_capture" in reasons

    allowed, reasons = sim.lifecycle_gate(spec, 900, metadata_capture_ms=0, min_entry_to_expiry_ms=1_000)
    assert allowed is False
    assert "before_creation" in reasons

    allowed, reasons = sim.lifecycle_gate(spec, 99_500, metadata_capture_ms=0, min_entry_to_expiry_ms=1_000)
    assert allowed is False
    assert "inside_expiry_entry_blackout" in reasons

    allowed, reasons = sim.lifecycle_gate(
        spec, 50_000, metadata_capture_ms=3_000, observed_state="delivered", min_entry_to_expiry_ms=1_000
    )
    assert allowed is False
    assert "observed_state_delivered" in reasons

    allowed, reasons = sim.lifecycle_gate(
        spec, 50_000, metadata_capture_ms=3_000, observed_state="CLOSED",
        min_entry_to_expiry_ms=1_000,
    )
    assert allowed is False
    assert "observed_state_closed" in reasons

    assert sim.lifecycle_gate(spec, 50_000, metadata_capture_ms=3_000, min_entry_to_expiry_ms=1_000) == (True, [])


def test_reverse_carry_is_unavailable_without_borrow_data() -> None:
    status = sim.reverse_carry_status(False)
    assert status["availability"] == "unavailable"
    assert status["opportunities"] is None
    assert "borrow" in status["reason"].lower()


def test_point_in_time_alignment_never_uses_future_snapshots() -> None:
    spot = [
        {"decision_ms": 100, "source_ms": 90, "bids_json": levels((99, 1)), "asks_json": levels((101, 1))},
        {"decision_ms": 220, "source_ms": 210, "bids_json": levels((199, 1)), "asks_json": levels((201, 1))},
        # Invalid row: its source is after its own declared decision and must never enter the as-of set.
        {"decision_ms": 250, "source_ms": 260, "bids_json": levels((299, 1)), "asks_json": levels((301, 1))},
    ]
    future = [
        {"decision_ms": 200, "source_ms": 195, "bids_json": levels((110, 1)), "asks_json": levels((111, 1))},
        # Invalid future snapshot: received after the decision.
        {"decision_ms": 300, "source_ms": 301, "bids_json": levels((210, 1)), "asks_json": levels((211, 1))},
    ]
    paired = sim.point_in_time_pairs(spot, future, max_staleness_ms=200)
    assert len(paired) == 1
    assert paired[0]["decision_ms"] == 200
    assert paired[0]["spot_source_ms"] == 90
    assert json.loads(paired[0]["spot_asks_json"])[0]["price"] == "101"
    assert paired[0]["spot_source_ms"] <= paired[0]["decision_ms"]
    assert paired[0]["future_source_ms"] <= paired[0]["decision_ms"]


def test_point_in_time_alignment_rejects_fresh_but_asynchronous_legs() -> None:
    spot = [{
        "decision_ms": 100_000,
        "source_ms": 1_000,
        "bids_json": levels((99, 1)),
        "asks_json": levels((101, 1)),
    }]
    future = [{
        "decision_ms": 100_000,
        "source_ms": 99_000,
        "bids_json": levels((110, 1)),
        "asks_json": levels((111, 1)),
    }]

    assert sim.point_in_time_pairs(spot, future) == []
    relaxed = sim.point_in_time_pairs(
        spot, future, max_source_skew_ms=100_000
    )
    assert len(relaxed) == 1
    assert relaxed[0]["source_skew_ms"] == 98_000


def test_replay_skip_gates_prevent_entry_before_metadata_or_near_expiry() -> None:
    spec = verified_spec(creation=0, expiry=10_000)
    spec["fees"] = {"maker_commission": 0.0, "taker_commission": 0.0}
    spot_spec = {"fees": {"maker_commission": 0.0, "taker_commission": 0.0}}
    pair = {
        "decision_ms": 1_000,
        "spot_source_ms": 900,
        "future_source_ms": 900,
        "spot_bids_json": levels((99, 1)),
        "spot_asks_json": levels((100, 1)),
        "future_bids_json": levels((120, 1)),
        "future_asks_json": levels((121, 1)),
    }
    result = sim.simulate_early_compression(
        [pair], spec, spot_spec, capture_ms=2_000, size=0.1, start_ms=0, end_ms=None
    )
    assert result["trades"] == []
    assert result["summary"]["open_position_at_partition_end"] is False
    assert result["summary"]["skipped_gates"]["before_current_metadata_capture"] == 1
    assert result["summary"]["skipped_gates"]["inside_expiry_entry_blackout"] == 1



def test_replay_exercises_compression_and_near_expiry_unwinds_without_lookahead() -> None:
    expiry = 100_000_000
    spec = verified_spec(creation=0, expiry=expiry)
    spec["fees"] = {"maker_commission": 0.0, "taker_commission": 0.0}
    spot_spec = {"fees": {"maker_commission": 0.0, "taker_commission": 0.0}}

    def pair(ts: int, spot_bid: float, spot_ask: float, future_bid: float, future_ask: float) -> dict[str, object]:
        return {
            "decision_ms": ts,
            "spot_source_ms": ts - 1,
            "future_source_ms": ts - 1,
            "spot_bids_json": levels((spot_bid, 1)),
            "spot_asks_json": levels((spot_ask, 1)),
            "future_bids_json": levels((future_bid, 1)),
            "future_asks_json": levels((future_ask, 1)),
        }

    compressed = sim.simulate_early_compression(
        [
            pair(1_000, 99, 100, 120, 121),
            pair(1_000 + sim.MIN_HOLD_MS, 101, 102, 104, 105),
        ],
        spec,
        spot_spec,
        capture_ms=0,
        size=0.1,
        start_ms=0,
        end_ms=None,
    )
    assert len(compressed["trades"]) == 1
    assert compressed["trades"][0]["exit_reason"] == "basis_compressed"

    near_expiry = sim.simulate_early_compression(
        [
            pair(1_000, 99, 100, 120, 121),
            pair(expiry - sim.NEAR_EXPIRY_WINDOW_MS // 2, 99, 100, 119, 121),
        ],
        spec,
        spot_spec,
        capture_ms=0,
        size=0.1,
        start_ms=0,
        end_ms=None,
    )
    assert len(near_expiry["trades"]) == 1
    assert near_expiry["trades"][0]["exit_reason"] == "near_expiry_executable_unwind"


def test_replay_uses_latest_already_observed_lifecycle_state_at_exit() -> None:
    expiry = 100_000_000
    spec = verified_spec(creation=0, expiry=expiry)
    spec["fees"] = {"maker_commission": 0.0, "taker_commission": 0.0}
    spot_spec = {"fees": {"maker_commission": 0.0, "taker_commission": 0.0}}

    def pair(ts: int, spot_bid: float, spot_ask: float, future_bid: float, future_ask: float) -> dict[str, object]:
        return {
            "decision_ms": ts,
            "spot_source_ms": ts - 1,
            "future_source_ms": ts - 1,
            "source_skew_ms": 0,
            "spot_bids_json": levels((spot_bid, 1)),
            "spot_asks_json": levels((spot_ask, 1)),
            "future_bids_json": levels((future_bid, 1)),
            "future_asks_json": levels((future_ask, 1)),
        }

    exit_ms = 1_000 + sim.MIN_HOLD_MS
    result = sim.simulate_early_compression(
        [
            pair(1_000, 99, 100, 120, 121),
            pair(exit_ms, 101, 102, 104, 105),
        ],
        spec,
        spot_spec,
        capture_ms=0,
        size=0.1,
        start_ms=0,
        end_ms=None,
        lifecycle_events=[
            {"received_at_ms": 500, "state": "open"},
            {"received_at_ms": exit_ms, "state": "closed"},
        ],
    )

    assert result["trades"] == []
    assert result["summary"]["open_position_at_partition_end"] is True
    assert result["summary"]["skipped_gates"]["observed_state_closed"] == 1