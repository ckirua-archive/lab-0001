from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

MODULE_PATH = Path(__file__).with_name("deribit_feed_funding_audit.py")
SPEC = importlib.util.spec_from_file_location("deribit_feed_funding_audit", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


def test_timing_statistics_separates_missing_negative_and_valid_lags() -> None:
    frame = pd.DataFrame(
        {
            "instrument_key": ["future:A", "future:A", "future:A", "future:B", "future:B"],
            "received_at_ms": [1_000, 1_100, 1_300, 500, 700],
            "exchange_ts_ms": [900, None, 1_250, 500, 750],
        }
    )

    result = AUDIT.timing_statistics(frame)

    assert result["rows"] == 5
    assert result["received_timestamp_missing"] == {"rows": 0, "ratio": 0.0}
    assert result["exchange_timestamp_missing"] == {"rows": 1, "ratio": 0.2}
    assert result["negative_exchange_to_receive_lag_rows"] == 1
    assert result["exchange_to_receive_lag_ms"] == {
        "p50": 50.0,
        "p95": 95.0,
        "p99": 99.0,
        "max": 100.0,
    }
    assert result["update_gap_ms"] == {
        "p50": 200.0,
        "p95": 200.0,
        "p99": 200.0,
        "max": 200.0,
    }
    assert result["positive_gap_observations"] == 3


def test_timing_statistics_reports_same_timestamp_updates_and_missing_receive_time() -> None:
    frame = pd.DataFrame(
        {
            "instrument_key": ["future:A", "future:A", "future:A", "future:A"],
            "received_at_ms": [1_000, 1_000, 1_250, None],
            "exchange_ts_ms": [990, 995, None, 1_300],
        }
    )

    result = AUDIT.timing_statistics(frame)

    assert result["received_timestamp_missing"] == {"rows": 1, "ratio": 0.25}
    assert result["exchange_timestamp_missing"] == {"rows": 1, "ratio": 0.25}
    assert result["same_receive_timestamp_updates"] == 1
    assert result["positive_gap_observations"] == 1
    assert result["update_gap_ms"] == {
        "p50": 250.0,
        "p95": 250.0,
        "p99": 250.0,
        "max": 250.0,
    }


def test_empty_timing_frame_has_explicit_null_statistics() -> None:
    result = AUDIT.timing_statistics(
        pd.DataFrame(columns=["instrument_key", "received_at_ms", "exchange_ts_ms"])
    )

    assert result["rows"] == 0
    assert result["received_timestamp_missing"] == {"rows": 0, "ratio": None}
    assert result["exchange_timestamp_missing"] == {"rows": 0, "ratio": None}
    assert result["exchange_to_receive_lag_ms"] is None
    assert result["update_gap_ms"] is None


def test_numeric_funding_with_regular_timestamps_remains_cash_pnl_unusable() -> None:
    contexts = pd.DataFrame(
        {
            "received_at_ms": [0, 3_600_000, 7_200_000],
            "instrument_key": ["future:BTC-PERPETUAL"] * 3,
            "funding": [0.0001, 0.0001, 0.0002],
        }
    )
    perpetuals = pd.DataFrame(
        {
            "received_at_ms": [0, 3_600_000, 7_200_000],
            "interest": [0.0003, 0.0003, 0.0003],
            "index_price": [60_000.0, 60_100.0, 60_200.0],
        }
    )

    result = AUDIT.classify_funding_usability(contexts, perpetuals)

    assert result["classification"] == "not_interpretable_as_rate_or_cash_accrual"
    assert result["usable_for_funding_cash_pnl"] is False
    assert result["usable_as_uninterpreted_numeric_feature"] is True
    assert result["observed"]["funding_non_null_rows"] == 3
    assert "funding interval or effective period" in result["missing_semantics"]
    assert "actual funding cash-flow amount or payment event" in result["missing_semantics"]


def test_absent_funding_is_not_promoted_from_interest_and_index_price() -> None:
    contexts = pd.DataFrame({"funding": [None, None]})
    perpetuals = pd.DataFrame({"interest": [0.0001], "index_price": [60_000.0]})

    result = AUDIT.classify_funding_usability(contexts, perpetuals)

    assert result["classification"] == "not_observed_and_not_interpretable"
    assert result["usable_for_funding_cash_pnl"] is False
    assert result["usable_as_uninterpreted_numeric_feature"] is False
    assert result["observed"]["interest_non_null_rows"] == 1


def test_output_is_restricted_to_basis_out(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Output must be under"):
        AUDIT._validated_out(tmp_path / "audit.json")
