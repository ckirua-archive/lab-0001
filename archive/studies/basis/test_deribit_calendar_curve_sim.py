from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "calendar_curve", Path(__file__).with_name("deribit_calendar_curve_sim.py")
)
assert SPEC and SPEC.loader
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)


def bucket(decision: int, carries: list[float], expiries: list[int] | None = None) -> list[dict[str, object]]:
    spot_mid = 100_000.0
    rows: list[dict[str, object]] = [{
        "decision_ms": decision,
        "instrument_key": study.SPOT_KEY,
        "received_at_ms": decision - 100,
        "bid": spot_mid - 1.0,
        "ask": spot_mid + 1.0,
        "bid_size": 2.0,
        "ask_size": 2.0,
        "lifecycle_state": "",
    }]
    if expiries is None:
        expiries = [decision + int(study.YEAR_MS * tau) for tau in (0.05, 0.10, 0.20, 0.40)]
    for index, (carry, expiry) in enumerate(zip(carries, expiries), 1):
        tau = (expiry - decision) / study.YEAR_MS
        mid = spot_mid * math.exp(carry * tau)
        rows.append({
            "decision_ms": decision,
            "instrument_key": f"future:BTC_USDC-{index}JAN30",
            "received_at_ms": decision - 100 - index,
            "bid": mid - 1.0,
            "ask": mid + 1.0,
            "bid_size": 1.0,
            "ask_size": 1.0,
            "expiry_ms": expiry,
            "lifecycle_state": "open",
        })
    return rows


def test_curve_residual_is_leave_one_maturity_out() -> None:
    decision = 1_000_000_000
    signals = study.construct_curve_signals(pd.DataFrame(bucket(decision, [0.10, 0.10, 0.10, 0.30])))

    outlier = signals[signals.instrument_key.eq("future:BTC_USDC-4JAN30")].iloc[0]
    assert len(signals) == 4
    assert outlier.loo_peer_count == 3
    assert outlier.loo_residual > 0.15
    assert outlier.residual_rank == 4
    assert sorted(signals.maturity_rank.tolist()) == [1, 2, 3, 4]


def test_targets_are_exact_and_do_not_use_later_buckets() -> None:
    decision = 2_000_000_000
    carries = [0.02, 0.08, 0.14, 0.45]
    frame = pd.DataFrame(
        bucket(decision, carries)
        + bucket(decision + 1_000, [0.04, 0.09, 0.13, 0.30])
        + bucket(decision + 1_001, [0.90, -0.40, 0.80, -0.30])
    )
    signals = study.construct_curve_signals(frame)
    pairs = study.candidate_pairs(signals)
    entry_pair = pairs[pairs.decision_ms.eq(decision)]
    assert len(entry_pair) == 1

    markout = study.evaluate_markouts(signals, entry_pair, {"strict": 1_000})
    assert len(markout) == 1
    assert int(markout.iloc[0].target_ms) == decision + 1_000

    altered = signals.copy()
    altered.loc[altered.decision_ms.eq(decision + 1_001), "loo_residual"] = 1_000_000.0
    repeated = study.evaluate_markouts(altered, entry_pair, {"strict": 1_000})
    pd.testing.assert_frame_equal(markout, repeated)
    assert study.evaluate_markouts(signals, entry_pair, {"missing": 999}).empty


def test_expiry_at_decision_is_excluded_before_curve_fit() -> None:
    decision = 3_000_000_000
    expiries = [
        decision,
        decision + int(0.10 * study.YEAR_MS),
        decision + int(0.20 * study.YEAR_MS),
        decision + int(0.40 * study.YEAR_MS),
    ]
    signals = study.construct_curve_signals(
        pd.DataFrame(bucket(decision, [0.01, 0.08, 0.12, 0.20], expiries))
    )

    assert len(signals) == 3
    assert "future:BTC_USDC-1JAN30" not in set(signals.instrument_key)
    assert (signals.expiry_ms > signals.decision_ms).all()


def test_current_snapshot_multiplier_sizing_fails_closed() -> None:
    current = {
        "contract_orientation": "linear",
        "contract_size": 0.0001,
        "contract_size_unit": "BTC",
        "quantity_unit": "BTC",
        "amount_unit": "BTC",
        "fees": {"taker_commission": 0.0005},
        "provenance": {
            "captured_at": "2026-08-10T13:27:36Z",
            "historical_validity": "not_asserted",
        },
    }
    multiplier, fee, reason = study.verified_linear_metadata(current, 1_786_300_000_000)

    assert multiplier == 0.0
    assert fee == 0.0
    assert reason == "metadata historical validity is not asserted"


def test_even_asserted_metadata_captured_later_fails_closed() -> None:
    spec = {
        "contract_orientation": "linear",
        "contract_size": 0.0001,
        "contract_size_unit": "BTC",
        "quantity_unit": "contracts",
        "fees": {"taker_commission": 0.0005},
        "provenance": {
            "captured_at": "2030-01-01T00:00:00Z",
            "historical_validity": "asserted_at_decision",
        },
    }
    assert study.verified_linear_metadata(spec, 1_786_300_000_000)[2] == "metadata was captured after the decision"


def test_closed_lifecycle_state_is_excluded_from_curve() -> None:
    decision = 4_000_000_000
    frame = pd.DataFrame(bucket(decision, [0.02, 0.08, 0.14, 0.45]))
    frame.loc[frame.instrument_key.eq("future:BTC_USDC-2JAN30"), "lifecycle_state"] = "closed"

    signals = study.construct_curve_signals(frame)

    assert len(signals) == 3
    assert "future:BTC_USDC-2JAN30" not in set(signals.instrument_key)


def test_executable_pair_endpoint_needs_only_its_two_exact_target_books() -> None:
    decision = 5_000_000_000
    target = decision + 1_000
    entry_quotes = pd.DataFrame(bucket(decision, [0.02, 0.08, 0.14, 0.45]))
    signals = study.construct_curve_signals(entry_quotes)
    pair = study.candidate_pairs(signals)
    assert len(pair) == 1
    selected = pair.iloc[0]
    endpoint_quotes = pd.DataFrame([
        {
            "decision_ms": target,
            "instrument_key": selected.cheap_future,
            "received_at_ms": target - 101,
            "bid": float(selected.cheap_entry_ask) + 2.0,
            "ask": float(selected.cheap_entry_ask) + 3.0,
            "bid_size": 1.0,
            "ask_size": 1.0,
            "lifecycle_state": "open",
        },
        {
            "decision_ms": target,
            "instrument_key": selected.rich_future,
            "received_at_ms": target - 100,
            "bid": float(selected.rich_entry_bid) - 3.0,
            "ask": float(selected.rich_entry_bid) - 2.0,
            "bid_size": 1.0,
            "ask_size": 1.0,
            "lifecycle_state": "open",
        },
    ])

    markout = study.evaluate_markouts(
        signals, pair, {"strict": 1_000}, endpoint_quotes=endpoint_quotes
    )

    assert len(markout) == 1
    assert markout.iloc[0].target_ms == target
    assert pd.isna(markout.iloc[0].target_residual_spread)
    assert pd.isna(markout.iloc[0].residual_convergence)
    assert math.isfinite(float(markout.iloc[0].gross_executable_markout_bps))


def test_summary_separates_possible_combinations_from_tested_min_max_pair(
    tmp_path: Path,
) -> None:
    decision = 6_000_000_000
    frame = pd.DataFrame(bucket(decision, [0.02, 0.08, 0.14, 0.45]))

    report = study.build_report(
        frame, decision + study.BUCKET_MS, tmp_path / "missing-specs.json"
    )

    assert report["summary"]["cross_sectional_pair_combinations_possible"] == 6
    assert report["summary"]["cross_sectional_pairs_evaluated"] == 1
    assert report["summary"]["candidate_pairs_evaluated"] == 1
