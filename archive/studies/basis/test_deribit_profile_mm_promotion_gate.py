from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "profile_mm_promotion_gate",
    Path(__file__).with_name("deribit_profile_mm_promotion_gate.py"),
)
assert SPEC and SPEC.loader
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)


def complete_evidence() -> dict[str, bool]:
    return {
        "chronological_inputs": True,
        "own_order_lifecycle_complete": True,
        "l2_queue_cancel_calibration": True,
        "partial_fills": True,
        "verified_fees": True,
        "calibrated_latency": True,
        "observed_inventory_liquidation": True,
        "reconciled_ledger": True,
    }


def zero_risk_counters() -> dict[str, int]:
    return {
        "hard_cap_breaches": 0,
        "unknown_terminal_order_states": 0,
        "unresolved_eligible_sequence_gaps": 0,
    }


def test_missing_evidence_fails_closed_with_unavailable_actual_fill_pnl() -> None:
    report = study.evaluate_promotion_gate({}, {})

    assert report["gate_status"] == "failed"
    assert report["actual_fill_pnl_status"] == "unavailable"
    assert report["promotion_status"] == "no_promotion"
    assert "chronological_inputs_missing_or_unverified" in report["failure_reasons"]
    assert "hard_cap_breaches_nonzero_or_unavailable" in report["failure_reasons"]


def test_complete_evidence_passes_abstract_gate_without_fabricating_pnl() -> None:
    report = study.evaluate_promotion_gate(complete_evidence(), zero_risk_counters())

    assert report["gate_status"] == "passed"
    assert report["failure_reasons"] == []
    assert report["actual_fill_pnl_status"] == "unavailable"
    assert report["promotion_status"] == "no_promotion"


def test_multiple_failure_inputs_return_deduplicated_reasons() -> None:
    report = study.evaluate_promotion_gate(
        {"chronological_inputs": False},
        {"hard_cap_breaches": 1},
    )

    reasons = report["failure_reasons"]
    assert report["gate_status"] == "failed"
    assert len(reasons) == len(set(reasons))
    assert reasons.count("chronological_inputs_missing_or_unverified") == 1
    assert reasons.count("hard_cap_breaches_nonzero_or_unavailable") == 1


def test_nonzero_hard_cap_breach_fails_gate() -> None:
    risk = zero_risk_counters()
    risk["hard_cap_breaches"] = 1

    report = study.evaluate_promotion_gate(complete_evidence(), risk)

    assert report["gate_status"] == "failed"
    assert report["failure_reasons"] == ["hard_cap_breaches_nonzero_or_unavailable"]
    assert report["actual_fill_pnl_status"] == "unavailable"
