"""Fail-closed promotion evidence gate for the Deribit profile-MM study.

The study's simulated fills and markouts are sensitivities, not realised PnL.
Consequently this gate can report complete evidence, but it never promotes the
policy without an explicit subsequent live-governance decision.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any


_REQUIRED_EVIDENCE: tuple[tuple[str, str], ...] = (
    ("chronological_inputs", "chronological_inputs_missing_or_unverified"),
    (
        "own_order_lifecycle_complete",
        "own_order_lifecycle_missing_or_unverified",
    ),
    (
        "l2_queue_cancel_calibration",
        "l2_queue_cancel_calibration_missing_or_unverified",
    ),
    ("partial_fills", "partial_fills_missing_or_unverified"),
    ("verified_fees", "verified_fees_missing_or_unverified"),
    ("calibrated_latency", "calibrated_latency_missing_or_unverified"),
    (
        "observed_inventory_liquidation",
        "observed_inventory_liquidation_missing_or_unverified",
    ),
    ("reconciled_ledger", "reconciled_ledger_missing_or_unverified"),
)

_REQUIRED_ZERO_RISK_COUNTERS: tuple[tuple[str, str], ...] = (
    ("hard_cap_breaches", "hard_cap_breaches_nonzero_or_unavailable"),
    (
        "unknown_terminal_order_states",
        "unknown_terminal_order_states_nonzero_or_unavailable",
    ),
    (
        "unresolved_eligible_sequence_gaps",
        "unresolved_eligible_sequence_gaps_nonzero_or_unavailable",
    ),
)


def _is_confirmed(value: Any) -> bool:
    """Return whether an evidence assertion is explicitly verified."""

    return value is True


def _is_zero_counter(value: Any) -> bool:
    """Return whether a risk counter is a finite numeric zero."""

    if isinstance(value, bool):
        return False
    try:
        return isfinite(value) and value == 0
    except (TypeError, ValueError, OverflowError):
        return False


def _append_once(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def evaluate_promotion_gate(
    evidence: Mapping[str, Any], risk: Mapping[str, Any]
) -> dict[str, Any]:
    """Evaluate evidence completeness and risk counters without promoting.

    Every evidence assertion must be the literal ``True``.  Each required risk
    counter must be a finite numeric zero.  This intentionally treats absent,
    inferred, and malformed values as failures.  ``actual_fill_pnl_status`` is
    passed through unchanged when supplied and is explicitly ``"unavailable"``
    otherwise, because simulated fills and markouts are not actual-fill PnL.
    """

    reasons: list[str] = []
    evidence_values: Mapping[str, Any]
    risk_values: Mapping[str, Any]

    if isinstance(evidence, Mapping):
        evidence_values = evidence
    else:
        evidence_values = {}
        _append_once(reasons, "invalid_evidence_mapping")

    if isinstance(risk, Mapping):
        risk_values = risk
    else:
        risk_values = {}
        _append_once(reasons, "invalid_risk_mapping")

    for key, reason in _REQUIRED_EVIDENCE:
        if not _is_confirmed(evidence_values.get(key)):
            _append_once(reasons, reason)

    for key, reason in _REQUIRED_ZERO_RISK_COUNTERS:
        if not _is_zero_counter(risk_values.get(key)):
            _append_once(reasons, reason)

    gate_status = "passed" if not reasons else "failed"
    return {
        "gate_status": gate_status,
        "failure_reasons": reasons,
        "actual_fill_pnl_status": evidence_values.get(
            "actual_fill_pnl_status", "unavailable"
        ),
        # Promotion is deliberately unavailable for this sensitivity study,
        # including when its evidence-completeness checks pass.
        "promotion_status": "no_promotion",
    }
