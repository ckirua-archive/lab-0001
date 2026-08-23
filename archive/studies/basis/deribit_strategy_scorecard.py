#!/usr/bin/env python3
"""Aggregate Deribit BTC research into a conservative strategy scorecard.

The ranking answers which hypothesis is most scientifically actionable next.  It
is deliberately not a profitability ranking.  Binance data is reference-only
and can never supply an execution or hedge leg.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

DEFAULT_INPUT_DIR = Path(__file__).with_name("out")
DEFAULT_OUTPUT = DEFAULT_INPUT_DIR / "deribit_strategy_scorecard.json"

# Every report is required: the first eight are the named research outputs and
# the last two are the earlier baselines used to keep the ranking anchored.
ARTIFACT_FILES: dict[str, str] = {
    "instrument_specs": "deribit_instrument_specs.json",
    "feed_funding_audit": "deribit_feed_funding_audit.json",
    "calendar_curve": "deribit_calendar_curve_sim.json",
    "walkforward_curve_replay": "deribit_walkforward_curve_replay.json",
    "cash_carry": "deribit_cash_carry_sim.json",
    "perpetual_basis": "deribit_perpetual_basis_sim.json",
    "paired_execution": "deribit_paired_execution_sim.json",
    "binance_reference": "binance_conditioned_basis_study.json",
    "passive_mm_baseline": "deribit_mm_replay.json",
    "basis_baseline": "deribit_btc_basis_study.json",
}

# Paths are intentionally limited to fields consumed by this aggregator.  A
# report that silently changes one of these contracts must fail rather than
# produce a plausible-looking scorecard from incomplete evidence.
REQUIRED_KEYS: dict[str, tuple[tuple[str, ...], ...]] = {
    "instrument_specs": (
        ("coverage", "instrument_count"),
        ("method", "captured_at"),
        ("normalized_instruments",),
    ),
    "feed_funding_audit": (
        ("funding_perpetuals_and_indexes", "funding_usability", "classification"),
        ("funding_perpetuals_and_indexes", "funding_usability", "usable_for_funding_cash_pnl"),
        ("summary", "same_quote_curve_overlap_quote_days"),
        ("summary", "same_quote_spot_dated_future_overlap_instrument_days"),
    ),
    "calendar_curve": (
        ("coverage", "curve_buckets"),
        ("summary", "candidate_pairs"),
        ("summary", "no_pnl_reason"),
        ("summary", "trade_pnl_status"),
    ),
    "walkforward_curve_replay": (
        ("coverage", "walk_forward_folds"),
        ("summary", "decision"),
        ("summary", "trade_pnl_status"),
        ("summary", "pnl_blockers"),
        ("summary", "no_promotion"),
    ),
    "cash_carry": (
        ("results", "realized_historical_trade_and_equity_summary", "availability"),
        ("results", "realized_historical_trade_and_equity_summary", "equity_curve"),
        ("summary", "eligible_aligned_size_observations"),
        ("summary", "hold_to_near_expiry_status"),
    ),
    "perpetual_basis": (
        ("results", "evidence_class"),
        ("results", "funding_audit", "usable_for_funding_cash_pnl"),
        ("results", "sizing_assessment", "historical_multiplier_verified"),
        ("summary", "deployable_recommendation"),
    ),
    "paired_execution": (
        ("coverage", "replayed_opportunities"),
        ("summary", "promotion_status"),
        ("summary", "total_modeled_first_leg_fills_across_sensitivities"),
        ("summary", "total_complete_hedges_across_sensitivities"),
    ),
    "binance_reference": (
        ("coverage", "holdout_decision_rows"),
        ("summary", "binance_feature_conclusion", "decision"),
        ("summary", "binance_feature_conclusion", "available_comparisons"),
    ),
    "passive_mm_baseline": (
        ("coverage", "instrument"),
        ("scenarios",),
        ("summary", "all_results_are_modeled_sensitivity_fills"),
    ),
    "basis_baseline": (
        ("summary", "trades"),
        ("trades",),
        ("universe",),
    ),
}

ACTIONABILITY_ORDER = {
    "falsifiable_now": 4,
    "bounded_counterfactual": 3,
    "diagnostic_ablation": 2,
    "blocked_pending_semantics": 1,
}
DIMENSION_ORDER: dict[str, dict[str, int]] = {
    "data_readiness": {
        "diagnostic_ready": 3,
        "partial": 2,
        "reference_only": 1,
        "blocked": 0,
    },
    "signal_evidence": {
        "chronological_holdout_diagnostic": 3,
        "observed_diagnostic": 2,
        "raw_price_diagnostic": 1,
        "none": 0,
    },
    "execution_evidence": {
        "two_sided_executable_markout": 3,
        "modeled_fill_and_hedge_sensitivity": 2,
        "modeled_fill_sensitivity": 1,
        "none": 0,
    },
    "cost_completeness": {
        "entry_exit_sensitivity": 2,
        "partial": 1,
        "unavailable": 0,
        "not_applicable": 0,
    },
    "risk_completeness": {
        "partial_sensitivity": 2,
        "incomplete": 1,
        "unavailable": 0,
        "not_applicable": 0,
    },
    "deployability": {
        "deployable": 1,
        "not_deployable": 0,
        "reference_only": 0,
    },
}


class ArtifactValidationError(ValueError):
    """A required report or report key is missing or malformed."""


def _path_text(parts: Sequence[str]) -> str:
    return ".".join(parts)


def require_path(report: Mapping[str, Any], parts: Sequence[str], artifact: str) -> Any:
    """Return a nested required value, distinguishing absent keys from null values."""
    current: Any = report
    traversed: list[str] = []
    for part in parts:
        traversed.append(part)
        if not isinstance(current, Mapping):
            parent = _path_text(traversed[:-1]) or "<root>"
            raise ArtifactValidationError(
                f"{artifact}: expected object at {parent} while reading {_path_text(parts)}"
            )
        if part not in current:
            raise ArtifactValidationError(
                f"{artifact}: missing required key {_path_text(parts)}"
            )
        current = current[part]
    return current


def _validate_walkforward_curve_replay(report: Mapping[str, Any]) -> None:
    """Fail closed unless the required rank-one replay records its blocked result."""
    source = ARTIFACT_FILES["walkforward_curve_replay"]
    fold_count = report["coverage"]["walk_forward_folds"]
    if not isinstance(fold_count, int) or isinstance(fold_count, bool) or fold_count != 0:
        raise ArtifactValidationError(
            f"{source}: coverage.walk_forward_folds must be the observed zero-fold result"
        )

    summary = report["summary"]
    if summary["decision"] != "blocked":
        raise ArtifactValidationError(
            f"{source}: summary.decision must be 'blocked' for the required rank-one replay"
        )
    if summary["trade_pnl_status"] != "unavailable":
        raise ArtifactValidationError(
            f"{source}: summary.trade_pnl_status must be 'unavailable' for the blocked replay"
        )
    blockers = summary["pnl_blockers"]
    if (
        not isinstance(blockers, list)
        or not blockers
        or any(not isinstance(blocker, str) or not blocker for blocker in blockers)
    ):
        raise ArtifactValidationError(
            f"{source}: summary.pnl_blockers must be a non-empty array of strings"
        )
    if summary["no_promotion"] is not True:
        raise ArtifactValidationError(
            f"{source}: summary.no_promotion must be true for the blocked replay"
        )


def validate_artifacts(artifacts: Mapping[str, Any]) -> None:
    """Validate the report set and all fields used to construct the scorecard."""
    for artifact, required_paths in REQUIRED_KEYS.items():
        if artifact not in artifacts:
            raise ArtifactValidationError(
                f"missing required artifact {ARTIFACT_FILES[artifact]}"
            )
        report = artifacts[artifact]
        if not isinstance(report, Mapping):
            raise ArtifactValidationError(
                f"{ARTIFACT_FILES[artifact]}: expected top-level JSON object"
            )
        for path in required_paths:
            require_path(report, path, ARTIFACT_FILES[artifact])
    _validate_walkforward_curve_replay(artifacts["walkforward_curve_replay"])


def load_artifacts(input_dir: Path = DEFAULT_INPUT_DIR) -> dict[str, Any]:
    """Load and validate all source artifacts from ``input_dir``."""
    reports: dict[str, Any] = {}
    for artifact, filename in ARTIFACT_FILES.items():
        path = input_dir / filename
        if not path.is_file():
            raise ArtifactValidationError(f"missing required artifact {path}")
        try:
            reports[artifact] = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ArtifactValidationError(f"{path}: invalid JSON: {exc.msg}") from exc
    validate_artifacts(reports)
    return reports


def _observed(source: str, metric: str, value: Any, evidence_class: str) -> dict[str, Any]:
    return {
        "evidence_class": evidence_class,
        "metric": metric,
        "source": source,
        "value": value,
    }


def _pnl_unavailable(source: str, reason: str) -> dict[str, Any]:
    # Null is semantically important: an unavailable PnL is never represented as
    # zero, even when the source report has zero eligible or realized trades.
    return {"reason": reason, "source": source, "status": "unavailable", "value": None}


def _contract_provenance(specs: Mapping[str, Any]) -> dict[str, Any]:
    instruments = specs["normalized_instruments"]
    if not isinstance(instruments, list):
        raise ArtifactValidationError(
            "deribit_instrument_specs.json: normalized_instruments must be an array"
        )
    validities = sorted({
        item.get("provenance", {}).get("historical_validity")
        for item in instruments
        if isinstance(item, Mapping)
        and isinstance(item.get("provenance"), Mapping)
        and item.get("provenance", {}).get("historical_validity") is not None
    })
    # The named artifact is a current snapshot.  Even an empty validity set cannot
    # be promoted to verified historical provenance.
    verified = bool(validities) and all(value == "asserted" for value in validities)
    return {
        "captured_at": specs["method"]["captured_at"],
        "historical_validity_values": validities,
        "source": ARTIFACT_FILES["instrument_specs"],
        "status": "verified" if verified else "unavailable_for_historical_decisions",
    }


def _mm_fill_count(mm_report: Mapping[str, Any]) -> int:
    scenarios = mm_report["scenarios"]
    if not isinstance(scenarios, list):
        raise ArtifactValidationError("deribit_mm_replay.json: scenarios must be an array")
    total = 0
    for index, scenario in enumerate(scenarios):
        if not isinstance(scenario, Mapping):
            raise ArtifactValidationError(
                f"deribit_mm_replay.json: scenarios[{index}] must be an object"
            )
        summary = scenario.get("summary")
        if not isinstance(summary, Mapping) or "modeled_fills" not in summary:
            raise ArtifactValidationError(
                f"deribit_mm_replay.json: missing required key scenarios[{index}].summary.modeled_fills"
            )
        value = summary["modeled_fills"]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ArtifactValidationError(
                f"deribit_mm_replay.json: scenarios[{index}].summary.modeled_fills must be a non-negative integer"
            )
        total += value
    return total


def _readiness(
    data: str,
    signal: str,
    execution: str,
    costs: str,
    risk: str,
    deployability: str = "not_deployable",
) -> dict[str, str]:
    return {
        "cost_completeness": costs,
        "data_readiness": data,
        "deployability": deployability,
        "execution_evidence": execution,
        "risk_completeness": risk,
        "signal_evidence": signal,
    }


def _enforce_promotion(row: dict[str, Any]) -> dict[str, Any]:
    """Fail closed on the two non-negotiable deployment prerequisites."""
    pnl_available = row["pnl_evidence"].get("status") == "available"
    provenance_verified = row["contract_provenance"].get("status") == "verified"
    if not (pnl_available and provenance_verified):
        if row["readiness"]["deployability"] == "deployable" or row["promotion_state"] == "deployable":
            row["blockers"].append(
                "Deployment is prohibited unless both PnL and historical contract provenance are available."
            )
        row["readiness"]["deployability"] = "not_deployable"
        row["promotion_state"] = "research_only"
    return row


def _rank_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    readiness = row["readiness"]
    return (
        -ACTIONABILITY_ORDER[row["scientific_actionability"]],
        -DIMENSION_ORDER["data_readiness"][readiness["data_readiness"]],
        -DIMENSION_ORDER["signal_evidence"][readiness["signal_evidence"]],
        -DIMENSION_ORDER["execution_evidence"][readiness["execution_evidence"]],
        -DIMENSION_ORDER["cost_completeness"][readiness["cost_completeness"]],
        -DIMENSION_ORDER["risk_completeness"][readiness["risk_completeness"]],
        -DIMENSION_ORDER["deployability"][readiness["deployability"]],
        str(row["strategy_id"]),
    )


def rank_strategy_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rank by scientific actionability, using strategy id as the tie-breaker."""
    ranked = [deepcopy(dict(row)) for row in rows]
    for row in ranked:
        actionability = row.get("scientific_actionability")
        if actionability not in ACTIONABILITY_ORDER:
            raise ValueError(f"unknown scientific_actionability: {actionability!r}")
        readiness = row.get("readiness")
        if not isinstance(readiness, Mapping):
            raise ValueError(f"{row.get('strategy_id')}: readiness must be an object")
        for dimension, statuses in DIMENSION_ORDER.items():
            status = readiness.get(dimension)
            if status not in statuses:
                raise ValueError(
                    f"{row.get('strategy_id')}: unknown {dimension} status {status!r}"
                )
    ranked.sort(key=_rank_key)
    for rank, row in enumerate(ranked, start=1):
        row["research_rank"] = rank
    return ranked


def build_scorecard(artifacts: Mapping[str, Any]) -> dict[str, Any]:
    """Build a deterministic scorecard without creating numeric PnL claims."""
    validate_artifacts(artifacts)
    specs = artifacts["instrument_specs"]
    audit = artifacts["feed_funding_audit"]
    curve = artifacts["calendar_curve"]
    replay = artifacts["walkforward_curve_replay"]
    cash = artifacts["cash_carry"]
    perp = artifacts["perpetual_basis"]
    paired = artifacts["paired_execution"]
    binance = artifacts["binance_reference"]
    mm = artifacts["passive_mm_baseline"]
    baseline = artifacts["basis_baseline"]
    provenance = _contract_provenance(specs)

    curve_summary = curve["summary"]
    replay_summary = replay["summary"]
    cash_summary = cash["summary"]
    cash_realized = cash["results"]["realized_historical_trade_and_equity_summary"]
    perp_results = perp["results"]
    paired_summary = paired["summary"]
    binance_conclusion = binance["summary"]["binance_feature_conclusion"]
    funding = audit["funding_perpetuals_and_indexes"]["funding_usability"]

    rows: list[dict[str, Any]] = [
        {
            "strategy_id": "calendar_curve_relative_value",
            "strategy": "Calendar curve relative value",
            "scientific_actionability": "falsifiable_now",
            "readiness": _readiness(
                "diagnostic_ready", "chronological_holdout_diagnostic",
                "two_sided_executable_markout", "entry_exit_sensitivity", "incomplete",
            ),
            "observed_evidence": [
                _observed(ARTIFACT_FILES["calendar_curve"], "curve_buckets", curve["coverage"]["curve_buckets"], "coverage"),
                _observed(ARTIFACT_FILES["calendar_curve"], "candidate_pairs", curve_summary["candidate_pairs"], "diagnostic_signal"),
                _observed(ARTIFACT_FILES["feed_funding_audit"], "same_quote_curve_overlap_quote_days", audit["summary"]["same_quote_curve_overlap_quote_days"], "coverage"),
                _observed(ARTIFACT_FILES["walkforward_curve_replay"], "rank_one_walk_forward_decision", replay_summary["decision"], "rank_one_falsification"),
                _observed(ARTIFACT_FILES["walkforward_curve_replay"], "rank_one_walk_forward_folds", replay["coverage"]["walk_forward_folds"], "rank_one_falsification"),
                _observed(ARTIFACT_FILES["walkforward_curve_replay"], "rank_one_trade_pnl_status", replay_summary["trade_pnl_status"], "rank_one_falsification"),
                _observed(ARTIFACT_FILES["walkforward_curve_replay"], "rank_one_pnl_blockers", replay_summary["pnl_blockers"], "rank_one_falsification"),
                _observed(ARTIFACT_FILES["walkforward_curve_replay"], "rank_one_no_promotion", replay_summary["no_promotion"], "rank_one_falsification"),
            ],
            "pnl_evidence": _pnl_unavailable(ARTIFACT_FILES["calendar_curve"], curve_summary["no_pnl_reason"]),
            "contract_provenance": deepcopy(provenance),
            "blockers": [
                "The rank-one replay is blocked: current data cannot form a required purged 24h-horizon walk-forward fold; a longer capture window is required before folds can be evaluated.",
                "Point-in-time multipliers, amount units, and fees are not verified for historical decisions.",
                "Historical combo books are absent; separate-leg latency and margin risk remain incomplete.",
            ],
            "next_falsification_experiment": "Run purged walk-forward curve residual replay with frozen thresholds, exact two-leg executable endpoints, verified point-in-time contracts, full fees, and worst credible legging; reject if any major maturity/liquidity regime has non-positive net convergence.",
            "promotion_state": "research_only",
        },
        {
            "strategy_id": "spot_dated_cash_carry",
            "strategy": "Spot-dated cash carry",
            "scientific_actionability": "falsifiable_now",
            "readiness": _readiness(
                "diagnostic_ready", "raw_price_diagnostic", "modeled_fill_and_hedge_sensitivity",
                "partial", "incomplete",
            ),
            "observed_evidence": [
                _observed(ARTIFACT_FILES["cash_carry"], "eligible_aligned_size_observations", cash_summary["eligible_aligned_size_observations"], "coverage"),
                _observed(ARTIFACT_FILES["feed_funding_audit"], "same_quote_spot_dated_future_overlap_instrument_days", audit["summary"]["same_quote_spot_dated_future_overlap_instrument_days"], "coverage"),
                _observed(ARTIFACT_FILES["cash_carry"], "hold_to_near_expiry_status", cash_summary["hold_to_near_expiry_status"], "availability"),
            ],
            "pnl_evidence": _pnl_unavailable(
                ARTIFACT_FILES["cash_carry"],
                cash_realized.get("reason", "Historical trade and equity PnL are unavailable."),
            ),
            "contract_provenance": deepcopy(provenance),
            "blockers": [
                "Spot quantity units and historical future sizing/fees are not verified.",
                "Delivery cash-flow linkage, settlement charges, financing, margin, and reverse-carry borrow are unavailable.",
            ],
            "next_falsification_experiment": "Persist point-in-time spot/future units and fees, then replay all-taker entry through verified delivery with actual settlement linkage, financing, and margin; reject if worst-case post-cost carry is non-positive.",
            "promotion_state": "research_only",
        },
        {
            "strategy_id": "simple_passive_spot_mm_baseline",
            "strategy": "Simple passive spot market-making baseline",
            "scientific_actionability": "bounded_counterfactual",
            "readiness": _readiness(
                "diagnostic_ready", "observed_diagnostic", "modeled_fill_sensitivity",
                "unavailable", "partial_sensitivity",
            ),
            "observed_evidence": [
                _observed(ARTIFACT_FILES["passive_mm_baseline"], "instrument", mm["coverage"]["instrument"], "scope"),
                _observed(ARTIFACT_FILES["passive_mm_baseline"], "modeled_fills_across_queue_sensitivities", _mm_fill_count(mm), "modeled_fill_sensitivity"),
                _observed(ARTIFACT_FILES["basis_baseline"], "baseline_realized_trade_count", baseline["summary"]["trades"], "baseline_coverage_not_profitability"),
            ],
            "pnl_evidence": _pnl_unavailable(
                ARTIFACT_FILES["passive_mm_baseline"],
                "Modeled queue-consumption fills and executable markouts omit fees and are not realized strategy PnL.",
            ),
            "contract_provenance": deepcopy(provenance),
            "blockers": [
                "Own queue position, acknowledgements, rejects, cancels, partial fills, and actual latency are unobserved.",
                "Fees and complete inventory liquidation accounting are absent.",
            ],
            "next_falsification_experiment": "Collect own-order lifecycle data and compare the same inventory-gated passive policy with a no-quote baseline under actual fills, fees, and executable liquidation; reject unless the worst credible queue regime has positive post-fee markout and bounded inventory tails.",
            "promotion_state": "research_only",
        },
        {
            "strategy_id": "maker_first_paired_execution",
            "strategy": "Maker-first paired execution",
            "scientific_actionability": "bounded_counterfactual",
            "readiness": _readiness(
                "partial", "observed_diagnostic", "modeled_fill_and_hedge_sensitivity",
                "partial", "partial_sensitivity",
            ),
            "observed_evidence": [
                _observed(ARTIFACT_FILES["paired_execution"], "replayed_opportunities", paired["coverage"]["replayed_opportunities"], "coverage"),
                _observed(ARTIFACT_FILES["paired_execution"], "modeled_first_leg_fills", paired_summary["total_modeled_first_leg_fills_across_sensitivities"], "modeled_fill_sensitivity"),
                _observed(ARTIFACT_FILES["paired_execution"], "complete_hedges", paired_summary["total_complete_hedges_across_sensitivities"], "modeled_hedge_sensitivity"),
            ],
            "pnl_evidence": _pnl_unavailable(
                ARTIFACT_FILES["paired_execution"],
                "Replay opportunities predate current sizing/fee metadata and modeled first-leg fills are counterfactual sensitivities.",
            ),
            "contract_provenance": deepcopy(provenance),
            "blockers": [
                "First-leg queue fill and hedge latency are sensitivities, not calibrated execution evidence.",
                "Historical sizing/fees, own-order events, unmatched liquidation, and complete margin risk are unavailable.",
            ],
            "next_falsification_experiment": "Replay captured own post-only acknowledgements and partial fills with measured hedge latency, point-in-time contracts, realized role fees, and forced unmatched liquidation; reject if maker-first does not beat identical all-taker signals in every conservative latency regime.",
            "promotion_state": "research_only",
        },
        {
            "strategy_id": "binance_reference_ablation",
            "strategy": "Binance delayed-reference ablation",
            "scientific_actionability": "diagnostic_ablation",
            "readiness": _readiness(
                "reference_only", "chronological_holdout_diagnostic", "none",
                "not_applicable", "not_applicable", "reference_only",
            ),
            "observed_evidence": [
                _observed(ARTIFACT_FILES["binance_reference"], "holdout_decision_rows", binance["coverage"]["holdout_decision_rows"], "coverage"),
                _observed(ARTIFACT_FILES["binance_reference"], "available_ablation_comparisons", binance_conclusion["available_comparisons"], "diagnostic_signal"),
                _observed(ARTIFACT_FILES["binance_reference"], "feature_decision", binance_conclusion["decision"], "diagnostic_signal"),
            ],
            "pnl_evidence": _pnl_unavailable(
                ARTIFACT_FILES["binance_reference"],
                "The ablation measures delayed-reference predictiveness only and contains no strategy PnL.",
            ),
            "contract_provenance": deepcopy(provenance),
            "blockers": [
                "Binance Vision trades are delayed reference data, not executable BBO or contemporaneous hedge data.",
                "The conservative holdout consistency rule does not retain the tested Binance features.",
            ],
            "next_falsification_experiment": "Repeat the strictly completed-bar, backward-only ablation across multiple regimes; retain a feature only if it consistently improves Deribit filled-order executable markouts, never as a Binance execution or hedge input.",
            "promotion_state": "reference_only",
        },
        {
            "strategy_id": "perpetual_funding_basis",
            "strategy": "Perpetual funding basis",
            "scientific_actionability": "blocked_pending_semantics",
            "readiness": _readiness(
                "blocked", "observed_diagnostic", "none", "unavailable", "unavailable",
            ),
            "observed_evidence": [
                _observed(ARTIFACT_FILES["perpetual_basis"], "evidence_class", perp_results["evidence_class"], "diagnostic_signal"),
                _observed(ARTIFACT_FILES["feed_funding_audit"], "funding_classification", funding["classification"], "semantic_audit"),
                _observed(ARTIFACT_FILES["feed_funding_audit"], "funding_cash_pnl_usable", funding["usable_for_funding_cash_pnl"], "semantic_audit"),
            ],
            "pnl_evidence": _pnl_unavailable(
                ARTIFACT_FILES["perpetual_basis"],
                "Funding rate units, cadence, accrual, notional, settlement conversion, and payment events are not verified.",
            ),
            "contract_provenance": deepcopy(provenance),
            "blockers": [
                "Stored funding is an uninterpreted numeric feature and cannot be accrued as cash.",
                "Historical leg sizing, fees, margin, liquidation, collateral yield, and spot borrow are unavailable.",
            ],
            "next_falsification_experiment": "Persist and reconcile official funding intervals, units, realized payment ledger, point-in-time contracts, positions, margin, and cash settlement; only then replay exact cash accrual and reject if carry fails full-cost and funding-reversal stress.",
            "promotion_state": "research_only",
        },
    ]

    rows = [_enforce_promotion(row) for row in rows]
    ranked = rank_strategy_rows(rows)
    deployable = [row for row in ranked if row["readiness"]["deployability"] == "deployable"]
    best = ranked[0]
    return {
        "artifact_schema_version": 1,
        "ranking_basis": {
            "description": "Scientific actionability: ability to run the next conservative falsification experiment with observed Deribit evidence.",
            "dimensions_in_priority_order": [
                "scientific_actionability", "data_readiness", "signal_evidence",
                "execution_evidence", "cost_completeness", "risk_completeness",
                "deployability",
            ],
            "profitability_used_for_ranking": False,
            "tie_breaker": "strategy_id ascending",
        },
        "source_artifacts": [ARTIFACT_FILES[key] for key in ARTIFACT_FILES],
        "strategies": ranked,
        "summary": {
            "any_deployable_strategy": bool(deployable),
            "best_research_candidate": best["strategy_id"],
            "best_research_candidate_reason": "Calendar curve relative value has point-in-time signal construction and two-sided executable markout diagnostics, so verified contracts and full cost/legging stress can directly falsify it next.",
            "deployable_strategy_count": len(deployable),
            "deployable_strategy_exists_statement": "No deployable strategy exists in the current evidence set." if not deployable else "At least one strategy satisfies every deployment prerequisite.",
            "strategy_count": len(ranked),
        },
    }


def write_scorecard(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    report = build_scorecard(load_artifacts(input_dir))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = write_scorecard(args.input_dir, args.output)
    summary = report["summary"]
    print(json.dumps({
        "any_deployable_strategy": summary["any_deployable_strategy"],
        "best_research_candidate": summary["best_research_candidate"],
        "output": str(args.output),
        "strategy_count": summary["strategy_count"],
    }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
