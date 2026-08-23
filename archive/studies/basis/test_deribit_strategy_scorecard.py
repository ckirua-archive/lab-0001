from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "deribit_strategy_scorecard",
    Path(__file__).with_name("deribit_strategy_scorecard.py"),
)
assert SPEC and SPEC.loader
scorecard = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = scorecard
SPEC.loader.exec_module(scorecard)

OUT = Path(__file__).with_name("out")


def test_missing_artifact_and_required_key_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(scorecard.ArtifactValidationError, match="missing required artifact"):
        scorecard.load_artifacts(tmp_path)

    reports = scorecard.load_artifacts(OUT)
    broken = copy.deepcopy(reports)
    del broken["calendar_curve"]["summary"]["trade_pnl_status"]
    with pytest.raises(
        scorecard.ArtifactValidationError,
        match=r"deribit_calendar_curve_sim\.json: missing required key summary\.trade_pnl_status",
    ):
        scorecard.build_scorecard(broken)


def test_walkforward_replay_artifact_is_required_and_malformed_results_fail_closed() -> None:
    reports = scorecard.load_artifacts(OUT)
    missing = copy.deepcopy(reports)
    del missing["walkforward_curve_replay"]
    with pytest.raises(
        scorecard.ArtifactValidationError,
        match=r"missing required artifact deribit_walkforward_curve_replay\.json",
    ):
        scorecard.build_scorecard(missing)

    malformed = copy.deepcopy(reports)
    malformed["walkforward_curve_replay"]["summary"]["pnl_blockers"] = []
    with pytest.raises(
        scorecard.ArtifactValidationError,
        match=r"deribit_walkforward_curve_replay\.json: summary\.pnl_blockers must be a non-empty array of strings",
    ):
        scorecard.build_scorecard(malformed)


def test_calendar_curve_retains_unavailable_pnl_after_rank_one_replay_integration() -> None:
    reports = scorecard.load_artifacts(OUT)
    report = scorecard.build_scorecard(reports)
    calendar = next(
        row
        for row in report["strategies"]
        if row["strategy_id"] == "calendar_curve_relative_value"
    )
    replay = reports["walkforward_curve_replay"]
    replay_evidence = {
        item["metric"]: item["value"]
        for item in calendar["observed_evidence"]
        if item["source"] == "deribit_walkforward_curve_replay.json"
    }

    assert "deribit_walkforward_curve_replay.json" in report["source_artifacts"]
    assert replay_evidence == {
        "rank_one_walk_forward_decision": replay["summary"]["decision"],
        "rank_one_walk_forward_folds": replay["coverage"]["walk_forward_folds"],
        "rank_one_trade_pnl_status": replay["summary"]["trade_pnl_status"],
        "rank_one_pnl_blockers": replay["summary"]["pnl_blockers"],
        "rank_one_no_promotion": replay["summary"]["no_promotion"],
    }
    assert calendar["pnl_evidence"]["status"] == "unavailable"
    assert calendar["pnl_evidence"]["value"] is None
    assert calendar["promotion_state"] == "research_only"
    assert calendar["readiness"]["deployability"] == "not_deployable"
    assert any(
        "required purged 24h-horizon walk-forward fold" in blocker
        for blocker in calendar["blockers"]
    )
    assert report["strategies"][0]["strategy_id"] == "calendar_curve_relative_value"
    assert report["summary"]["any_deployable_strategy"] is False


def test_unavailable_pnl_is_not_converted_to_zero() -> None:
    reports = scorecard.load_artifacts(OUT)
    # The older baseline records zero trades/returns; that is absence of trades,
    # not evidence that unavailable strategy PnL equals zero.
    assert reports["basis_baseline"]["summary"]["trades"] == 0

    report = scorecard.build_scorecard(reports)
    for row in report["strategies"]:
        assert row["pnl_evidence"]["status"] == "unavailable"
        assert row["pnl_evidence"]["value"] is None
        assert row["readiness"]["deployability"] != "deployable"
    assert report["summary"]["any_deployable_strategy"] is False
    assert report["summary"]["deployable_strategy_count"] == 0


def _tied_row(strategy_id: str) -> dict[str, object]:
    return {
        "strategy_id": strategy_id,
        "scientific_actionability": "bounded_counterfactual",
        "readiness": {
            "cost_completeness": "partial",
            "data_readiness": "partial",
            "deployability": "not_deployable",
            "execution_evidence": "modeled_fill_sensitivity",
            "risk_completeness": "incomplete",
            "signal_evidence": "observed_diagnostic",
        },
    }


def test_ranking_ties_use_strategy_id_deterministically() -> None:
    forward = scorecard.rank_strategy_rows([_tied_row("zeta"), _tied_row("alpha")])
    reverse = scorecard.rank_strategy_rows([_tied_row("alpha"), _tied_row("zeta")])

    assert [row["strategy_id"] for row in forward] == ["alpha", "zeta"]
    assert [row["strategy_id"] for row in reverse] == ["alpha", "zeta"]
    assert [row["research_rank"] for row in forward] == [1, 2]


def test_promotion_guard_requires_pnl_and_contract_provenance() -> None:
    row = {
        "pnl_evidence": {"status": "unavailable", "value": None},
        "contract_provenance": {"status": "verified"},
        "readiness": {"deployability": "deployable"},
        "promotion_state": "deployable",
        "blockers": [],
    }
    guarded = scorecard._enforce_promotion(row)
    assert guarded["readiness"]["deployability"] == "not_deployable"
    assert guarded["promotion_state"] == "research_only"

    row["pnl_evidence"] = {"status": "available", "value": 1.0}
    row["contract_provenance"] = {"status": "unavailable_for_historical_decisions"}
    row["readiness"]["deployability"] = "deployable"
    row["promotion_state"] = "deployable"
    guarded = scorecard._enforce_promotion(row)
    assert guarded["readiness"]["deployability"] == "not_deployable"
