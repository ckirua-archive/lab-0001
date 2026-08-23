from __future__ import annotations

from dataclasses import replace

import pytest

from volume_mm.constants import MarketType
from volume_mm.ranking import (
    CoverageKey,
    MarketIdentity,
    OutOfSampleFoldResult,
    RankingConfig,
    RejectionCode,
    rank_candidates,
)


MARKET = MarketIdentity("binance", MarketType.UM, "BTCUSDT")
CONFIG = RankingConfig(
    market=MARKET,
    fold_indices=(0, 1),
    regimes=("calm", "volatile"),
    min_effect_size=0.20,
    max_adverse_selection=0.20,
    min_net_metric=0.10,
    max_fold_net_std=0.20,
    max_regime_net_range=0.20,
    min_decay_horizon=2.0,
    max_computational_cost=0.40,
)


def _results(signal_id: str) -> tuple[OutOfSampleFoldResult, ...]:
    return tuple(
        OutOfSampleFoldResult(
            signal_id=signal_id,
            market=MARKET,
            fold_index=fold_index,
            regime=regime,
            evaluated_at_ms=(fold_index + 1) * 1_000,
            effect_size=0.50,
            adverse_selection=0.10,
            net_metric=0.50,
            decay_horizon=3.0,
            computational_cost=0.05,
        )
        for fold_index in CONFIG.fold_indices
        for regime in CONFIG.regimes
    )


def test_rank_candidates_accepts_complete_cost_adjusted_stable_candidate() -> None:
    result = rank_candidates(("alpha",), _results("alpha"), CONFIG)

    assert result.market == MARKET
    assert [candidate.signal_id for candidate in result.accepted] == ["alpha"]
    candidate = result.accepted[0]
    assert candidate.rank == 1
    assert candidate.market == MARKET
    assert candidate.metrics.effect_size == pytest.approx(0.50)
    assert candidate.metrics.adverse_selection == pytest.approx(0.10)
    assert candidate.metrics.net_metric == pytest.approx(0.50)
    assert candidate.metrics.fold_net_std == pytest.approx(0.0)
    assert candidate.metrics.regime_net_range == pytest.approx(0.0)
    assert candidate.metrics.decay_horizon == pytest.approx(3.0)
    assert candidate.metrics.computational_cost == pytest.approx(0.20)
    assert result.rejected == ()


@pytest.mark.parametrize(
    ("name", "results", "expected_reason"),
    [
        ("effect", tuple(replace(item, effect_size=0.0) for item in _results("effect")), RejectionCode.EFFECT_SIZE),
        (
            "adverse",
            tuple(replace(item, adverse_selection=0.30) for item in _results("adverse")),
            RejectionCode.ADVERSE_SELECTION,
        ),
        ("net", tuple(replace(item, net_metric=0.0) for item in _results("net")), RejectionCode.NET_METRIC),
        (
            "fold_instability",
            tuple(
                replace(item, net_metric=0.30 if item.fold_index == 0 else 0.90)
                for item in _results("fold_instability")
            ),
            RejectionCode.FOLD_INSTABILITY,
        ),
        (
            "regime_instability",
            tuple(
                replace(item, net_metric=0.30 if item.regime == "calm" else 0.90)
                for item in _results("regime_instability")
            ),
            RejectionCode.REGIME_INSTABILITY,
        ),
        (
            "decay",
            tuple(replace(item, decay_horizon=1.0) for item in _results("decay")),
            RejectionCode.DECAY_HORIZON,
        ),
        (
            "cost",
            tuple(replace(item, computational_cost=0.11) for item in _results("cost")),
            RejectionCode.COMPUTATIONAL_COST,
        ),
    ],
)
def test_rank_candidates_rejects_each_measured_threshold(
    name: str,
    results: tuple[OutOfSampleFoldResult, ...],
    expected_reason: RejectionCode,
) -> None:
    result = rank_candidates((name,), results, CONFIG)

    assert result.accepted == ()
    rejected = result.rejected[0]
    assert rejected.signal_id == name
    assert rejected.metrics is not None
    assert [reason.code for reason in rejected.reasons] == [expected_reason]
    assert rejected.reasons[0].observed is not None
    assert rejected.reasons[0].threshold is not None


def test_rank_candidates_rejects_incomplete_and_unexpected_coverage_transparently() -> None:
    complete = _results("coverage")
    missing_result = rank_candidates(("coverage",), complete[:-1], CONFIG)

    missing = missing_result.rejected[0]
    assert missing.metrics is None
    assert len(missing.reasons) == 1
    assert missing.reasons[0].code is RejectionCode.INCOMPLETE_COVERAGE
    assert missing.reasons[0].coverage == (CoverageKey(1, "volatile"),)

    unexpected_row = replace(complete[0], fold_index=2, evaluated_at_ms=3_000)
    unexpected_result = rank_candidates(("coverage",), complete + (unexpected_row,), CONFIG)
    assert [reason.code for reason in unexpected_result.rejected[0].reasons] == [RejectionCode.UNEXPECTED_COVERAGE]
    assert unexpected_result.rejected[0].reasons[0].coverage == (CoverageKey(2, "calm"),)


def test_rank_candidates_breaks_metric_ties_by_signal_id() -> None:
    result = rank_candidates(("zeta", "alpha"), _results("zeta") + _results("alpha"), CONFIG)

    assert [(candidate.rank, candidate.signal_id) for candidate in result.accepted] == [(1, "alpha"), (2, "zeta")]
