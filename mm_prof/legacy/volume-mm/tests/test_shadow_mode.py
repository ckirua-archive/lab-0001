from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from volume_mm.constants import MarketType
from volume_mm.models import SignalSnapshot
from volume_mm.ranking import CandidateMetrics, MarketIdentity, RankedCandidate
from volume_mm.shadow_mode import (
    BaselineQuote,
    InputState,
    RealizedOutcome,
    ShadowEvaluator,
)


MARKET = MarketIdentity("binance", MarketType.UM, "BTCUSDT")
HASH = "a" * 64


def _candidate(signal_id: str = "profile-flow") -> RankedCandidate:
    return RankedCandidate(
        rank=1,
        signal_id=signal_id,
        market=MARKET,
        metrics=CandidateMetrics(0.4, 0.1, 0.3, 0.1, 0.1, 5.0, 0.2),
    )


def _baseline(event_time_ms: int = 1_000) -> BaselineQuote:
    return BaselineQuote(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=event_time_ms,
        bid_price=99.0,
        ask_price=101.0,
        inventory_qty=10.0,
        source_file="bbo.csv",
        source_sha256=HASH,
        ingest_version="fixture-v1",
    )


def _signal(event_time_ms: int = 999, **changes: object) -> SignalSnapshot:
    values: dict[str, object] = {
        "venue": "binance",
        "market_type": MarketType.UM,
        "symbol": "BTCUSDT",
        "event_time_ms": event_time_ms,
        "source_file": "signals.parquet",
        "source_sha256": HASH,
        "ingest_version": "fixture-v1",
        "mid_price": 100.0,
        "skew_multiplier": 0.5,
        "spread_multiplier": 1.5,
        "size_multiplier": 1.0,
        "confidence": 0.8,
    }
    values.update(changes)
    return SignalSnapshot(**values)  # type: ignore[arg-type]


def _outcome(event_time_ms: int = 1_100, **changes: object) -> RealizedOutcome:
    values: dict[str, object] = {
        "venue": "binance",
        "market_type": MarketType.UM,
        "symbol": "BTCUSDT",
        "event_time_ms": event_time_ms,
        "mark_price": 102.0,
        "source_file": "marks.csv",
        "source_sha256": HASH,
        "ingest_version": "fixture-v1",
    }
    values.update(changes)
    return RealizedOutcome(**values)  # type: ignore[arg-type]


def test_shadow_evaluator_records_a_counterfactual_and_later_immutable_outcomes() -> None:
    evaluator = ShadowEvaluator((_candidate(),))

    decision = evaluator.evaluate(_baseline(), _signal(), "profile-flow")

    assert decision.input_state is InputState.FRESH
    assert decision.event_time_ms == 1_000
    assert decision.counterfactual.bid_price == pytest.approx(99.0)
    assert decision.counterfactual.ask_price == pytest.approx(102.0)
    assert decision.counterfactual.inventory_unwind_fraction == pytest.approx(0.25)
    assert decision.counterfactual.inventory_unwind_qty == pytest.approx(2.5)
    assert decision.counterfactual.target_inventory_qty == pytest.approx(7.5)
    assert evaluator.decisions == (decision,)
    with pytest.raises(FrozenInstanceError):
        decision.signal_id = "mutated"  # type: ignore[misc]

    result = evaluator.record_outcome(decision.decision_id, _outcome())
    assert result.markout.event_time_ms == 1_100
    assert result.markout.market == MARKET
    assert result.markout.incremental_markout > 0
    assert result.adverse_selection.counterfactual_adverse_selection >= 0
    assert evaluator.markouts == (result.markout,)
    assert evaluator.adverse_selection == (result.adverse_selection,)


def test_shadow_evaluator_fails_closed_for_stale_or_extreme_signals() -> None:
    evaluator = ShadowEvaluator((_candidate(),))

    stale = evaluator.evaluate(_baseline(10_000), _signal(4_999), "profile-flow")
    extreme = evaluator.evaluate(_baseline(20_000), _signal(19_999, skew_multiplier=2.0), "profile-flow")

    for decision, state, reason in (
        (stale, InputState.STALE, "signal_stale"),
        (extreme, InputState.INVALID, "skew_out_of_bounds"),
    ):
        assert decision.input_state is state
        assert decision.safety_reason == reason
        assert decision.counterfactual.skew_offset == 0.0
        assert decision.counterfactual.spread_multiplier == 2.0
        assert decision.counterfactual.target_inventory_qty == 0.0


def test_shadow_evaluator_rejects_nonshortlisted_mismatched_and_out_of_order_updates() -> None:
    evaluator = ShadowEvaluator((_candidate(),))
    baseline = _baseline()
    signal = _signal()
    decision = evaluator.evaluate(baseline, signal, "profile-flow")

    with pytest.raises(ValueError, match="accepted shortlist"):
        evaluator.evaluate(_baseline(2_000), _signal(1_999), "not-accepted")
    with pytest.raises(ValueError, match="identities must match"):
        evaluator.evaluate(
            _baseline(2_000),
            _signal(1_999, symbol="ETHUSDT"),
            "profile-flow",
        )
    with pytest.raises(ValueError, match="strictly increase"):
        evaluator.evaluate(_baseline(), signal, "profile-flow")
    with pytest.raises(ValueError, match="identities must match"):
        evaluator.record_outcome(decision.decision_id, _outcome(symbol="ETHUSDT"))
    with pytest.raises(ValueError, match="later than"):
        evaluator.record_outcome(decision.decision_id, _outcome(1_000))

    next_decision = evaluator.evaluate(_baseline(2_000), _signal(1_999), "profile-flow")
    evaluator.record_outcome(decision.decision_id, _outcome(3_000))
    with pytest.raises(ValueError, match="strictly increase"):
        evaluator.record_outcome(next_decision.decision_id, _outcome(2_500))


def test_shadow_evaluator_requires_an_explicit_accepted_shortlist() -> None:
    with pytest.raises(ValueError, match="non-empty tuple"):
        ShadowEvaluator(())
    with pytest.raises(ValueError, match="non-empty tuple"):
        ShadowEvaluator([_candidate()])  # type: ignore[arg-type]
