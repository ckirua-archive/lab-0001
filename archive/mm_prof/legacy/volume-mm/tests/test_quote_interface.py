from __future__ import annotations

import pytest

from volume_mm.constants import MarketType
from volume_mm.models import SignalSnapshot
from volume_mm.quote_interface import (
    QuoteControlConfig,
    QuoteFallbackReason,
    QuoteFreshness,
    build_quote_control,
    derive_quote_control,
)
from volume_mm.ranking import CandidateMetrics, MarketIdentity, RankedCandidate


MARKET = MarketIdentity("binance", MarketType.UM, "BTCUSDT")
OTHER_MARKET = MarketIdentity("binance", MarketType.UM, "ETHUSDT")
SHA = "a" * 64


def _candidate(signal_id: str, rank: int = 1, market: MarketIdentity = MARKET) -> RankedCandidate:
    return RankedCandidate(
        rank=rank,
        signal_id=signal_id,
        market=market,
        metrics=CandidateMetrics(
            effect_size=0.4,
            adverse_selection=0.1,
            net_metric=0.3,
            fold_net_std=0.1,
            regime_net_range=0.1,
            decay_horizon=3.0,
            computational_cost=0.2,
        ),
    )


def _snapshot(
    *,
    market: MarketIdentity = MARKET,
    event_time_ms: int = 9_500,
    fair_value: float = 100.0,
    skew: float = 0.2,
    spread: float = 1.2,
    unwind: float = 1.4,
    confidence: float = 0.8,
) -> SignalSnapshot:
    return SignalSnapshot(
        venue=market.venue,
        market_type=market.market_type,
        symbol=market.symbol,
        event_time_ms=event_time_ms,
        source_file="state.json",
        source_sha256=SHA,
        ingest_version="test-v1",
        mid_price=fair_value,
        skew_multiplier=skew,
        spread_multiplier=spread,
        size_multiplier=unwind,
        confidence=confidence,
    )


def test_build_quote_control_emits_canonical_aggregate_with_audit_provenance() -> None:
    candidates = (_candidate("alpha"), _candidate("beta", rank=2))
    control = build_quote_control(
        candidates,
        {
            "alpha": _snapshot(fair_value=100.0, skew=0.2, spread=1.0, unwind=1.2, confidence=0.6),
            "beta": _snapshot(fair_value=102.0, skew=-0.1, spread=1.4, unwind=1.6, confidence=0.8),
        },
        event_time_ms=10_000,
        fallback_fair_value=99.0,
    )

    assert control.freshness is QuoteFreshness.FRESH
    assert control.fallback_reason is None
    assert control.fair_value == pytest.approx(101.0)
    assert control.skew_multiplier == pytest.approx(0.05)
    assert control.spread_multiplier == pytest.approx(1.2)
    assert control.inventory_unwind_multiplier == pytest.approx(1.4)
    assert control.snapshot.confidence == pytest.approx(0.7)
    assert control.snapshot.market_type is MarketType.UM
    assert control.accepted_signal_ids == ("alpha", "beta")
    assert [item.signal_id for item in control.provenance] == ["alpha", "beta"]
    assert control.snapshot.source_file == "quote-interface/accepted-oos-shortlist"
    assert len(control.snapshot.source_sha256) == 64
    assert derive_quote_control(candidates, {"alpha": _snapshot(), "beta": _snapshot()}, event_time_ms=10_000, fallback_fair_value=99.0) == build_quote_control(candidates, {"alpha": _snapshot(), "beta": _snapshot()}, event_time_ms=10_000, fallback_fair_value=99.0).snapshot


@pytest.mark.parametrize(
    ("snapshots", "reason", "freshness"),
    [
        ({}, QuoteFallbackReason.MISSING_INPUT, QuoteFreshness.UNAVAILABLE),
        ({"alpha": _snapshot(event_time_ms=4_999)}, QuoteFallbackReason.STALE_INPUT, QuoteFreshness.STALE),
        ({"alpha": _snapshot(event_time_ms=10_001)}, QuoteFallbackReason.FUTURE_INPUT, QuoteFreshness.UNAVAILABLE),
        ({"alpha": _snapshot(spread=3.1)}, QuoteFallbackReason.OUT_OF_BOUNDS_INPUT, QuoteFreshness.UNAVAILABLE),
    ],
)
def test_bad_live_inputs_fail_closed_to_neutral_wider_flattening(
    snapshots: dict[str, SignalSnapshot], reason: QuoteFallbackReason, freshness: QuoteFreshness
) -> None:
    config = QuoteControlConfig(max_input_age_ms=5_000, max_spread_multiplier=3.0, max_inventory_unwind_multiplier=2.5)
    control = build_quote_control(
        (_candidate("alpha"),),
        snapshots,
        event_time_ms=10_000,
        fallback_fair_value=99.0,
        config=config,
    )

    assert control.freshness is freshness
    assert control.fallback_reason is reason
    assert control.fair_value == 99.0
    assert control.skew_multiplier == 0.0
    assert control.spread_multiplier == 3.0
    assert control.inventory_unwind_multiplier == 2.5
    assert control.snapshot.confidence == 0.0

def test_extreme_aggregate_fails_closed_instead_of_overflowing() -> None:
    control = build_quote_control(
        (_candidate("alpha"), _candidate("beta", rank=2)),
        {
            "alpha": _snapshot(fair_value=1e308),
            "beta": _snapshot(fair_value=1e308),
        },
        event_time_ms=10_000,
        fallback_fair_value=99.0,
    )

    assert control.freshness is QuoteFreshness.UNAVAILABLE
    assert control.fallback_reason is QuoteFallbackReason.OUT_OF_BOUNDS_INPUT
    assert control.fair_value == 99.0


def test_shortlist_requires_accepted_oos_evidence_and_one_market_identity() -> None:
    with pytest.raises(ValueError, match="accepted_shortlist"):
        build_quote_control((), {}, event_time_ms=10_000, fallback_fair_value=99.0)

    with pytest.raises(ValueError, match="mix market identities"):
        build_quote_control(
            (_candidate("alpha"), _candidate("beta", 2, OTHER_MARKET)),
            {},
            event_time_ms=10_000,
            fallback_fair_value=99.0,
        )


def test_rejects_non_shortlisted_and_mixed_market_live_inputs() -> None:
    candidate = _candidate("alpha")
    with pytest.raises(ValueError, match="only accepted shortlist"):
        build_quote_control(
            (candidate,),
            {"other": _snapshot()},
            event_time_ms=10_000,
            fallback_fair_value=99.0,
        )

    with pytest.raises(ValueError, match="market identity"):
        build_quote_control(
            (candidate,),
            {"alpha": _snapshot(market=OTHER_MARKET)},
            event_time_ms=10_000,
            fallback_fair_value=99.0,
        )


def test_configuration_rejects_invalid_multiplier_bounds() -> None:
    with pytest.raises(ValueError, match="min_spread_multiplier"):
        QuoteControlConfig(min_spread_multiplier=2.0, max_spread_multiplier=1.0)
    with pytest.raises(ValueError, match="max_abs_skew_multiplier"):
        QuoteControlConfig(max_abs_skew_multiplier=0.0)
