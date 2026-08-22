from __future__ import annotations

from hashlib import sha256

from volume_mm.constants import MarketType
from volume_mm.paper_pipeline import BaselineQuoteInputs, PaperPipeline, PaperPipelineConfig
from volume_mm.ranking import CandidateMetrics, MarketIdentity, RankedCandidate
from volume_mm.models import Trade


_SOURCE = "fixture://normalized-um-trades"
_SHA256 = sha256(b"paper pipeline fixture").hexdigest()
_MARKET = MarketIdentity("binance", MarketType.UM, "BTCUSDT")


def _candidate() -> RankedCandidate:
    return RankedCandidate(
        rank=1,
        signal_id="profile-reversion-v1",
        market=_MARKET,
        metrics=CandidateMetrics(
            effect_size=0.4,
            adverse_selection=0.2,
            net_metric=0.5,
            fold_net_std=0.1,
            regime_net_range=0.2,
            decay_horizon=30.0,
            computational_cost=1.0,
        ),
    )


def _trade(event_time_ms: int, price: float, trade_id: int) -> Trade:
    return Trade(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=event_time_ms,
        source_file=_SOURCE,
        source_sha256=_SHA256,
        ingest_version="fixture-v1",
        trade_id=trade_id,
        price=price,
        is_buyer_maker=False,
        base_qty=2.0,
        quote_qty=price * 2.0,
    )


def _baseline(event_time_ms: int) -> BaselineQuoteInputs:
    return BaselineQuoteInputs(
        market=_MARKET,
        event_time_ms=event_time_ms,
        mid_price=101.0,
        inventory=5.0,
        spread_multiplier=1.0,
        inventory_unwind_pace=1.0,
    )


def test_normalized_um_data_flows_incrementally_to_safe_snapshot_and_shadow_outcome() -> None:
    candidate = _candidate()
    pipeline = PaperPipeline(
        _MARKET,
        (candidate,),
        config=PaperPipelineConfig(profile_window_ms=1_000, max_input_age_ms=100),
    )

    first = pipeline.evaluate(_trade(1_000, 100.0, 1), candidate, _baseline(1_000), now_ms=1_010)
    result = pipeline.evaluate(_trade(1_010, 102.0, 2), candidate, _baseline(1_010), now_ms=1_020)

    assert first.profile is not None
    assert result.profile is not None
    assert result.profile.price_base_qty == ((100.0, 2.0), (102.0, 2.0))
    assert result.state.observation_count == 2
    assert result.state.profile_levels == 2
    assert result.state.last_error is None
    assert result.snapshot.mid_price == 101.0
    assert result.snapshot.size_multiplier > 1.0
    assert result.snapshot.spread_multiplier == 1.2
    assert dict(result.snapshot.features)["quote_freshness"] == 1.0
    assert result.decision.action == "quote"
    assert result.decision.event_time_ms == 1_010
    assert result.outcome.outcome == "recorded"
    assert result.outcome.mark_to_mid == 1.0
    assert ("mode", "shadow") in result.decision.audit_fields
    assert ("counterfactual", "true") in result.outcome.audit_fields
    assert result.quote_control is not None
    assert result.quote_control.accepted_signal_ids == (candidate.signal_id,)
    assert result.shadow_audit is not None
    assert result.evaluated_outcome is not None


def test_stale_or_unaccepted_inputs_fail_closed_without_mutating_profile() -> None:
    candidate = _candidate()
    pipeline = PaperPipeline(_MARKET, (candidate,), config=PaperPipelineConfig(max_input_age_ms=10))

    stale = pipeline.evaluate(_trade(1_000, 100.0, 1), candidate, _baseline(1_000), now_ms=1_011)

    assert stale.profile is None
    assert stale.state.observation_count == 0
    assert stale.state.last_error == "stale_trade"
    assert stale.snapshot.skew_multiplier == 0.0
    assert stale.snapshot.spread_multiplier == 4.0
    assert stale.decision.action == "flatten"
    assert stale.outcome.outcome == "blocked"

def test_mixed_market_baseline_fails_closed_with_visible_error() -> None:
    candidate = _candidate()
    pipeline = PaperPipeline(_MARKET, (candidate,))
    mixed_baseline = BaselineQuoteInputs(
        market=MarketIdentity("binance", MarketType.UM, "ETHUSDT"),
        event_time_ms=1_000,
        mid_price=101.0,
        inventory=0.0,
    )

    result = pipeline.evaluate(_trade(1_000, 100.0, 1), candidate, mixed_baseline, now_ms=1_001)

    assert result.profile is None
    assert result.state.last_error == "mixed_market"
    assert result.decision.action == "flatten"
