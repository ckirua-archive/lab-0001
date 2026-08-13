from datetime import datetime, timedelta, timezone

import pytest

from mm_prof.research.intrabar import HitKind, OrderedTrade, ohlc_first_hit, ordered_first_hit
from mm_prof.research.market_profile_events import EventHypothesis, make_event
from mm_prof.research.profile_contracts import ContractViolation, canonical_hash
from mm_prof.research.profile_features import causal_feature_hash, latest_known_as_of

UTC = timezone.utc
T0 = datetime(2026, 7, 11, tzinfo=UTC)
CONFIG_HASH = canonical_hash({"config": "test"})


def _event(**updates):
    values = dict(
        symbol="BTCUSDT",
        track="scalp",
        zone_id="zone-1",
        zone_type="naked_poc",
        origin_id="profile-1",
        session_family="Asia",
        hypothesis=EventHypothesis.MAGNET,
        source_ts=T0,
        known_ts=T0 + timedelta(minutes=1),
        event_ts=T0 + timedelta(minutes=2),
        eligible_ts=T0 + timedelta(minutes=1),
        direction=1,
        entry_price=99.0,
        zone_low=100.0,
        zone_high=101.0,
        tick_size=0.1,
        touch_sequence=0,
        config_hash=CONFIG_HASH,
        features={"snapshot": "a"},
    )
    values.update(updates)
    return make_event(**values)


def test_future_poisoning_does_not_change_asof_feature():
    past = {"known_ts": T0 + timedelta(minutes=1), "value": 1}
    future = {"known_ts": T0 + timedelta(minutes=3), "value": 999}
    selected = latest_known_as_of(
        [past, future],
        event_ts=T0 + timedelta(minutes=2),
        known_ts_getter=lambda row: row["known_ts"],
    )
    assert selected is past
    assert causal_feature_hash(
        event_ts=T0 + timedelta(minutes=2), snapshot=past, zone_state=None
    ) == causal_feature_hash(
        event_ts=T0 + timedelta(minutes=2), snapshot=dict(past), zone_state=None
    )


def test_feature_payload_rejects_future_known_state():
    with pytest.raises(ContractViolation, match="not known"):
        causal_feature_hash(
            event_ts=T0 + timedelta(minutes=2),
            snapshot={"known_ts": T0 + timedelta(minutes=3)},
            zone_state=None,
        )


def test_acceptance_event_is_emitted_only_at_confirmation():
    event = _event(
        hypothesis=EventHypothesis.ACCEPTANCE_BREAKOUT,
        source_ts=T0 + timedelta(minutes=2),
        known_ts=T0 + timedelta(minutes=4),
        event_ts=T0 + timedelta(minutes=4),
        acceptance_known_ts=T0 + timedelta(minutes=4),
    )
    assert event.source_ts < event.acceptance_known_ts == event.event_ts


def test_acceptance_known_after_event_is_rejected():
    with pytest.raises(ContractViolation, match="acceptance_known_ts"):
        _event(
            hypothesis=EventHypothesis.ACCEPTANCE_BREAKOUT,
            acceptance_known_ts=T0 + timedelta(minutes=3),
        )


def test_event_identity_ignores_label_only_future():
    assert _event().event_id == _event().event_id
    assert _event(features={"snapshot": "changed"}).event_id == _event().event_id


def test_ordered_target_stop_and_same_timestamp_tie_policy():
    rows = [
        OrderedTrade(T0 + timedelta(seconds=1), 100.0, 1),
        OrderedTrade(T0 + timedelta(seconds=2), 102.0, 2),
        OrderedTrade(T0 + timedelta(seconds=3), 98.0, 3),
    ]
    assert ordered_first_hit(rows, direction=1, target=101.0, stop=99.0).kind is HitKind.TARGET
    tied = [
        OrderedTrade(T0 + timedelta(seconds=1), 102.0, 1),
        OrderedTrade(T0 + timedelta(seconds=1), 98.0, 2),
    ]
    hit = ordered_first_hit(tied, direction=1, target=101.0, stop=99.0)
    assert hit.kind is HitKind.STOP
    assert hit.ambiguous


def test_ambiguous_ohlc_is_adverse_and_marked():
    hit = ohlc_first_hit(
        ts=T0, high=102.0, low=98.0, direction=1, target=101.0, stop=99.0
    )
    assert hit.kind is HitKind.STOP
    assert hit.ambiguous
