from datetime import datetime, timedelta, timezone

from mm_prof.research.intrabar import OrderedTrade
from mm_prof.research.market_profile_events import EventHypothesis, make_event
from mm_prof.research.profile_contracts import canonical_hash
from mm_prof.research.profile_labels import label_event

UTC = timezone.utc
T0 = datetime(2026, 7, 11, tzinfo=UTC)


def _event():
    return make_event(
        symbol="BTCUSDT",
        track="scalp",
        zone_id="zone-1",
        zone_type="naked_poc",
        origin_id="profile-1",
        session_family="Asia",
        hypothesis=EventHypothesis.MAGNET,
        source_ts=T0,
        known_ts=T0,
        event_ts=T0,
        eligible_ts=T0,
        direction=1,
        entry_price=99.0,
        zone_low=100.0,
        zone_high=101.0,
        tick_size=0.1,
        touch_sequence=0,
        config_hash=canonical_hash({"test": 1}),
        features={"past": 1},
    )


def test_labels_start_strictly_after_event_and_use_ordered_first_hit():
    event = _event()
    rows = [
        OrderedTrade(T0, 500.0, 0),
        OrderedTrade(T0 + timedelta(seconds=1), 99.5, 1),
        OrderedTrade(T0 + timedelta(seconds=2), event.target_90, 2),
        OrderedTrade(T0 + timedelta(seconds=3), event.stop_price, 3),
    ]
    label = label_event(
        event,
        rows,
        horizon=timedelta(minutes=5),
        tape_end_ts=T0 + timedelta(minutes=5),
    )
    assert label is not None
    assert label.label_start_ts > event.event_ts
    assert label.target_90_before_stop is True
    assert label.primary_hit == "target"
    assert label.net_return_8bps == label.gross_return_bps - 8.0


def test_future_changes_labels_not_event_identity():
    event = _event()
    win = label_event(
        event,
        [OrderedTrade(T0 + timedelta(seconds=1), event.target_90, 1)],
        horizon=timedelta(minutes=5),
        tape_end_ts=T0 + timedelta(minutes=5),
    )
    lose = label_event(
        event,
        [OrderedTrade(T0 + timedelta(seconds=1), event.stop_price, 1)],
        horizon=timedelta(minutes=5),
        tape_end_ts=T0 + timedelta(minutes=5),
    )
    assert win is not None and lose is not None
    assert win.event_id == lose.event_id == event.event_id
    assert win.primary_hit != lose.primary_hit


def test_time_to_touch_is_censored_when_zone_not_reached():
    label = label_event(
        _event(),
        [OrderedTrade(T0 + timedelta(seconds=1), 99.2, 1)],
        horizon=timedelta(minutes=5),
        tape_end_ts=T0 + timedelta(minutes=5),
    )
    assert label is not None
    assert label.touch_ts is None
    assert label.touch_censored
    assert label.time_to_touch_seconds is None


def test_same_timestamp_target_stop_tie_is_adverse():
    event = _event()
    label = label_event(
        event,
        [
            OrderedTrade(T0 + timedelta(seconds=1), event.target_90, 1),
            OrderedTrade(T0 + timedelta(seconds=1), event.stop_price, 2),
        ],
        horizon=timedelta(minutes=5),
        tape_end_ts=T0 + timedelta(minutes=5),
    )
    assert label is not None
    assert label.primary_hit == "stop"
    assert label.primary_ambiguous
