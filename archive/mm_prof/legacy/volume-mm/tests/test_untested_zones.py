from __future__ import annotations

from volume_mm.constants import MarketType, ZoneType
from volume_mm.models import Profile
from volume_mm.untested_zones import UntestedZoneTracker, track_untested_zones

_SHA256 = "a" * 64


def _profile(
    session_id: str,
    end_time_ms: int,
    prices: tuple[float, ...],
    poc_price: float,
) -> Profile:
    histogram = tuple((price, 1.0) for price in prices)
    return Profile(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=end_time_ms,
        source_file=f"{session_id}.zip",
        source_sha256=_SHA256,
        ingest_version="test",
        profile_id=session_id,
        window_start_time_ms=end_time_ms - 1,
        window_end_time_ms=end_time_ms,
        poc_price=poc_price,
        value_area_low_price=prices[0],
        value_area_high_price=prices[-1],
        total_base_qty=float(len(prices)),
        price_base_qty=histogram,
    )


def _zone(tracker: UntestedZoneTracker, zone_type: ZoneType, suffix: str):
    return next(zone for zone in tracker.zones if zone.zone_type is zone_type and zone.zone_id.endswith(suffix))


def test_npoc_is_created_on_close_and_filled_only_later() -> None:
    tracker = UntestedZoneTracker()
    session = _profile("s1", 10, (100.0, 101.0, 102.0), 101.0)

    tracker.close_session(session)
    npoc = _zone(tracker, ZoneType.NAKED_POC, "npoc")
    assert npoc.fill_fraction == 0.0
    assert tracker.observe_price_range(10, 101.0, 101.0, session_id="s1") == ()

    changed = tracker.observe_price_range(11, 101.0, 101.0, session_id="s2")
    assert changed == (tracker.zones[0],)
    assert changed[0].fill_fraction == 1.0
    assert changed[0].filled_time_ms == 11
    assert changed[0].time_to_fill_ms == 1
    assert changed[0] not in tracker.live_zones


def test_gap_is_created_between_sessions_then_partially_and_fully_filled() -> None:
    tracker = UntestedZoneTracker(minimum_gap=5.0)
    tracker.close_session(_profile("s1", 10, (100.0, 101.0, 102.0), 101.0))
    tracker.close_session(_profile("s2", 20, (110.0, 111.0, 112.0), 111.0))

    gap = _zone(tracker, ZoneType.GAP, "gap-up")
    assert (gap.low_price, gap.high_price, gap.fill_fraction) == (102.0, 110.0, 0.0)
    assert tracker.observe_price_range(21, 104.0, 106.0, session_id="s3")[0] != gap
    partial = _zone(tracker, ZoneType.GAP, "gap-up")
    assert partial.fill_fraction == 0.25
    assert partial.filled_time_ms == 21

    tracker.observe_price_range(22, 102.0, 110.0, session_id="s3")
    full = _zone(tracker, ZoneType.GAP, "gap-up")
    assert full.fill_fraction == 1.0
    assert full.filled_time_ms == 22
    assert full.time_to_fill_ms == 2


def test_tail_thickness_supports_partial_then_full_fill() -> None:
    tracker = UntestedZoneTracker(tail_thickness=2)
    tracker.close_session(_profile("s1", 10, (100.0, 101.0, 102.0, 103.0, 104.0), 102.0))

    low_tail = _zone(tracker, ZoneType.TAIL, "tail-low")
    high_tail = _zone(tracker, ZoneType.TAIL, "tail-high")
    assert (low_tail.low_price, low_tail.high_price) == (100.0, 101.0)
    assert (high_tail.low_price, high_tail.high_price) == (103.0, 104.0)

    tracker.observe_price_range(11, 100.25, 100.75, session_id="s2")
    partial = _zone(tracker, ZoneType.TAIL, "tail-low")
    assert partial.fill_fraction == 0.5
    assert partial in tracker.live_zones

    tracker.observe_price_range(12, 100.0, 101.0, session_id="s2")
    full = _zone(tracker, ZoneType.TAIL, "tail-low")
    assert full.fill_fraction == 1.0
    assert full.filled_time_ms == 12
    assert full not in tracker.live_zones


def test_processing_order_is_incremental_and_has_no_same_session_lookahead() -> None:
    first = _profile("s1", 10, (100.0, 101.0, 102.0), 101.0)
    second = _profile("s2", 20, (110.0, 111.0, 112.0), 111.0)

    tracker = UntestedZoneTracker(minimum_gap=5.0)
    first_changes = tracker.process_session(first)
    assert [zone.zone_type for zone in first_changes] == [
        ZoneType.NAKED_POC,
        ZoneType.TAIL,
        ZoneType.TAIL,
    ]
    assert all(zone.fill_fraction == 0.0 for zone in first_changes)

    second_changes = tracker.process_session(second)
    # Any old-zone changes precede current-session creation; the new gap has not
    # seen s2's own range and must still be live.
    created_after_s2 = second_changes[-4:]
    assert [zone.zone_type for zone in created_after_s2] == [
        ZoneType.GAP,
        ZoneType.NAKED_POC,
        ZoneType.TAIL,
        ZoneType.TAIL,
    ]
    assert all(zone.fill_fraction == 0.0 for zone in created_after_s2)
    assert _zone(tracker, ZoneType.GAP, "gap-up") in tracker.live_zones

    history = track_untested_zones((first, second), minimum_gap=5.0)
    assert [zone.zone_id for zone in history] == [zone.zone_id for zone in tracker.zones]
