"""Real trade gaps are causal and distinct from value-area separation."""

from __future__ import annotations

from datetime import datetime, timezone

from mm_prof.profile.gaps import TradeGapConfig, TradeObservation, detect_trade_gaps
from mm_prof.profile.zones import ZoneType

UTC = timezone.utc


def ts(hour: int) -> datetime:
    return datetime(2026, 8, 1, hour, tzinfo=UTC)


def trade(identifier: str, hour: int, price: float) -> TradeObservation:
    return TradeObservation(
        symbol="BTCUSDT",
        observation_id=identifier,
        source_ts=ts(hour),
        known_ts=ts(hour),
        price=price,
    )


def test_real_gap_excludes_traded_endpoints() -> None:
    zones = detect_trade_gaps(
        [trade("a", 1, 100.0), trade("b", 2, 103.0)],
        as_of=ts(2),
        config=TradeGapConfig(tick_size=1.0),
    )

    assert len(zones) == 1
    assert zones[0].zone_type is ZoneType.TRADE_GAP
    assert (zones[0].price_low, zones[0].price_high) == (101.0, 102.0)
    assert zones[0].session_family == "trade_tape"


def test_future_observation_does_not_poison_past_gap_detection() -> None:
    prefix = [trade("a", 1, 100.0), trade("b", 2, 103.0)]
    future = trade("c", 3, 110.0)
    config = TradeGapConfig(tick_size=1.0)

    before = detect_trade_gaps(prefix, as_of=ts(2), config=config)
    with_future = detect_trade_gaps(prefix + [future], as_of=ts(2), config=config)

    assert with_future == before


def test_adjacent_trades_do_not_create_gap() -> None:
    assert (
        detect_trade_gaps(
            [trade("a", 1, 100.0), trade("b", 2, 101.0)],
            as_of=ts(2),
            config=TradeGapConfig(tick_size=1.0),
        )
        == []
    )
