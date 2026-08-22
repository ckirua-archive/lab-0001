from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import duckdb
import pytest

from volume_mm.constants import MarketType
from volume_mm.models import FootprintBar, FootprintCell
from volume_mm.profile_event_store import (
    ProfileMeanReversionMarkout,
    materialize_profile_candidate_events,
    profile_candidate_id,
)
from volume_mm.profile_strategy import ProfileMeanReversionParameters, generate_profile_mean_reversion_events
from volume_mm.sessions import SessionId


_SOURCE = "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2026-08-03.zip"
_SHA256 = sha256(b"profile event-store fixture").hexdigest()


def _ms(day: int, hour: int) -> int:
    return int(datetime(2026, 8, day, hour, tzinfo=UTC).timestamp() * 1_000)


def _bar(start: int, end: int, close: float, levels: tuple[tuple[float, float, float], ...]) -> FootprintBar:
    cells = tuple(
        FootprintCell(
            venue="binance",
            market_type=MarketType.UM,
            symbol="BTCUSDT",
            event_time_ms=end,
            source_file=_SOURCE,
            source_sha256=_SHA256,
            ingest_version="test",
            bar_start_time_ms=start,
            bar_end_time_ms=end,
            price=price,
            buy_base_qty=buy,
            sell_base_qty=sell,
        )
        for price, buy, sell in levels
    )
    return FootprintBar(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=end,
        source_file=_SOURCE,
        source_sha256=_SHA256,
        ingest_version="test",
        bar_start_time_ms=start,
        bar_end_time_ms=end,
        bar_kind="time",
        bar_size=3_600_000.0,
        open_price=close,
        high_price=close,
        low_price=close,
        close_price=close,
        buy_base_qty=sum(buy for _, buy, _ in levels),
        sell_base_qty=sum(sell for _, _, sell in levels),
        cells=cells,
    )


def _event(minimum_delta_fraction: float):
    previous = _bar(
        _ms(3, 8),
        _ms(3, 9),
        100.0,
        ((99.0, 1.0, 0.0), (100.0, 10.0, 0.0), (101.0, 2.0, 0.0)),
    )
    trigger = _bar(_ms(4, 0), _ms(4, 1), 102.0, ((102.0, 10.0, 1.0),))
    events = generate_profile_mean_reversion_events(
        (previous, trigger),
        ProfileMeanReversionParameters(SessionId.ASIA, minimum_delta_fraction, 5.0),
    )
    assert len(events) == 1
    return events[0]


def test_materialization_preserves_stacked_rows_and_replaces_only_profile_rows(tmp_path: Path) -> None:
    database = tmp_path / "footprints.duckdb"
    with duckdb.connect(str(database)) as connection:
        connection.execute("""CREATE TABLE footprint_candidate_events (
            source_run_id VARCHAR, candidate_id VARCHAR, decision_time_ms BIGINT,
            entry_time_ms BIGINT, markout_time_ms BIGINT, side DOUBLE,
            entry_price DOUBLE, markout_price DOUBLE
        )""")
        connection.execute(
            "INSERT INTO footprint_candidate_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ["source-run-v2", "stacked-imbalance-stall-reversal:bar=minute", 1, 1, 2, 1.0, 100.0, 101.0],
        )

    first = ProfileMeanReversionMarkout(_event(0.25), _ms(4, 2), 101.0)
    second = ProfileMeanReversionMarkout(_event(0.50), _ms(4, 3), 100.0)
    assert materialize_profile_candidate_events(database, "source-run-v2", (first, second)) == 2

    with duckdb.connect(str(database), read_only=True) as connection:
        rows = connection.execute(
            """SELECT candidate_id, decision_time_ms, entry_time_ms, markout_time_ms, side, entry_price, markout_price
               FROM footprint_candidate_events WHERE source_run_id = ? ORDER BY candidate_id""",
            ["source-run-v2"],
        ).fetchall()
    assert len(rows) == 3
    assert rows[0] == ("profile-mean-reversion:session=asia:delta=0.25:extension-bps=5:value-area=0.7", _ms(4, 1), _ms(4, 1), _ms(4, 2), -1.0, 102.0, 101.0)
    assert rows[1] == ("profile-mean-reversion:session=asia:delta=0.5:extension-bps=5:value-area=0.7", _ms(4, 1), _ms(4, 1), _ms(4, 3), -1.0, 102.0, 100.0)
    assert rows[2][0] == "stacked-imbalance-stall-reversal:bar=minute"

    assert materialize_profile_candidate_events(database, "source-run-v2", (second,)) == 1
    with duckdb.connect(str(database), read_only=True) as connection:
        candidates = connection.execute(
            "SELECT candidate_id FROM footprint_candidate_events WHERE source_run_id = ? ORDER BY candidate_id",
            ["source-run-v2"],
        ).fetchall()
    assert candidates == [(profile_candidate_id(second.event),), ("stacked-imbalance-stall-reversal:bar=minute",)]


def test_markout_must_be_later_than_the_closed_event() -> None:
    event = _event(0.25)
    with pytest.raises(ValueError, match="strictly after"):
        ProfileMeanReversionMarkout(event, event.event_time_ms, 101.0)
