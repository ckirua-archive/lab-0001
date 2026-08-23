from __future__ import annotations

import numpy as np
import pytest

from volume_mm.constants import MarketType
from volume_mm.footprint import FootprintBarDefinition, FootprintBarKind, build_footprint_bars
from volume_mm.models import Trade


_SHA256 = "a" * 64


def _trade(
    trade_id: int,
    event_time_ms: int,
    price: float,
    base_qty: float,
    is_buyer_maker: bool,
) -> Trade:
    return Trade(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=event_time_ms,
        source_file="BTCUSDT-trades-2024-01-01.zip",
        source_sha256=_SHA256,
        ingest_version="test",
        trade_id=trade_id,
        price=price,
        base_qty=base_qty,
        quote_qty=price * base_qty,
        is_buyer_maker=is_buyer_maker,
    )


@pytest.fixture
def trades() -> tuple[Trade, ...]:
    return (
        _trade(1, 1_000, 100.0, 1.0, True),
        _trade(2, 1_100, 101.0, 2.0, False),
        _trade(3, 1_200, 100.0, 3.0, True),
        _trade(4, 2_100, 102.0, 4.0, False),
    )


@pytest.mark.parametrize(
    ("definition", "expected_count", "expected_boundaries"),
    (
        (
            FootprintBarDefinition(FootprintBarKind.TIME, 1_000, 1.0),
            2,
            ((1_000, 1_999), (2_000, 2_999)),
        ),
        (
            FootprintBarDefinition(FootprintBarKind.TICK_COUNT, 2, 1.0),
            2,
            ((1_000, 1_100), (1_200, 2_100)),
        ),
        (
            FootprintBarDefinition(FootprintBarKind.VOLUME, 3.0, 1.0),
            3,
            ((1_000, 1_100), (1_200, 1_200), (2_100, 2_100)),
        ),
        (
            FootprintBarDefinition(FootprintBarKind.DOLLAR_VALUE, 300.0, 1.0),
            3,
            ((1_000, 1_100), (1_200, 1_200), (2_100, 2_100)),
        ),
    ),
)
def test_builds_each_bar_family_with_boundaries(
    trades: tuple[Trade, ...],
    definition: FootprintBarDefinition,
    expected_count: int,
    expected_boundaries: tuple[tuple[int, int], ...],
) -> None:
    bars = build_footprint_bars(np.asarray(trades, dtype=object), definition)

    assert len(bars) == expected_count
    assert tuple((bar.bar_start_time_ms, bar.bar_end_time_ms) for bar in bars) == expected_boundaries
    assert all(bar.bar_kind == definition.kind.value for bar in bars)
    assert all(tuple(cell.price for cell in bar.cells) == tuple(sorted(cell.price for cell in bar.cells)) for bar in bars)


def test_footprint_cells_conserve_native_volume_and_aggression(trades: tuple[Trade, ...]) -> None:
    bars = build_footprint_bars(trades, bar_kind="time", bar_size=1_000, tick_size=1.0)

    assert sum(
        cell.buy_base_qty + cell.sell_base_qty
        for bar in bars
        for cell in bar.cells
    ) == sum(trade.base_qty for trade in trades)
    assert sum(cell.buy_base_qty for bar in bars for cell in bar.cells) == 6.0
    assert sum(cell.sell_base_qty for bar in bars for cell in bar.cells) == 4.0
    first_bar_volumes = {
        cell.price: (cell.buy_base_qty, cell.sell_base_qty)
        for cell in bars[0].cells
    }
    assert first_bar_volumes == {100.0: (0.0, 4.0), 101.0: (2.0, 0.0)}

def test_empty_inputs_are_deterministic() -> None:
    definition = FootprintBarDefinition("time", 1_000, 0.5)

    assert build_footprint_bars((), definition) == ()
    assert build_footprint_bars(np.asarray([], dtype=object), definition) == ()


def test_rejects_unsorted_trades_invalid_definitions_and_mixed_markets(trades: tuple[Trade, ...]) -> None:
    with pytest.raises(ValueError, match="sorted"):
        build_footprint_bars((trades[1], trades[0]), "time", bar_size=1_000, tick_size=1.0)
    with pytest.raises(ValueError, match="whole number"):
        FootprintBarDefinition("tick_count", 1.5, 1.0)
    with pytest.raises(ValueError, match="tick_size"):
        FootprintBarDefinition("time", 1_000, 0.0)

    cm_trade = Trade(
        venue="binance",
        market_type=MarketType.CM,
        symbol="BTCUSD_PERP",
        event_time_ms=1_300,
        source_file="BTCUSD_PERP-trades-2024-01-01.zip",
        source_sha256=_SHA256,
        ingest_version="test",
        trade_id=5,
        price=100.0,
        contracts_qty=1.0,
        is_buyer_maker=False,
    )
    with pytest.raises(ValueError, match="share one venue, market, symbol, and source lineage"):
        build_footprint_bars((*trades, cm_trade), "time", bar_size=1_000, tick_size=1.0)
