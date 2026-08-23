from __future__ import annotations

import numpy as np
import pytest

from volume_mm.constants import MarketType
from volume_mm.delta import DeltaConfig, compute_delta
from volume_mm.models import FootprintBar, FootprintCell

_SHA256 = "0" * 64


def _cell(start: int, price: float, buy: float, sell: float) -> FootprintCell:
    return FootprintCell(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=start,
        source_file="trades.zip",
        source_sha256=_SHA256,
        ingest_version="test",
        bar_start_time_ms=start,
        bar_end_time_ms=start + 59_999,
        price=price,
        buy_base_qty=buy,
        sell_base_qty=sell,
    )


def _bar(start: int, cells: tuple[tuple[float, float, float], ...]) -> FootprintBar:
    footprint_cells = tuple(_cell(start, price, buy, sell) for price, buy, sell in cells)
    prices = [cell[0] for cell in cells] or [100.0]
    return FootprintBar(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=start,
        source_file="trades.zip",
        source_sha256=_SHA256,
        ingest_version="test",
        bar_start_time_ms=start,
        bar_end_time_ms=start + 59_999,
        bar_kind="time",
        bar_size=60_000,
        open_price=prices[0],
        high_price=max(prices),
        low_price=min(prices),
        close_price=prices[-1],
        buy_base_qty=sum(cell[1] for cell in cells),
        sell_base_qty=sum(cell[2] for cell in cells),
        cells=footprint_cells,
    )


def test_buy_sell_delta_and_session_cumulative_delta() -> None:
    first = _bar(1_000, ((100.0, 10.0, 4.0), (101.0, 2.0, 5.0)))
    second = _bar(61_000, ((100.0, 3.0, 8.0),))

    result = compute_delta((first, second), DeltaConfig(imbalance_ratio=3, minimum_stack_length=2))

    assert result.bars[0].source is first
    assert result.bars[0].cell_delta.tolist() == [6.0, -3.0]
    assert result.bars[0].delta == 3.0
    assert result.bars[0].cumulative_delta == 3.0
    assert result.bars[1].delta == -5.0
    assert result.bar_delta.tolist() == [3.0, -5.0]
    assert result.cumulative_delta.tolist() == [3.0, -2.0]
    assert result.total_delta == -2.0
    assert not result.bars[0].cell_delta.flags.writeable
    assert not result.cumulative_delta.flags.writeable


def test_ratio_threshold_records_raw_level_flags_and_direction() -> None:
    bar = _bar(1_000, ((100.0, 30.0, 10.0), (101.0, 20.0, 10.0), (102.0, 0.0, 5.0)))

    result = compute_delta((bar,), DeltaConfig(imbalance_ratio=3, minimum_stack_length=2))
    facts = result.bars[0]

    assert facts.buy_imbalance.tolist() == [True, False, False]
    assert facts.sell_imbalance.tolist() == [False, False, True]
    assert facts.imbalance_direction.tolist() == [1, 0, -1]
    assert facts.stack_length.tolist() == [1, 0, 1]
    assert facts.stacked_imbalance.tolist() == [False, False, False]


def test_consecutive_same_direction_levels_form_a_stack() -> None:
    bar = _bar(
        1_000,
        ((100.0, 9.0, 1.0), (101.0, 12.0, 2.0), (102.0, 15.0, 3.0), (103.0, 1.0, 10.0)),
    )

    facts = compute_delta((bar,), DeltaConfig(imbalance_ratio=3, minimum_stack_length=3)).bars[0]

    assert facts.imbalance_direction.tolist() == [1, 1, 1, -1]
    assert facts.stack_length.tolist() == [1, 2, 3, 1]
    assert facts.stacked_imbalance.tolist() == [False, False, True, False]


def test_cross_bar_mode_can_continue_a_directional_stack() -> None:
    first = _bar(1_000, ((100.0, 9.0, 1.0),))
    second = _bar(61_000, ((101.0, 12.0, 2.0),))
    config = DeltaConfig(imbalance_ratio=3, minimum_stack_length=2)

    within_bars = compute_delta((first, second), config)
    across_bars = compute_delta(
        (first, second),
        DeltaConfig(imbalance_ratio=3, minimum_stack_length=2, across_bars=True),
    )

    assert within_bars.bars[1].stack_length.tolist() == [1]
    assert within_bars.bars[1].stacked_imbalance.tolist() == [False]
    assert across_bars.bars[1].stack_length.tolist() == [2]
    assert across_bars.bars[1].stacked_imbalance.tolist() == [True]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"imbalance_ratio": 0.99, "minimum_stack_length": 2}, "at least one"),
        ({"imbalance_ratio": float("inf"), "minimum_stack_length": 2}, "finite"),
        ({"imbalance_ratio": 3, "minimum_stack_length": 0}, "positive integer"),
        ({"imbalance_ratio": 3, "minimum_stack_length": 2, "quantity": "lots"}, "quantity"),
    ],
)
def test_config_validates_imbalance_parameters(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DeltaConfig(**kwargs)  # type: ignore[arg-type]


def test_empty_input_is_deterministic() -> None:
    result = compute_delta((), DeltaConfig(imbalance_ratio=2, minimum_stack_length=1))

    assert result.bars == ()
    assert result.total_delta == 0.0
    np.testing.assert_array_equal(result.bar_delta, np.array([], dtype=np.float64))
    np.testing.assert_array_equal(result.cumulative_delta, np.array([], dtype=np.float64))
