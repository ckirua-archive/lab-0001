"""Grid prices, multi-fill, inventory fade/RO, and fee-on for the slow grid."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from hype_mm.research.slow_grid_inventory import (
    GridParams,
    GridResult,
    add_side_mult,
    grid_prices,
    grid_step,
    level_sizes,
    promote_grid_arm,
    run_grid_sim,
)
from hype_mm.research.slow_trend_atr import fee_floor_half_price


def _bars(rows: list[tuple[int, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ts_ms": t, "open": o, "high": h, "low": lo, "close": c, "volume": 1.0}
            for t, o, h, lo, c in rows
        ]
    )


def _flat(n: int, px: float = 100.0, start_ms: int = 0) -> list[tuple[int, float, float, float, float]]:
    return [(start_ms + i * 60_000, px, px, px, px) for i in range(n)]


def test_grid_prices_symmetric_around_fair() -> None:
    bids, asks = grid_prices(100.0, 1.0, 3)
    assert bids == [99.0, 98.0, 97.0]
    assert asks == [101.0, 102.0, 103.0]


def test_grid_step_respects_fee_floor() -> None:
    floor = fee_floor_half_price(80.0, maker_fee_bps=1.5, taker_fee_bps=3.5, fee_buffer_bps=0.5)
    step = grid_step(atr=0.01, step_atr=0.5, fee_floor=floor)
    assert step >= floor - 1e-12
    assert grid_step(atr=2.0, step_atr=1.5, fee_floor=floor) == pytest.approx(3.0)


def test_level_sizes_equal_and_invdist() -> None:
    eq = level_sizes(3, 0.5, "equal")
    assert eq == [0.5, 0.5, 0.5]
    inv = level_sizes(3, 0.5, "invdist")
    assert inv[0] < inv[1] < inv[2]
    assert sum(inv) == pytest.approx(1.5)


def test_add_side_mult_fades_then_blanks() -> None:
    assert add_side_mult(0.0, soft=10.0, hard=20.0) == pytest.approx(1.0)
    assert add_side_mult(5.0, soft=10.0, hard=20.0) == pytest.approx(0.5)
    assert add_side_mult(10.0, soft=10.0, hard=20.0) == pytest.approx(0.0)
    assert add_side_mult(-20.0, soft=10.0, hard=20.0) == pytest.approx(0.0)


def test_multi_fill_one_bar_hits_all_levels() -> None:
    rows = _flat(20)
    # L1..L3 sit at 100 - i * fee_floor (ATR=0 on a flat tape).
    rows.append((20 * 60_000, 100.0, 100.0, 99.60, 100.0))
    bars = _bars(rows)
    p = GridParams(
        name="mf",
        mid_mode="hma",
        n_levels=3,
        step_atr=1.0,
        inventory_model=False,
        no_chase=False,
        clip_coin=0.5,
        max_position_coin=20.0,
        maker_fee_bps=10.0,
        taker_fee_bps=0.0,
        fee_buffer_bps=0.0,
        ewma_halflife=8.0,
        hma_period=8,
        atr_period=5,
    )
    r = run_grid_sim(bars, params=p)
    assert r.n_fills == 3
    assert r.leftover_pos == pytest.approx(1.5)
    floor = fee_floor_half_price(100.0, maker_fee_bps=10.0, taker_fee_bps=0.0, fee_buffer_bps=0.0)
    assert floor == pytest.approx(0.10)
    # Deepest fill is L3 = fair - 3*step.
    assert 100.0 - 3.0 * floor >= 99.60


def test_fade_ro_blanks_add_side() -> None:
    """Past the soft band, a bid-touching bar must not add; asks still flatten."""
    rows = _flat(20)
    # Wide down-bar: with clip=2 and soft=2, first add fill hits the soft rail.
    rows.append((20 * 60_000, 100.0, 100.0, 99.60, 100.0))
    # Same-side chase bar — must not add.
    rows.append((21 * 60_000, 100.0, 100.0, 99.60, 100.0))
    # Flatten bar.
    rows.append((22 * 60_000, 100.0, 100.40, 100.0, 100.0))
    bars = _bars(rows)
    p = GridParams(
        name="ro",
        mid_mode="hma",
        n_levels=3,
        step_atr=1.0,
        inventory_model=True,
        no_chase=True,
        clip_coin=2.0,
        max_position_coin=4.0,
        soft_frac=0.5,
        maker_fee_bps=10.0,
        taker_fee_bps=0.0,
        fee_buffer_bps=0.0,
        ewma_halflife=8.0,
        hma_period=8,
        atr_period=5,
    )
    r = run_grid_sim(bars, params=p)
    assert r.max_abs_pos <= 2.0 + 1e-9
    # First bar adds; second bar is blanked (RO); third bar reduces.
    assert r.n_fills == 2
    assert r.leftover_pos == pytest.approx(0.0, abs=1e-9)


def test_noinv_can_dump_to_hard_band() -> None:
    rows = _flat(20)
    # One wide bid wick; high stays at mid so asks (fair+step) do not fill.
    rows.append((20 * 60_000, 100.0, 100.0, 90.0, 100.0))
    rows.append((21 * 60_000, 100.0, 100.0, 100.0, 100.0))
    bars = _bars(rows)
    p = GridParams(
        name="dump",
        mid_mode="hma",
        n_levels=3,
        step_atr=1.0,
        inventory_model=False,
        no_chase=False,
        clip_coin=2.0,
        max_position_coin=4.0,
        maker_fee_bps=10.0,
        taker_fee_bps=0.0,
        fee_buffer_bps=0.0,
        ewma_halflife=8.0,
        hma_period=8,
        atr_period=5,
    )
    r = run_grid_sim(bars, params=p)
    assert r.leftover_pos == pytest.approx(4.0)
    assert r.max_abs_pos == pytest.approx(4.0)
    assert r.time_at_hard_frac > 0.0


def test_fee_on_single_grid_buy_then_mark() -> None:
    rows = _flat(20)
    rows.append((20 * 60_000, 100.0, 100.0, 99.80, 101.0))
    bars = _bars(rows)
    p = GridParams(
        name="acct",
        mid_mode="hma",
        n_levels=3,
        step_atr=1.0,
        inventory_model=False,
        no_chase=False,
        clip_coin=1.0,
        max_position_coin=10.0,
        maker_fee_bps=10.0,
        taker_fee_bps=0.0,
        fee_buffer_bps=0.0,
        ewma_halflife=8.0,
        hma_period=8,
        atr_period=5,
    )
    r = run_grid_sim(bars, params=p)
    floor = fee_floor_half_price(100.0, maker_fee_bps=10.0, taker_fee_bps=0.0, fee_buffer_bps=0.0)
    # low=99.80 fills L1 (99.90) and L2 (99.80).
    assert r.n_fills == 2
    assert r.leftover_pos == pytest.approx(2.0)
    px1, px2 = 100.0 - floor, 100.0 - 2.0 * floor
    fee = (px1 + px2) * 10.0 * 1e-4
    cash = -(px1 + px2 + fee)
    assert r.fees_usd == pytest.approx(fee)
    assert r.inventory_mtm_usd == pytest.approx(202.0)
    assert r.fee_on_equity_usd == pytest.approx(cash + 202.0)


def test_promote_requires_both_baselines_and_rejects_pin() -> None:
    join = GridResult(
        name="join_1",
        n_fills=10,
        n_bars=10,
        hours=1.0,
        fee_on_equity_usd=-50.0,
        fees_usd=2.0,
        inventory_mtm_usd=0.0,
        leftover_pos=-5.0,
        max_abs_pos=10.0,
        max_drawdown_usd=20.0,
        mean_step_usd=0.1,
        mean_atr=0.2,
        fills_per_hour=10.0,
        time_at_hard_frac=0.0,
        n_bars_at_hard=0,
        params={"max_position_coin": 20.0},
    )
    hma = GridResult(
        name="hma_k15",
        n_fills=4,
        n_bars=10,
        hours=1.0,
        fee_on_equity_usd=-39.0,
        fees_usd=1.0,
        inventory_mtm_usd=-100.0,
        leftover_pos=-20.0,
        max_abs_pos=20.0,
        max_drawdown_usd=12.0,
        mean_step_usd=0.2,
        mean_atr=0.2,
        fills_per_hour=4.0,
        time_at_hard_frac=0.8,
        n_bars_at_hard=8,
        params={"max_position_coin": 20.0},
    )
    win = GridResult(
        name="grid_n3_s1",
        n_fills=8,
        n_bars=10,
        hours=1.0,
        fee_on_equity_usd=-10.0,
        fees_usd=1.5,
        inventory_mtm_usd=0.0,
        leftover_pos=-2.0,
        max_abs_pos=8.0,
        max_drawdown_usd=15.0,
        mean_step_usd=0.15,
        mean_atr=0.2,
        fills_per_hour=8.0,
        time_at_hard_frac=0.0,
        n_bars_at_hard=0,
        params={"max_position_coin": 20.0},
    )
    pinned = GridResult(
        name="grid_n3_s1_noinv",
        n_fills=20,
        n_bars=10,
        hours=1.0,
        fee_on_equity_usd=-5.0,
        fees_usd=3.0,
        inventory_mtm_usd=-400.0,
        leftover_pos=-20.0,
        max_abs_pos=20.0,
        max_drawdown_usd=10.0,
        mean_step_usd=0.15,
        mean_atr=0.2,
        fills_per_hour=20.0,
        time_at_hard_frac=0.7,
        n_bars_at_hard=7,
        params={"max_position_coin": 20.0},
    )
    g = promote_grid_arm(win, join, hma)
    assert g["pass"] is True
    g2 = promote_grid_arm(pinned, join, hma)
    assert g2["pass"] is False
    assert g2["hard_pinned"] is True
    late = GridResult(
        name="late_rail",
        n_fills=4,
        n_bars=10,
        hours=1.0,
        fee_on_equity_usd=-1.0,
        fees_usd=0.2,
        inventory_mtm_usd=-400.0,
        leftover_pos=-20.0,
        max_abs_pos=20.0,
        max_drawdown_usd=10.0,
        mean_step_usd=0.2,
        mean_atr=0.2,
        fills_per_hour=4.0,
        time_at_hard_frac=0.01,
        n_bars_at_hard=1,
        params={"max_position_coin": 20.0},
    )
    g3 = promote_grid_arm(late, join, hma)
    assert g3["hard_pinned"] is True
    assert g3["pass"] is False
    assert math.isfinite(g["dd_cap"])
