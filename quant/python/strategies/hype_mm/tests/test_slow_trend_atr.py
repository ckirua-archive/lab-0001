"""HMA / EWMA / Wilder ATR math + fee-on accounting for the slow HYPE model."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from hype_mm.research.slow_trend_atr import (
    resample_ohlc,
    SlowParams,
    ewma_halflife,
    fee_floor_half_price,
    hull_moving_average,
    promote_vs_baseline,
    rolling_hma,
    rolling_wma,
    run_bar_sim,
    true_range,
    wilder_atr,
    wma_last,
)


def test_wma_last_matches_weighted_sum() -> None:
    vals = [float(i) for i in range(1, 21)]
    w = wma_last(vals, 5)
    assert w is not None
    assert abs(w - (16 + 2 * 17 + 3 * 18 + 4 * 19 + 5 * 20) / 15.0) < 1e-12
    assert wma_last(vals[:3], 5) is None


def test_hma_of_ramp_is_finite_and_near_end() -> None:
    vals = [float(i) for i in range(1, 40)]
    h = hull_moving_average(vals, 21)
    assert h is not None and math.isfinite(h)
    # HMA of a straight line tracks the last point closely.
    assert abs(h - vals[-1]) < 1.5
    arr = rolling_hma(vals, 8)
    assert math.isfinite(float(arr[-1]))
    assert all(math.isnan(float(x)) for x in arr[:7])


def test_rolling_wma_matches_wma_last() -> None:
    vals = [10.0, 11.0, 12.0, 13.0, 14.0]
    rw = rolling_wma(vals, 3)
    assert abs(float(rw[-1]) - float(wma_last(vals, 3) or 0.0)) < 1e-12


def test_ewma_half_life_halfway_on_step() -> None:
    # Constant 0 then a step to 1; after exactly one half-life the EWMA is 0.5.
    hl = 8.0
    x = [0.0] * 5 + [1.0] * int(hl)
    e = ewma_halflife(x, hl)
    assert abs(float(e[4]) - 0.0) < 1e-12
    assert abs(float(e[4 + int(hl)]) - 0.5) < 1e-9


def test_wilder_atr_seed_and_recurse() -> None:
    # Two 2-wide bars: first TR uses H-L (no prev close), second includes gaps.
    high = [12.0, 12.0, 13.0]
    low = [10.0, 10.0, 10.0]
    close = [11.0, 11.0, 11.0]
    atr = wilder_atr(high, low, close, period=2)
    assert math.isnan(float(atr[0]))
    # TR0=2, TR1=max(2,1,1)=2 -> seed ATR=2. Then TR2=max(3,2,1)=3
    # ATR2 = (2*(2-1) + 3) / 2 = 2.5
    assert abs(float(atr[1]) - 2.0) < 1e-12
    assert abs(float(atr[2]) - 2.5) < 1e-12
    assert abs(true_range(12.0, 10.0, 10.0) - 2.0) < 1e-12


def test_fee_floor_covers_maker_taker_and_join_floor() -> None:
    mid = 80.0
    half = fee_floor_half_price(mid, maker_fee_bps=1.5, taker_fee_bps=3.5, fee_buffer_bps=0.5)
    # Full spread ≥ maker+taker+buffer = 5.5 bp → half ≥ 2.75 bp.
    assert half >= mid * 5.5e-4 / 2.0 - 1e-12
    # Also ≥ join_as half floor (maker+buffer = 2.0 bp).
    assert half >= mid * 2.0e-4 - 1e-12


def _bars(rows: list[tuple[int, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ts_ms": t, "open": o, "high": h, "low": lo, "close": c, "volume": 1.0}
            for t, o, h, lo, c in rows
        ]
    )


def test_fee_on_single_buy_then_mark() -> None:
    # Zero-range warmup so quotes never fill; last bar wicks through the bid.
    rows = [(i * 60_000, 100.0, 100.0, 100.0, 100.0) for i in range(50)]
    rows.append((50 * 60_000, 100.0, 100.0, 98.0, 101.0))
    bars = _bars(rows)
    p = SlowParams(
        name="acct",
        mid_mode="mid_join",
        k_atr=0.0,
        inv_lambda=0.0,
        clip_coin=1.0,
        max_position_coin=10.0,
        maker_fee_bps=10.0,
        taker_fee_bps=0.0,
        fee_buffer_bps=0.0,
        ewma_halflife=5.0,
        hma_period=8,
        atr_period=5,
    )
    r = run_bar_sim(bars, params=p)
    assert r.n_fills == 1
    assert r.leftover_pos == pytest.approx(1.0)
    assert r.inventory_mtm_usd == pytest.approx(101.0)
    half = fee_floor_half_price(100.0, maker_fee_bps=10.0, taker_fee_bps=0.0, fee_buffer_bps=0.0)
    fill_px = 100.0 - half
    fee = fill_px * 1.0 * 10.0 * 1e-4
    cash = -(fill_px + fee)
    assert r.fees_usd == pytest.approx(fee)
    assert r.fee_on_equity_usd == pytest.approx(cash + 101.0)


def test_fee_on_round_trip_fees_eat_spread() -> None:
    """Fee-floor half = 10 bp and maker = 10 bp => flat leftover, fee-on ~ 0."""
    rows = [(i * 60_000, 100.0, 100.0, 100.0, 100.0) for i in range(50)]
    rows.append((50 * 60_000, 100.0, 102.0, 98.0, 100.0))
    bars = _bars(rows)
    p = SlowParams(
        name="rt",
        mid_mode="mid_join",
        clip_coin=2.0,
        max_position_coin=20.0,
        maker_fee_bps=10.0,
        taker_fee_bps=0.0,
        fee_buffer_bps=0.0,
        ewma_halflife=8.0,
        atr_period=5,
        hma_period=8,
    )
    r = run_bar_sim(bars, params=p)
    assert r.n_fills == 2
    assert r.leftover_pos == pytest.approx(0.0)
    assert r.inventory_mtm_usd == pytest.approx(0.0)
    assert r.fees_usd > 0.0
    assert r.fee_on_equity_usd == pytest.approx(0.0, abs=1e-9)


def test_promote_gates() -> None:
    from hype_mm.research.slow_trend_atr import SlowResult

    base = SlowResult(
        name="hft_baseline",
        n_fills=10,
        n_bars=10,
        hours=1.0,
        fee_on_equity_usd=-5.0,
        fees_usd=1.0,
        inventory_mtm_usd=0.0,
        leftover_pos=0.0,
        max_abs_pos=10.0,
        max_drawdown_usd=8.0,
        mean_half_usd=0.1,
        mean_atr=0.2,
        fills_per_hour=10.0,
        params={},
    )
    win = SlowResult(
        name="blend",
        n_fills=4,
        n_bars=10,
        hours=1.0,
        fee_on_equity_usd=-1.0,
        fees_usd=0.4,
        inventory_mtm_usd=0.0,
        leftover_pos=0.0,
        max_abs_pos=12.0,
        max_drawdown_usd=9.0,
        mean_half_usd=0.2,
        mean_atr=0.2,
        fills_per_hour=4.0,
        params={},
    )
    blow = SlowResult(
        name="wide",
        n_fills=2,
        n_bars=10,
        hours=1.0,
        fee_on_equity_usd=10.0,
        fees_usd=0.1,
        inventory_mtm_usd=50.0,
        leftover_pos=20.0,
        max_abs_pos=20.0,
        max_drawdown_usd=20.0,
        mean_half_usd=0.3,
        mean_atr=0.2,
        fills_per_hour=2.0,
        params={},
    )
    g = promote_vs_baseline(win, base)
    assert g["pass"] is True
    g2 = promote_vs_baseline(blow, base)
    assert g2["pass"] is False
    assert g2["pos_ok"] is False or g2["dd_ok"] is False


def test_resample_ohlc_ts_ms_is_milliseconds() -> None:
    rows = [(1_787_041_620_000 + i * 60_000, 100.0 + i * 0.01, 100.2, 99.8, 100.0) for i in range(15)]
    bars = _bars(rows)
    out = resample_ohlc(bars, "5min")
    assert len(out) >= 2
    assert out["ts_ms"].iloc[0] >= 1_000_000_000_000  # ms epoch, not seconds
    step = int(out["ts_ms"].iloc[1] - out["ts_ms"].iloc[0])
    assert step == 300_000
