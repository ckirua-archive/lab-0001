"""Tests for multipair global inventory + HYPE alias."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.data import resolve_pair
from stink_quoter.strategy.multipair import (
    multipair_paper_params,
    prepare_pair,
    run_multipair_backtest,
)
from stink_quoter.strategy.sim import DenseBars
from stink_quoter.strategy.stink import StinkParams


def test_hype_alias():
    assert resolve_pair("HYPE") == "HYPEUSD"
    assert resolve_pair("HYPEUSD") == "HYPEUSD"


def _synth(pair: str, n: int = 250, *, dump_at: int = 180, px: float = 100.0, seed: int = 0) -> DenseBars:
    rng = np.random.default_rng(seed)
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    close = px + np.cumsum(rng.normal(0, px * 0.0002, size=n))
    if 0 < dump_at < n:
        close[dump_at:] = close[dump_at] * 0.97
    high = close + px * 0.0003
    low = close - px * 0.0003
    if 0 < dump_at < n:
        low[dump_at] = close[dump_at - 1] * 0.96
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    sell = np.zeros(n)
    buy = np.ones(n)
    if 0 < dump_at < n:
        sell[dump_at - 4 : dump_at + 1] = 10.0
        buy[dump_at - 4 : dump_at + 1] = 1.0
    return DenseBars(
        pair=pair,
        ts=ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=np.ones(n),
        sell_vol=sell,
        buy_vol=buy,
        bar_minutes=1,
    )


def test_global_max_positions_one_across_pairs():
    """Two pairs dump same bar → only one global fill when max_positions=1."""
    a = _synth("AAAUSD", dump_at=180, px=100.0, seed=1)
    b = _synth("BBBUSD", dump_at=180, px=50.0, seed=2)
    # Align timestamps exactly (already same grid).
    p = StinkParams(
        depths=(0.02,),
        size_fractions=(1.0,),
        vol_gate=False,
        sell_flow_arm=False,
        min_dd_to_arm=0.005,
        exit_horizon_m=15,
        max_positions=1,
        warmup_m=30,
        session_gate=False,
        sizing_mode="flat",
        base_size=1.0,
    )
    states = [prepare_pair("AAAUSD", a, p), prepare_pair("BBBUSD", b, p)]
    res = run_multipair_backtest(states, p, max_positions_global=1)
    # At the shared dump minute at most one new position; total fills can be >1 over time
    # but never two opens overlapping — check no two fills share fill_ts while both open.
    by_ts: dict[int, list[str]] = {}
    for pos in res.positions:
        by_ts.setdefault(pos.fill_ts, []).append(pos.pair)
    assert all(len(v) == 1 for v in by_ts.values())
    assert res.fills >= 1


def test_multipair_paper_clears_base_qty_cap():
    p = multipair_paper_params()
    assert p.sizing_mode == "risk"
    assert p.equity_usd == 100.0
    assert p.max_base_qty is None
    assert p.max_notional == 40.0


def test_fill_touches_modes():
    from stink_quoter.strategy.sim import fill_touches

    n = 3
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    bars = DenseBars(
        pair="TEST",
        ts=ts,
        open=np.array([100.0, 100.0, 100.0]),
        high=np.array([101.0, 101.0, 101.0]),
        low=np.array([98.0, 98.5, 99.5]),
        close=np.array([100.5, 99.0, 100.0]),
        volume=np.ones(n),
        sell_vol=np.array([1.0, 5.0, 0.5]),
        buy_vol=np.array([2.0, 1.0, 3.0]),
        bar_minutes=1,
    )
    limit = 99.0
    assert fill_touches(bars, 0, limit, fill_mode="bar_low")  # low 98
    assert not fill_touches(bars, 0, limit, fill_mode="close_le_limit")  # close 100.5
    assert not fill_touches(bars, 0, limit, fill_mode="sell_aggression")  # buy>sell
    assert fill_touches(bars, 1, limit, fill_mode="close_le_limit")  # close 99
    assert fill_touches(bars, 1, limit, fill_mode="sell_aggression")  # sell>buy
    assert not fill_touches(bars, 2, limit, fill_mode="bar_low")  # low 99.5 > limit
