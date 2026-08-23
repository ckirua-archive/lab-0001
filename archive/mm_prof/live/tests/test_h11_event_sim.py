"""Causal vs look-ahead H11 event book."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mm_prof.research.h11_event_sim import (
    H11EventParams,
    _minimal_data,
    run_h11_event_sim,
    select_best,
)
from mm_prof.research.h11_signal import h11_fade_events


def _bars_and_mids(n: int = 20, mid0: float = 100.0, dt_us: int = 3_600_000_000):
    ts = (np.arange(n, dtype=np.int64) + 1) * dt_us
    bars = {
        "symbol": np.full(n, "TEST", dtype=object),
        "bar_type": np.full(n, "time", dtype=object),
        "bar_size": np.full(n, "3600s", dtype=object),
        "bar_index": np.arange(n, dtype=np.int64),
        "bar_start": ts - dt_us + 1,
        "bar_end": ts,
        "bar_delta": np.zeros(n),
        "cum_delta": np.zeros(n),
        "buy_volume": np.ones(n),
        "sell_volume": np.ones(n),
        "total_volume": np.full(n, 2.0),
    }
    mid = np.full(n, mid0, dtype=np.float64)
    return bars, mid, ts


def _data(bars, mid):
    ts = bars["bar_end"]
    trades = {"ts": ts, "price": mid}
    return _minimal_data(Path("."), "TEST", trades, bars)


def test_causal_enters_after_confirmation_and_captures_post_window_move():
    bars, mid, _ = _bars_and_mids()
    # Stack at bar 2. Confirmation J=3 uses bars 3,4,5 (flat → absorbed).
    # After confirm, price drops 2% over hold=2 (bars 6,7) → short profits.
    mid[6:] = 98.0
    absorbed = {
        "i0": np.asarray([2], dtype=np.int64),
        "stack_ts": bars["bar_end"][2:3],
        "sign": np.asarray([-1.0]),
        "strength": np.asarray([1.0]),
        "mid0": np.asarray([100.0]),
    }
    causal = run_h11_event_sim(
        _data(bars, mid),
        H11EventParams(
            j=3,
            hold_bars=2,
            roundtrip_bps=0.0,
            entry_mode="causal",
            invalidate=False,
        ),
        bars=bars,
        mid=mid,
        absorbed=absorbed,
    )
    look = run_h11_event_sim(
        _data(bars, mid),
        H11EventParams(
            j=3,
            hold_bars=2,
            roundtrip_bps=0.0,
            entry_mode="lookahead",
            invalidate=False,
        ),
        bars=bars,
        mid=mid,
        absorbed=absorbed,
    )
    assert causal.stats["n_trades"] == 1
    assert look.stats["n_trades"] == 1
    # Causal entry at i0+J=5 (still 100), exit at 7 (98) → +2% on short.
    assert causal.entry_px[0] == 100.0
    assert causal.exit_px[0] == 98.0
    assert causal.pnl[0] == np.float64(0.02) or abs(float(causal.pnl[0]) - 0.02) < 1e-12
    # Lookahead enters at stack close (bar 2, px 100) and exits 2 bars later
    # still at 100 → 0, while causal made the post-confirm move.
    assert look.entry_ts[0] < causal.entry_ts[0]
    assert abs(float(look.pnl[0])) < 1e-12


def test_invalidation_cuts_hold_on_continuation():
    bars, mid, _ = _bars_and_mids()
    mid[7] = 101.0  # new high vs mid0 after causal entry at 5, hold 4
    absorbed = {
        "i0": np.asarray([2], dtype=np.int64),
        "stack_ts": bars["bar_end"][2:3],
        "sign": np.asarray([-1.0]),
        "strength": np.asarray([1.0]),
        "mid0": np.asarray([100.0]),
    }
    res = run_h11_event_sim(
        _data(bars, mid),
        H11EventParams(
            j=3,
            hold_bars=4,
            roundtrip_bps=0.0,
            entry_mode="causal",
            invalidate=True,
            delta_bps=5.0,
        ),
        bars=bars,
        mid=mid,
        absorbed=absorbed,
    )
    assert res.stats["n_trades"] == 1
    assert bool(res.invalidated[0])
    # 5 bps of 100 = 0.05; 101 >= 100.05 → stop at bar 7
    assert res.exit_px[0] == 101.0


def test_overlap_skip_keeps_one_position():
    bars, mid, _ = _bars_and_mids()
    absorbed = {
        "i0": np.asarray([2, 3], dtype=np.int64),
        "stack_ts": bars["bar_end"][[2, 3]],
        "sign": np.asarray([-1.0, -1.0]),
        "strength": np.asarray([1.0, 1.0]),
        "mid0": np.asarray([100.0, 100.0]),
    }
    res = run_h11_event_sim(
        _data(bars, mid),
        H11EventParams(
            j=1,
            hold_bars=4,
            roundtrip_bps=0.0,
            entry_mode="causal",
            overlap="skip",
            invalidate=False,
        ),
        bars=bars,
        mid=mid,
        absorbed=absorbed,
    )
    assert res.stats["n_trades"] == 1


def test_select_best_uses_in_sample_only():
    rows = [
        {
            "entry_mode": "causal",
            "n_is": 40,
            "sharpe_is": 1.2,
            "sharpe_oos": -3.0,
        },
        {
            "entry_mode": "causal",
            "n_is": 40,
            "sharpe_is": 0.4,
            "sharpe_oos": 9.0,
        },
        {
            "entry_mode": "lookahead",
            "n_is": 40,
            "sharpe_is": 50.0,
            "sharpe_oos": 50.0,
        },
    ]
    best = select_best(rows)
    assert best is not None
    assert best["sharpe_is"] == 1.2


def test_immediate_fades_stack_without_waiting():
    bars, mid, _ = _bars_and_mids()
    # Continuation after stack — absorption filter would reject; immediate still enters.
    mid[3:] = 102.0
    absorbed = {
        "i0": np.asarray([2], dtype=np.int64),
        "stack_ts": bars["bar_end"][2:3],
        "sign": np.asarray([-1.0]),
        "strength": np.asarray([1.0]),
        "mid0": np.asarray([100.0]),
    }
    res = run_h11_event_sim(
        _data(bars, mid),
        H11EventParams(
            j=3,
            hold_bars=2,
            roundtrip_bps=0.0,
            entry_mode="immediate",
            invalidate=True,
        ),
        bars=bars,
        mid=mid,
        absorbed=absorbed,
    )
    assert res.stats["n_trades"] == 1
    assert res.entry_px[0] == 100.0
    # Continuation invalidates at bar 3 (102 >= 100.05)
    assert bool(res.invalidated[0])
    assert res.exit_px[0] == 102.0


def test_h11_fade_events_empty_without_stacks():
    bars, mid, _ = _bars_and_mids()
    ts, sign, strength = h11_fade_events(_data(bars, mid))
    assert ts.size == 0
    assert sign.size == 0
    assert strength.size == 0
