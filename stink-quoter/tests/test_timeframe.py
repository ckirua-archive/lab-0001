"""Multi-interval dense bars + backtest smoke."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.data import Trades
from stink_quoter.strategy import build_dense_bars, run_backtest, tuned_params


def _tiny_trades(n: int = 5_000) -> Trades:
    rng = np.random.default_rng(2)
    t0 = 1_767_225_600.0
    ts = t0 + np.sort(rng.uniform(0, 3 * 86400, size=n))
    px = 90_000 + np.cumsum(rng.normal(0, 5, size=n))
    vol = rng.uniform(0.001, 0.05, size=n)
    side = np.where(rng.random(n) > 0.45, "s", "b")
    return Trades(pair="XBTUSD", ts=ts, price=px, volume=vol, side=side)


def test_build_dense_bars_intervals():
    tr = _tiny_trades()
    b1 = build_dense_bars(tr, interval=1)
    b5 = build_dense_bars(tr, interval=5)
    b15 = build_dense_bars(tr, interval=15)
    assert b1.bar_minutes == 1
    assert b5.bar_minutes == 5
    assert b15.bar_minutes == 15
    assert len(b5) < len(b1)
    assert len(b15) < len(b5)
    p = tuned_params().with_updates(warmup_m=60, vol_gate=False, sell_flow_arm=False, min_dd_to_arm=0.0)
    r1 = run_backtest(b1, p)
    r5 = run_backtest(b5, p)
    assert r1.n_bars == len(b1)
    assert r5.n_bars == len(b5)
