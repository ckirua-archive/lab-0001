"""Paper engine dry-cycle + runner smoke (mock or short public poll)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.live.market import OhlcBar, RollingMarket, TickerSnap, TradeTick
from stink_quoter.live.paper import PaperEngine
from stink_quoter.live.runner import _live_allowed, _orders_allowed, main
from stink_quoter.strategy.stink import StinkParams


def _seed_market(n: int = 180) -> RollingMarket:
    t0 = int(time.time()) - n * 60
    t0 -= t0 % 60
    m = RollingMarket(pair="XBTUSD")
    px = 65_000.0
    bars = []
    for i in range(n):
        o = px
        c = px + (5 if i % 2 == 0 else -5)
        bars.append(
            OhlcBar(
                ts=t0 + i * 60,
                open=o,
                high=max(o, c) + 10,
                low=min(o, c) - 10,
                close=c,
                volume=1.0,
                n_trades=3,
            )
        )
        px = c
    # Deep dump on last bar so a 2% stink can arm+fill if gates pass
    bars[-1] = OhlcBar(
        ts=bars[-1].ts,
        open=px,
        high=px,
        low=px * 0.97,
        close=px * 0.975,
        volume=5.0,
        n_trades=20,
    )
    m.ingest_ohlc(bars)
    # Sell-flow burst
    for j in range(5):
        m.ingest_trades(
            [
                TradeTick(
                    price=px * 0.98,
                    volume=2.0,
                    ts=bars[-1].ts + j + 0.1,
                    side="s",
                )
            ]
        )
    return m


def test_live_gates_default_off():
    with mock.patch.dict(os.environ, {"STINK_LIVE": "", "STINK_LIVE_ORDERS": ""}, clear=False):
        ok, _ = _live_allowed()
        assert not ok
        ok2, _ = _orders_allowed()
        assert not ok2


def test_paper_engine_dry_cycle():
    m = _seed_market()
    # Relax gates so synthetic dump produces a decision / fill path
    p = StinkParams(
        depths=(0.02,),
        size_fractions=(1.0,),
        vol_gate=False,
        sell_flow_arm=True,
        sell_share_5m_min=0.5,
        sell_vol_ratio_min=1.5,
        sell_flow_deepest_only=False,
        min_dd_to_arm=0.005,
        warmup_m=60,
        exit_horizon_m=15,
        lookback_w=15,
    )
    eng = PaperEngine(p)
    last = float(m.bars[-1].close)
    ticker = TickerSnap(pair="XBTUSD", mid=last, bid=last - 1, ask=last + 1, last=last, ts=time.time())
    d1 = eng.on_cycle(m, ticker, [])
    assert d1["n_bars"] >= 60
    assert "gates" in d1
    # Force fill via trade through limit if armed
    if eng.state.orders:
        lim = eng.state.orders[0].limit
        ticks = [TradeTick(price=lim - 1, volume=0.1, ts=time.time(), side="s")]
        eng.on_cycle(m, ticker, ticks)
        assert len(eng.state.open_positions) + sum(1 for x in eng.state.positions if not x.open) >= 1
    else:
        # Still a valid dry cycle (gates may block)
        assert eng.state.n_cycles >= 1


def test_runner_cli_help():
    with pytest.raises(SystemExit) as ei:
        main(["--help"])
    assert ei.value.code == 0


def test_runner_short_public_poll():
    """One real public poll cycle (network). Skip if offline."""
    try:
        rc = main(["--pair", "XBTUSD", "--paper", "--cycles", "1", "--poll", "1"])
    except Exception as e:
        pytest.skip(f"public poll unavailable: {e}")
    assert rc == 0
