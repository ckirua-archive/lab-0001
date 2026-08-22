#!/usr/bin/env python3
"""Synthetic MM tick-to-trade latency bench (Tier A3 / B4 hook).

Measures local path timestamps on a mocked event loop:
  ticker_rx → should_requote → reconcile_start → submit_done

Usage::

    python3 gateway-cpp/bench/bench_mm_tick_to_trade.py
    python3 gateway-cpp/bench/bench_mm_tick_to_trade.py --mode tick_mm

Does not submit live orders.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _pctl(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[int(p * (len(s) - 1))]


def bench_inventory_mm(*, bursts: int = 50) -> dict[str, float]:
    from stink_quoter.futures.inventory_mm.engine import InventoryMmEngine
    from stink_quoter.futures.inventory_mm.event_loop import MmEventLoop, MmEventLoopConfig
    from stink_quoter.futures.inventory_mm.signals import InventorySignalEngine
    from stink_quoter.futures.rest import FutInstrumentMeta

    meta = {
        "PF_XBTUSD": FutInstrumentMeta(
            symbol="PF_XBTUSD",
            tick_size=0.5,
            size_decimals=4,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        )
    }
    sig = InventorySignalEngine(pairs=["PF_XBTUSD"])
    sig.set_last_target("PF_XBTUSD", 0.1)
    engine = InventoryMmEngine(["PF_XBTUSD"], meta, signal_engine=sig, pair_cap_usd=10.0)
    engine.set_target("PF_XBTUSD", 0.1, 50_000.0)
    broker = mock.Mock()
    broker.sync_positions_on_wake = mock.Mock()
    broker.reconcile = mock.Mock(return_value=[])

    kraken = mock.Mock()
    kraken.connected = mock.Mock(return_value=True)
    kraken.wait = mock.Mock(return_value=True)
    kraken.notify = mock.Mock()
    kraken.bars = mock.Mock(return_value=[])
    mids = [49_900.0 + (i % 5) * 20.0 for i in range(bursts)]
    kraken.tickers = mock.Mock(side_effect=lambda _p: {"PF_XBTUSD": mock.Mock(mid=mids.pop(0) if mids else 50_000.0)})

    loop = MmEventLoop(
        pairs=["PF_XBTUSD"],
        kraken=kraken,
        binance=mock.Mock(),
        sig=sig,
        engine=engine,
        broker=broker,
        dry_run=True,
        config=MmEventLoopConfig(requote_min_ms=0.0, mid_drift_bps=1.0, max_idle_s=5.0),
    )
    loop.last_quote_mid["PF_XBTUSD"] = 49_800.0

    wake_to_reconcile: list[float] = []
    reconcile_to_submit: list[float] = []

    for i in range(bursts):
        mid = 49_900.0 + (i % 5) * 20.0
        kraken.tickers = mock.Mock(return_value={"PF_XBTUSD": mock.Mock(mid=mid)})
        t_rx = time.monotonic()
        if not loop.should_requote("PF_XBTUSD", mid, "ticker"):
            continue
        t_reconcile = time.monotonic()
        loop.refresh_quotes("PF_XBTUSD", mid, "ticker")
        t_done = time.monotonic()
        wake_to_reconcile.append((t_reconcile - t_rx) * 1000.0)
        reconcile_to_submit.append((t_done - t_reconcile) * 1000.0)

    return {
        "wake_reconcile_p50_ms": _pctl(wake_to_reconcile, 0.50),
        "wake_reconcile_p99_ms": _pctl(wake_to_reconcile, 0.99),
        "reconcile_submit_p50_ms": _pctl(reconcile_to_submit, 0.50),
        "reconcile_submit_p99_ms": _pctl(reconcile_to_submit, 0.99),
        "n": float(len(wake_to_reconcile)),
    }


def bench_tick_mm(*, bursts: int = 50) -> dict[str, float]:
    from stink_quoter.futures.tick_mm.engine import TickMmEngine
    from stink_quoter.futures.tick_mm.profile_bridge import TickMmProfileBridge
    from stink_quoter.futures.rest import FutInstrumentMeta

    meta = {
        "PF_XBTUSD": FutInstrumentMeta(
            symbol="PF_XBTUSD",
            tick_size=0.5,
            size_decimals=4,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        )
    }
    bridge = TickMmProfileBridge(pairs=["PF_XBTUSD"])
    engine = TickMmEngine(["PF_XBTUSD"], meta, bridge=bridge, pair_cap_usd=10.0)
    latencies: list[float] = []
    for i in range(bursts):
        mid = 50_000.0 + (i % 3) * 10.0
        t0 = time.monotonic()
        engine.desired_quotes("PF_XBTUSD", mid=mid)
        latencies.append((time.monotonic() - t0) * 1000.0)
    return {
        "decision_p50_ms": _pctl(latencies, 0.50),
        "decision_p99_ms": _pctl(latencies, 0.99),
        "n": float(len(latencies)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="MM tick-to-trade bench")
    ap.add_argument("--mode", choices=("inventory_mm", "tick_mm", "both"), default="both")
    ap.add_argument("--bursts", type=int, default=50)
    args = ap.parse_args()

    if args.mode in ("inventory_mm", "both"):
        inv = bench_inventory_mm(bursts=args.bursts)
        print(
            f"inventory_mm n={int(inv['n'])} "
            f"wake→reconcile p50={inv['wake_reconcile_p50_ms']:.3f}ms "
            f"p99={inv['wake_reconcile_p99_ms']:.3f}ms "
            f"reconcile→submit p50={inv['reconcile_submit_p50_ms']:.3f}ms "
            f"p99={inv['reconcile_submit_p99_ms']:.3f}ms"
        )

    if args.mode in ("tick_mm", "both"):
        tick = bench_tick_mm(bursts=args.bursts)
        print(
            f"tick_mm n={int(tick['n'])} "
            f"book→decision p50={tick['decision_p50_ms']:.3f}ms "
            f"p99={tick['decision_p99_ms']:.3f}ms"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
