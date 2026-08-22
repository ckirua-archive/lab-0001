#!/usr/bin/env python3
"""E2E tick MM latency bench — book/ticker update → resting quote decision path.

Extends Tier A tick-to-trade instrumentation for the tick MM bot (Tier B4).
Measures local decision + reconcile timestamps without live gateway submit.

Usage::

    PYTHONPATH=/home/dev/dev/lab/stink-quoter:/home/dev/dev/lab/mm_prof \\
      python research/bench_tick_mm_latency.py [--bursts 50]

SLO (initial, paper canary):
  - ticker_rx → decision_done p99 < 5 ms
  - decision_done → reconcile_done p99 < 10 ms (dry_run router)
  - end-to-end p99 < 50 ms excluding REST submit ack
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
_MM_PROF = _ROOT.parent / "mm_prof"
for p in (_ROOT, _MM_PROF):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mm_prof.strategy.params import SPEC_VERSION, StrategyParams

from stink_quoter.futures.inventory_mm.signals import pf_to_binance_um
from stink_quoter.futures.rest import FutInstrumentMeta
from stink_quoter.futures.tick_mm.broker import TickMmBroker
from stink_quoter.futures.tick_mm.engine import TickMmEngine
from stink_quoter.futures.tick_mm.event_loop import TickMmEventLoop, TickMmEventLoopConfig
from stink_quoter.futures.tick_mm.profile_bridge import TickMmProfileBridge


def _meta() -> dict[str, FutInstrumentMeta]:
    return {
        "PF_XBTUSD": FutInstrumentMeta(
            symbol="PF_XBTUSD",
            tick_size=0.5,
            size_decimals=4,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        )
    }


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    return ys[int(p * (len(ys) - 1))]


def run_bench(*, bursts: int, mid_start: float, mid_step_bps: float) -> dict[str, float]:
    pair = "PF_XBTUSD"
    params = StrategyParams()
    bridge = TickMmProfileBridge(pairs=[pair], params=params)
    engine = TickMmEngine([pair], _meta(), bridge=bridge, pair_cap_usd=10.0, params=params)
    router = mock.Mock()
    router.submit = mock.Mock(return_value={"result": "dry_run"})
    router.cancel_order = mock.Mock(return_value={"result": "dry_run"})
    broker = TickMmBroker(client=mock.Mock(), engine=engine, router=router, dry_run=True)

    kraken = mock.Mock()
    kraken.connected = mock.Mock(return_value=True)
    kraken.wait = mock.Mock(return_value=False)
    kraken.notify = mock.Mock()
    mid = mid_start
    kraken.tickers = mock.Mock(
        side_effect=lambda _pairs: {pair: mock.Mock(mid=mid)}
    )

    binance = mock.Mock()
    binance.drain_trades = mock.Mock(return_value=([], 0))
    binance.toxicity_snapshot = mock.Mock(return_value={"valid": False})
    binance.band_depths = mock.Mock(return_value={"valid": False})

    loop = TickMmEventLoop(
        pairs=[pair],
        kraken=kraken,
        binance=binance,
        engine=engine,
        broker=broker,
        bridge=bridge,
        dry_run=True,
        config=TickMmEventLoopConfig(requote_min_ms=0.0, mid_drift_bps=1.0, max_idle_s=0.01),
    )

    decision_us: list[float] = []
    reconcile_us: list[float] = []
    e2e_us: list[float] = []

    for i in range(bursts):
        mid = mid_start * (1.0 + (i * mid_step_bps) * 1e-4)
        kraken.tickers = mock.Mock(
            side_effect=lambda _pairs, m=mid: {pair: mock.Mock(mid=m)}
        )
        t0 = time.monotonic()
        loop.bridge.ingest_binance(binance, now_ms=int(time.time() * 1000))
        t1 = time.monotonic()
        intents = engine.desired_quotes(pair, mid=mid)
        t2 = time.monotonic()
        broker.reconcile(intents, bar_ts=int(time.time()), reason="bench")
        t3 = time.monotonic()
        decision_us.append((t2 - t1) * 1e6)
        reconcile_us.append((t3 - t2) * 1e6)
        e2e_us.append((t3 - t0) * 1e6)

    return {
        "spec_version": SPEC_VERSION,
        "bursts": float(bursts),
        "decision_p50_us": statistics.median(decision_us),
        "decision_p99_us": _percentile(decision_us, 0.99),
        "reconcile_p50_us": statistics.median(reconcile_us),
        "reconcile_p99_us": _percentile(reconcile_us, 0.99),
        "e2e_p50_us": statistics.median(e2e_us),
        "e2e_p99_us": _percentile(e2e_us, 0.99),
        "um_symbol": pf_to_binance_um(pair),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Tick MM E2E latency bench (dry_run)")
    ap.add_argument("--bursts", type=int, default=100)
    ap.add_argument("--mid-start", type=float, default=50_000.0)
    ap.add_argument("--mid-step-bps", type=float, default=6.0)
    args = ap.parse_args()
    stats = run_bench(bursts=args.bursts, mid_start=args.mid_start, mid_step_bps=args.mid_step_bps)
    print(f"tick_mm bench spec={stats['spec_version']} bursts={int(stats['bursts'])}")
    print(
        f"  decision_us p50={stats['decision_p50_us']:.0f} p99={stats['decision_p99_us']:.0f}"
    )
    print(
        f"  reconcile_us p50={stats['reconcile_p50_us']:.0f} p99={stats['reconcile_p99_us']:.0f}"
    )
    print(f"  e2e_us p50={stats['e2e_p50_us']:.0f} p99={stats['e2e_p99_us']:.0f}")
    ok = stats["e2e_p99_us"] < 50_000.0
    print(f"  slo_e2e_p99_lt_50ms={'PASS' if ok else 'REVIEW'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
