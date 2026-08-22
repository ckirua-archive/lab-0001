#!/usr/bin/env python3
"""Synthetic tick-to-trade latency bench for inventory MM event loop (Tier A3).

Measures local path timestamps on a mocked gateway:
  ticker_rx → should_requote → reconcile_start → submit_done

Usage::

    python3 research/bench_mm_latency.py [--bursts 5] [--requote-min-ms 0]

Outputs summary p50/p99 in milliseconds (local path only; excludes Kraken REST).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.inventory_mm.broker import InventoryMmBroker
from stink_quoter.futures.inventory_mm.engine import InventoryMmEngine
from stink_quoter.futures.inventory_mm.event_loop import MmEventLoop, MmEventLoopConfig
from stink_quoter.futures.inventory_mm.signals import InventorySignalEngine
from stink_quoter.futures.rest import FutInstrumentMeta


def _percentile(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    xs = sorted(samples)
    return xs[int(p * (len(xs) - 1))]


@dataclass
class LatencySample:
    ticker_rx_ms: float = 0.0
    should_requote_ms: float = 0.0
    reconcile_start_ms: float = 0.0
    submit_done_ms: float = 0.0


@dataclass
class BenchHarness:
    loop: MmEventLoop
    broker: InventoryMmBroker
    pair: str = "PF_XBTUSD"
    mid: float = 50000.0
    samples: list[LatencySample] = field(default_factory=list)

    def run_burst(self) -> LatencySample:
        t_ticker = time.monotonic()
        self.loop.schedule_ticker()
        t_should = time.monotonic()
        ok = self.loop.should_requote(self.pair, self.mid + 50.0, "ticker")
        t_reconcile = time.monotonic()
        if ok:
            self.loop.refresh_quotes(self.pair, self.mid + 50.0, "ticker")
        t_done = time.monotonic()
        base = t_ticker
        sample = LatencySample(
            ticker_rx_ms=(t_should - base) * 1000.0,
            should_requote_ms=(t_reconcile - base) * 1000.0,
            reconcile_start_ms=(t_reconcile - base) * 1000.0,
            submit_done_ms=(t_done - base) * 1000.0,
        )
        self.samples.append(sample)
        return sample


def _build_harness(*, requote_min_ms: float) -> BenchHarness:
    pair = "PF_XBTUSD"
    meta = {
        pair: FutInstrumentMeta(
            symbol=pair,
            tick_size=0.5,
            size_decimals=4,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        )
    }
    sig = InventorySignalEngine(pairs=[pair])
    sig.set_last_target(pair, 0.1)
    engine = InventoryMmEngine([pair], meta, signal_engine=sig, pair_cap_usd=10.0)
    engine.set_target(pair, 0.1, 50000.0)

    router = mock.Mock()

    def _submit(*_a: Any, **_kw: Any) -> dict[str, Any]:
        time.sleep(0.001)
        return {"result": "dry_run", "submit_us": 1000}

    router.submit = mock.Mock(side_effect=_submit)
    router.cancel_order = mock.Mock(return_value={"result": "ok"})
    client = mock.Mock()
    client.fills_since = mock.Mock(return_value={"cursor": 0, "fills": []})
    client.open_positions = mock.Mock(return_value=[])
    broker = InventoryMmBroker(client=client, engine=engine, router=router, dry_run=True)
    kraken = mock.Mock()
    kraken.connected = mock.Mock(return_value=True)
    kraken.wait = mock.Mock(return_value=True)
    kraken.notify = mock.Mock()
    kraken.tickers = mock.Mock(return_value={pair: mock.Mock(mid=50000.0)})
    kraken.bars = mock.Mock(return_value=[])
    binance = mock.Mock()
    cfg = MmEventLoopConfig(requote_min_ms=requote_min_ms, mid_drift_bps=5.0, max_idle_s=5.0)
    loop = MmEventLoop(
        pairs=[pair],
        kraken=kraken,
        binance=binance,
        sig=sig,
        engine=engine,
        broker=broker,
        dry_run=True,
        config=cfg,
    )
    loop.last_quote_mid[pair] = 49900.0
    return BenchHarness(loop=loop, broker=broker, pair=pair)


def run_bench(*, bursts: int, requote_min_ms: float) -> dict[str, float]:
    harness = _build_harness(requote_min_ms=requote_min_ms)
    for _ in range(bursts):
        harness.run_burst()
        time.sleep(0.002)
    wake_to_reconcile = [s.reconcile_start_ms for s in harness.samples]
    mid_to_submit = [s.submit_done_ms for s in harness.samples]
    return {
        "n": float(len(harness.samples)),
        "wake_to_reconcile_p50_ms": _percentile(wake_to_reconcile, 0.50),
        "wake_to_reconcile_p99_ms": _percentile(wake_to_reconcile, 0.99),
        "mid_to_submit_p50_ms": _percentile(mid_to_submit, 0.50),
        "mid_to_submit_p99_ms": _percentile(mid_to_submit, 0.99),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Inventory MM tick-to-trade latency bench")
    p.add_argument("--bursts", type=int, default=20)
    p.add_argument("--requote-min-ms", type=float, default=0.0)
    args = p.parse_args()
    stats = run_bench(bursts=args.bursts, requote_min_ms=args.requote_min_ms)
    print(
        "mm_tick_to_trade  n={n:.0f}  "
        "wake→reconcile p50={wake_to_reconcile_p50_ms:.3f}ms p99={wake_to_reconcile_p99_ms:.3f}ms  "
        "mid→submit p50={mid_to_submit_p50_ms:.3f}ms p99={mid_to_submit_p99_ms:.3f}ms".format(
            **stats
        )
    )
    print("  SLO targets (local, ex-REST): wake→reconcile p99 < 5 ms; mid→requote p99 < 100 ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
