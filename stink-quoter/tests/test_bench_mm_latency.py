"""Unit test wrapper for research/bench_mm_latency.py."""

from __future__ import annotations

from research.bench_mm_latency import run_bench


def test_bench_mm_latency_runs() -> None:
    stats = run_bench(bursts=3, requote_min_ms=0.0)
    assert stats["n"] >= 3.0
    assert stats["wake_to_reconcile_p99_ms"] >= 0.0
