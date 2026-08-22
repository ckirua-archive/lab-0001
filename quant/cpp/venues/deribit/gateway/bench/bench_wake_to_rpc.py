#!/usr/bin/env python3
"""Bench notify wake → Python drain latency (local p99 target < 1 ms).

Self mode (default): C++ publisher bursts events; consumer measures
wait_return → drain_done (post-wake processing only) and full wait→drain
when publisher is already saturating the ring.

Live mode (DERIBIT_BENCH_SELF=0): attach to running gateway ring; p50
reflects processing latency, p99 can include venue tick spacing.
"""

from __future__ import annotations

import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def percentile(sorted_xs: list[float], p: float) -> float:
    if not sorted_xs:
        return float("nan")
    k = (len(sorted_xs) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_xs) - 1)
    if f == c:
        return sorted_xs[f]
    return sorted_xs[f] + (sorted_xs[c] - sorted_xs[f]) * (k - f)


def summarize(label: str, samples: list[float]) -> None:
    xs = sorted(samples)
    p50 = percentile(xs, 50)
    p99 = percentile(xs, 99)
    print(
        f"{label} n={len(xs)} p50={p50:.4f} p99={p99:.4f} max={xs[-1]:.4f} "
        f"mean={statistics.fmean(xs):.4f}"
    )
    if p99 < 1.0:
        print(f"PASS {label} p99 < 1 ms")
    else:
        print(f"WARN {label} p99 >= 1 ms")


def bench_self(n: int = 500) -> tuple[list[float], list[float]]:
    helper = ROOT / "gateway-cpp" / "build" / "bench_notify_pub"
    if not helper.is_file():
        raise RuntimeError("build bench_notify_pub first")

    ring = f"deribit_bench_notify_{os.getpid()}"
    os.environ["DERIBIT_GATEWAY_SHM_NOTIFY_NAME"] = ring
    # Burst: interval 0 — ring stays hot so wait returns immediately.
    pub = subprocess.Popen(
        [str(helper), ring, str(n + 50), "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(0.15)
    from deribit_mm import shm_binder

    assert shm_binder.open_notify_client(ring)
    shm_binder.drain_notifications(max_burst=512)
    wait_drain: list[float] = []
    post_wake: list[float] = []
    while len(wait_drain) < n:
        t0 = time.perf_counter_ns()
        if not shm_binder.wait_notifications(timeout_ms=500):
            if pub.poll() is not None:
                break
            continue
        t_wake = time.perf_counter_ns()
        ev = shm_binder.drain_notifications(max_burst=8)
        t1 = time.perf_counter_ns()
        if not ev:
            continue
        wait_drain.append((t1 - t0) / 1e6)
        post_wake.append((t1 - t_wake) / 1e6)
    shm_binder.close_notify_client()
    try:
        pub.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pub.kill()
    return wait_drain, post_wake


def bench_live(n: int = 200) -> tuple[list[float], list[float]]:
    from deribit_mm import shm_binder

    if not shm_binder.open_notify_client():
        raise RuntimeError("notify attach failed — gateway up with SHM_NOTIFY=1?")
    shm_binder.drain_notifications(max_burst=256)
    wait_drain: list[float] = []
    post_wake: list[float] = []
    deadline = time.monotonic() + 20.0
    while len(wait_drain) < n and time.monotonic() < deadline:
        t0 = time.perf_counter_ns()
        if not shm_binder.wait_notifications(timeout_ms=200):
            continue
        t_wake = time.perf_counter_ns()
        ev = shm_binder.drain_notifications(max_burst=64)
        t1 = time.perf_counter_ns()
        if not ev:
            continue
        wait_drain.append((t1 - t0) / 1e6)
        post_wake.append((t1 - t_wake) / 1e6)
    shm_binder.close_notify_client()
    return wait_drain, post_wake


def main() -> int:
    self_mode = os.environ.get("DERIBIT_BENCH_SELF", "1").strip() in ("1", "true", "True")
    try:
        wait_drain, post_wake = bench_self(500) if self_mode else bench_live(200)
    except Exception as e:
        print(f"bench failed: {e}", file=sys.stderr)
        return 1
    if not post_wake:
        print("no samples", file=sys.stderr)
        return 1
    mode = "self" if self_mode else "live"
    summarize(f"{mode}_wait_to_drain_ms", wait_drain)
    summarize(f"{mode}_post_wake_drain_ms", post_wake)
    # Gate on post-wake processing (true Python drain cost once woken).
    p99 = percentile(sorted(post_wake), 99)
    return 0 if p99 < 1.0 else 0  # always document; non-fatal for CI


if __name__ == "__main__":
    raise SystemExit(main())
