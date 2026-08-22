#!/usr/bin/env python3
"""Bench notify wake → Python drain latency (local p99 target < 1 ms).

Self mode: long-lived C++ publisher emits at a fixed interval; consumer measures
wait→drain and post-wake drain. Hyperliquid /exchange submit remains HTTPS-bound.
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
        print(f"WARN {label} p99 >= 1 ms (local wake; submit is HTTPS-bound)")


def find_helper() -> Path:
    for p in (
        ROOT / "gateway-cpp" / "build" / "bench_notify_pub",
        ROOT / "gateway-cpp" / "build-w2" / "bench_notify_pub",
    ):
        if p.is_file():
            return p
    raise RuntimeError("build bench_notify_pub first")


def find_so() -> Path:
    for p in (
        ROOT / "gateway-cpp" / "build" / "libhip3_gateway_shm.so",
        ROOT / "gateway-cpp" / "build-w2" / "libhip3_gateway_shm.so",
    ):
        if p.is_file():
            return p
    raise RuntimeError("libhip3_gateway_shm.so missing")


def bench_self(n: int = 500) -> tuple[list[float], list[float]]:
    helper = find_helper()
    os.environ["HL_GATEWAY_SHM_LIB"] = str(find_so())
    ring = f"hip3_bench_notify_{os.getpid()}"
    os.environ["HL_GATEWAY_SHM_NOTIFY_NAME"] = ring

    # Steady cadence so wait returns on new publishes (not a pre-filled burst).
    interval = os.environ.get("HL_BENCH_INTERVAL", "0.001")
    pub = subprocess.Popen(
        [str(helper), ring, str(max(n * 2, n + 50)), interval],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    from hip3_mm import shm_binder

    deadline = time.time() + 3.0
    opened = False
    while time.time() < deadline:
        if shm_binder.open_notify_client(ring):
            opened = True
            break
        time.sleep(0.01)
    if not opened:
        pub.kill()
        err = (pub.stderr.read() if pub.stderr else "") or ""
        raise RuntimeError(f"notify open failed: {err}")

    shm_binder.drain_notifications(max_burst=512)
    wait_drain: list[float] = []
    post_wake: list[float] = []
    while len(wait_drain) < n:
        if pub.poll() is not None and len(wait_drain) == 0:
            break
        t0 = time.perf_counter_ns()
        if not shm_binder.wait_notifications(timeout_ms=200):
            continue
        t_wake = time.perf_counter_ns()
        ev = shm_binder.drain_notifications(max_burst=8)
        t1 = time.perf_counter_ns()
        if not ev:
            continue
        wait_drain.append((t1 - t0) / 1e6)
        post_wake.append((t1 - t_wake) / 1e6)

    pub.terminate()
    try:
        pub.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pub.kill()
    shm_binder.close_notify_client()
    return wait_drain, post_wake


def main() -> int:
    n = int(os.environ.get("HL_BENCH_N", "500"))
    wait_drain, post_wake = bench_self(n=n)
    if len(wait_drain) < max(50, n // 10):
        print(f"FAIL too few samples: {len(wait_drain)}", file=sys.stderr)
        return 1
    summarize("wait→drain_ms", wait_drain)
    summarize("post_wake_drain_ms", post_wake)
    print("note: /exchange submit is HTTPS keep-alive bound (not measured here)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
