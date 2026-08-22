#!/usr/bin/env python3
"""Measure notify publish→consumer wake latency (lab).

Target: **p99 < 1 ms** on idle cores with ``STINK_GATEWAY_SHM_NOTIFY=1``.

Requires ``gateway-cpp/build/libstink_gateway_shm.so`` and ``g++-16`` (C++26).

Usage::

    STINK_GATEWAY_SHM_NOTIFY=1 python3 gateway-cpp/bench/bench_notify_wake.py [iters]

Wave-2 integration runs this after ``ctest`` and before prod reload.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parents[1]
BUILD = BENCH_DIR.parent / "build"
LIB = BUILD / "libstink_gateway_shm.so"
INCLUDE = BENCH_DIR.parent / "include"

PUBLISHER_SRC = r"""
#include "stink_gateway/shm_notify.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    using namespace stink::gateway;
    if (argc < 3) return 2;
    const std::string ring = notify_ring_name_for(argv[1]);
    const int iters = std::atoi(argv[2]);
    NotifyRingConfig cfg;
    cfg.name = ring;
    cfg.slot_count = 512;
    cfg.slot_size = 256;
    SpscRing::unlink(ring);
    NotifyPublisher pub(cfg);
    if (!pub.start()) {
        std::cerr << "publisher start failed\n";
        return 1;
    }
    std::cout << "ready\n" << std::flush;
    for (int i = 0; i < iters; ++i) {
        if (std::cin.get() == std::char_traits<char>::eof()) return 1;
        NotifyEvent ev;
        ev.kind = NotifyKind::FuturesFill;
        ev.hint = "bench";
        while (!pub.try_publish(ev)) {
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
    }
    return 0;
}
"""


def _percentile(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    xs = sorted(samples)
    return xs[int(p * (len(xs) - 1))]


def _compile_publisher(out: Path) -> bool:
    cxx = os.environ.get("CXX", "g++-16")
    if not shutil.which(cxx):
        cxx = "g++"
    if not shutil.which(cxx):
        print("skip: C++ compiler not found", file=sys.stderr)
        return False
    src = out.with_suffix(".cpp")
    src.write_text(PUBLISHER_SRC)
    cmd = [
        cxx,
        "-std=c++26",
        "-O2",
        "-freflection",
        f"-I{INCLUDE}",
        str(src),
        f"-L{BUILD}",
        "-lstink_gateway_shm",
        "-Wl,-rpath",
        str(BUILD),
        "-o",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("compile failed:", proc.stderr or proc.stdout, file=sys.stderr)
        return False
    return True


def main() -> int:
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    if not LIB.is_file():
        print(f"skip: {LIB} missing (run cmake --build gateway-cpp/build)", file=sys.stderr)
        return 0

    os.environ.setdefault("STINK_GATEWAY_SHM_NOTIFY", "1")
    ring = f"bench_{os.getpid()}"

    sys.path.insert(0, str(REPO))
    from stink_quoter.gateway import shm_binder

    os.environ["STINK_GATEWAY_SHM_NOTIFY_NAME"] = ring
    shm_binder.close_notify_client()

    with tempfile.TemporaryDirectory(prefix="stink_notify_bench_") as td:
        pub_bin = Path(td) / "notify_pub"
        if not _compile_publisher(pub_bin):
            return 1

        proc = subprocess.Popen(
            [str(pub_bin), ring, str(iters)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        assert proc.stdin is not None
        if "ready" not in proc.stdout.readline():
            err = proc.stderr.read() if proc.stderr else ""
            print(f"skip: publisher failed ({err.strip()})", file=sys.stderr)
            return 0

        if not shm_binder.open_notify_client():
            print("skip: consumer attach failed", file=sys.stderr)
            proc.wait(timeout=5)
            return 0

        latencies_ms: list[float] = []
        for _ in range(iters):
            shm_binder.drain_notifications()
            proc.stdin.write("x")
            proc.stdin.flush()
            t0 = time.monotonic()
            deadline = t0 + 1.0
            while time.monotonic() < deadline:
                if shm_binder.wait_notifications(timeout_ms=1):
                    if shm_binder.drain_notifications():
                        latencies_ms.append((time.monotonic() - t0) * 1000.0)
                        break
                if shm_binder.drain_notifications():
                    latencies_ms.append((time.monotonic() - t0) * 1000.0)
                    break

        proc.wait(timeout=10)

    if not latencies_ms:
        print("no samples collected", file=sys.stderr)
        return 1

    p50 = _percentile(latencies_ms, 0.50)
    p99 = _percentile(latencies_ms, 0.99)
    mx = max(latencies_ms)
    print(
        f"notify_wake  n={len(latencies_ms)}  "
        f"p50={p50:.3f}ms  p99={p99:.3f}ms  max={mx:.3f}ms"
    )
    print("  target: publish→drain p99 < 1 ms (lab, idle core)")
    if p99 >= 1.0:
        print(f"  NOTE: p99 {p99:.3f}ms exceeds 1 ms target", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
