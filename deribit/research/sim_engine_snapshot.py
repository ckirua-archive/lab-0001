#!/usr/bin/env python
"""Build a pinned snapshot of the `deribit_mm` strategy package for sim runs.

Why this exists
---------------
`/home/dev/dev/lab/quant/python/strategies` is shared with LIVE development. A
research wave that imports it directly is silently coupled to whatever
uncommitted edit happens to be in the working tree at run time. That is not a
hypothetical: an in-flight inventory reduce-only change in `strategy/engine.py`
(wipe the opposing side when a reduce-only clip cannot be sized) dropped the
`fair_tox` reference arm from ~6.2k fills to 49 on an unchanged tape, which
makes every arm-vs-arm delta in that wave meaningless.

The snapshot copies the package's Python sources and then restores selected
files to their committed (HEAD) content, so a wave can be pinned to strategy
code that is not moving underneath it. LIVE and paper units are untouched: this
only ever writes into a scratch directory.

Usage::

    python research/sim_engine_snapshot.py --print-root
    DERIBIT_MM_SIM_ENGINE_ROOT=$(python research/sim_engine_snapshot.py --print-root) \
        python research/run_carry_target_mm_sim.py --signal-consumer-bakeoff
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

LAB = Path("/home/dev/dev/lab")
SRC_PKG = LAB / "quant" / "python" / "strategies" / "deribit_mm"
DEFAULT_ROOT = Path("/tmp/deribit_sim_engine/strategies")

# Files restored to committed content. These are the strategy modules with
# uncommitted LIVE-safety work in flight; pinning them keeps sim quoting stable.
PINNED_AT_HEAD = (
    "strategy/engine.py",
    "strategy/risk.py",
    "runner.py",
)

REPO_PREFIX = "quant/python/strategies/deribit_mm"


def _git_show(rel: str) -> bytes:
    return subprocess.run(
        ["git", "show", f"HEAD:{REPO_PREFIX}/{rel}"],
        cwd=str(LAB),
        check=True,
        capture_output=True,
    ).stdout


def build_snapshot(root: Path = DEFAULT_ROOT, *, pin: bool = True) -> Path:
    """Materialise the snapshot at ``root`` and return the importable root dir."""
    pkg = root / "deribit_mm"
    if root.exists():
        shutil.rmtree(root)
    pkg.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        SRC_PKG,
        pkg,
        ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "out", "notebooks", "*.parquet", "*.png", "*.csv"
        ),
    )
    if pin:
        for rel in PINNED_AT_HEAD:
            dst = pkg / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(_git_show(rel))
    return root


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument(
        "--no-pin",
        action="store_true",
        help="copy the working tree as-is (no HEAD restore)",
    )
    ap.add_argument("--print-root", action="store_true")
    args = ap.parse_args()

    root = build_snapshot(args.root, pin=not args.no_pin)
    if args.print_root:
        print(str(root))
    else:
        print(f"snapshot root: {root}")
        print(f"pinned at HEAD: {'none' if args.no_pin else ', '.join(PINNED_AT_HEAD)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
