#!/usr/bin/env python3
"""CLI: multi-sleeve risk allocator (research-only Phase A).

Reproduce (fixture dry-run):
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  python research/run_multi_strat_risk_alloc.py --fixture

Bakeoff parquet (when present):
  python research/run_multi_strat_risk_alloc.py \\
      --equity-parquet research/out/ridge_signal_bakeoff/arm_equity_curves.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))

from multi_strat_risk_alloc import (  # noqa: E402
    DEFAULT_W_MAX,
    default_paths,
    load_equity_curves,
    run_allocator,
    write_outputs,
)


def main(argv: list[str] | None = None) -> int:
    paths = default_paths(REPO)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--equity-parquet",
        type=Path,
        default=None,
        help="arm equity curves parquet (arm, ts_ms, equity_usd)",
    )
    ap.add_argument(
        "--fixture",
        action="store_true",
        help=f"use bundled fixture at {paths['fixture']}",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=paths["out_dir"],
        help="JSON/MD output directory",
    )
    ap.add_argument("--w-max", type=float, default=DEFAULT_W_MAX)
    ap.add_argument("--fair-tox-arm", type=str, default="fair_tox")
    args = ap.parse_args(argv)

    if args.fixture:
        src = paths["fixture"]
    elif args.equity_parquet is not None:
        src = args.equity_parquet
    elif paths["bakeoff"].is_file():
        src = paths["bakeoff"]
    elif paths["fixture"].is_file():
        print(
            f"note: bakeoff parquet missing at {paths['bakeoff']}; "
            f"falling back to fixture {paths['fixture']}",
            file=sys.stderr,
        )
        src = paths["fixture"]
    else:
        print(
            "error: no equity parquet found.\n"
            f"  expected bakeoff: {paths['bakeoff']}\n"
            f"  or pass --fixture / --equity-parquet",
            file=sys.stderr,
        )
        return 2

    if not src.is_file():
        print(f"error: equity parquet not found: {src}", file=sys.stderr)
        return 2

    df = load_equity_curves(src)
    result = run_allocator(df, w_max=args.w_max, fair_tox_arm=args.fair_tox_arm)
    result.extras["source_parquet"] = str(src)
    written = write_outputs(result, args.out_dir)
    print(f"source: {src}")
    print(f"kept: {result.kept_arms}")
    print(f"dropped: {[d['arm'] for d in result.dropped_arms]}")
    print(f"weights: {result.weights}")
    print(f"cov: {result.cov_method}")
    print(f"wrote: {written['json']}")
    print(f"wrote: {written['md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
