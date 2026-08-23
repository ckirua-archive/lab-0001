#!/usr/bin/env python
"""Run a single sim arm and print why quotes were (not) produced.

Diagnostic only: writes no artifacts, so it is safe to run against either the
working-tree engine or a clean checkout via PYTHONPATH shadowing.

    python research/diag_one_arm.py --track signal_consumer --arm fair_tox
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))

# The harness pins the working-tree strategies dir onto sys.path at import time,
# so an alternative engine has to be bound in sys.modules *before* that happens.
_ENGINE_ROOT = None
for _i, _a in enumerate(sys.argv):
    if _a == "--engine-root" and _i + 1 < len(sys.argv):
        _ENGINE_ROOT = sys.argv[_i + 1]
if _ENGINE_ROOT:
    sys.path.insert(0, str(_ENGINE_ROOT))
    import deribit_mm  # noqa: F401,E402

import run_carry_target_mm_sim as M  # noqa: E402

TRACKS = {
    "signal_consumer": "SIGNAL_CONSUMER_ARMS",
    "ridge_bakeoff": "RIDGE_BAKEOFF_ARMS",
    "ridge_visibility": "RIDGE_VISIBILITY_ARMS",
}

KEYS = (
    "fee_on_equity_usd",
    "n_fills",
    "n_quote_attempts",
    "signed_markout_5s_usd",
    "inventory_tw_abs",
    "max_abs_net_delta",
    "max_drawdown_usd",
    "fill_ratio",
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="signal_consumer", choices=sorted(TRACKS))
    ap.add_argument("--arm", default="fair_tox")
    ap.add_argument("--window-hours", type=float, default=66.0)
    ap.add_argument("--engine-root", default=None)
    args = ap.parse_args()

    import deribit_mm.strategy.engine as _eng

    print(f"engine module: {_eng.__file__}")

    arms = {a.name: a for a in getattr(M, TRACKS[args.track])}
    if args.arm not in arms:
        print(f"ERROR: arm {args.arm!r} not in {args.track}: {sorted(arms)}")
        return 1
    arm = arms[args.arm]

    try:
        import run_fair_mid_equity_sim as _FM

        books, trades, dmeta = _FM.load_deribit_with_sizes(float(args.window_hours))
    except Exception as exc:  # pragma: no cover - data path
        print(f"size books unavailable ({exc}); BBO-only fallback")
        books, trades, dmeta = M._LS.load_deribit(float(args.window_hours))

    _, _, books_h, trades_h = M._LS._split_holdout(books, trades, M.HOLDOUT_FRAC)
    print(f"DATA books={len(books_h)} trades={len(trades_h)}")

    bn_ts = bn_mid = None
    bn_df, _ = M._LS.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    if len(bn_df) and "ts_ms" in bn_df.columns and "mid" in bn_df.columns:
        bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64)
        bn_mid = bn_df["mid"].to_numpy(dtype=float)

    met = M.run_arm(
        arm,
        books_h,
        trades_h,
        [],
        bn_ts=bn_ts,
        bn_mid=bn_mid,
        gate_signals=[],
    )
    print(f"\n=== {args.track}/{args.arm} ===")
    for k in KEYS:
        print(f"  {k:24s} {met.get(k)}")
    print("  reason_counts:")
    for r, n in (met.get("reason_counts") or {}).items():
        print(f"    {n:>8d}  {r}")
    extra = {
        k: v
        for k, v in met.items()
        if k.startswith(("n_", "frac_")) and k not in ("n_fills",)
    }
    print("  counters: " + json.dumps(extra, default=str)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
