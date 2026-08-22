#!/usr/bin/env python3
"""XBT PF/FF inventory-band and causal carry replay (Sep + Dec vs PF_XBT).

Mirrors run_eth_inventory_carry.py arms A–D for two FF sleeves sharing PF_XBT.
Research only — no order-entry imports.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRATEGIES = HERE.parents[1]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.run_features_equity_sim import fetch_public_trades  # noqa: E402
from kraken_mm.strategy.carry_target import (  # noqa: E402
    CarryTargetConfig,
    CausalCarryTarget,
    leg_action,
)

PF = "PF_XBTUSD"
FF_SEP = "FF_XBTUSD_260925"
FF_DEC = "FF_XBTUSD_261225"
SYMBOLS = (PF, FF_SEP, FF_DEC)
OUT = HERE / "out" / "xbt_inventory_carry"
JSON_OUT = OUT / "xbt_inventory_carry_results.json"
PNG_OUT = OUT / "xbt_inventory_carry.png"
MD_OUT = OUT / "XBT_INVENTORY_CARRY.md"


@dataclass(frozen=True)
class Params:
    clip: float = 0.004
    soft: float = 0.0102
    hard: float = 0.017
    max_pos: float = 0.021
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    flatten_slippage_bps: float = 3.0
    leg_band: float = 0.004
    max_gross_target: float = 0.016
    entry_z: float = 0.75
    min_persistence: float = 0.35
    fast_halflife_s: float = 300.0
    slow_halflife_s: float = 3600.0
    persistence_halflife_s: float = 120.0
    l0_widen_bps: float = 8.0
    early_soft_frac: float = 0.5
    tick: float = 1.0


def load_tape(pages: int) -> pd.DataFrame:
    frames = [fetch_public_trades(s, max_pages=pages) for s in SYMBOLS]
    return pd.concat(frames, ignore_index=True).sort_values("ts_ms").reset_index(drop=True)


def build_grid(tape: pd.DataFrame, stride_ms: int = 1000) -> pd.DataFrame:
    starts = [int(g.ts_ms.min()) for _, g in tape.groupby("instrument")]
    ends = [int(g.ts_ms.max()) for _, g in tape.groupby("instrument")]
    lo, hi = max(starts), min(ends)
    ts = np.arange(lo, hi + 1, stride_ms, dtype=np.int64)
    out = pd.DataFrame({"ts_ms": ts})
    for sym in SYMBOLS:
        g = tape[tape.instrument == sym].sort_values("ts_ms")
        px = g.price.to_numpy(float)
        tt = g.ts_ms.to_numpy(np.int64)
        idx = np.searchsorted(tt, ts, side="right") - 1
        vals = np.where(idx >= 0, px[np.maximum(idx, 0)], np.nan)
        out[sym] = vals
    return out.dropna().reset_index(drop=True)


def _arm_flags(arm: str) -> tuple[bool, bool]:
    return arm in ("C", "D"), arm in ("B", "D")


def replay(arm: str, grid: pd.DataFrame, tape: pd.DataFrame, p: Params) -> dict:
    carry_on, controls_on = _arm_flags(arm)
    cfg = CarryTargetConfig(
        enabled=carry_on,
        fast_halflife_s=p.fast_halflife_s,
        slow_halflife_s=p.slow_halflife_s,
        persistence_halflife_s=p.persistence_halflife_s,
        entry_z=p.entry_z,
        min_persistence=p.min_persistence,
        max_gross_coin=p.max_gross_target,
        max_net_coin=p.hard,
        leg_band_coin=p.leg_band,
    )
    trackers = {FF_SEP: CausalCarryTarget(cfg), FF_DEC: CausalCarryTarget(cfg)}
    pos = {s: 0.0 for s in SYMBOLS}
    cash = {s: 0.0 for s in SYMBOLS}
    targets = {s: 0.0 for s in SYMBOLS}
    fills = []
    hard_events = 0
    equity_curve = []

    trades_by_second: dict[tuple[int, str], pd.DataFrame] = {}
    work = tape.copy()
    work["bucket"] = (work.ts_ms // 1000).astype(np.int64)
    for key, g in work.groupby(["bucket", "instrument"]):
        trades_by_second[(int(key[0]), str(key[1]))] = g

    def execute(sym, side, px, size, ts, kind, i):
        signed = size if side == "buy" else -size
        fee_rate = p.maker_fee_bps * 1e-4 if kind == "maker" else p.taker_fee_bps * 1e-4
        fee = size * px * fee_rate
        pos[sym] += signed
        cash[sym] -= signed * px + fee
        fills.append({"symbol": sym, "fee_usd": fee, "kind": kind})

    for i in range(len(grid) - 1):
        row = grid.iloc[i]
        ts = int(row.ts_ms)
        pf_mid = float(row[PF])
        t_pf, t_sep, t_dec = 0.0, 0.0, 0.0
        if carry_on:
            s_sep = trackers[FF_SEP].update(ts, pf_mid, float(row[FF_SEP]))
            s_dec = trackers[FF_DEC].update(ts, pf_mid, float(row[FF_DEC]))
            t_pf = s_sep.pf_target_coin + s_dec.pf_target_coin
            t_sep, t_dec = s_sep.ff_target_coin, s_dec.ff_target_coin
        targets = {PF: t_pf, FF_SEP: t_sep, FF_DEC: t_dec}
        net_pf = pos[PF] + pos[FF_SEP] + pos[FF_DEC]
        hard_now = abs(net_pf) >= p.hard - 1e-12
        if hard_now:
            hard_events += 1
            for sym in SYMBOLS:
                if abs(pos[sym]) < 1e-12:
                    continue
                side = "sell" if pos[sym] > 0 else "buy"
                slip = p.flatten_slippage_bps * 1e-4
                px = float(row[sym]) * (1.0 - slip if side == "sell" else 1.0 + slip)
                execute(sym, side, px, abs(pos[sym]), ts, "hard_flatten", i)
            continue

        for sym in SYMBOLS:
            mid = float(row[sym])
            action = leg_action(pos[sym], targets[sym], p.leg_band)
            target_policy = carry_on or controls_on
            allow_buy = not target_policy or action in ("buy", "hold")
            allow_sell = not target_policy or action in ("sell", "hold")
            buy_px, sell_px = mid - p.tick, mid + p.tick
            bucket = ts // 1000 + 1
            prints = trades_by_second.get((bucket, sym))
            if prints is None or prints.empty:
                next_mid = float(grid.iloc[i + 1][sym])
                low, high, size = next_mid, next_mid, p.clip
            else:
                low, high = float(prints.price.min()), float(prints.price.max())
                size = min(p.clip, max(0.0, 0.25 * float(prints["size"].sum())))
            if allow_buy and low <= buy_px - p.tick:
                execute(sym, "buy", buy_px, size, ts + 1000, "maker", i)
            elif allow_sell and high >= sell_px + p.tick:
                execute(sym, "sell", sell_px, size, ts + 1000, "maker", i)
        equity_curve.append(sum(cash[s] + pos[s] * float(row[s]) for s in SYMBOLS))

    return {
        "arm": arm,
        "fee_pnl_usd": float(sum(cash.values())),
        "hard_events": hard_events,
        "maker_fills": sum(1 for f in fills if f["kind"] == "maker"),
        "equity_curve": equity_curve,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=80)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    tape = load_tape(8 if args.smoke else args.pages)
    grid = build_grid(tape)
    if args.smoke:
        grid = grid.iloc[:200].reset_index(drop=True)
    p = Params()
    holdout = {a: replay(a, grid, tape, p) for a in ("A", "B", "C", "D")}
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "symbols": list(SYMBOLS),
        "holdout": holdout,
        "parameters": asdict(p),
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(8, 4))
    for a, r in holdout.items():
        ax.plot(r["equity_curve"], label=a)
    ax.legend()
    ax.set_title("XBT inventory carry arms")
    fig.savefig(PNG_OUT, dpi=150)
    plt.close(fig)
    MD_OUT.write_text(
        f"# XBT inventory carry\n\nRun `{payload['run_utc']}`. See `{JSON_OUT}`.\n"
    )
    print(json.dumps({"json": str(JSON_OUT), "png": str(PNG_OUT)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
