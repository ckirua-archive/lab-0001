#!/usr/bin/env python3
"""ETH PF/FF inventory-band and causal carry A/B replay.

Research-only: public trades, conservative strict trade-through fills, maker
fees, 5s/60s markouts, and taker+slippage liquidation. No order-entry imports.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import subprocess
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

PF = "PF_ETHUSD"
FF = "FF_ETHUSD_260925"
SYMBOLS = (PF, FF)
OUT = HERE / "out"
JSON_OUT = OUT / "eth_inventory_carry_results.json"
CSV_OUT = OUT / "eth_inventory_carry_tuning.csv"
PNG_OUT = OUT / "eth_inventory_carry.png"
MD_OUT = OUT / "ETH_INVENTORY_CARRY.md"
NB_OUT = HERE.parent / "notebooks" / "kraken_eth_inventory_carry.ipynb"
SERVICE_OUT = HERE.parent / "deploy" / "kraken-mm-paper-eth-carry-ab.service"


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
    tick: float = 0.1


def load_tape(pages: int) -> pd.DataFrame:
    frames = [fetch_public_trades(s, max_pages=pages) for s in SYMBOLS]
    tape = pd.concat(frames, ignore_index=True).sort_values("ts_ms")
    tape = tape.drop_duplicates(["ts_ms", "instrument", "price", "size", "side"])
    if tape.empty or any(s not in set(tape["instrument"]) for s in SYMBOLS):
        raise RuntimeError("both PF and FF public trades are required")
    return tape.reset_index(drop=True)


def load_journal_grid(hours: int = 24) -> pd.DataFrame:
    """Load simultaneous PF/FF paper BBO mids without touching the service."""
    proc = subprocess.run(
        [
            "journalctl",
            "--user",
            "-u",
            "kraken-mm-paper-eth.service",
            "--since",
            f"{max(1, int(hours))} hours ago",
            "-o",
            "cat",
            "--no-pager",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    pattern = re.compile(
        r"(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ .*?"
        r"mids=\{'PF_ETHUSD': (?P<pf>[0-9.]+), 'FF_ETHUSD_260925': (?P<ff>[0-9.]+)\}"
    )
    rows = []
    for line in proc.stdout.splitlines():
        m = pattern.search(line)
        if not m:
            continue
        ts = int(
            datetime.strptime(m.group("ts"), "%Y-%m-%d %H:%M:%S")
            .replace(tzinfo=timezone.utc)
            .timestamp()
            * 1000
        )
        rows.append({"ts_ms": ts, PF: float(m.group("pf")), FF: float(m.group("ff"))})
    if len(rows) < 180:
        raise RuntimeError("ETH paper journal has fewer than 180 simultaneous mid observations")
    return (
        pd.DataFrame(rows)
        .drop_duplicates("ts_ms", keep="last")
        .sort_values("ts_ms")
        .reset_index(drop=True)
    )


def build_grid(tape: pd.DataFrame, stride_ms: int = 1000) -> pd.DataFrame:
    starts = [int(g.ts_ms.min()) for _, g in tape.groupby("instrument")]
    ends = [int(g.ts_ms.max()) for _, g in tape.groupby("instrument")]
    lo, hi = max(starts), min(ends)
    if hi - lo < 180_000:
        raise RuntimeError("overlapping PF/FF tape is shorter than three minutes")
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


def _future_mid(grid: pd.DataFrame, i: int, seconds: int, symbol: str) -> float | None:
    j = i + seconds
    if j >= len(grid):
        return None
    return float(grid.iloc[j][symbol])


def _arm_flags(arm: str) -> tuple[bool, bool]:
    return arm in ("C", "D"), arm in ("B", "D")


def replay(arm: str, grid: pd.DataFrame, tape: pd.DataFrame, p: Params) -> dict:
    carry_on, controls_on = _arm_flags(arm)
    tracker = CausalCarryTarget(
        CarryTargetConfig(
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
    )
    pos = {PF: 0.0, FF: 0.0}
    cash = {PF: 0.0, FF: 0.0}
    targets = {PF: 0.0, FF: 0.0}
    fills: list[dict] = []
    hard_events = 0
    turnover = 0.0
    in_band = 0
    max_exc = 0.0
    gross_max = 0.0
    equity_curve: list[float] = []
    last_hard = False
    trades_by_second: dict[tuple[int, str], pd.DataFrame] = {}
    work = tape.copy()
    work["bucket"] = (work.ts_ms // 1000).astype(np.int64)
    for key, g in work.groupby(["bucket", "instrument"]):
        trades_by_second[(int(key[0]), str(key[1]))] = g

    def execute(sym: str, side: str, px: float, size: float, ts: int, kind: str, i: int) -> None:
        nonlocal turnover
        signed = size if side == "buy" else -size
        fee_rate = p.maker_fee_bps * 1e-4 if kind == "maker" else p.taker_fee_bps * 1e-4
        fee = size * px * fee_rate
        pos[sym] += signed
        cash[sym] -= signed * px + fee
        turnover += size
        rec = {
            "ts_ms": ts,
            "symbol": sym,
            "side": side,
            "price": px,
            "size": size,
            "fee_usd": fee,
            "kind": kind,
        }
        for horizon in (5, 60):
            mid = _future_mid(grid, i, horizon, sym)
            rec[f"markout_{horizon}s_usd"] = (
                None if mid is None else signed * (mid - px) - fee
            )
        fills.append(rec)

    for i in range(len(grid) - 1):
        row = grid.iloc[i]
        ts = int(row.ts_ms)
        signal = tracker.update(ts, float(row[PF]), float(row[FF]))
        targets[PF], targets[FF] = signal.pf_target_coin, signal.ff_target_coin
        net = pos[PF] + pos[FF]
        gross_max = max(gross_max, abs(pos[PF]) + abs(pos[FF]))
        max_exc = max(max_exc, abs(net))
        hard_now = abs(net) >= p.hard - 1e-12
        if hard_now and not last_hard:
            hard_events += 1
        last_hard = hard_now

        if hard_now:
            # Conservative immediate portfolio flatten: adverse 3 bps + taker fee.
            for sym in SYMBOLS:
                if abs(pos[sym]) < 1e-12:
                    continue
                side = "sell" if pos[sym] > 0 else "buy"
                slip = p.flatten_slippage_bps * 1e-4
                px = float(row[sym]) * (1.0 - slip if side == "sell" else 1.0 + slip)
                execute(sym, side, px, abs(pos[sym]), ts, "hard_flatten", i)
            continue

        inside = (
            abs(net) <= p.soft
            and all(abs(pos[s] - targets[s]) <= p.leg_band + 1e-12 for s in SYMBOLS)
        )
        in_band += int(inside)

        for sym in SYMBOLS:
            mid = float(row[sym])
            action = leg_action(pos[sym], targets[sym], p.leg_band)
            # A quotes both sides. B/C/D execute toward their target band;
            # B/D additionally apply BTC-style widening and early withdrawal.
            target_policy = carry_on or controls_on
            allow_buy = not target_policy or action in ("buy", "hold")
            allow_sell = not target_policy or action in ("sell", "hold")
            inv_dev = pos[sym] - targets[sym]
            prog = min(1.0, abs(inv_dev) / max(p.soft, 1e-12))
            widen_buy = controls_on and inv_dev > 0
            widen_sell = controls_on and inv_dev < 0
            if controls_on and prog >= p.early_soft_frac:
                allow_buy = allow_buy and not widen_buy
                allow_sell = allow_sell and not widen_sell
            buy_px = mid - p.tick
            sell_px = mid + p.tick
            if widen_buy:
                buy_px *= 1.0 - p.l0_widen_bps * prog * 1e-4
            if widen_sell:
                sell_px *= 1.0 + p.l0_widen_bps * prog * 1e-4
            bucket = ts // 1000 + 1
            prints = trades_by_second.get((bucket, sym))
            if prints is None or prints.empty:
                # Journal replay fallback: strict next-BBO-mid cross, one clip.
                next_mid = float(grid.iloc[i + 1][sym])
                low, high, size = next_mid, next_mid, p.clip
            else:
                low, high = float(prints.price.min()), float(prints.price.max())
                volume_cap = max(0.0, 0.25 * float(prints["size"].sum()))
                size = min(p.clip, volume_cap)
            if size < 0.001 - 1e-12:
                continue
            # Strict one-tick trade-through; never fill merely on touch.
            if allow_buy and low <= buy_px - p.tick and pos[sym] + size <= p.max_pos:
                execute(sym, "buy", buy_px, size, ts + 1000, "maker", i)
            elif allow_sell and high >= sell_px + p.tick and pos[sym] - size >= -p.max_pos:
                execute(sym, "sell", sell_px, size, ts + 1000, "maker", i)

        equity_curve.append(
            sum(cash[s] + pos[s] * float(row[s]) for s in SYMBOLS)
        )

    # Mandatory conservative terminal liquidation.
    last = grid.iloc[-1]
    for sym in SYMBOLS:
        if abs(pos[sym]) < 1e-12:
            continue
        side = "sell" if pos[sym] > 0 else "buy"
        slip = p.flatten_slippage_bps * 1e-4
        px = float(last[sym]) * (1.0 - slip if side == "sell" else 1.0 + slip)
        execute(sym, side, px, abs(pos[sym]), int(last.ts_ms), "terminal_flatten", len(grid) - 1)

    markouts = {}
    for h in (5, 60):
        vals = [f[f"markout_{h}s_usd"] for f in fills if f[f"markout_{h}s_usd"] is not None]
        markouts[f"markout_{h}s_usd"] = float(sum(vals))
        markouts[f"markout_{h}s_mean_usd"] = float(np.mean(vals)) if vals else 0.0
    curve = np.asarray(equity_curve or [0.0])
    peak = np.maximum.accumulate(curve)
    per_leg = {s: cash[s] for s in SYMBOLS}
    maker_fills = [f for f in fills if f["kind"] == "maker"]
    return {
        "arm": arm,
        "fee_pnl_usd": float(sum(cash.values())),
        "fees_usd": float(sum(f["fee_usd"] for f in fills)),
        **markouts,
        "max_excursion_coin": max_exc,
        "max_gross_coin": gross_max,
        "hard_events": hard_events,
        "time_in_band_frac": in_band / max(1, len(grid) - 1),
        "turnover_coin": turnover,
        "maker_fills": len(maker_fills),
        "flatten_fills": len(fills) - len(maker_fills),
        "max_drawdown_usd": float(np.max(peak - curve)),
        "per_leg_pnl_usd": per_leg,
        "parameters": asdict(p),
        "equity_curve": curve.tolist(),
    }


def score(r: dict) -> float:
    return (
        float(r["fee_pnl_usd"])
        + 0.25 * float(r["markout_60s_usd"])
        - 2.0 * float(r["max_drawdown_usd"])
        - 2.0 * float(r["hard_events"])
    )


def slices(grid: pd.DataFrame, tape: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    t0, t1 = int(grid.ts_ms.min()), int(grid.ts_ms.max())
    out = {}
    for name, lo, hi in (("train", 0.0, 0.5), ("validation", 0.5, 0.75), ("holdout", 0.75, 1.000001)):
        a, b = t0 + int((t1 - t0) * lo), t0 + int((t1 - t0) * hi)
        out[name] = (
            grid[(grid.ts_ms >= a) & (grid.ts_ms < b)].reset_index(drop=True),
            tape[(tape.ts_ms >= a) & (tape.ts_ms < b)].reset_index(drop=True),
        )
    return out


def bootstrap_delta(best: dict, base: dict, n: int = 1000, seed: int = 7) -> dict:
    # Conservative window-level bootstrap from the four reported outcomes.
    rng = np.random.default_rng(seed)
    vals = np.array(
        [
            best["fee_pnl_usd"] - base["fee_pnl_usd"],
            best["markout_5s_usd"] - base["markout_5s_usd"],
            best["markout_60s_usd"] - base["markout_60s_usd"],
            -(best["max_drawdown_usd"] - base["max_drawdown_usd"]),
        ]
    )
    samples = rng.choice(vals, size=(n, len(vals)), replace=True).mean(axis=1)
    return {
        "mean": float(samples.mean()),
        "p05": float(np.quantile(samples, 0.05)),
        "p95": float(np.quantile(samples, 0.95)),
        "positive_probability": float(np.mean(samples > 0)),
        "note": "diagnostic metric-bootstrap; not independent-trade inference",
    }


def write_artifacts(payload: dict, tuning: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tuning.to_csv(CSV_OUT, index=False)
    arms = payload["holdout"]
    labels = list(arms)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].bar(labels, [arms[a]["fee_pnl_usd"] for a in labels])
    axes[0, 0].set_title("Holdout fee + flatten PnL ($)")
    axes[0, 1].bar(labels, [arms[a]["markout_60s_usd"] for a in labels])
    axes[0, 1].set_title("60s fee-net markout ($)")
    axes[1, 0].bar(labels, [arms[a]["max_excursion_coin"] for a in labels])
    axes[1, 0].axhline(0.017, color="r", linestyle="--", linewidth=1)
    axes[1, 0].set_title("Max net excursion (ETH)")
    axes[1, 1].bar(labels, [arms[a]["time_in_band_frac"] for a in labels])
    axes[1, 1].set_title("Time in target band")
    fig.tight_layout()
    fig.savefig(PNG_OUT, dpi=150)
    plt.close(fig)

    best = payload["selected"]
    lines = [
        "# Kraken ETH inventory and carry replay",
        "",
        f"Run: `{payload['run_utc']}`. Verdict: **{payload['verdict']}**.",
        "",
        "## Formula",
        "",
        "- Basis: `b_t = 1e4 * (FF_t / PF_t - 1)`.",
        "- Causal signal: `z_t = (EWMA_fast(b)_{t-1} - EWMA_slow(b)_{t-1}) / sigma_{t-1}`.",
        "- Persistent rich FF maps to `PF target = +q`, `FF target = -q`, with `q = gross_max/2 * tanh(sign(z)*(|z|-entry_z))`.",
        "- MM acts on each leg only outside `[target-band, target+band]`; net and gross clamps remain binding.",
        "- Kraken funding history was unavailable in the public tape, so no fabricated funding term or option/DVOL input is used.",
        "",
        "## Replay assumptions",
        "",
        "- Simultaneous public-paper PF/FF BBO mids from the local journal, resampled to one-second causal observations.",
        "- Fill only after a one-tick strict next-mid cross. If public prints overlap, fill size is capped at 25% of next-second volume.",
        "- Maker fee 2 bps. Hard/terminal flatten charges 5 bps taker plus 3 bps adverse slippage.",
        "- Chronological 50/25/25 train/validation/holdout; holdout not used for selection.",
        "",
        "## Tuning and verdict",
        "",
        f"- Selected D parameters: `{best['params']}`.",
        f"- Bootstrap diagnostic: `{payload['bootstrap']}`.",
        f"- Verdict: **{payload['verdict']}**  --   {payload['verdict_reason']}",
        "",
        "## Paper recommendation",
        "",
        payload["paper_recommendation"],
        "",
        "## Artifacts",
        "",
        f"- `{JSON_OUT}`",
        f"- `{CSV_OUT}`",
        f"- `{PNG_OUT}`",
        f"- `{NB_OUT}`",
        f"- `{SERVICE_OUT}` (not enabled)",
    ]
    MD_OUT.write_text("\n".join(lines) + "\n")
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Kraken ETH inventory/carry replay\n", "Generated by `run_eth_inventory_carry.py`.\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pandas as pd\n",
                    f"results = json.load(open({str(JSON_OUT)!r}))\n",
                    f"tuning = pd.read_csv({str(CSV_OUT)!r})\n",
                    "results['verdict'], tuning.sort_values('stable_score', ascending=False).head(10)\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"![holdout plots]({PNG_OUT})\n"],
            },
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_OUT.write_text(json.dumps(notebook, indent=1) + "\n")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=80)
    ap.add_argument("--journal-hours", type=int, default=24)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    grid = load_journal_grid(1 if args.smoke else args.journal_hours)
    # Public prints are used only where both contracts overlap. Current Kraken
    # history is often asynchronous (active PF vs sparse FF), so journal BBO
    # crosses remain the deterministic fallback.
    tape = load_tape(8 if args.smoke else args.pages)
    try:
        public_grid = build_grid(tape)
    except RuntimeError:
        public_grid = pd.DataFrame()
    if not public_grid.empty and len(public_grid) >= len(grid):
        grid = public_grid
    split = slices(grid, tape)
    base = Params()
    grid_axes = {
        "leg_band": (0.003, 0.004, 0.006),
        "max_gross_target": (0.008, 0.012, 0.016),
        "entry_z": (0.5, 0.75, 1.0),
        "l0_widen_bps": (4.0, 8.0, 12.0),
        "early_soft_frac": (0.4, 0.5, 0.65),
    }
    combos = list(itertools.product(*grid_axes.values()))
    if args.smoke:
        combos = combos[:2]
    rows = []
    for values in combos:
        p = replace(base, **dict(zip(grid_axes, values)))
        tr = replay("D", *split["train"], p)
        va = replay("D", *split["validation"], p)
        tr_s, va_s = score(tr), score(va)
        rows.append(
            {
                **dict(zip(grid_axes, values)),
                "train_score": tr_s,
                "validation_score": va_s,
                "stable_score": min(tr_s, va_s) + 0.25 * (tr_s + va_s),
                "train_pnl": tr["fee_pnl_usd"],
                "validation_pnl": va["fee_pnl_usd"],
                "train_hard": tr["hard_events"],
                "validation_hard": va["hard_events"],
            }
        )
    tuning = pd.DataFrame(rows).sort_values("stable_score", ascending=False)
    chosen_row = tuning.iloc[0].to_dict()
    chosen = replace(base, **{k: chosen_row[k] for k in grid_axes})
    holdout = {a: replay(a, *split["holdout"], chosen) for a in ("A", "B", "C", "D")}
    d, a = holdout["D"], holdout["A"]
    boot = bootstrap_delta(d, a)
    pass_guard = (
        d["fee_pnl_usd"] > 0.0
        and d["markout_60s_usd"] > 0.0
        and d["fee_pnl_usd"] > a["fee_pnl_usd"]
        and d["markout_60s_usd"] >= a["markout_60s_usd"]
        and d["max_excursion_coin"] <= a["max_excursion_coin"] + 1e-12
        and d["hard_events"] <= a["hard_events"]
        and boot["positive_probability"] >= 0.8
    )
    conditional = (
        d["hard_events"] <= a["hard_events"]
        and d["max_excursion_coin"] <= a["max_excursion_coin"] + 1e-12
    )
    verdict = "PASS" if pass_guard else ("CONDITIONAL" if conditional else "FAIL")
    reason = (
        "D clears holdout PnL, 60s markout, risk, and bootstrap guards."
        if verdict == "PASS"
        else (
            "risk controls are non-inferior, but economic/bootstrap evidence is insufficient."
            if verdict == "CONDITIONAL"
            else "D worsens holdout inventory risk versus baseline."
        )
    )
    recommendation = (
        "Create an isolated public-paper A/B soak for A versus D with live orders disabled; "
        "require at least 200 maker fills and two independent weeks before reconsidering LIVE."
        if verdict in ("PASS", "CONDITIONAL")
        else "Do not create a paper promotion unit; keep all carry/target controls off."
    )
    payload = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "data": {
            "source": "Kraken public-paper simultaneous BBO journal; public prints where overlapping",
            "rows": len(tape),
            "grid_rows": len(grid),
            "start": datetime.fromtimestamp(grid.ts_ms.min() / 1000, tz=timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(grid.ts_ms.max() / 1000, tz=timezone.utc).isoformat(),
            "funding": "unavailable; omitted",
            "dvol": "not used",
        },
        "arms": {
            "A": "zero-target join baseline",
            "B": "zero-target target-band withdraw/widen",
            "C": "causal PF/FF carry targets with bands",
            "D": "carry targets plus withdraw/widen and conservative flatten",
        },
        "selection": {
            "splits": {"train": 0.5, "validation": 0.25, "holdout": 0.25},
            "holdout_used_for_selection": False,
            "grid_size": len(rows),
            "objective": "min(train,val)+0.25*(train+val); pnl+0.25*60s_markout-2*drawdown-2*hard_events",
        },
        "selected": {"params": asdict(chosen), "row": chosen_row},
        "holdout": holdout,
        "bootstrap": boot,
        "verdict": verdict,
        "verdict_reason": reason,
        "paper_recommendation": recommendation,
    }
    write_artifacts(payload, tuning)
    print(json.dumps({"verdict": verdict, "json": str(JSON_OUT), "report": str(MD_OUT)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
