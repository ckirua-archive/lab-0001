#!/usr/bin/env python3
"""Multi-TF magnet skew bakeoff — 15m/45m/4h/24h blended profiles (research only)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESEARCH = Path(__file__).resolve().parent
STRATEGIES = RESEARCH.parent.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import scale_knobs
from kraken_mm.research.magnet_skew_bakeoff_common import build_mtf_arms, pick_verdict, run_skew_arm, score_arm
from kraken_mm.research.run_magnet_skew_bakeoff import (
    ETH_CLIP_MICRO, ETH_SOFT_FRAC, ETH_SOFT_USD, EQUITY_USD, SYMBOL_META,
    plot_equity, plot_forward, plot_markout,
)
from kraken_mm.research.run_magnet_vwap_bakeoff import bars_from_trades
from kraken_mm.research.run_liq_reversal_tick_equity import load_or_fetch_trades

OUT_DIR = RESEARCH / "out" / "magnet_mtf"
JSON_OUT = OUT_DIR / "bakeoff_summary.json"
PNG_EQUITY = OUT_DIR / "equity_curves.png"
PNG_MARKOUT = OUT_DIR / "markout_distribution.png"
PNG_FORWARD = OUT_DIR / "forward_hit_rate.png"
PNG_MTF = OUT_DIR / "mtf_skew_comparison.png"
MD_OUT = OUT_DIR / "MAGNET_MTF.md"
DEFAULT_PAGES = 800
ARMS = tuple(a.name for a in build_mtf_arms())


def plot_mtf_skew(by_symbol, path):
    primary = by_symbol.get("PF_ETHUSD") or next(iter(by_symbol.values()), {})
    ok = [r for r in primary.get("arms") or [] if r.get("status") == "ok"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar([r["arm"] for r in ok], [r.get("skew_bps_mean", 0) for r in ok], color="#826")
    ax.set_ylabel("mean |skew| bps"); ax.tick_params(axis="x", rotation=35)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def write_md(payload):
    d = payload["decision"]
    lines = ["# Multi-TF magnet skew bakeoff", "", f"Generated: `{payload['generated_at']}`", "",
             "Windows: 15m / 45m / 4h / 24h blended skew + POC momentum.",
             f"Baseline magnet_lean m5={d.get('baseline_m5', 0):.2f}",
             f"**Verdict:** `{d['verdict']}` — {d['reason']}",
             f"- Beats magnet_lean: **{d.get('beats_magnet_lean')}**",
             f"- Paper trial: `{d.get('paper_trial')}` | LIVE: **False**", ""]
    for sym, block in payload["symbols"].items():
        lean = next((r for r in block.get("arms") or [] if r.get("arm") == "magnet_lean" and r.get("status") == "ok"), None)
        lean_m5 = float((lean.get("markout_5s") or {}).get("mean") or 0) if lean else 0
        lines += [f"## {sym}", "",
            "| Arm | eq | m5 | m30 | win5% | fwd5% | fwd30% | inv_align% | skew_mean | fills | d_m5 |",
            "|-----|---:|---:|----:|------:|------:|-------:|-----------:|----------:|------:|-----:|"]
        for r in block.get("arms") or []:
            if r.get("status") != "ok": continue
            m5, m30 = r.get("markout_5s") or {}, r.get("markout_30s") or {}
            dm5 = (m5.get("mean") or 0) - lean_m5
            lines.append(
                f"| {r['arm']} | {r.get('fee_adj_equity', 0):+.3f} | {m5.get('mean')} | {m30.get('mean')} | "
                f"{100*(m5.get('win_rate') or 0):.1f} | {r.get('forward_hit_5m_pct', 0):.1f} | "
                f"{r.get('forward_hit_30m_pct', 0):.1f} | {r.get('inv_magnet_aligned_pct', 0):.1f} | "
                f"{r.get('skew_bps_mean', 0):.2f} | {r.get('n_fills')} | {dm5:+.2f} |")
        lines.append("")
    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_symbol(symbol, *, pages, refresh):
    print(f"\n=== magnet MTF {symbol} pages={pages} ===", flush=True)
    trades, src = load_or_fetch_trades(symbol, max_pages=pages, refresh=refresh)
    bars = bars_from_trades(trades)
    mid0 = float(trades[len(trades) // 2].price) if trades else 0.0
    tick = float(SYMBOL_META[symbol]["tick"])
    if symbol == "PF_XBTUSD":
        fat = scale_knobs(EQUITY_USD, clip_follows=True)
        hard, max_pos, soft, base_clip = float(fat.max_net_delta_coin), float(fat.max_position_coin), float(fat.max_net_delta_coin)*0.6, float(fat.clip_coin)
    else:
        soft = ETH_SOFT_USD / max(mid0, 1e-9); hard = soft / ETH_SOFT_FRAC; max_pos = hard; base_clip = ETH_CLIP_MICRO
    rows = []
    for arm in build_mtf_arms():
        print(f"  {arm.name}...", flush=True)
        row = run_skew_arm(arm, trades, bars, symbol=symbol, tick=tick, hard=hard, soft=soft, max_pos=max_pos, base_clip=base_clip)
        rows.append(row)
        if row.get("status") == "ok":
            m5 = row.get("markout_5s") or {}
            print(f"    eq={row['fee_adj_equity']:+.4f} m5={m5.get('mean')} fwd5={row.get('forward_hit_5m_pct', 0):.1f}% fwd30={row.get('forward_hit_30m_pct', 0):.1f}%")
    ok = [r for r in rows if r.get("status") == "ok"]
    return {"symbol": symbol, "tape_src": src, "tape_hours": ok[0]["tape_hours"] if ok else 0, "arms": rows,
            "ranked": [r["arm"] for r in sorted(ok, key=score_arm, reverse=True)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pages", type=int, default=DEFAULT_PAGES)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--symbols", default="PF_ETHUSD,PF_XBTUSD")
    args = ap.parse_args()
    pages = 40 if args.smoke else max(40, int(args.pages))
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_symbol = {sym: run_symbol(sym, pages=pages, refresh=bool(args.refresh_cache)) for sym in symbols if sym in SYMBOL_META}
    primary = by_symbol.get("PF_ETHUSD") or next(iter(by_symbol.values()), None)
    ranked_rows = sorted([r for r in (primary or {}).get("arms", []) if r.get("status") == "ok"], key=score_arm, reverse=True)
    decision = pick_verdict(ranked_rows, baseline_arm="magnet_lean")
    payload = {"generated_at": datetime.now(tz=timezone.utc).isoformat(), "live_unchanged": True, "pages": pages,
               "mtf_windows": ["15m", "45m", "4h", "24h"], "symbols": by_symbol, "decision": decision, "arms": list(ARMS)}
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    plot_equity(by_symbol, PNG_EQUITY); plot_markout(by_symbol, PNG_MARKOUT)
    plot_forward(by_symbol, PNG_FORWARD); plot_mtf_skew(by_symbol, PNG_MTF)
    write_md(payload)
    print("\n=== DECISION ==="); print(json.dumps(decision, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
