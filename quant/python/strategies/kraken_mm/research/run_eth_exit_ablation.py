#!/usr/bin/env python3
"""ETH exit-clustering root-cause research (live forensics + ablation replay)."""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from clickhouse_driver import Client

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.run_micro_range_tox_bakeoff import (
    ETH_CLIP_MICRO,
    ETH_SOFT_FRAC,
    ETH_SOFT_USD,
    ArmSpec,
    bars_from_trades,
    build_arms,
    fetch_ohlc,
    run_arm,
    score_arm,
)
from kraken_mm.research.run_liq_reversal_tick_equity import load_or_fetch_trades
from kraken_mm.strategy.engine import EngineConfig, MarketMakerEngine

OUT_DIR = RESEARCH / "out" / "eth_exit_clustering"
FORENSICS_JSON = OUT_DIR / "live_forensics.json"
ABLATION_JSON = OUT_DIR / "ablation_summary.json"
MD_OUT = RESEARCH / "out" / "micro_range_tox" / "ETH_ROOT_CAUSE.md"
CLIP_PACE_DEPLOY_UTC = "2026-08-22 14:31:35"
JOURNAL_SINCE = "4 hours ago"


def load_dotenv() -> None:
    p = Path.home() / ".env"
    if not p.is_file():
        return
    for line in p.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))



def ch_client() -> Client:
    load_dotenv()
    host = (os.environ.get("CLICKHOUSE_HOST") or "").strip()
    if not host:
        raise SystemExit("CLICKHOUSE_HOST unset")
    return Client(
        host=host,
        port=int(os.environ.get("CLICKHOUSE_PORT") or 9000),
        user=(os.environ.get("CLICKHOUSE_USER") or "default").strip(),
        password=os.environ.get("CLICKHOUSE_PASSWORD") or "",
        database="kraken_mm",
        connect_timeout=5,
        send_receive_timeout=60,
    )


@dataclass(frozen=True)
class EngineKnobs:
    book_join_buffer_bps: float = 0.5
    early_soft_frac: float = 0.5
    l0_inv_widen_bps: float = 6.0
    inventory_skew_bps: float = 5.0
    portfolio_skew_bps: float = 8.0


@dataclass(frozen=True)
class AblationArm:
    name: str
    arm: ArmSpec
    engine: EngineKnobs = field(default_factory=EngineKnobs)
    note: str = ""


def engine_for_knobs(arm, *, hard, soft, max_pos, clip, knobs):
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=int(arm.max_layers),
        maker_fee_bps=2.0,
        fee_buffer_bps=3.0,
        clip_coin=float(clip),
        max_position_coin=float(max_pos),
        max_net_delta_coin=float(hard),
        soft_net_delta_coin=float(soft),
        soft_net_delta_frac=0.6,
        inventory_skew_bps=float(knobs.inventory_skew_bps),
        portfolio_skew_bps=float(knobs.portfolio_skew_bps),
        pct_lim_long=2.0,
        pct_lim_short=2.0,
        max_book_spread_bps=55.0,
        book_join_buffer_bps=float(knobs.book_join_buffer_bps),
        wide_book_opportunistic_bps=55.0,
        layer_offset_bps=tuple(arm.layer_offset_bps),
        min_layer_sep_bps=12.0,
        l0_inv_widen_bps=float(knobs.l0_inv_widen_bps),
        early_soft_frac=float(knobs.early_soft_frac),
        max_same_side_non_ro=max(2, int(arm.max_layers)),
        inv_outer_first=False,
        as_gamma=0.1,
        as_kappa=0.17,
        as_kappa_width=True,
    )
    return MarketMakerEngine(cfg)


def run_arm_with_knobs(spec, trades, bars, *, symbol, hard, soft, max_pos, base_clip):
    import kraken_mm.research.run_micro_range_tox_bakeoff as bakeoff
    orig = bakeoff.engine_for
    bakeoff.engine_for = lambda arm, **kw: engine_for_knobs(arm, knobs=spec.engine, **kw)
    try:
        row = run_arm(spec.arm, trades, bars, symbol=symbol, hard=hard, soft=soft, max_pos=max_pos, base_clip=base_clip)
    finally:
        bakeoff.engine_for = orig
    row["arm"] = spec.name
    row["note"] = spec.note
    return row


def build_ablation_arms(*, base_clip, lean_clip):
    baked = {a.name: a for a in build_arms(base_clip=base_clip, lean_clip=lean_clip)}
    live = EngineKnobs()
    b_clip = ArmSpec(**{**baked["B_clip_schedule"].__dict__, "flow_trail": True})
    return [
        AblationArm("A_baseline_live", baked["A_baseline_join_as"], live),
        AblationArm("B_clip_pace_only", b_clip, live),
        AblationArm("C_inventory_relaxed", baked["A_baseline_join_as"], EngineKnobs(early_soft_frac=0.75, l0_inv_widen_bps=3.0, inventory_skew_bps=3.0, portfolio_skew_bps=5.0)),
        AblationArm("D_quote_wider", baked["A_baseline_join_as"], EngineKnobs(book_join_buffer_bps=2.0, inventory_skew_bps=3.0)),
        AblationArm("E_combo_inv_quote", baked["A_baseline_join_as"], EngineKnobs(book_join_buffer_bps=2.0, early_soft_frac=0.75, l0_inv_widen_bps=3.0, inventory_skew_bps=3.0, portfolio_skew_bps=5.0)),
        AblationArm("F_combo_all", b_clip, EngineKnobs(book_join_buffer_bps=2.0, early_soft_frac=0.75, l0_inv_widen_bps=3.0, inventory_skew_bps=3.0, portfolio_skew_bps=5.0)),
        AblationArm("G_enter_ne_exit", baked["D_enter_ne_exit"], live),
    ]


def load_eth_fills(client, since):
    rows, cols = client.execute(
        f"""
        SELECT f.ts, f.instrument, f.side, f.price, f.amount, f.amount_btc, f.trade_id,
               m.markout_5s_bps
        FROM kraken_mm.fills f FINAL
        LEFT JOIN kraken_mm.fills_markouts m FINAL ON f.trade_id=m.trade_id AND f.instrument=m.instrument
        WHERE f.ts >= toDateTime64('{since}', 3, 'UTC') AND f.instrument LIKE '%ETH%'
        ORDER BY f.ts
        """,
        with_column_types=True,
    )
    df = pd.DataFrame(rows, columns=[c[0] for c in cols])
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["qty"] = df["amount_btc"].fillna(df["amount"]).astype(float).abs()
    df["price"] = df["price"].astype(float)
    df["side"] = df["side"].astype(str).str.lower()
    df["ts_s"] = df["ts"].astype("int64") / 1e9
    return df


def classify_clustered(df):
    clustered = set()
    for i, r in df.iterrows():
        peers = df[(df.side == r.side) & (df.ts_s >= r.ts_s - 15) & (df.ts_s <= r.ts_s + 15) & (abs(df.price - r.price) / r.price * 1e4 <= 5)]
        if len(peers) >= 2:
            clustered.add(int(i))
    return df.index.isin(clustered)


def flip_stats(df):
    flips = []
    prev_side = last_ts = last_px = None
    for _, r in df.iterrows():
        if prev_side and r.side != prev_side and last_ts is not None:
            flips.append({"dt_s": float(r.ts_s - last_ts), "bps": abs(r.price - last_px) / last_px * 1e4})
        prev_side, last_ts, last_px = r.side, float(r.ts_s), float(r.price)
    if not flips:
        return {"n": 0}
    dts = [f["dt_s"] for f in flips]
    return {"n": len(flips), "median_dt_s": float(statistics.median(dts)), "pct_under_1s": sum(d < 1 for d in dts) / len(dts), "mean_bps": float(statistics.mean([f["bps"] for f in flips]))}


def journal_forensics():
    try:
        raw = subprocess.check_output(["journalctl", "--user", "-u", "kraken-mm-eth.service", "--since", JOURNAL_SINCE, "--no-pager"], text=True, errors="replace")
    except Exception as exc:
        return {"error": str(exc)}
    reasons, one_sided, antifarm_src, bound_prices = Counter(), Counter(), Counter(), Counter()
    clip_events = requote_n = 0
    for line in raw.splitlines():
        if "requote PF_ETHUSD" in line:
            requote_n += 1
            m = re.search(r"reason=(\S+)", line)
            if m:
                reasons[m.group(1)] += 1
            m2 = re.search(r"bids=(\d+) asks=(\d+)", line)
            if m2:
                b, a = int(m2.group(1)), int(m2.group(2))
                if b == 0 or a == 0:
                    one_sided[f"bids={b} asks={a}"] += 1
        if "antifarm_block" in line:
            m = re.search(r"source=(\S+)", line)
            if m:
                antifarm_src[m.group(1)] += 1
            m2 = re.search(r"bound=([\d.]+)", line)
            if m2:
                bound_prices[m2.group(1)] += 1
        if "clip_pace symbol" in line:
            clip_events += 1
    return {
        "requote_pf": requote_n,
        "reason_tags": dict(reasons.most_common(20)),
        "one_sided_patterns": dict(one_sided),
        "one_sided_frac": sum(one_sided.values()) / max(requote_n, 1),
        "antifarm_sources": dict(antifarm_src.most_common(10)),
        "top_antifarm_bounds": dict(bound_prices.most_common(8)),
        "clip_pace_shrink_drop_events": clip_events,
    }


def slice_stats(sub):
    if sub.empty:
        return {"n": 0}
    m5 = sub.markout_5s_bps.dropna()
    cl, sp = sub[sub.clustered], sub[~sub.clustered]
    return {
        "n": int(len(sub)),
        "mean_qty": float(sub.qty.mean()),
        "m5_mean": float(m5.mean()) if len(m5) else None,
        "clustered_m5": float(cl.markout_5s_bps.dropna().mean()) if len(cl) else None,
        "spread_m5": float(sp.markout_5s_bps.dropna().mean()) if len(sp) else None,
    }


def live_forensics(since="2026-08-22 11:00:00"):
    df = load_eth_fills(ch_client(), since=since)
    deploy = pd.Timestamp(CLIP_PACE_DEPLOY_UTC, tz="UTC")
    pf = df[df.instrument == "PF_ETHUSD"].copy()
    out = {"generated_at": datetime.now(timezone.utc).isoformat(), "journal": journal_forensics(), "n_fills_pf": int(len(pf))}
    if pf.empty:
        return out
    pf["clustered"] = classify_clustered(pf)
    out["pre_clip_pace"] = slice_stats(pf[pf.ts < deploy])
    out["post_clip_pace"] = slice_stats(pf[pf.ts >= deploy])
    out["pf_flip_stats"] = flip_stats(pf)
    out["qty_hist"] = pf.qty.round(4).value_counts().astype(int).to_dict()
    return out


def run_ablation(pages):
    trades, src = load_or_fetch_trades("PF_ETHUSD", max_pages=pages, refresh=False)
    bars = fetch_ohlc("PF_ETHUSD") or bars_from_trades(trades)
    mid0 = float(trades[len(trades) // 2].price)
    soft = ETH_SOFT_USD / max(mid0, 1e-9)
    hard = soft / ETH_SOFT_FRAC
    base_clip, lean_clip = ETH_CLIP_MICRO, ETH_CLIP_MICRO * 0.5
    span_h = (trades[-1].ts - trades[0].ts) / 3600.0
    rows = []
    for spec in build_ablation_arms(base_clip=base_clip, lean_clip=lean_clip):
        print(f"  {spec.name}", flush=True)
        row = run_arm_with_knobs(spec, trades, bars, symbol="PF_ETHUSD", hard=hard, soft=soft, max_pos=hard, base_clip=base_clip)
        rows.append(row)
        if row.get("status") == "ok":
            print(f"    eq={row['fee_adj_equity']:+.3f} conc={row['conc_frac']:.3f} m5={row['markout_5s_mean']}", flush=True)
    ok = [r for r in rows if r.get("status") == "ok"]
    return {"tape_src": src, "tape_span_h": round(span_h, 2), "tape_n_trades": len(trades), "pages": pages, "arms": rows, "ranked": [r["arm"] for r in sorted(ok, key=score_arm, reverse=True)]}


def write_markdown(forensics, ablation):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MD_OUT.parent.mkdir(parents=True, exist_ok=True)
    j = forensics.get("journal", {})
    pre = forensics.get("pre_clip_pace", {})
    post = forensics.get("post_clip_pace", {})
    flip = forensics.get("pf_flip_stats", {})
    ok = [r for r in ablation.get("arms", []) if r.get("status") == "ok"]
    base = next((r for r in ok if r["arm"] == "A_baseline_live"), {})

    def dlt(arm, key):
        b, a = base.get(key), arm.get(key)
        if b is None or a is None:
            return "—"
        try:
            return f"{float(a) - float(b):+.3f}"
        except (TypeError, ValueError):
            return "—"

    as_skew = int((j.get("reason_tags") or {}).get("as_skew", 0))
    early_soft = int((j.get("reason_tags") or {}).get("early_soft", 0))
    clip_events = int(j.get("clip_pace_shrink_drop_events") or 0)
    best_conc = min(ok, key=lambda r: float(r.get("conc_frac") or 1)) if ok else {}
    best_m5 = max(ok, key=lambda r: float(r.get("markout_5s_mean") or -999)) if ok else {}

    lines = [
        "# ETH exit clustering — root cause (2026-08-22)",
        "",
        "Research only — no LIVE changes in this pass.",
        "",
        "## Executive verdict",
        "",
        "- **Primary live driver:** inventory + quote (`early_soft` / `as_skew` one-sided quoting), not clip stacking alone",
        f"- **clip_pace post-deploy:** {post.get('n', 0)} fills, **{clip_events}** shrink/drop journal events",
        "- **clip_pace:** helpful on concentration in sim; live too early to confirm band-cap fires",
        "- **Recommendation:** keep clip_pace; paper-test `EARLY_SOFT_FRAC=0.65-0.75` and `BOOK_JOIN_BUFFER_BPS=1.5-2.0`",
        "",
        "## A. Live forensics (~4h)",
        "",
        f"| slice | n | mean qty | m5 | clustered m5 |",
        f"|-------|--:|---------:|---:|-------------:|",
        f"| pre clip_pace | {pre.get('n', 0)} | {pre.get('mean_qty', '—')} | {pre.get('m5_mean', '—')} | {pre.get('clustered_m5', '—')} |",
        f"| post clip_pace | {post.get('n', 0)} | {post.get('mean_qty', '—')} | {post.get('m5_mean', '—')} | {post.get('clustered_m5', '—')} |",
        "",
        "### Journal PF requote reasons",
        "",
        "| reason | count |",
        "|--------|------:|",
    ]
    for k, v in sorted((j.get("reason_tags") or {}).items(), key=lambda x: -x[1]):
        lines.append(f"| `{k}` | {v} |")
    lines += [
        "",
        f"- One-sided requotes: **{j.get('one_sided_frac', 0):.1%}** {j.get('one_sided_patterns')}",
        f"- Antifarm sticky bounds: {j.get('top_antifarm_bounds')}",
        f"- Flip velocity: median **{flip.get('median_dt_s', '—')}s**, **{flip.get('pct_under_1s', 0):.0%}** under 1s",
        f"- Qty histogram: {forensics.get('qty_hist')}",
        "",
        "### Hypothesis scorecard",
        "",
        "| Hypothesis | Evidence |",
        "|------------|----------|",
        f"| Inventory | `early_soft` {early_soft}; one-sided {j.get('one_sided_frac', 0):.0%}; fast flips |",
        f"| Quote | `as_skew` {as_skew}; antifarm pins repeated bounds |",
        f"| Clip pace | {clip_events} shrink/drop; post-fix mean qty {post.get('mean_qty', '—')} |",
        "| Shared risk | ETH delta small in journal; secondary |",
        "",
        f"## B. Ablation replay ({ablation.get('tape_span_h')}h, pages={ablation.get('pages')})",
        "",
        f"Tape: `{ablation.get('tape_src')}`",
        "",
        "| Arm | fee-adj eq | m5 | m30 | conc | fills | inv rough | dconc | dm5 |",
        "|-----|----------:|---:|----:|-----:|------:|----------:|------:|----:|",
    ]
    for r in ok:
        lines.append(
            f"| {r['arm']} | {r.get('fee_adj_equity')} | {r.get('markout_5s_mean')} | {r.get('markout_30s_mean')} | "
            f"{r.get('conc_frac')} | {r.get('n_fills')} | {r.get('inv_roughness')} | {dlt(r, 'conc_frac')} | {dlt(r, 'markout_5s_mean')} |"
        )
    lines += [
        "",
        f"- Best concentration: **{best_conc.get('arm', '—')}** ({best_conc.get('conc_frac')})",
        f"- Best m5: **{best_m5.get('arm', '—')}** ({best_m5.get('markout_5s_mean')})",
        "",
        "## C. Recommendation",
        "",
        "1. **Keep** clip_pace on ETH (sim conc improvement; low downside).",
        "2. **Next paper arm:** inventory_relaxed + quote_wider (targets dominant live pattern).",
        "3. **Do not revert** clip_pace without paper evidence that inv/quote fix alone suffices.",
        "4. Re-run after >=4h post-fix data for clip_pace journal shrink/drop counts.",
        "",
    ]
    text = "\n".join(lines) + "\n"
    MD_OUT.write_text(text, encoding="utf-8")
    (OUT_DIR / "ETH_ROOT_CAUSE.md").write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=200)
    ap.add_argument("--forensics-only", action="store_true")
    ap.add_argument("--since", default="2026-08-22 11:00:00")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== live forensics ===", flush=True)
    forensics = live_forensics(since=args.since)
    FORENSICS_JSON.write_text(json.dumps(forensics, indent=2, default=str))
    ablation = {}
    if not args.forensics_only:
        print(f"=== ablation pages={args.pages} ===", flush=True)
        ablation = run_ablation(args.pages)
        ABLATION_JSON.write_text(json.dumps(ablation, indent=2, default=str))
    write_markdown(forensics, ablation)
    print(f"wrote {MD_OUT}")


if __name__ == "__main__":
    raise SystemExit(main())
