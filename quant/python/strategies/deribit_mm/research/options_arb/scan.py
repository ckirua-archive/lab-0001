"""Orchestrate multi-window options arb signal battery."""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import (
    DEFAULT_SNAP_DIR,
    ChainSnapshot,
    ch_coverage_report,
    ch_dvol_and_rv,
    ch_futures_term_mids,
    fetch_instruments,
    fetch_live_snapshot,
    fetch_option_trades,
    load_snapshots_dir,
    parse_option_name,
    save_snapshot,
)
from .fees import FeeSchedule
from .structures import (
    Signal,
    scan_box,
    scan_butterfly_eagle,
    scan_implied_forward_term,
    scan_jelly_roll_calendar,
    scan_pcp_conversion,
    scan_synthetic_vs_f,
    summarize_signals,
    time_to_fade,
)

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm")
OUT_DIR = REPO / "research" / "out"


STRUCTURE_SCANNERS = (
    ("pcp_future", lambda snap, fees, **kw: scan_pcp_conversion(snap, fees, hedge_mode="future", max_spread_btc=0.02, **kw)),
    ("pcp_perp", lambda snap, fees, **kw: scan_pcp_conversion(snap, fees, hedge_mode="perp", max_spread_btc=0.02, **kw)),
    ("synthetic_vs_f", lambda snap, fees, **kw: scan_synthetic_vs_f(snap, fees, hedge_mode="future", max_spread_btc=0.02, **kw)),
    ("box", lambda snap, fees, **kw: scan_box(snap, fees)),
    ("jelly_roll_calendar", lambda snap, fees, **kw: scan_jelly_roll_calendar(snap, fees)),
    ("butterfly", lambda snap, fees, **kw: scan_butterfly_eagle(snap, fees, wing=1)),
    ("eagle", lambda snap, fees, **kw: scan_butterfly_eagle(snap, fees, wing=2)),
    ("implied_forward_term", lambda snap, fees, **kw: scan_implied_forward_term(snap, fees)),
)


def _verdict(summary: dict[str, Any], *, hard_arb: bool = True) -> str:
    n = summary.get("n") or 0
    if n < 20:
        return "CONDITIONAL" if n > 0 else "FAIL"
    surv_t = summary.get("survival_taker") or 0.0
    med = summary.get("median_edge_after_taker_bps")
    if med is None:
        return "FAIL"
    if hard_arb:
        # Ruthless: need material positive after-cost median AND survival
        if surv_t >= 0.15 and med >= 5.0:
            return "PASS"
        if surv_t >= 0.05 and med >= 1.0:
            return "CONDITIONAL"
        return "FAIL"
    # vol premium: softer
    if med >= 2.0:
        return "CONDITIONAL"
    return "FAIL"


def scan_snapshot(snap: ChainSnapshot, fees: FeeSchedule, **kw: Any) -> list[Signal]:
    all_sigs: list[Signal] = []
    for name, fn in STRUCTURE_SCANNERS:
        try:
            sigs = fn(snap, fees, **kw)
        except TypeError:
            sigs = fn(snap, fees)
        for s in sigs:
            # normalize structure name for pcp variants
            if name.startswith("pcp_") and s.structure.startswith("pcp_"):
                pass
            elif name in ("butterfly", "eagle"):
                s.structure = name
            elif name == "synthetic_vs_f":
                s.structure = "synthetic_vs_f"
            all_sigs.append(s)
    return all_sigs


def collect_windows(
    *,
    n_windows: int,
    interval_s: float,
    snap_dir: Path,
    book_top: int = 40,
) -> list[ChainSnapshot]:
    meta = fetch_instruments("BTC")
    snaps: list[ChainSnapshot] = []
    for i in range(n_windows):
        snap = fetch_live_snapshot(
            meta=meta, include_order_book_top=book_top, window_i=i
        )
        save_snapshot(snap, snap_dir / f"snap_{snap.ts_ms}.json")
        snaps.append(snap)
        print(f"[collect] window {i+1}/{n_windows} ts={snap.ts_ms} options={len(snap.options)}", flush=True)
        if i + 1 < n_windows:
            time.sleep(interval_s)
    return snaps


def trade_based_pcp_residuals(
    trades: list[dict[str, Any]],
    meta: dict[str, Any],
    fees: FeeSchedule,
) -> dict[str, Any]:
    """Approximate PCP residuals from public option prints (multi-day coverage)."""
    # Bucket trades by (instrument, minute)
    by_min: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for t in trades:
        name = t.get("instrument_name")
        ts = int(t.get("timestamp") or 0)
        if not name or not ts:
            continue
        by_min[(name, ts // 60_000)].append(t)

    # For each minute with both C and P same strike/expiry, compute residual vs index
    # Group names by expiry-strike
    residuals = []
    # index trades by expiry-strike-type-minute using meta
    typed: dict[tuple[int, float, str, int], list[float]] = defaultdict(list)
    for (name, minute), rows in by_min.items():
        m = meta.get(name)
        if m is None:
            parsed = parse_option_name(name)
            if parsed is None:
                continue
            # expiry unknown — skip trade residual without expiry
            continue
        if m.expiry_ms <= 0:
            continue
        px = [float(r["price"]) for r in rows if float(r.get("price") or 0) > 0]
        if not px:
            continue
        typed[(m.expiry_ms, m.strike, m.option_type, minute)].extend(px)

    minutes = sorted({k[3] for k in typed})
    for minute in minutes:
        # all strikes present that minute
        strikes = {(e, k) for (e, k, typ, mi) in typed if mi == minute}
        for exp, strike in strikes:
            cs = typed.get((exp, strike, "C", minute))
            ps = typed.get((exp, strike, "P", minute))
            if not cs or not ps:
                continue
            c = float(np.median(cs))
            p = float(np.median(ps))
            # use last trade index from any trade that minute — approximate via price level
            # Without synced F, use C-P vs 0 ATM heuristic only near ATM later
            residuals.append(
                {
                    "minute": minute,
                    "expiry_ms": exp,
                    "strike": strike,
                    "cp": c - p,
                    "c": c,
                    "p": p,
                }
            )
    if not residuals:
        return {"n": 0, "note": "insufficient paired C/P prints"}
    cps = [r["cp"] for r in residuals]
    return {
        "n": len(residuals),
        "median_cp": float(np.median(cps)),
        "mean_cp": float(np.mean(cps)),
        "std_cp": float(np.std(cps)),
        "n_days_span": (
            (max(r["minute"] for r in residuals) - min(r["minute"] for r in residuals)) / (60 * 24)
        ),
        "note": "Trade-paired C-P without synced F — coverage/health check, not hard arb.",
    }


def assign_holdout_splits(snaps: list[ChainSnapshot]) -> list[str]:
    n = len(snaps)
    if n < 3:
        return ["all"] * n
    a = max(1, n // 3)
    b = max(a + 1, 2 * n // 3)
    out = []
    for i in range(n):
        if i < a:
            out.append("train")
        elif i < b:
            out.append("validate")
        else:
            out.append("holdout")
    return out



def _best_direction(signals: list[Signal]) -> list[Signal]:
    """Keep the side with larger after-taker edge per key (conversion vs reversal)."""
    best: dict[tuple, Signal] = {}
    for s in signals:
        key = (s.structure, s.expiry_ms, s.strikes, s.hedge, s.ts_ms, s.window_i)
        prev = best.get(key)
        if prev is None or s.edge_after_taker_btc > prev.edge_after_taker_btc:
            best[key] = s
    return list(best.values())

def run_battery(
    *,
    snaps: list[ChainSnapshot],
    fees: FeeSchedule | None = None,
    out_prefix: Path | None = None,
    collect_trades: bool = True,
) -> dict[str, Any]:
    fees = fees or FeeSchedule()
    out_prefix = out_prefix or (OUT_DIR / "options_arb")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    coverage = ch_coverage_report()
    dvol_rv = ch_dvol_and_rv(72)
    fut_term = ch_futures_term_mids(sample_every_ms=300_000, max_points=2000)

    splits = assign_holdout_splits(snaps)
    all_signals: list[Signal] = []
    by_window: list[list[Signal]] = []
    for snap, split in zip(snaps, splits):
        sigs = scan_snapshot(snap, fees)
        for s in sigs:
            s.split = split
        by_window.append(sigs)
        all_signals.extend(sigs)

    # Per-structure summaries overall + holdout
    structures = sorted({s.structure for s in all_signals})
    per_structure: dict[str, Any] = {}
    for st in structures:
        subset = [s for s in all_signals if s.structure == st]
        # ATM band for PCP / synthetic (details.atm_band)
        atm = [s for s in subset if (s.details or {}).get("atm_band") is True]
        use_for_verdict = atm if st.startswith("pcp_") or st == "synthetic_vs_f" else subset
        # best direction per (expiry, strikes, hedge, window): avoid double-counting conv+rev
        use_for_verdict = _best_direction(use_for_verdict)
        overall = summarize_signals(use_for_verdict)
        hold = summarize_signals([s for s in use_for_verdict if s.split == "holdout"])
        train = summarize_signals([s for s in use_for_verdict if s.split == "train"])
        hard = st != "iv_rv_vol_premium"
        per_structure[st] = {
            "overall": overall,
            "train": train,
            "holdout": hold,
            "overall_all_strikes": summarize_signals(subset),
            "n_atm": len(atm),
            "verdict": _verdict(hold if hold["n"] else overall, hard_arb=hard),
        }

    fade = time_to_fade(by_window)

    # Futures-only term structure from CH (calendar gaps without options)
    fut_term_summary = _futures_calendar_summary(fut_term)

    # IV-RV vol premium (not hard arb)
    iv_rv = {
        **dvol_rv,
        "structure": "iv_rv_vol_premium",
        "verdict": "CONDITIONAL"
        if (dvol_rv.get("premium_vs_rv24_pp") or 0) > 2
        else "FAIL",
        "label": "VOL PREMIUM — not hard arb",
    }
    per_structure["iv_rv_vol_premium"] = {
        "overall": {
            "n": dvol_rv.get("n_dvol") or 0,
            "median_edge_after_taker_bps": dvol_rv.get("premium_vs_rv24_pp"),
            "mean_edge_after_taker_bps": dvol_rv.get("premium_vs_rv24_pp"),
            "survival_taker": None,
            "n_survive_taker": None,
            "note": "vol premium pp vs 24h RV",
        },
        "holdout": {},
        "train": {},
        "verdict": iv_rv["verdict"],
    }

    trades_summary = {}
    if collect_trades:
        try:
            meta = snaps[0].meta if snaps else fetch_instruments("BTC")
            trades = fetch_option_trades(lookback_ms=3 * 86_400_000, max_pages=25)
            trades_summary = trade_based_pcp_residuals(trades, meta, fees)
            trades_summary["n_trades_pulled"] = len(trades)
        except Exception as exc:
            trades_summary = {"error": str(exc)}

    # Rank opportunities by holdout after-cost median (taker), ruthless
    ranked = []
    for st, block in per_structure.items():
        h = block.get("holdout") or block.get("overall") or {}
        ranked.append(
            {
                "structure": st,
                "verdict": block["verdict"],
                "n": h.get("n"),
                "survival_taker": h.get("survival_taker"),
                "median_edge_after_taker_bps": h.get("median_edge_after_taker_bps"),
                "mean_edge_after_taker_bps": h.get("mean_edge_after_taker_bps"),
                "median_capacity_usd": h.get("median_capacity_usd"),
            }
        )
    ranked.sort(
        key=lambda r: (
            0 if r["verdict"] == "PASS" else 1 if r["verdict"] == "CONDITIONAL" else 2,
            -(r["median_edge_after_taker_bps"] or -1e9),
        )
    )

    promote = _promote_criteria(per_structure, fade)

    summary = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "n_windows": len(snaps),
        "window_ts": [s.ts_ms for s in snaps],
        "splits": splits,
        "fees": asdict(fees),
        "fee_notes": {
            "futures_bps": "maker 1.5 / taker 3.5 (standard, Aug 2026)",
            "options_bps": "maker 3.0 / taker 3.0 of underlying, cap 12.5% premium",
            "execution": "touch=taker hit; maker=join touch (optimistic fill)",
        },
        "coverage": coverage,
        "per_structure": per_structure,
        "ranked": ranked,
        "fade": fade,
        "futures_term_ch": fut_term_summary,
        "iv_rv": iv_rv,
        "trades_residual": trades_summary,
        "promote_criteria": promote,
        "signals_n": len(all_signals),
        "index_prices": [s.index_price for s in snaps],
    }

    # Write artifacts
    out_json = Path(str(out_prefix) + "_summary.json")
    out_csv = Path(str(out_prefix) + "_signals.csv")
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_signals_csv(all_signals, out_csv)
    _plots(all_signals, per_structure, dvol_rv, Path(str(out_prefix)))

    summary["paths"] = {
        "summary_json": str(out_json),
        "signals_csv": str(out_csv),
        "plots": str(out_prefix) + "_*.png",
    }
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _futures_calendar_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    # At each ts, compute near-far mid spreads in bps for available dated futures
    by_ts: dict[int, dict[str, float]] = defaultdict(dict)
    for r in rows:
        by_ts[r["ts_ms"]][r["instrument"]] = r["mid"]
    spreads = []
    for ts, mids in by_ts.items():
        names = sorted(mids)
        # exclude perpetual-like
        dated = [n for n in names if "PERPETUAL" not in n]
        if len(dated) < 2:
            continue
        # adjacent calendar
        for a, b in zip(dated, dated[1:]):
            if mids[a] > 0:
                spreads.append(
                    {
                        "ts_ms": ts,
                        "near": a,
                        "far": b,
                        "spread_bps": (mids[b] - mids[a]) / mids[a] / 1e-4,
                    }
                )
    if not spreads:
        return {"n": 0}
    vals = [s["spread_bps"] for s in spreads]
    return {
        "n": len(spreads),
        "n_timestamps": len(by_ts),
        "median_calendar_bps": float(np.median(vals)),
        "mean_calendar_bps": float(np.mean(vals)),
        "std_calendar_bps": float(np.std(vals)),
        "note": "CH futures-only calendar; options jelly-roll needs option chain.",
    }


def _promote_criteria(per_structure: dict[str, Any], fade: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_scanner_unit_if": [
            "Holdout survival_taker >= 15% after standard fees + touch economics",
            "Holdout median_edge_after_taker_bps >= 5 bps of forward notional",
            "Capacity median >= $5k notional with displayed-size caps",
            "Fade: >50% of positive signals still positive at horizon h=2 windows",
            "Multi-session: >= 3 distinct UTC days of option books (upgrade CH ingest)",
            "No LIVE / no options OE until paper unit PASS on fresh holdout",
        ],
        "current_best": [
            {
                "structure": st,
                "verdict": block["verdict"],
                "holdout_med_bps": (block.get("holdout") or {}).get("median_edge_after_taker_bps"),
                "holdout_surv": (block.get("holdout") or {}).get("survival_taker"),
            }
            for st, block in per_structure.items()
            if block["verdict"] in ("PASS", "CONDITIONAL")
        ],
        "fade_summary": fade,
        "blocker": "deribit_btc has zero option books — live REST windows only until ingest exists",
    }


def _write_signals_csv(signals: list[Signal], path: Path) -> None:
    if not signals:
        path.write_text("", encoding="utf-8")
        return
    rows = [s.to_row() for s in signals]
    # flatten details lightly
    fieldnames = [
        "structure",
        "direction",
        "expiry_ms",
        "strikes",
        "instruments",
        "hedge",
        "edge_mid_bps",
        "edge_touch_taker_bps",
        "edge_after_taker_bps",
        "edge_after_maker_bps",
        "edge_after_taker_btc",
        "fee_taker_btc",
        "size_cap_btc",
        "capacity_usd",
        "liquid",
        "stale",
        "crossed",
        "ts_ms",
        "window_i",
        "split",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = dict(r)
            r["strikes"] = "|".join(str(x) for x in r.get("strikes") or [])
            r["instruments"] = "|".join(str(x) for x in r.get("instruments") or [])
            w.writerow(r)


def _plots(
    signals: list[Signal],
    per_structure: dict[str, Any],
    dvol_rv: dict[str, Any],
    prefix: Path,
) -> None:
    # 1) survival + median edge bar
    names = [k for k in per_structure if k != "iv_rv_vol_premium"]
    surv = [
        ((per_structure[k].get("holdout") or per_structure[k]["overall"]).get("survival_taker") or 0)
        * 100
        for k in names
    ]
    meds = [
        (per_structure[k].get("holdout") or per_structure[k]["overall"]).get(
            "median_edge_after_taker_bps"
        )
        or 0
        for k in names
    ]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].barh(names, surv, color="#2f5d8a")
    ax[0].axvline(15, color="red", ls="--", lw=1, label="promote 15%")
    ax[0].set_xlabel("Holdout taker survival %")
    ax[0].legend(fontsize=8)
    ax[1].barh(names, meds, color="#6b8f71")
    ax[1].axvline(5, color="red", ls="--", lw=1, label="promote 5 bps")
    ax[1].set_xlabel("Holdout median after-taker edge bps")
    ax[1].legend(fontsize=8)
    fig.suptitle("Options arb signal battery (after fees, touch)")
    fig.tight_layout()
    fig.savefig(str(prefix) + "_survival_edge.png", dpi=120)
    plt.close(fig)

    # 2) edge distribution for pcp_future
    pcp = [s.edge_after_taker_bps for s in signals if s.structure == "pcp_future" and s.liquid]
    if pcp:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(pcp, bins=50, color="#2f5d8a", alpha=0.85)
        ax.axvline(0, color="black", lw=1)
        ax.set_title("PCP vs future: after-taker edge bps")
        ax.set_xlabel("bps")
        fig.tight_layout()
        fig.savefig(str(prefix) + "_pcp_edge_hist.png", dpi=120)
        plt.close(fig)

    # 3) DVOL vs note
    series = dvol_rv.get("series_tail") or []
    if series:
        fig, ax = plt.subplots(figsize=(7, 4))
        xs = [s["ts_ms"] for s in series]
        ys = [s["dvol"] for s in series]
        ax.plot(xs, ys, color="#8a4b2f")
        rv = dvol_rv.get("rv_24h_pct")
        if rv is not None:
            ax.axhline(rv, color="#2f5d8a", ls="--", label=f"RV24={rv:.1f}%")
        ax.set_title("DVOL (vol premium — not hard arb)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(str(prefix) + "_dvol_rv.png", dpi=120)
        plt.close(fig)
