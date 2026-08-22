#!/usr/bin/env python3
"""HYPE sober-stack diagnostics — inventory path, markouts, tox pauses.

Not a multi-arm bakeoff. Runs the live-proven-shaped stack on public tape
and reports whether fills look careful (not crowning a deep-red winner).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from hype_mm.research.harvest import (
    coverage_summary,
    load_ch_books,
    load_ch_funding,
    load_ch_trades,
)
from hype_mm.research.kappa_fit import fit_kappa_from_public
from hype_mm.research.quote_inventory_sim import SimParams, run_sim, score_result

OUT = Path(__file__).resolve().parent / "out"
JSON_OUT = OUT / "hype_sober_stack_diag.json"
CSV_FILLS = OUT / "hype_sober_stack_fills.csv"
PNG_OUT = OUT / "hype_sober_stack_diag.png"
MD_OUT = OUT / "HYPE_SOBER_STACK_DIAG.md"
REC_OUT = OUT / "hype_sober_stack_recommended_env.json"

BP = 1e-4


def sober_params(kappa: float, *, name: str = "sober_fair_tox_inv", ols: bool = False) -> SimParams:
    k = float(kappa) if math.isfinite(kappa) and kappa > 0 else 0.32
    return SimParams(
        name=name,
        half_mode="join_as_kappa",
        kappa=k,
        gamma=0.1,
        fee_buffer_bps=1.0,
        join_buffer_bps=0.5,
        soft_frac=0.5,
        hard_frac=1.0,
        inventory_skew_bps=10.0,
        clip_coin=0.5,
        funding_tilt_bps=2.0,
        toxicity_widen=True,
        tox_window_s=3.0,
        tox_jump_bps=3.0,
        tox_widen_bps=2.5,
        # EMA fair as offline proxy for live fair_cross
        fair_ema_halflife_s=5.0,
        fair_max_basis_bps=15.0,
        # demoted
        use_gueant=False,
        use_as_reservation=False,
        ofi_skew_bps=0.0,
    )


def _run_path_diag(books: pd.DataFrame, trades: pd.DataFrame, funding, params: SimParams) -> dict:
    """Augmented sim pass that records inventory path + tox pause proxies."""
    # Reuse run_sim for summary; path from a light re-walk of fills already in result.
    # For tox pauses we approximate via the same window gate used in sim.
    from hype_mm.research.quote_inventory_sim import (  # local import keep script lean
        _toxicity_widen_from_window,
    )

    r = run_sim(books, trades, params=params, funding=funding)
    t = trades.sort_values("ts_ms").reset_index(drop=True)
    b = books.sort_values("ts_ms").reset_index(drop=True)
    trade_ts = t["ts_ms"].to_numpy(dtype=np.int64)
    trade_px = t["price"].to_numpy(dtype=float)
    trade_side = t["side"].astype(str).str.lower().to_numpy()
    book_ts = b["ts_ms"].to_numpy(dtype=np.int64)
    book_mid = b["mid"].to_numpy(dtype=float)
    bi = np.searchsorted(book_ts, trade_ts, side="right") - 1

    tox_events = 0
    tox_j0 = 0
    n_buy = n_sell = 0
    for i in range(len(trade_ts)):
        if int(bi[i]) < 0:
            continue
        t_now = int(trade_ts[i])
        lo = t_now - int(params.tox_window_s * 1000)
        while tox_j0 <= i and int(trade_ts[tox_j0]) < lo:
            s0 = trade_side[tox_j0]
            if s0 == "buy":
                n_buy -= 1
            elif s0 == "sell":
                n_sell -= 1
            tox_j0 += 1
        s_cur = trade_side[i]
        if s_cur == "buy":
            n_buy += 1
        elif s_cur == "sell":
            n_sell += 1
        px0 = float(trade_px[tox_j0]) if tox_j0 <= i else float(trade_px[i])
        px1 = float(trade_px[i])
        ret_bps = (px1 - px0) / px0 / BP if px0 > 0 else 0.0
        w = _toxicity_widen_from_window(
            ret_bps=ret_bps, n_buy=n_buy, n_sell=n_sell, p=params
        )
        if w > 0:
            tox_events += 1

    # Inventory path from sequential mid samples (coarse)
    mids = book_mid[:: max(1, len(book_mid) // 2000)]
    mid_path = [float(x) for x in mids if math.isfinite(x)]

    return {
        "sim": r.to_dict(),
        "score": score_result(r),
        "tox_widen_events": int(tox_events),
        "tox_widen_rate": float(tox_events / max(1, len(trade_ts))),
        "mid_path_sample": mid_path[:500],
        "mid_start": mid_path[0] if mid_path else None,
        "mid_end": mid_path[-1] if mid_path else None,
        "caveat": (
            "Offline trade-through sim ≠ paper SHM mid-cross ≠ LIVE OE fills. "
            "Fee-on equity deep red on Aug 6–13 tape is expected under aggressive fills; "
            "use markouts + inventory halts + tox rate, not promote ranking."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kappa", type=float, default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cov = coverage_summary()
    blim = 8_000 if args.smoke else None
    tlim = 80_000 if args.smoke else None
    books = load_ch_books(limit=blim)
    trades = load_ch_trades(limit=tlim)
    if books.empty or trades.empty:
        raise SystemExit("need CH books+trades")
    lo, hi = int(books["ts_ms"].min()), int(books["ts_ms"].max())
    trades = trades[(trades["ts_ms"] >= lo) & (trades["ts_ms"] <= hi)].reset_index(drop=True)
    funding = load_ch_funding(start_ms=lo, end_ms=hi)

    if args.kappa is not None:
        kappa = float(args.kappa)
        kappa_meta = {"source": "cli_override", "kappa": kappa}
    else:
        mid = lo + (hi - lo) // 2
        kr = fit_kappa_from_public(
            books[books["ts_ms"] < mid],
            trades[trades["ts_ms"] < mid],
            subsample_books=min(15_000, max(100, (books["ts_ms"] < mid).sum())),
        )
        kappa = float(kr.kappa) if kr.kappa == kr.kappa and kr.kappa > 0 else 0.32
        kappa_meta = kr.to_dict()

    # Full window sober stack + lean baseline control (not a 7-arm race)
    arms = {
        "sober_fair_tox_inv": sober_params(kappa),
        "control_kappa_soft": SimParams(
            name="control_kappa_soft",
            half_mode="join_as_kappa",
            kappa=kappa,
            gamma=0.1,
            fee_buffer_bps=1.0,
            soft_frac=0.5,
            inventory_skew_bps=10.0,
            clip_coin=0.5,
            funding_tilt_bps=2.0,
        ),
    }
    diags = {}
    for name, p in arms.items():
        diags[name] = _run_path_diag(books, trades, funding, p)

    sober = diags["sober_fair_tox_inv"]
    sim = sober["sim"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    # Mid regime
    axes[0].plot(sober["mid_path_sample"], color="#2f6f7e", lw=1.0)
    axes[0].set_title(f"Mid path sample ({sober['mid_start']:.1f}→{sober['mid_end']:.1f})")
    axes[0].set_ylabel("mid")
    # Markouts
    mos = [sim.get("fill_mo_1s_bps"), sim.get("fill_mo_5s_bps"), sim.get("fill_mo_30s_bps")]
    axes[1].bar(["mo1", "mo5", "mo30"], [m if m is not None else 0 for m in mos], color="#c45c26")
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_title("Fill markouts (bps)")
    # Inventory / halts
    axes[2].bar(
        ["fills", "soft_halts", "hard_halts", "tox_ev/100"],
        [
            sim["n_fills"],
            sim["soft_halts"],
            sim["hard_halts"],
            sober["tox_widen_events"] / 100.0,
        ],
        color="#5b7c99",
    )
    axes[2].set_title("Activity / pauses")
    fig.suptitle(
        f"HYPE sober stack diag — equity={sim['fee_on_equity_usd']:.1f} "
        f"mo5={sim.get('fill_mo_5s_bps')} (NOT a promote)"
    )
    fig.tight_layout()
    fig.savefig(PNG_OUT, dpi=120)
    plt.close(fig)

    promote = False  # never auto-promote from offline red tape
    result = {
        "stack": "sober_fair_tox_inv",
        "promote_paper": promote,
        "coverage": cov,
        "kappa_fit": kappa_meta,
        "mid_regime_note": (
            f"tape mid ~{sober['mid_start']:.1f}→{sober['mid_end']:.1f}; "
            "live paper ~75 — regime mismatch"
        ),
        "diags": {k: {kk: vv for kk, vv in v.items() if kk != "mid_path_sample"} for k, v in diags.items()},
        "autopsy_ref": "HYPE_MULTI_MODEL_AUTOPSY.md",
    }
    JSON_OUT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    md = []
    md.append("# HYPE sober stack diagnostics\n")
    md.append("**Not a bakeoff.** One stack shaped like deribit `live-fair-tox` + inventory.\n")
    md.append(f"- Tape mid: `{sober['mid_start']:.2f}` → `{sober['mid_end']:.2f}` (live paper ~75)\n")
    md.append(f"- Fee-on equity: `{sim['fee_on_equity_usd']:.2f}` (offline; expect red under aggressive fills)\n")
    md.append(f"- Fills: `{sim['n_fills']}`  soft_halts=`{sim['soft_halts']}` hard_halts=`{sim['hard_halts']}`\n")
    md.append(f"- Markouts mo1/mo5/mo30: `{sim.get('fill_mo_1s_bps')}` / `{sim.get('fill_mo_5s_bps')}` / `{sim.get('fill_mo_30s_bps')}`\n")
    md.append(f"- Tox widen events: `{sober['tox_widen_events']}` (rate `{sober['tox_widen_rate']:.4f}`)\n")
    md.append(f"- Promote paper: **`False`** — soak LIVE=0 paper journals for inventory path + markouts.\n")
    md.append("\n## Mirrors LIVE\n")
    md.append("| LIVE | HYPE paper |\n|------|------------|\n")
    md.append("| deribit join_as + fair_mid + tox | join_as + fair_cross + tox widen/one-side |\n")
    md.append("| inventory soft/hard + withdraw | soft/hard + skew + withdraw |\n")
    md.append("| mo_alpha_ols / ridge (light) | optional `HYPE_MM_SIGNAL_OLS` on arm-B |\n")
    md.append("| κ width | HYPE κ≈0.32 floor |\n")
    md.append("\nSee autopsy: `HYPE_MULTI_MODEL_AUTOPSY.md`.\n")
    MD_OUT.write_text("\n".join(md), encoding="utf-8")

    if not REC_OUT.exists():
        REC_OUT.write_text(
            json.dumps({"stack": "sober_fair_tox_inv", "promote_paper": False}, indent=2),
            encoding="utf-8",
        )
    print(json.dumps({"ok": True, "equity": sim["fee_on_equity_usd"], "fills": sim["n_fills"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
