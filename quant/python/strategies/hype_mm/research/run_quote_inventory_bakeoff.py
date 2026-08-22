#!/usr/bin/env python3
"""HYPE quote/inventory bakeoff — fee-on equity + fill-conditional markouts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from hype_mm.research.quote_inventory_sim import bakeoff

OUT = Path(__file__).resolve().parent / "out"
JSON_OUT = OUT / "hype_quote_inventory_bakeoff.json"
CSV_OUT = OUT / "hype_quote_inventory_bakeoff.csv"
PNG_OUT = OUT / "hype_quote_inventory_bakeoff.png"
MD_OUT = OUT / "HYPE_QUOTE_INVENTORY_BAKEOFF.md"
REC_OUT = OUT / "hype_paper_recommended_env.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kappa", type=float, default=None, help="override fitted κ")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cov = coverage_summary()
    blim = 8_000 if args.smoke else None
    tlim = 100_000 if args.smoke else None
    books = load_ch_books(limit=blim)
    trades = load_ch_trades(limit=tlim)
    if books.empty or trades.empty:
        raise SystemExit("need CH books+trades")
    lo, hi = int(books["ts_ms"].min()), int(books["ts_ms"].max())
    trades = trades[(trades["ts_ms"] >= lo) & (trades["ts_ms"] <= hi)].reset_index(drop=True)
    funding = load_ch_funding(start_ms=lo, end_ms=hi)
    if len(funding) > 150_000:
        funding = funding.iloc[:: max(1, len(funding) // 80_000)].reset_index(drop=True)

    if args.kappa is not None:
        kappa = float(args.kappa)
        kappa_meta = {"source": "cli_override", "kappa": kappa}
    else:
        # Fit on train half only to avoid leakage into arm selection
        mid = lo + (hi - lo) // 2
        b_train = books[books["ts_ms"] < mid]
        t_train = trades[trades["ts_ms"] < mid]
        kr = fit_kappa_from_public(b_train, t_train, subsample_books=min(15_000, len(b_train)))
        kappa = float(kr.kappa) if kr.kappa == kr.kappa and kr.kappa > 0 else float("nan")
        kappa_meta = kr.to_dict()

    result = bakeoff(books, trades, funding, kappa=kappa)
    result["coverage"] = cov
    result["kappa_fit"] = kappa_meta
    JSON_OUT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    rows = []
    for r in result["leaderboard"]:
        rows.append(
            {
                "name": r["name"],
                "stability_score": r["stability_score"],
                "train_equity": r["train"]["fee_on_equity_usd"],
                "val_equity": r["val"]["fee_on_equity_usd"],
                "train_mo5": r["train"]["fill_mo_5s_bps"],
                "val_mo5": r["val"]["fill_mo_5s_bps"],
                "train_fills": r["train"]["n_fills"],
                "val_fills": r["val"]["n_fills"],
            }
        )
    pd.DataFrame(rows).to_csv(CSV_OUT, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = [r["name"] for r in result["leaderboard"][:10]][::-1]
    scores = [r["stability_score"] for r in result["leaderboard"][:10]][::-1]
    axes[0].barh(names, scores, color="#2f6f7e")
    axes[0].set_title("Train+val stability score")
    axes[0].set_xlabel("score")
    hw = result["holdout_winner"]
    hb = result["holdout_baseline"]
    axes[1].bar(
        ["baseline", "winner"],
        [hb["fee_on_equity_usd"], hw["fee_on_equity_usd"]],
        color=["#888", "#c45c26"],
    )
    axes[1].set_title("Holdout fee-on equity (USD)")
    axes[1].axhline(0, color="k", lw=0.6)
    fig.suptitle(f"HYPE quote/inventory bakeoff — winner={result['winner']}")
    fig.tight_layout()
    fig.savefig(PNG_OUT, dpi=120)
    plt.close(fig)

    rec = result["recommended"]
    env = {
        "HYPE_MM_QUOTE_MODEL": "join_as",
        "HYPE_MM_MAKER_FEE_BPS": rec.get("maker_fee_bps", 1.5),
        "HYPE_MM_FEE_BUFFER_BPS": rec.get("fee_buffer_bps", 0.5),
        "HYPE_MM_BOOK_JOIN_BUFFER_BPS": rec.get("join_buffer_bps", 0.5),
        "HYPE_MM_GAMMA": rec.get("gamma", 0.1),
        "HYPE_MM_KAPPA": round(float(kappa), 4) if kappa == kappa else 0.0,
        "HYPE_MM_AS_KAPPA_WIDTH": 1 if rec.get("half_mode") == "join_as_kappa" else 0,
        "HYPE_MM_INVENTORY_SKEW_BPS": rec.get("inventory_skew_bps", 8.0),
        "HYPE_MM_SOFT_FRAC": rec.get("soft_frac", 0.6),
        "HYPE_MM_CLIP_COIN": rec.get("clip_coin", 1.0),
        "HYPE_MM_MAX_POSITION_COIN": rec.get("max_position_coin", 20.0),
        "HYPE_MM_FUNDING_TILT_BPS": rec.get("funding_tilt_bps", 0.0),
        "promote_paper": result["promote_paper"],
        "winner_arm": result["winner"],
        "reason": result["recommend_reason"],
    }
    REC_OUT.write_text(json.dumps(env, indent=2), encoding="utf-8")

    md = f"""# HYPE quote / inventory bakeoff

**Winner (train+val):** `{result['winner']}`  
**Promote paper:** `{result['promote_paper']}` — {result['recommend_reason']}

## Data window

CH `perp:HYPE` trades/books (see coverage). Paper soak is separate and much shorter.

- Fitted κ (train-half): **{kappa if kappa == kappa else 'n/a'}** (not BTC 0.17)
- Holdout winner fee-on equity: **{hw['fee_on_equity_usd']:.4f}** USD
- Holdout baseline fee-on equity: **{hb['fee_on_equity_usd']:.4f}** USD
- Holdout winner mo5: **{hw['fill_mo_5s_bps']}** bps · fills={hw['n_fills']}

## Gates

```json
{json.dumps(result['gates'], indent=2)}
```

## Recommended paper env

```json
{json.dumps(env, indent=2)}
```

## Artifacts

- `{JSON_OUT}`
- `{CSV_OUT}`
- `{PNG_OUT}`
- `{REC_OUT}`
"""
    MD_OUT.write_text(md, encoding="utf-8")
    print(json.dumps({"winner": result["winner"], "promote_paper": result["promote_paper"], "kappa": kappa}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
