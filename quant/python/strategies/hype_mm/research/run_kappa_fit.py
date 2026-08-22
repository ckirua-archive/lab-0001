#!/usr/bin/env python3
"""Fit HYPE κ from public trade-through (and paper if available)."""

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

from hype_mm.research.harvest import harvest_paper_journal, load_ch_books, load_ch_trades
from hype_mm.research.kappa_fit import fit_kappa_from_paper, fit_kappa_from_public

OUT = Path(__file__).resolve().parent / "out"
JSON_OUT = OUT / "hype_kappa_fit.json"
PNG_OUT = OUT / "hype_kappa_fit.png"
MD_OUT = OUT / "HYPE_KAPPA_FIT.md"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--book-subsample", type=int, default=20_000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    blim = 8_000 if args.smoke else None
    tlim = 80_000 if args.smoke else None
    books = load_ch_books(limit=blim)
    trades = load_ch_trades(limit=tlim)
    if books.empty or trades.empty:
        raise SystemExit("need CH books+trades for perp:HYPE")

    # Align trades to book window
    lo, hi = int(books["ts_ms"].min()), int(books["ts_ms"].max())
    trades = trades[(trades["ts_ms"] >= lo) & (trades["ts_ms"] <= hi)].reset_index(drop=True)

    pub = fit_kappa_from_public(
        books,
        trades,
        subsample_books=min(args.book_subsample, len(books)),
    )
    pq, pf = harvest_paper_journal()
    paper = fit_kappa_from_paper(pq, pf)

    chosen = paper if (paper and paper.converged and paper.kappa == paper.kappa and paper.kappa > 0) else pub
    payload = {
        "public": pub.to_dict(),
        "paper": paper.to_dict() if paper else None,
        "chosen": chosen.to_dict(),
        "btc_kappa_not_used": 0.17,
        "note": (
            "Do not copy Kraken BTC κ=0.17. Chosen source="
            f"{chosen.source} kappa={chosen.kappa:.4f}"
        ),
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # Plot pooled curve from public bid side if present
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plotted = False
    for side_row in pub.by_side:
        agg = side_row.get("agg") or {}
        if not agg:
            continue
        d = agg.get("depth_bps") or []
        n = agg.get("n_fills") or []
        e = agg.get("exposure_s") or []
        if not d:
            continue
        lam = [3600.0 * (ni / ei) if ei else float("nan") for ni, ei in zip(n, e)]
        ax.plot(d, lam, marker="o", label=f"{side_row['side']} empirical")
        plotted = True
    if plotted and chosen.kappa and chosen.kappa > 0 and chosen.A and chosen.A > 0:
        import numpy as np

        xs = np.linspace(0.5, 20.0, 50)
        ys = 3600.0 * chosen.A * np.exp(-chosen.kappa * xs)
        ax.plot(xs, ys, "--", color="black", label=f"fit κ={chosen.kappa:.3f}")
    ax.set_xlabel("depth from touch (bps)")
    ax.set_ylabel("fills / hour")
    ax.set_title("HYPE synthetic fill intensity vs depth")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PNG_OUT, dpi=120)
    plt.close(fig)

    md = f"""# HYPE κ fit

**Chosen:** source=`{chosen.source}` **κ={chosen.kappa:.4f}**/bp  A={chosen.A:.6g}/s  
half-life≈{chosen.half_life_bps:.2f} bps · intensity half≈{chosen.intensity_half_bps:.2f} bps  

Kraken BTC κ=0.17 was **not** copied.

## Caveats

- Public fit uses synthetic resting depths + trade-through attribution (not own quotes).
- Paper journal fills at time of fit: {0 if paper is None else paper.n_fills}.
- CH tick window ends before current paper soak — recalibrate after soak accumulates fills with depth variation.

## Artifacts

- `{JSON_OUT}`
- `{PNG_OUT}`
"""
    MD_OUT.write_text(md, encoding="utf-8")
    print(json.dumps({"chosen_kappa": chosen.kappa, "source": chosen.source, "A": chosen.A}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
