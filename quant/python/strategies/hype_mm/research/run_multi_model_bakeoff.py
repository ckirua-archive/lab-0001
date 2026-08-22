#!/usr/bin/env python3
"""HYPE multi-model quote/inventory bakeoff (paper-grounded arms)."""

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
JSON_OUT = OUT / "hype_multi_model_bakeoff.json"
CSV_OUT = OUT / "hype_multi_model_bakeoff.csv"
PNG_OUT = OUT / "hype_multi_model_bakeoff.png"
MD_OUT = OUT / "HYPE_MULTI_MODEL_BAKEOFF.md"
REC_OUT = OUT / "hype_multi_model_recommended_env.json"
SHORTLIST_OUT = OUT / "HYPE_MM_MODEL_SHORTLIST.md"


def _env_from_params(rec: dict, kappa: float, *, winner: str, promote: bool, reason: str) -> dict:
    return {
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
        "HYPE_MM_AS_RESERVATION": 1 if rec.get("use_as_reservation") else 0,
        "HYPE_MM_AS_RESERVATION_WEIGHT": rec.get("as_reservation_weight", 0.35),
        "HYPE_MM_AS_SIGMA": rec.get("as_sigma", 0.8),
        "HYPE_MM_GUEANT": 1 if rec.get("use_gueant") else 0,
        "HYPE_MM_GUEANT_A": rec.get("gueant_A", 1.0),
        "HYPE_MM_TOXICITY": 1 if rec.get("toxicity_widen") else 0,
        "HYPE_MM_TOXICITY_WIDEN_BPS": rec.get("tox_widen_bps", 2.5),
        "HYPE_MM_TOXICITY_JUMP_BPS": rec.get("tox_jump_bps", 3.0),
        "HYPE_MM_OFI_SKEW_BPS": rec.get("ofi_skew_bps", 0.0),
        # fair_cross stays a paper ablation (live feeds); EMA fair is sim-only proxy
        "HYPE_MM_FAIR_CROSS": 1 if float(rec.get("fair_ema_halflife_s") or 0) > 0 else None,
        "promote_paper": promote,
        "winner_arm": winner,
        "reason": reason,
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
    if len(funding) > 150_000:
        funding = funding.iloc[:: max(1, len(funding) // 80_000)].reset_index(drop=True)

    if args.kappa is not None:
        kappa = float(args.kappa)
        kappa_meta = {"source": "cli_override", "kappa": kappa}
    else:
        mid = lo + (hi - lo) // 2
        b_train = books[books["ts_ms"] < mid]
        t_train = trades[trades["ts_ms"] < mid]
        kr = fit_kappa_from_public(b_train, t_train, subsample_books=min(15_000, len(b_train)))
        kappa = float(kr.kappa) if kr.kappa == kr.kappa and kr.kappa > 0 else float("nan")
        kappa_meta = kr.to_dict()

    result = bakeoff(books, trades, funding, kappa=kappa, preset="multi")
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
    # attach holdout ranking
    hold_map = {h["name"]: h for h in result.get("holdout_all", [])}
    for row in rows:
        h = hold_map.get(row["name"], {})
        row["holdout_equity"] = h.get("fee_on_equity_usd")
        row["holdout_mo5"] = h.get("fill_mo_5s_bps")
        row["holdout_fills"] = h.get("n_fills")
        row["holdout_score"] = h.get("score")
    pd.DataFrame(rows).to_csv(CSV_OUT, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = [r["name"] for r in result["leaderboard"]][::-1]
    scores = [r["stability_score"] for r in result["leaderboard"]][::-1]
    axes[0].barh(names, scores, color="#2f6f7e")
    axes[0].set_title("Train+val stability")
    axes[0].set_xlabel("score")
    hold_sorted = sorted(result.get("holdout_all", []), key=lambda x: x.get("score", -1e18))
    hn = [h["name"] for h in hold_sorted]
    he = [h["fee_on_equity_usd"] for h in hold_sorted]
    axes[1].barh(hn, he, color="#c45c26")
    axes[1].axvline(0, color="k", lw=0.6)
    axes[1].set_title("Holdout fee-on equity (USD)")
    fig.suptitle(f"HYPE multi-model bakeoff — winner={result['winner']}")
    fig.tight_layout()
    fig.savefig(PNG_OUT, dpi=120)
    plt.close(fig)

    rec = result["recommended"]
    env = _env_from_params(
        rec,
        kappa,
        winner=result["winner"],
        promote=result["promote_paper"],
        reason=result["recommend_reason"],
    )
    # drop None fair_cross key for cleanliness
    env = {k: v for k, v in env.items() if v is not None}
    REC_OUT.write_text(json.dumps(env, indent=2), encoding="utf-8")

    hw = result["holdout_winner"]
    hb = result["holdout_baseline"]
    rank_lines = []
    for i, h in enumerate(result.get("holdout_all", []), 1):
        rank_lines.append(
            f"{i}. `{h['name']}` equity={h['fee_on_equity_usd']:.2f} "
            f"mo5={h.get('fill_mo_5s_bps')} fills={h['n_fills']} score={h.get('score'):.2f}"
        )

    md = f"""# HYPE multi-model bakeoff

**Winner (train+val):** `{result['winner']}`  
**Promote paper:** `{result['promote_paper']}` — {result['recommend_reason']}

## Holdout ranking (all arms)

{chr(10).join(rank_lines)}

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
- `{SHORTLIST_OUT}`
"""
    MD_OUT.write_text(md, encoding="utf-8")

    shortlist = """# HYPE MM model shortlist (single-coin)

Why **HYPE only** first: inventory MM needs one book’s κ, markouts, and fill clock;
multi-symbol early just confounds inventory and fee floors. Expand later.

| Arm | Paper / lab source | Why for single HYPE |
|-----|--------------------|---------------------|
| `baseline_join` | join_as fee+book floor | Control |
| `kappa_soft_lean` | AS intensity half (κ fit) + soft inventory | Current paper winner; HYPE κ≈0.32 ≠ BTC |
| `as_reservation` | Avellaneda–Stoikov reservation (mega-papers `01-avellaneda-stoikov`) | Inventory → fair shift; light weight |
| `gueant_approx` | Guéant et al. Prop.3 (`Dealing_with_the_Inventory_Risk`, `02/03-gueant*`) | Intensity + inventory closed form |
| `toxicity_widen` | deribit_mm toxicity / AR mm_information; adverse-selection PDF | HYPE jumps — widen when toxic |
| `ofi_skew` | Cont OFI / mega `execution-and-signals` + deribit ofi_features | Bid/ask size imbalance skew |
| `fair_ema_reserve` | Offline proxy for paper `HYPE_MM_FAIR_CROSS` | Reservation without BN/Kraken CH join |

**Deferred:** RL MM notebooks, DeepLOB, Hawkes MM — too heavy for paper sandbox.

**Paper soak:** keep primary unit on `kappa_soft_lean` + `FAIR_CROSS=1`; optional arm-B
unit for next promote (toxicity or Guéant) with `LIVE=0`.
"""
    SHORTLIST_OUT.write_text(shortlist, encoding="utf-8")

    print(
        json.dumps(
            {
                "winner": result["winner"],
                "promote_paper": result["promote_paper"],
                "kappa": kappa,
                "holdout_rank": [h["name"] for h in result.get("holdout_all", [])],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
