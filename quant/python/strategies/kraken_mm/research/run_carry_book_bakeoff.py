#!/usr/bin/env python3
"""Cross-sectional carry book bakeoff (research only — no LIVE OE)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
STRATEGIES = HERE.parents[1]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.carry_book.replay import (  # noqa: E402
    ARM_SPECS,
    ReplayParams,
    replay,
    score,
    slices,
)
from kraken_mm.research.carry_book.funding import PF_SYMBOLS, load_funding_for_window  # noqa: E402
from kraken_mm.research.carry_book.tape import (  # noqa: E402
    OUT_DIR,
    build_carry_book_tape,
    tape_to_grid,
)
from kraken_mm.research.run_features_equity_sim import fetch_public_trades  # noqa: E402

OUT = OUT_DIR
JSON_OUT = OUT / "carry_book_bakeoff_summary.json"
MD_OUT = OUT / "carry_book_bakeoff.md"
PNG_EQUITY = OUT / "equity_curves.png"
PNG_DELTA = OUT / "delta_and_residual.png"
PNG_BASIS = OUT / "basis_z_paths.png"

ARMS = tuple(ARM_SPECS.keys())
SYMBOLS = (
    "PF_XBTUSD",
    "FF_XBTUSD_260925",
    "FF_XBTUSD_261225",
    "PF_ETHUSD",
    "FF_ETHUSD_260925",
)


def load_trades(pages: int) -> "pd.DataFrame":
    import pandas as pd

    frames = [fetch_public_trades(s, max_pages=pages) for s in SYMBOLS if s.startswith("PF_")]
    if not frames:
        return pd.DataFrame()
    tape = pd.concat(frames, ignore_index=True).sort_values("ts_ms")
    return tape.reset_index(drop=True)


def verdict(holdout: dict[str, dict], baseline: str = "baseline_mm", primary: str = "carry_book") -> tuple[str, str]:
    b = holdout[baseline]
    c = holdout[primary]
    pass_guard = (
        score(c) > score(b)
        and c["max_drawdown_usd"] <= b["max_drawdown_usd"] + 1e-9
        and c["hard_events"] <= b["hard_events"]
        and c["delta_in_band_frac"] >= 0.85
        and c["maker_fills"] >= 100
    )
    conditional = (
        c["hard_events"] <= b["hard_events"] + 1
        and c["delta_in_band_frac"] >= 0.70
    )
    if pass_guard:
        return "PASS", "carry_book beats baseline on score with delta in-band and maker fills."
    if conditional:
        return "CONDITIONAL", "risk controls OK but economics/bootstrap weak on short overlap."
    return "FAIL", "carry_book does not beat baseline or delta neutrality weak."


def write_plots(holdout: dict[str, dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    for arm in ARMS:
        curve = holdout[arm].get("equity_curve") or []
        if curve:
            ax.plot(curve, label=arm, alpha=0.85)
    ax.set_title("Holdout equity curves")
    ax.legend(fontsize=8)
    ax.set_ylabel("USD")
    fig.tight_layout()
    fig.savefig(PNG_EQUITY, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    cb = holdout.get("carry_book") or holdout.get("baseline_mm")
    if cb:
        axes[0].plot(cb.get("delta_path") or [], label="portfolio Δ USD")
        axes[0].axhline(120, color="orange", linestyle="--", linewidth=0.8)
        axes[0].axhline(-120, color="orange", linestyle="--", linewidth=0.8)
        axes[0].set_ylabel("Δ USD")
        axes[0].legend()
        axes[1].plot(cb.get("residual_path") or [], label="|r| proxy (residual USD)", color="green")
        axes[1].set_ylabel("residual USD")
        axes[1].set_xlabel("step")
    fig.suptitle("Delta neutrality + pair residual (carry_book holdout)")
    fig.tight_layout()
    fig.savefig(PNG_DELTA, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    bz = (holdout.get("carry_book") or {}).get("basis_z_path") or {}
    for sid, path in bz.items():
        if path:
            ax.plot(path, label=sid, alpha=0.8)
    ax.set_title("Basis z paths (carry_book holdout)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PNG_BASIS, dpi=150)
    plt.close(fig)


def write_md(payload: dict) -> None:
    v = payload["verdict"]
    lines = [
        "# Cross-sectional carry book bakeoff",
        "",
        f"Run: `{payload['run_utc']}`. Verdict: **{v}**.",
        "",
        payload["verdict_reason"],
        "",
        "## Holdout leaderboard",
        "",
        "| Arm | Score | Fee PnL | 60s MO | maxDD | hard | Δ in-band | makers |",
        "|-----|------:|--------:|-------:|------:|-----:|----------:|-------:|",
    ]
    for arm in ARMS:
        r = payload["holdout"][arm]
        lines.append(
            f"| {arm} | {r['score']:.2f} | {r['fee_pnl_usd']:.2f} | {r['markout_60s_usd']:.2f} | "
            f"{r['max_drawdown_usd']:.2f} | {r['hard_events']} | {r['delta_in_band_frac']:.1%} | {r['maker_fills']} |"
        )
    lines.extend(
        [
            "",
            "## Promote / kill",
            "",
            "| Arm | Verdict |",
            "|-----|---------|",
            f"| carry_book | **{v}** |",
            "| taker_basis | expect FAIL (control) |",
            "",
            "## Artifacts",
            "",
            f"- `{JSON_OUT}`",
            f"- `{MD_OUT}`",
            f"- `{PNG_EQUITY}`",
            f"- `{PNG_DELTA}`",
            f"- `{PNG_BASIS}`",
            "",
            "**No LIVE** — PAIR_RESIDUAL remains off; no deploy changes.",
        ]
    )
    MD_OUT.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=800)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    pages = 40 if args.smoke else args.pages

    tape = build_carry_book_tape(pages=pages, refresh=args.refresh)
    grid = tape_to_grid(tape)["grid"]
    t0_ms, t1_ms = int(tape.ts_ms[0]), int(tape.ts_ms[-1])
    funding = load_funding_for_window(PF_SYMBOLS, t0_ms, t1_ms, refresh=args.refresh)
    trades = load_trades(min(pages, 80))
    split = slices(grid, trades)
    params = ReplayParams()

    results: dict[str, dict] = {}
    for split_name in ("train", "validation", "holdout"):
        g, t = split[split_name]
        if args.smoke:
            g = g.iloc[: min(300, len(g))].reset_index(drop=True)
        results[split_name] = {arm: replay(arm, g, t, params, funding) for arm in ARMS}

    holdout_scored = {arm: {**results["holdout"][arm], "score": score(results["holdout"][arm])} for arm in ARMS}
    v, reason = verdict(holdout_scored)

    payload = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "data": {
            "overlap_h": tape.overlap_h,
            "n_steps": tape.n_steps,
            "source": tape.source,
            "gaps": list(tape.gaps),
        },
        "arms": ARM_SPECS,
        "splits": {"train": 0.5, "validation": 0.25, "holdout": 0.25},
        "holdout": holdout_scored,
        "train": {a: {"score": score(results["train"][a]), "fee_pnl_usd": results["train"][a]["fee_pnl_usd"]} for a in ARMS},
        "validation": {a: {"score": score(results["validation"][a]), "fee_pnl_usd": results["validation"][a]["fee_pnl_usd"]} for a in ARMS},
        "verdict": v,
        "verdict_reason": reason,
        "parameters": params.__dict__,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    # trim paths for JSON size
    json_holdout = {a: {k: v for k, v in holdout_scored[a].items() if k not in ("equity_curve", "basis_z_path", "residual_path", "delta_path", "fills")} for a in ARMS}
    payload["holdout_summary"] = json_holdout
    JSON_OUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    write_plots(holdout_scored)
    write_md(payload)
    print(json.dumps({"verdict": v, "json": str(JSON_OUT), "report": str(MD_OUT)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
