#!/usr/bin/env python3
"""ETH-only parameter tuning on the stable features-equity simulation harness.

Selection uses chronological train/validation windows.  The final holdout is
evaluated only after a candidate is selected, preventing holdout leakage.
Research only: this script writes artifacts under research/out and never
changes runtime or LIVE configuration.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

from kraken_mm.research import run_features_equity_sim as harness


OUT_DIR = Path(__file__).resolve().parent / "out"
JSON_OUT = OUT_DIR / "eth_tune_best.json"
REPORT_OUT = OUT_DIR / "ETH_TUNING_REPORT.md"


@dataclass(frozen=True)
class Candidate:
    fee_buffer_bps: float
    join_buffer_bps: float
    soft_net_delta_frac: float
    hard_net_delta_equity_frac: float
    clip_equity_usd_frac: float
    pf_max_book_spread_bps: float
    ff_max_book_spread_bps: float


GRID = {
    "fee_buffer_bps": (0.5, 1.0),
    "join_buffer_bps": (0.5, 1.0),
    "soft_net_delta_frac": (0.4, 0.6),
    "hard_net_delta_equity_frac": (0.3, 0.4),
    "clip_equity_usd_frac": (0.05, 0.1),
    "pf_max_book_spread_bps": (5.0, 25.0),
    "ff_max_book_spread_bps": (15.0, 25.0),
}


def candidates() -> list[Candidate]:
    keys = list(GRID)
    return [Candidate(**dict(zip(keys, values))) for values in itertools.product(*(GRID[k] for k in keys))]


def window_slice(
    books: pd.DataFrame, trades: pd.DataFrame, lo: float, hi: float
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    t0 = int(min(books["ts_ms"].min(), trades["ts_ms"].min()))
    t1 = int(max(books["ts_ms"].max(), trades["ts_ms"].max()))
    a = t0 + int((t1 - t0) * lo)
    b = t0 + int((t1 - t0) * hi)
    book_w = books[(books["ts_ms"] >= a) & (books["ts_ms"] < b)].copy()
    trade_w = trades[(trades["ts_ms"] >= a) & (trades["ts_ms"] < b)].copy()
    return book_w, trade_w, {
        "start": datetime.fromtimestamp(a / 1000, tz=timezone.utc).isoformat(),
        "end": datetime.fromtimestamp(b / 1000, tz=timezone.utc).isoformat(),
        "books": int(len(book_w)),
        "trades": int(len(trade_w)),
    }


def tuned_params(base: harness.SimParams, c: Candidate) -> harness.SimParams:
    equity_coin = base.equity_usd / base.spot_mid
    hard = equity_coin * c.hard_net_delta_equity_frac
    clip = equity_coin * c.clip_equity_usd_frac
    return replace(base, clip_coin=clip, hard_coin=hard, max_pos_coin=hard * 1.25)


@contextmanager
def engine_overrides(c: Candidate) -> Iterator[None]:
    original = harness.base_engine_cfg

    def configured(params: harness.SimParams, **overrides):
        cfg = original(params, **overrides)
        return replace(
            cfg,
            fee_buffer_bps=c.fee_buffer_bps,
            book_join_buffer_bps=c.join_buffer_bps,
            max_book_spread_bps=c.pf_max_book_spread_bps,
            max_book_spread_bps_by_symbol={
                "PF_ETHUSD": c.pf_max_book_spread_bps,
                "FF_ETHUSD_260925": c.ff_max_book_spread_bps,
            },
        )

    harness.base_engine_cfg = configured
    try:
        yield
    finally:
        harness.base_engine_cfg = original


def run_candidate(
    label: str,
    c: Candidate,
    books: pd.DataFrame,
    trades: pd.DataFrame,
    base_params: harness.SimParams,
) -> dict:
    params = tuned_params(base_params, c)
    with engine_overrides(c):
        result = harness.run_arm(
            label,
            books,
            trades,
            params,
            soft_frac=c.soft_net_delta_frac,
        )
    result.pop("equity_curve", None)
    return result


def objective(result: dict) -> float:
    """Fee-inclusive equity plus fill markout quality, penalized for drawdown."""
    equity = float(result["final_equity_usd"])
    markout_adj = float(result["markout_adj_pnl_usd"])
    drawdown = float(result["max_drawdown_usd"])
    return 0.5 * equity + 0.5 * markout_adj - 0.25 * drawdown


def baseline_candidate() -> Candidate:
    return Candidate(
        fee_buffer_bps=1.0,
        join_buffer_bps=1.0,
        soft_net_delta_frac=0.6,
        hard_net_delta_equity_frac=0.4,
        clip_equity_usd_frac=0.1,
        pf_max_book_spread_bps=25.0,
        ff_max_book_spread_bps=25.0,
    )


def compact_metrics(result: dict) -> dict:
    keys = (
        "final_equity_usd",
        "markout_adj_pnl_usd",
        "markout_5s_usd",
        "n_fills",
        "max_drawdown_usd",
        "inventory_tw_abs",
        "max_abs_net_delta",
        "n_book_too_wide",
        "hard_fuse_rate",
        "mean_quote_spread_bps",
    )
    return {k: result.get(k) for k in keys}


def pct_delta(best: float, base: float) -> float | None:
    if abs(base) < 1e-12:
        return None
    return (best / base - 1.0) * 100.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ETH-only Kraken MM tuning grid")
    p.add_argument("--underlying", default="ETH", choices=("ETH",), help="Locked to ETH")
    p.add_argument("--poll-seconds", type=float, default=8.0)
    p.add_argument("--pf-pages", type=int, default=50)
    p.add_argument("--ff-pages", type=int, default=30)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    started = time.time()
    spot = harness.fetch_spot_mid("PF_ETHUSD")
    if spot is None or spot <= 0:
        raise RuntimeError("could not fetch PF_ETHUSD mid")
    params = harness.resolve_sim_params("ETH", spot_mid=spot)

    pf = harness.fetch_public_trades(params.symbols[0], max_pages=args.pf_pages)
    ff = harness.fetch_public_trades(params.symbols[1], max_pages=args.ff_pages)
    trades = (
        pd.concat([pf, ff], ignore_index=True)
        .sort_values("ts_ms")
        .drop_duplicates(["ts_ms", "instrument", "price", "size", "side"])
        .reset_index(drop=True)
    )
    poll = harness.fetch_ticker_snaps(params.symbols, seconds=args.poll_seconds, dt=0.5)
    tick_by = {
        s.symbol: float(s.tick_size)
        for s in harness.catalog_from_symbols(list(params.symbols))
    }
    books = harness.synthesize_books_from_trades(
        trades, poll, tick=params.tick, tick_by_symbol=tick_by
    )
    if books.empty or trades.empty:
        raise RuntimeError("empty ETH books/trades")

    windows = {}
    split_data = {}
    for name, lo, hi in (("train", 0.0, 0.5), ("validation", 0.5, 0.75), ("holdout", 0.75, 1.000001)):
        b, t, meta = window_slice(books, trades, lo, hi)
        if b.empty or t.empty:
            raise RuntimeError(f"{name} window is empty")
        split_data[name] = (b, t)
        windows[name] = meta

    base_c = baseline_candidate()
    baseline_train = run_candidate("baseline_train", base_c, *split_data["train"], params)
    baseline_val = run_candidate("baseline_validation", base_c, *split_data["validation"], params)
    min_train_fills = max(2, math.floor(int(baseline_train["n_fills"]) * 0.5))
    min_val_fills = max(2, math.floor(int(baseline_val["n_fills"]) * 0.5))

    rows = []
    for i, c in enumerate(candidates()):
        train = run_candidate(f"grid_{i:03d}_train", c, *split_data["train"], params)
        validation = run_candidate(f"grid_{i:03d}_validation", c, *split_data["validation"], params)
        drought = (
            int(train["n_fills"]) < min_train_fills
            or int(validation["n_fills"]) < min_val_fills
        )
        train_score = objective(train)
        val_score = objective(validation)
        # Stability-first: weak-window score dominates; mean breaks close ties.
        stable_score = min(train_score, val_score) + 0.25 * (train_score + val_score)
        rows.append(
            {
                "index": i,
                "params": asdict(c),
                "rejected_fill_drought": drought,
                "train_score": train_score,
                "validation_score": val_score,
                "stable_score": stable_score,
                "train": compact_metrics(train),
                "validation": compact_metrics(validation),
            }
        )

    eligible = [r for r in rows if not r["rejected_fill_drought"]]
    if not eligible:
        raise RuntimeError("all candidates rejected by fill-drought guard")
    selected = max(eligible, key=lambda r: (r["stable_score"], r["validation_score"]))
    best_c = Candidate(**selected["params"])

    # Holdout is touched only after selection.
    baseline_holdout = run_candidate("baseline_holdout", base_c, *split_data["holdout"], params)
    best_holdout = run_candidate("best_holdout", best_c, *split_data["holdout"], params)
    base_m = compact_metrics(baseline_holdout)
    best_m = compact_metrics(best_holdout)
    holdout_delta = {
        "equity_usd": best_m["final_equity_usd"] - base_m["final_equity_usd"],
        "equity_pct": pct_delta(best_m["final_equity_usd"], base_m["final_equity_usd"]),
        "markout_adj_usd": best_m["markout_adj_pnl_usd"] - base_m["markout_adj_pnl_usd"],
        "markout_adj_pct": pct_delta(
            best_m["markout_adj_pnl_usd"], base_m["markout_adj_pnl_usd"]
        ),
        "fills": int(best_m["n_fills"]) - int(base_m["n_fills"]),
    }
    improvement_epsilon = 1e-9
    pass_holdout = (
        best_m["final_equity_usd"] > 0
        and best_m["markout_adj_pnl_usd"] > 0
        and best_m["final_equity_usd"]
        > base_m["final_equity_usd"] + improvement_epsilon
        and best_m["markout_adj_pnl_usd"]
        > base_m["markout_adj_pnl_usd"] + improvement_epsilon
        and best_m["n_fills"] >= max(2, math.floor(base_m["n_fills"] * 0.5))
    )
    verdict = "PASS" if pass_holdout else "CONDITIONAL"

    payload = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "underlying": "ETH",
        "research_only": True,
        "harness": "run_features_equity_sim.py --underlying ETH",
        "selection_protocol": {
            "splits": {"train": 0.5, "validation": 0.25, "holdout": 0.25},
            "holdout_used_during_selection": False,
            "objective": "min(train,val)+0.25*(train+val), each=0.5*fee_adjusted_equity+0.5*markout_adj-0.25*max_drawdown",
            "fill_drought_minimums": {
                "train": min_train_fills,
                "validation": min_val_fills,
            },
        },
        "windows": windows,
        "grid": {
            "axes": GRID,
            "size": len(rows),
            "eligible": len(eligible),
            "rejected_fill_drought": len(rows) - len(eligible),
            "antifarm_reverse_edge": {
                "status": "unsupported",
                "reason": "stable equity harness does not model runner fill-memory/cooldown reverse-edge",
            },
        },
        "spot_mid_usd": params.spot_mid,
        "baseline_params": asdict(base_c),
        "best_stable_params": asdict(best_c),
        "selection_metrics": selected,
        "holdout": {
            "baseline": base_m,
            "best": best_m,
            "delta_vs_baseline": holdout_delta,
        },
        "verdict": verdict,
        "runtime_s": round(time.time() - started, 2),
        "all_candidates": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n")

    lines = [
        "# ETH Kraken MM parameter tuning",
        "",
        f"Run: `{payload['run_utc']}`. Research-only; LIVE and XBT untouched.",
        "",
        "## Protocol",
        "",
        "- Chronological train/validation/holdout: 50%/25%/25%; holdout evaluated once after selection.",
        f"- Full Cartesian grid: {len(rows)} candidates; {len(eligible)} eligible; {len(rows)-len(eligible)} fill-drought rejects.",
        "- Objective combines fee-inclusive equity, markout-adjusted PnL, and drawdown; selection is stability-first across train and validation.",
        "- Antifarm reverse-edge was not tuned: it is unsupported by the stable harness because runner fill-memory/cooldown is absent.",
        "",
        "## Best stable parameters",
        "",
    ]
    lines.extend(f"- `{k}`: {v}" for k, v in asdict(best_c).items())
    lines += [
        "",
        "## Holdout versus baseline",
        "",
        f"- Fee-adjusted equity: {best_m['final_equity_usd']:.6f} vs {base_m['final_equity_usd']:.6f} (Δ {holdout_delta['equity_usd']:+.6f}).",
        f"- Markout-adjusted PnL: {best_m['markout_adj_pnl_usd']:.6f} vs {base_m['markout_adj_pnl_usd']:.6f} (Δ {holdout_delta['markout_adj_usd']:+.6f}).",
        f"- Fills: {best_m['n_fills']} vs {base_m['n_fills']} (Δ {holdout_delta['fills']:+d}).",
        f"- 5s mean fill markout: {best_m['markout_5s_usd']:.6f} vs {base_m['markout_5s_usd']:.6f}.",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — " + (
            "best stable candidate clears baseline equity and markout-adjusted PnL without a holdout fill drought."
            if pass_holdout
            else "selection is not promotion-ready because holdout did not clear all equity, markout, and fill-quality guards."
        ),
        "",
        "## Artifacts",
        "",
        f"- `{JSON_OUT}`",
        f"- `{REPORT_OUT}`",
    ]
    REPORT_OUT.write_text("\n".join(lines) + "\n")
    print(json.dumps({"json": str(JSON_OUT), "report": str(REPORT_OUT), "verdict": verdict}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
