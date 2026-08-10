#!/usr/bin/env python3
"""Phase 3 churn sweep: min_rest_bars / depth_improve under calibrated fills.

Offline only — does not touch live systemd / env. See
``FUTURES_RESEARCH_PROCESS.md`` and pipeline Phase 3.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stink_quoter.futures.experiments import _load_states, _row, slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF, futures_live_params
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import run_futures_backtest

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_churn_sweep.json"
OUT_MD = RESEARCH / "FUTURES_CHURN_SWEEP.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

# Plan Phase 2 trimmed book.
TRIM6 = (
    "PF_XBTUSD",
    "PF_ETHUSD",
    "PF_XRPUSD",
    "PF_ADAUSD",
    "PF_ZECUSD",
    "PF_SUIUSD",
)

MIN_REST_GRID = (0, 3, 5)
DEPTH_IMPROVE_GRID = (0.0, 5.0, 10.0)

# Calibrated holdout baseline from fill calibration (legacy fill-first path).
BASELINE_HOLDOUT_NET = 37.80
BASELINE_HOLDOUT_MAXDD = -2.14


def _live_params(**overlays: Any):
    return harness.live_baseline_params(**overlays)


def _metrics(res) -> dict[str, Any]:
    row = _row(res)
    return {
        "fills": int(row["fills"]),
        "win_rate": float(row["win_rate"]),
        "net_pnl_usd": float(row["net_pnl_usd"]),
        "avg_pnl_bps": float(row["avg_pnl_bps"]),
        "sharpe_like": float(row["sharpe_like"]),
        "max_dd_usd": float(row["max_dd_usd"]),
        "fees_usd": float(row["fees_usd"]),
        "funding_usd": float(row["funding_usd"]),
        "long_fills": int(row["long_fills"]),
        "short_fills": int(row["short_fills"]),
        "notes": str(getattr(res, "notes", "") or ""),
    }


def _run(
    states,
    params,
    *,
    fill_profile: str,
    min_rest_bars: int,
    depth_improve_bps: float,
    model_resting_arms: bool | None,
):
    pp = params.with_updates(max_positions=1)
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fill_profile,
        min_rest_bars=int(min_rest_bars),
        depth_improve_bps=float(depth_improve_bps),
        model_resting_arms=model_resting_arms,
    )


def load_book(symbols: tuple[str, ...], params):
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy
    print(f"=== Load book ({len(symbols)}) {TRAIN_START}→{HOLDOUT_END} ===", flush=True)
    states, load_notes = _load_states(
        symbols, start=TRAIN_START, end=HOLDOUT_END, params=params
    )
    if not states:
        raise RuntimeError(f"no states loaded for {symbols}")
    loaded = [st.pair for st in states]
    print(f"  loaded={loaded}", flush=True)
    return states, load_notes, loaded


def cell_label(min_rest: int, depth_improve: float, resting: bool | None) -> str:
    if min_rest == 0 and not resting:
        return "legacy_min_rest=0"
    return f"rest_min={min_rest}_improve={depth_improve:g}"


def sweep_book(
    *,
    book_name: str,
    symbols: tuple[str, ...],
    params,
    fill_profile: str = "calibrated",
) -> dict[str, Any]:
    states, load_notes, loaded = load_book(symbols, params)
    train_states = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
    hold_states = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]

    cells: list[dict[str, Any]] = []

    # Explicit legacy baseline cell (min_rest=0 → fill-first, no resting).
    grid: list[tuple[int, float, bool | None]] = [(0, 0.0, False)]
    for mr in MIN_REST_GRID:
        for di in DEPTH_IMPROVE_GRID:
            if mr == 0 and di == 0.0:
                # Free-rearm resting model (not legacy) — useful contrast.
                grid.append((0, 0.0, True))
            else:
                grid.append((mr, di, True))

    # Dedup while preserving order.
    seen: set[tuple[int, float, bool | None]] = set()
    uniq_grid: list[tuple[int, float, bool | None]] = []
    for g in grid:
        if g in seen:
            continue
        seen.add(g)
        uniq_grid.append(g)

    print(f"\n=== Sweep {book_name} / {fill_profile} ({len(uniq_grid)} cells) ===", flush=True)
    for min_rest, depth_improve, resting in uniq_grid:
        label = cell_label(min_rest, depth_improve, resting)
        print(f"  → {label}", flush=True)
        row: dict[str, Any] = {
            "label": label,
            "book": book_name,
            "min_rest_bars": min_rest,
            "depth_improve_bps": depth_improve,
            "model_resting_arms": resting,
            "fill_profile": fill_profile,
        }
        for split_name, split_states in (
            ("train", train_states),
            ("holdout", hold_states),
        ):
            res = _run(
                split_states,
                params,
                fill_profile=fill_profile,
                min_rest_bars=min_rest,
                depth_improve_bps=depth_improve,
                model_resting_arms=resting,
            )
            m = _metrics(res)
            row[split_name] = m
            print(
                f"     {split_name}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"maxDD={m['max_dd_usd']:.2f} fees=${m['fees_usd']:.2f}",
                flush=True,
            )
        ho = row["holdout"]
        is_legacy = label == "legacy_min_rest=0"
        row["vs_baseline"] = {
            "holdout_net_delta": float(ho["net_pnl_usd"]) - BASELINE_HOLDOUT_NET,
            "holdout_maxdd_delta": float(ho["max_dd_usd"]) - BASELINE_HOLDOUT_MAXDD,
            "net_beats": float(ho["net_pnl_usd"]) > BASELINE_HOLDOUT_NET,
            "maxdd_beats": float(ho["max_dd_usd"]) > BASELINE_HOLDOUT_MAXDD,
        }
        # Legacy cell is the reference, not a promotional candidate.
        row["gate_pass"] = bool(
            (not is_legacy)
            and row["vs_baseline"]["net_beats"]
            and row["vs_baseline"]["maxdd_beats"]
        )
        cells.append(row)

    cells_sorted = sorted(
        cells,
        key=lambda c: (
            -float(c["holdout"]["net_pnl_usd"]),
            -float(c["holdout"]["max_dd_usd"]),
        ),
    )
    return {
        "book": book_name,
        "symbols": loaded,
        "load_notes": load_notes,
        "fill_profile": fill_profile,
        "cells": cells,
        "ranked": [c["label"] for c in cells_sorted],
        "best": cells_sorted[0] if cells_sorted else None,
        "gate_passers": [c["label"] for c in cells if c["gate_pass"]],
    }


def write_md(payload: dict[str, Any]) -> None:
    lines = [
        "# Futures churn sweep (sim)",
        "",
        "**Scope:** multipair `min_rest_bars` / `depth_improve_bps` under "
        "`fill_profile=calibrated`. Live deploy untouched; no `live_engine` churn yet.",
        "",
        f"**Generated:** unix {payload['generated_unix']} ({payload['elapsed_s']}s)",
        "",
        "## Grid",
        "",
        f"- min_rest_bars ∈ {list(MIN_REST_GRID)}",
        f"- depth_improve_bps ∈ {list(DEPTH_IMPROVE_GRID)}",
        "- Plus explicit `legacy_min_rest=0` (fill-first, no resting slot) and "
        "`rest_min=0_improve=0` (resting with free rearm).",
        f"- Baseline gate: calibrated holdout net ${BASELINE_HOLDOUT_NET:.2f} / "
        f"maxDD {BASELINE_HOLDOUT_MAXDD:.2f} (fill calibration).",
        "",
    ]
    for book in payload["books"]:
        lines += [
            f"## Book: {book['book']}",
            "",
            f"Symbols ({len(book['symbols'])}): " + ", ".join(book["symbols"]),
            "",
            "| label | min_rest | improve_bps | resting | "
            "train net/dd | holdout net/dd | fills | fees | "
            "Δholdout net | gate |",
            "|-------|---------:|------------:|:-------:|"
            "-------------:|---------------:|------:|-----:|"
            "-------------:|:----:|",
        ]
        for c in book["cells"]:
            tr, ho = c["train"], c["holdout"]
            vs = c["vs_baseline"]
            lines.append(
                f"| {c['label']} | {c['min_rest_bars']} | {c['depth_improve_bps']:g} | "
                f"{c['model_resting_arms']!s} | "
                f"{tr['net_pnl_usd']:.2f} / {tr['max_dd_usd']:.2f} | "
                f"{ho['net_pnl_usd']:.2f} / {ho['max_dd_usd']:.2f} | "
                f"{ho['fills']} | {ho['fees_usd']:.2f} | "
                f"{vs['holdout_net_delta']:+.2f} | "
                f"{'Y' if c['gate_pass'] else 'N'} |"
            )
        best = book.get("best") or {}
        passers = book.get("gate_passers") or []
        lines += [
            "",
            f"- **Best holdout net:** `{best.get('label')}` "
            f"(${(best.get('holdout') or {}).get('net_pnl_usd', float('nan')):.2f})",
            f"- **Gate passers vs calibrated baseline:** "
            + (", ".join(f"`{x}`" for x in passers) if passers else "none"),
            "",
        ]

    summary = payload.get("summary") or {}
    lines += [
        "## Promotion note",
        "",
        summary.get(
            "note",
            "No candidate cleared holdout net+maxDD vs calibrated baseline; "
            "do not apply churn flags to live.",
        ),
        "",
        "Candidate live flags (only if gate passes later): "
        "`min_rest_bars`, `depth_improve_bps` on futures `decide` / broker reconcile — "
        "**not applied to systemd in this experiment.**",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD}", flush=True)


def run(*, include_trim6: bool = True, append_ledger: bool = True) -> dict[str, Any]:
    t0 = time.time()
    params = _live_params()
    books_out: list[dict[str, Any]] = []
    books_out.append(
        sweep_book(
            book_name="live10",
            symbols=tuple(DEFAULT_LIVE_PF),
            params=params,
            fill_profile="calibrated",
        )
    )
    if include_trim6:
        books_out.append(
            sweep_book(
                book_name="trim6",
                symbols=TRIM6,
                params=params,
                fill_profile="calibrated",
            )
        )

    # Side-by-side fill profiles for legacy + best resting cell on live10.
    live = books_out[0]
    best_rest = next(
        (c for c in live["cells"] if c["model_resting_arms"] and c["gate_pass"]),
        next((c for c in live["cells"] if c["model_resting_arms"]), live["cells"][0]),
    )
    legacy = next(c for c in live["cells"] if c["label"] == "legacy_min_rest=0")

    states, _, loaded = load_book(tuple(DEFAULT_LIVE_PF), params)
    train_states = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
    hold_states = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]

    def score_fp(cell: dict[str, Any]) -> dict[str, Any]:
        scores: dict[str, Any] = {"train": {}, "holdout": {}}
        for split_name, split_states in (
            ("train", train_states),
            ("holdout", hold_states),
        ):
            for fp in harness.REPORT_FILL_PROFILES:
                if fp not in harness.FILL_PROFILES:
                    scores[split_name][fp] = {"status": "pending"}
                    continue
                res = _run(
                    split_states,
                    params,
                    fill_profile=fp,
                    min_rest_bars=int(cell["min_rest_bars"]),
                    depth_improve_bps=float(cell["depth_improve_bps"]),
                    model_resting_arms=cell["model_resting_arms"],
                )
                m = _metrics(res)
                m["status"] = "ok"
                scores[split_name][fp] = m
        return scores

    print("\n=== Side-by-side profiles (legacy + best resting) ===", flush=True)
    legacy_scores = score_fp(legacy)
    best_scores = score_fp(best_rest)
    gate = harness.promotion_decision(
        best_scores,
        legacy_scores,
        fill_profile="calibrated",
    )

    any_pass = any(b.get("gate_passers") for b in books_out)
    best_ho = float(best_scores["holdout"]["calibrated"]["net_pnl_usd"])
    leg_ho = float(legacy_scores["holdout"]["calibrated"]["net_pnl_usd"])
    if any_pass and gate.get("promote"):
        note = (
            f"Sim gate interest — `{best_rest['label']}` holdout calibrated "
            f"${best_ho:.2f} vs legacy ${leg_ho:.2f}. "
            f"Candidate live flags later: min_rest_bars={best_rest['min_rest_bars']}, "
            f"depth_improve_bps={best_rest['depth_improve_bps']}. Not applied to systemd."
        )
    else:
        note = (
            f"No resting-arm churn cell beat calibrated holdout baseline "
            f"(${BASELINE_HOLDOUT_NET:.2f} net / ${BASELINE_HOLDOUT_MAXDD:.2f} maxDD); "
            f"best resting `{best_rest['label']}` holdout ${best_ho:.2f} vs legacy "
            f"${leg_ho:.2f}. Do not implement live_engine churn yet."
        )

    payload = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "exp": "churn_sim",
        "window": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "baseline_calibrated_holdout": {
            "net_pnl_usd": BASELINE_HOLDOUT_NET,
            "max_dd_usd": BASELINE_HOLDOUT_MAXDD,
            "source": "FUTURES_FILL_CALIBRATION.md",
        },
        "grid": {
            "min_rest_bars": list(MIN_REST_GRID),
            "depth_improve_bps": list(DEPTH_IMPROVE_GRID),
        },
        "books": books_out,
        "side_by_side": {
            "legacy": {"cell": legacy, "scores": legacy_scores},
            "best_resting": {"cell": best_rest, "scores": best_scores},
        },
        "gate": gate,
        "symbols_live10": loaded,
        "summary": {"note": note, "any_gate_pass": any_pass},
        "note": note,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_JSON}", flush=True)
    write_md(payload)

    if append_ledger:
        # Ledger row uses side-by-side scores for the best resting candidate.
        harness.append_ledger_row(
            exp="churn_sim",
            note=note.replace("|", "/"),
            scores=best_scores,
            gate=gate,
            artifact=f"{OUT_MD.name} / {OUT_JSON.relative_to(RESEARCH)}",
            date_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        )
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-trim6", action="store_true", help="skip 6-name book")
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args(argv)
    run(include_trim6=not args.no_trim6, append_ledger=not args.no_ledger)


if __name__ == "__main__":
    main()
