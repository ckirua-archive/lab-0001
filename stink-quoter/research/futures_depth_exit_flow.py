#!/usr/bin/env python3
"""Phase 4–6: depth grid, vol-scaled depth, exits, flow arm gate (calibrated).

Offline only — does not touch live systemd / env. See
``FUTURES_RESEARCH_PROCESS.md`` and pipeline Phases 4–6.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import os

import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv(Path.home() / ".env")
except Exception:
    pass

# Local zip research path never hits S3; KrakenData still requires auth at init.
for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.experiments import _load_states, _row, slice_fut_pair
from stink_quoter.futures.fees import FuturesCostModel, default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import prepare_fut_pair, run_futures_backtest

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_depth_exit_flow.json"
OUT_MD = RESEARCH / "FUTURES_DEPTH_EXIT_FLOW.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

BASELINE_HOLDOUT_NET = 37.80
BASELINE_HOLDOUT_MAXDD = -2.14

MIN_DEPTH_GRID = (0.008, 0.01, 0.012, 0.015, 0.02)
MAX_DEPTH_GRID = (0.025, 0.03, 0.04)  # optional band tops; baseline max=0.03
# k applied to 1m return σ (fraction). XBT σ≈8e-4 → k=12.5 ≈ min_depth 0.01.
VOL_K_GRID = (8, 10, 12, 15, 18, 22, 25, 30)
TRAIL_GRID = ((8.0, 4.0), (10.0, 5.0), (12.0, 6.0))
TIMEOUT_GRID = (15, 30, 45)
# Directional flow share / ratio (live already has sell_flow_arm=True).
SHARE_GRID = (0.55, 0.60, 0.65, 0.70)
RATIO_GRID = (1.5, 2.0, 3.0)
# Dead-LVN min aggressor vol (coin units over ~5m); 0 = off (baseline).
MIN_FLOW_VOL_GRID = (0.0, 0.5, 1.0, 2.0, 5.0)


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
        "avg_hold_m": float(row.get("avg_hold_m") or 0.0),
    }


def _run(
    states,
    params,
    *,
    fill_profile: str = "calibrated",
    costs: FuturesCostModel | None = None,
):
    pp = params.with_updates(max_positions=1)
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=costs or default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fill_profile,
    )


def _gate_vs_baseline(ho: dict[str, Any], *, is_baseline_cell: bool = False) -> dict[str, Any]:
    net = float(ho["net_pnl_usd"])
    dd = float(ho["max_dd_usd"])
    net_beats = net > BASELINE_HOLDOUT_NET
    dd_beats = dd > BASELINE_HOLDOUT_MAXDD
    return {
        "holdout_net_delta": net - BASELINE_HOLDOUT_NET,
        "holdout_maxdd_delta": dd - BASELINE_HOLDOUT_MAXDD,
        "net_beats": net_beats,
        "maxdd_beats": dd_beats,
        "gate_pass": (not is_baseline_cell) and net_beats and dd_beats,
    }


def _symbol_vol(bars, *, start_ts: int | None = None, end_ts: int | None = None) -> float:
    """Train-window 1m log-return σ (fraction). Use with ``VOL_K_GRID`` ~50–300."""
    close = np.asarray(bars.close, dtype=np.float64)
    ts = np.asarray(bars.ts, dtype=np.int64)
    if start_ts is not None:
        m = ts >= int(start_ts)
        close = close[m]
        ts = ts[m]
    if end_ts is not None:
        close = close[ts < int(end_ts)]
    if close.size < 10:
        return float("nan")
    rets = np.diff(np.log(np.clip(close, 1e-12, None)))
    rets = rets[np.isfinite(rets)]
    if rets.size < 5:
        return float("nan")
    return float(np.std(rets))


def _parse_ts(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


class StateCache:
    """Cache prepared FutPairState by (symbol, min_depth, max_depth)."""

    def __init__(self, params, *, btc_mid: float):
        self.params = params
        self.btc_mid = btc_mid
        self._cache: dict[tuple[str, float, float], Any] = {}

    def get(self, symbol: str, *, min_depth: float, max_depth: float):
        key = (symbol, float(min_depth), float(max_depth))
        if key in self._cache:
            return self._cache[key]
        bars, funding = load_pf_dense_bars(
            symbol, start=TRAIN_START, end=HOLDOUT_END
        )
        pp = self.params.with_updates(
            profile_min_depth=float(min_depth),
            profile_max_depth=float(max_depth),
        )
        st = prepare_fut_pair(
            symbol,
            bars,
            funding,
            pp,
            start=TRAIN_START,
            end=HOLDOUT_END,
            btc_mid=self.btc_mid,
        )
        self._cache[key] = st
        return st

    def book(
        self,
        symbols: tuple[str, ...],
        *,
        min_depth: float | dict[str, float],
        max_depth: float = 0.03,
    ):
        states = []
        for sym in symbols:
            d = (
                float(min_depth[sym])
                if isinstance(min_depth, dict)
                else float(min_depth)
            )
            states.append(self.get(sym, min_depth=d, max_depth=float(max_depth)))
        train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
        hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]
        return train, hold


def _score_cell(
    train_st,
    hold_st,
    params,
    *,
    fill_profile: str = "calibrated",
    costs: FuturesCostModel | None = None,
    is_baseline_cell: bool = False,
) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        res = _run(split_states, params, fill_profile=fill_profile, costs=costs)
        m = _metrics(res)
        row[split_name] = m
        print(
            f"     {split_name}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
            f"maxDD={m['max_dd_usd']:.2f} fees=${m['fees_usd']:.2f}",
            flush=True,
        )
    row["vs_baseline"] = _gate_vs_baseline(
        row["holdout"], is_baseline_cell=is_baseline_cell
    )
    row["gate_pass"] = bool(row["vs_baseline"]["gate_pass"])
    return row


def sweep_depth_grid(cache: StateCache, symbols: tuple[str, ...], params) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    print("\n=== Depth grid (min × max) / calibrated ===", flush=True)
    for dmin in MIN_DEPTH_GRID:
        for dmax in MAX_DEPTH_GRID:
            if dmax <= dmin:
                continue
            label = f"min={dmin:g}_max={dmax:g}"
            print(f"  → {label}", flush=True)
            train_st, hold_st = cache.book(symbols, min_depth=dmin, max_depth=dmax)
            run_p = params.with_updates(
                profile_min_depth=float(dmin), profile_max_depth=float(dmax)
            )
            is_base = abs(dmin - 0.01) < 1e-12 and abs(dmax - 0.03) < 1e-12
            cell = _score_cell(
                train_st, hold_st, run_p, is_baseline_cell=is_base
            )
            cell.update(
                {
                    "label": label,
                    "family": "depth_grid",
                    "profile_min_depth": dmin,
                    "profile_max_depth": dmax,
                    "is_baseline_twin": is_base,
                }
            )
            cells.append(cell)
    return {"family": "depth_grid", "cells": cells}


def sweep_vol_scaled(
    cache: StateCache, symbols: tuple[str, ...], params
) -> dict[str, Any]:
    print("\n=== Vol-scaled depth (fit k on train) / calibrated ===", flush=True)
    t0 = _parse_ts(TRAIN_START)
    t1 = _parse_ts(TRAIN_END)
    vols: dict[str, float] = {}
    for sym in symbols:
        bars, _ = load_pf_dense_bars(sym, start=TRAIN_START, end=TRAIN_END)
        vols[sym] = _symbol_vol(bars, start_ts=t0, end_ts=t1)
        print(f"  vol[{sym}]={vols[sym]:.6g}", flush=True)

    cells: list[dict[str, Any]] = []
    for k in VOL_K_GRID:
        mins: dict[str, float] = {}
        for sym in symbols:
            v = vols.get(sym, float("nan"))
            if not np.isfinite(v) or v <= 0:
                mins[sym] = 0.01
            else:
                mins[sym] = float(np.clip(float(k) * float(v), 0.008, 0.02))
        label = f"vol_k={k:g}"
        print(f"  → {label} mins={[round(mins[s], 4) for s in symbols[:3]]}...", flush=True)
        train_st, hold_st = cache.book(symbols, min_depth=mins, max_depth=0.03)
        # Params carry a sentinel shared min; limits already baked per-state.
        run_p = params.with_updates(profile_min_depth=0.01, profile_max_depth=0.03)
        cell = _score_cell(train_st, hold_st, run_p)
        cell.update(
            {
                "label": label,
                "family": "vol_scaled",
                "k": float(k),
                "per_symbol_min_depth": mins,
                "train_vols": vols,
            }
        )
        cells.append(cell)

    # Train-select k, report holdout of that pick.
    best_train = max(cells, key=lambda c: float(c["train"]["net_pnl_usd"]))
    return {
        "family": "vol_scaled",
        "cells": cells,
        "train_selected": best_train["label"],
        "train_vols": vols,
    }


def sweep_exits(cache: StateCache, symbols: tuple[str, ...], params) -> dict[str, Any]:
    print("\n=== Exit path (trail × timeout × maker-exit fee) / calibrated ===", flush=True)
    train_st, hold_st = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    cells: list[dict[str, Any]] = []

    # Baseline trail/timeout + wider trails / longer timeouts.
    for act, trail in TRAIL_GRID:
        for horizon in TIMEOUT_GRID:
            for exit_maker in (False, True):
                for maker_h in (None, 30, 45):
                    # Only attach maker-longer-timeout when base horizon is 15
                    # and maker_h > horizon (avoid duplicate cells).
                    if maker_h is not None:
                        if horizon != 15 or maker_h <= horizon:
                            continue
                        if exit_maker:
                            # fee-model maker-exit already slow; skip combo explosion
                            continue
                    label_bits = [f"trail=+{act:g}/-{trail:g}", f"to={horizon}m"]
                    if exit_maker:
                        label_bits.append("exit_maker_fee")
                    if maker_h is not None:
                        label_bits.append(f"maker_to={maker_h}m")
                    label = "_".join(label_bits)
                    print(f"  → {label}", flush=True)
                    overlays: dict[str, Any] = {
                        "exit_trail_activate_bps": float(act),
                        "exit_trail_bps": float(trail),
                        "exit_horizon_m": int(horizon),
                        "exit_horizon_maker_m": (
                            int(maker_h) if maker_h is not None else None
                        ),
                        "profile_min_depth": 0.01,
                        "profile_max_depth": 0.03,
                    }
                    run_p = params.with_updates(**overlays)
                    costs = (
                        FuturesCostModel(exit_is_taker=False)
                        if exit_maker
                        else default_cost_model()
                    )
                    is_base = (
                        abs(act - 8.0) < 1e-12
                        and abs(trail - 4.0) < 1e-12
                        and horizon == 15
                        and not exit_maker
                        and maker_h is None
                    )
                    cell = _score_cell(
                        train_st,
                        hold_st,
                        run_p,
                        costs=costs,
                        is_baseline_cell=is_base,
                    )
                    cell.update(
                        {
                            "label": label,
                            "family": "exit",
                            "exit_trail_activate_bps": act,
                            "exit_trail_bps": trail,
                            "exit_horizon_m": horizon,
                            "exit_maker_only_fee": exit_maker,
                            "exit_horizon_maker_m": maker_h,
                            "is_baseline_twin": is_base,
                        }
                    )
                    cells.append(cell)

    best_train = max(cells, key=lambda c: float(c["train"]["net_pnl_usd"]))
    return {
        "family": "exit",
        "cells": cells,
        "train_selected": best_train["label"],
    }


def sweep_flow(cache: StateCache, symbols: tuple[str, ...], params) -> dict[str, Any]:
    print("\n=== Flow arm gate / calibrated ===", flush=True)
    train_st, hold_st = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    cells: list[dict[str, Any]] = []

    # Off vs live-default directional gate, plus share/ratio grid, plus min_flow.
    base_cases = [
        {
            "label": "flow_off",
            "sell_flow_arm": False,
            "sell_share_5m_min": 0.60,
            "sell_vol_ratio_min": 2.0,
            "min_flow_vol_5m": 0.0,
        },
        {
            "label": "flow_live_default",
            "sell_flow_arm": True,
            "sell_share_5m_min": 0.60,
            "sell_vol_ratio_min": 2.0,
            "min_flow_vol_5m": 0.0,
            "is_baseline_twin": True,
        },
    ]
    for case in base_cases:
        print(f"  → {case['label']}", flush=True)
        run_p = params.with_updates(
            sell_flow_arm=bool(case["sell_flow_arm"]),
            sell_share_5m_min=float(case["sell_share_5m_min"]),
            sell_vol_ratio_min=float(case["sell_vol_ratio_min"]),
            min_flow_vol_5m=float(case["min_flow_vol_5m"]),
            sell_flow_deepest_only=False,
        )
        cell = _score_cell(
            train_st,
            hold_st,
            run_p,
            is_baseline_cell=bool(case.get("is_baseline_twin")),
        )
        cell.update({"family": "flow", **case})
        cells.append(cell)

    for share in SHARE_GRID:
        for ratio in RATIO_GRID:
            if abs(share - 0.60) < 1e-12 and abs(ratio - 2.0) < 1e-12:
                continue  # already have live_default
            label = f"share={share:g}_ratio={ratio:g}"
            print(f"  → {label}", flush=True)
            run_p = params.with_updates(
                sell_flow_arm=True,
                sell_share_5m_min=float(share),
                sell_vol_ratio_min=float(ratio),
                min_flow_vol_5m=0.0,
                sell_flow_deepest_only=False,
            )
            cell = _score_cell(train_st, hold_st, run_p)
            cell.update(
                {
                    "label": label,
                    "family": "flow",
                    "sell_flow_arm": True,
                    "sell_share_5m_min": share,
                    "sell_vol_ratio_min": ratio,
                    "min_flow_vol_5m": 0.0,
                }
            )
            cells.append(cell)

    for mf in MIN_FLOW_VOL_GRID:
        if mf <= 0:
            continue
        label = f"min_flow_vol={mf:g}"
        print(f"  → {label}", flush=True)
        run_p = params.with_updates(
            sell_flow_arm=True,
            sell_share_5m_min=0.60,
            sell_vol_ratio_min=2.0,
            min_flow_vol_5m=float(mf),
            sell_flow_deepest_only=False,
        )
        cell = _score_cell(train_st, hold_st, run_p)
        cell.update(
            {
                "label": label,
                "family": "flow",
                "sell_flow_arm": True,
                "sell_share_5m_min": 0.60,
                "sell_vol_ratio_min": 2.0,
                "min_flow_vol_5m": mf,
            }
        )
        cells.append(cell)

    best_train = max(cells, key=lambda c: float(c["train"]["net_pnl_usd"]))
    return {
        "family": "flow",
        "cells": cells,
        "train_selected": best_train["label"],
    }


def _pick_train_winner(cells: list[dict[str, Any]], *, skip_baseline: bool = True):
    cand = [
        c
        for c in cells
        if not (skip_baseline and c.get("is_baseline_twin"))
    ]
    if not cand:
        cand = list(cells)
    return max(
        cand,
        key=lambda c: (
            float(c["train"]["net_pnl_usd"]),
            float(c["train"]["max_dd_usd"]),
        ),
    )


def _side_by_side(train_st, hold_st, params, *, costs=None) -> dict[str, Any]:
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        for fp in harness.REPORT_FILL_PROFILES:
            if fp not in harness.FILL_PROFILES:
                scores[split_name][fp] = {"status": "pending"}
                continue
            res = _run(split_states, params, fill_profile=fp, costs=costs)
            m = _metrics(res)
            m["status"] = "ok"
            scores[split_name][fp] = m
    return scores


def write_md(payload: dict[str, Any]) -> None:
    lines = [
        "# Futures depth / vol-scale / exit / flow sweeps (calibrated)",
        "",
        "**Scope:** offline sim on full 10-name live book, max_pos=1, "
        "`fill_profile=calibrated`. Live deploy untouched.",
        "",
        f"**Train / holdout:** {TRAIN_START} → {TRAIN_END} / {TRAIN_END} → {HOLDOUT_END}",
        f"**Baseline gate:** calibrated holdout net ${BASELINE_HOLDOUT_NET:.2f} / "
        f"maxDD {BASELINE_HOLDOUT_MAXDD:.2f}",
        f"**Generated:** unix {payload['generated_unix']} ({payload['elapsed_s']}s)",
        "",
    ]

    for fam_key, title in (
        ("depth_grid", "Depth grid (profile_min_depth × max)"),
        ("vol_scaled", "Vol-scaled depth (`min_depth_i = clip(k·σ_i, 0.008, 0.02)`)"),
        ("exit", "Exit path (trail / timeout / maker-exit fee)"),
        ("flow", "Flow arm gate (share/ratio + min_flow_vol_5m)"),
    ):
        block = payload["families"].get(fam_key) or {}
        cells = block.get("cells") or []
        lines += [f"## {title}", ""]
        if fam_key == "vol_scaled" and block.get("train_selected"):
            lines.append(f"- **Train-selected k:** `{block['train_selected']}`")
            lines.append("")
        if fam_key == "depth_grid":
            lines += [
                "| label | min | max | train net/dd | holdout net/dd | fills | fees | "
                "Δholdout net | gate |",
                "|-------|----:|----:|-------------:|---------------:|------:|-----:|"
                "-------------:|:----:|",
            ]
            for c in cells:
                tr, ho, vs = c["train"], c["holdout"], c["vs_baseline"]
                lines.append(
                    f"| {c['label']} | {c['profile_min_depth']:g} | "
                    f"{c['profile_max_depth']:g} | "
                    f"{tr['net_pnl_usd']:.2f} / {tr['max_dd_usd']:.2f} | "
                    f"{ho['net_pnl_usd']:.2f} / {ho['max_dd_usd']:.2f} | "
                    f"{ho['fills']} | {ho['fees_usd']:.2f} | "
                    f"{vs['holdout_net_delta']:+.2f} | "
                    f"{'Y' if c['gate_pass'] else ('—' if c.get('is_baseline_twin') else 'N')} |"
                )
        elif fam_key == "vol_scaled":
            lines += [
                "| label | k | train net/dd | holdout net/dd | fills | fees | "
                "Δholdout net | gate |",
                "|-------|--:|-------------:|---------------:|------:|-----:|"
                "-------------:|:----:|",
            ]
            for c in cells:
                tr, ho, vs = c["train"], c["holdout"], c["vs_baseline"]
                lines.append(
                    f"| {c['label']} | {c['k']:g} | "
                    f"{tr['net_pnl_usd']:.2f} / {tr['max_dd_usd']:.2f} | "
                    f"{ho['net_pnl_usd']:.2f} / {ho['max_dd_usd']:.2f} | "
                    f"{ho['fills']} | {ho['fees_usd']:.2f} | "
                    f"{vs['holdout_net_delta']:+.2f} | "
                    f"{'Y' if c['gate_pass'] else 'N'} |"
                )
        elif fam_key == "exit":
            lines += [
                "| label | train net/dd | holdout net/dd | fills | fees | "
                "Δholdout net | gate |",
                "|-------|-------------:|---------------:|------:|-----:|"
                "-------------:|:----:|",
            ]
            for c in cells:
                tr, ho, vs = c["train"], c["holdout"], c["vs_baseline"]
                lines.append(
                    f"| {c['label']} | "
                    f"{tr['net_pnl_usd']:.2f} / {tr['max_dd_usd']:.2f} | "
                    f"{ho['net_pnl_usd']:.2f} / {ho['max_dd_usd']:.2f} | "
                    f"{ho['fills']} | {ho['fees_usd']:.2f} | "
                    f"{vs['holdout_net_delta']:+.2f} | "
                    f"{'Y' if c['gate_pass'] else ('—' if c.get('is_baseline_twin') else 'N')} |"
                )
        else:
            lines += [
                "| label | share | ratio | min_flow | train net/dd | holdout net/dd | "
                "fills | fees | Δholdout net | gate |",
                "|-------|------:|------:|---------:|-------------:|---------------:|"
                "------:|-----:|-------------:|:----:|",
            ]
            for c in cells:
                tr, ho, vs = c["train"], c["holdout"], c["vs_baseline"]
                arm = "off" if not c.get("sell_flow_arm", True) else "on"
                lines.append(
                    f"| {c['label']} ({arm}) | {c.get('sell_share_5m_min', 0):g} | "
                    f"{c.get('sell_vol_ratio_min', 0):g} | "
                    f"{c.get('min_flow_vol_5m', 0):g} | "
                    f"{tr['net_pnl_usd']:.2f} / {tr['max_dd_usd']:.2f} | "
                    f"{ho['net_pnl_usd']:.2f} / {ho['max_dd_usd']:.2f} | "
                    f"{ho['fills']} | {ho['fees_usd']:.2f} | "
                    f"{vs['holdout_net_delta']:+.2f} | "
                    f"{'Y' if c['gate_pass'] else ('—' if c.get('is_baseline_twin') else 'N')} |"
                )
        tw = block.get("train_winner") or {}
        passers = [c["label"] for c in cells if c.get("gate_pass")]
        lines += [
            "",
            f"- **Train-selected (non-baseline):** `{tw.get('label', '—')}` "
            f"holdout ${((tw.get('holdout') or {}).get('net_pnl_usd', float('nan'))):.2f}",
            f"- **Gate passers:** "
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
            "do not change live.",
        ),
        "",
        "Sim additions used here: `min_flow_vol_5m` (dead-LVN), "
        "`exit_horizon_maker_m` (longer timeout if maker entry), "
        "`FuturesCostModel(exit_is_taker=False)` as exit_maker_only fee approx.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD}", flush=True)


def run(*, append_ledger: bool = True) -> dict[str, Any]:
    t0 = time.time()
    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    print(f"=== Load book ({len(symbols)}) for depth cache seed ===", flush=True)
    seed_states, load_notes = _load_states(
        symbols, start=TRAIN_START, end=HOLDOUT_END, params=params
    )
    loaded = [st.pair for st in seed_states]
    symbols = tuple(loaded)
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(btc_bars.close[len(btc_bars) // 2]) if len(btc_bars) else 90_000.0
    cache = StateCache(params, btc_mid=btc_mid)
    # Seed cache with live-depth states already loaded.
    for st in seed_states:
        cache._cache[(st.pair, 0.01, 0.03)] = st

    families: dict[str, Any] = {}
    for sweep_fn, key in (
        (sweep_depth_grid, "depth_grid"),
        (sweep_vol_scaled, "vol_scaled"),
        (sweep_exits, "exit"),
        (sweep_flow, "flow"),
    ):
        block = sweep_fn(cache, symbols, params)
        tw = _pick_train_winner(block["cells"])
        block["train_winner"] = {
            "label": tw["label"],
            "train": tw["train"],
            "holdout": tw["holdout"],
            "gate_pass": tw["gate_pass"],
            "vs_baseline": tw["vs_baseline"],
        }
        families[key] = block

    all_cells = [c for b in families.values() for c in b["cells"]]
    gate_passers = [c for c in all_cells if c.get("gate_pass")]
    best_holdout = max(
        (c for c in all_cells if not c.get("is_baseline_twin")),
        key=lambda c: (
            float(c["holdout"]["net_pnl_usd"]),
            float(c["holdout"]["max_dd_usd"]),
        ),
        default=None,
    )

    # Side-by-side profiles for train-selected winners of each family.
    print("\n=== Side-by-side fill profiles (family train winners) ===", flush=True)
    baseline_scores = harness._baseline_calibrated_scores()
    side_by_side: dict[str, Any] = {}
    ledger_extra: list[dict[str, Any]] = []

    for fam_key, block in families.items():
        tw = block["train_winner"]
        label = tw["label"]
        # Rebuild params / states for the winner cell.
        cell = next(c for c in block["cells"] if c["label"] == label)
        if fam_key == "depth_grid":
            train_st, hold_st = cache.book(
                symbols,
                min_depth=float(cell["profile_min_depth"]),
                max_depth=float(cell["profile_max_depth"]),
            )
            run_p = params.with_updates(
                profile_min_depth=float(cell["profile_min_depth"]),
                profile_max_depth=float(cell["profile_max_depth"]),
            )
            costs = None
        elif fam_key == "vol_scaled":
            train_st, hold_st = cache.book(
                symbols,
                min_depth=cell["per_symbol_min_depth"],
                max_depth=0.03,
            )
            run_p = params
            costs = None
        elif fam_key == "exit":
            train_st, hold_st = cache.book(symbols, min_depth=0.01, max_depth=0.03)
            run_p = params.with_updates(
                exit_trail_activate_bps=float(cell["exit_trail_activate_bps"]),
                exit_trail_bps=float(cell["exit_trail_bps"]),
                exit_horizon_m=int(cell["exit_horizon_m"]),
                exit_horizon_maker_m=cell.get("exit_horizon_maker_m"),
            )
            costs = (
                FuturesCostModel(exit_is_taker=False)
                if cell.get("exit_maker_only_fee")
                else None
            )
        else:
            train_st, hold_st = cache.book(symbols, min_depth=0.01, max_depth=0.03)
            run_p = params.with_updates(
                sell_flow_arm=bool(cell.get("sell_flow_arm", True)),
                sell_share_5m_min=float(cell.get("sell_share_5m_min", 0.60)),
                sell_vol_ratio_min=float(cell.get("sell_vol_ratio_min", 2.0)),
                min_flow_vol_5m=float(cell.get("min_flow_vol_5m", 0.0)),
                sell_flow_deepest_only=False,
            )
            costs = None

        print(f"  side-by-side {fam_key}/{label}", flush=True)
        scores = _side_by_side(train_st, hold_st, run_p, costs=costs)
        gate = (
            harness.promotion_decision(scores, baseline_scores, fill_profile="calibrated")
            if baseline_scores
            else {
                "promote": False,
                "fill_profile": "calibrated",
                "reason": "no baseline scores",
            }
        )
        side_by_side[fam_key] = {
            "label": label,
            "scores": scores,
            "gate": gate,
        }
        ledger_extra.append(
            {
                "exp": "depth_vol_exit_flow",
                "note": f"{fam_key} train-winner={label}; "
                f"gate={'PASS' if gate.get('promote') else 'FAIL'}",
                "scores": scores,
                "gate": gate,
                "artifact": f"{OUT_MD.name}#{fam_key}",
                "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            }
        )

    any_promote = any(
        (side_by_side[k]["gate"] or {}).get("promote") for k in side_by_side
    )
    if gate_passers or any_promote:
        tops = ", ".join(
            f"`{c['label']}`(${c['holdout']['net_pnl_usd']:.2f})"
            for c in gate_passers[:5]
        ) or "side-by-side only"
        note = (
            f"Holdout gate interest — {tops}. "
            "Still require sensitivity + paper before live. Not applied to systemd."
        )
    else:
        bh = (
            f"${best_holdout['holdout']['net_pnl_usd']:.2f}"
            if best_holdout
            else "n/a"
        )
        bl = best_holdout["label"] if best_holdout else "—"
        note = (
            f"No depth/vol/exit/flow cell beat calibrated holdout baseline "
            f"(${BASELINE_HOLDOUT_NET:.2f} net / ${BASELINE_HOLDOUT_MAXDD:.2f} maxDD); "
            f"best non-baseline holdout `{bl}` {bh}. Do not change live."
        )

    # Aggregate scores for main ledger row = best holdout non-baseline under calibrated.
    if best_holdout is not None:
        best_fam = best_holdout["family"]
        main_scores = side_by_side[best_fam]["scores"]
        main_gate = side_by_side[best_fam]["gate"]
    else:
        main_scores = {
            "train": {fp: {"status": "pending"} for fp in harness.REPORT_FILL_PROFILES},
            "holdout": {fp: {"status": "pending"} for fp in harness.REPORT_FILL_PROFILES},
        }
        main_gate = {
            "promote": False,
            "fill_profile": "calibrated",
            "reason": "no cells",
        }

    payload = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "exp": "depth_vol_exit_flow",
        "window": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "symbols": list(symbols),
        "baseline_calibrated_holdout": {
            "net_pnl_usd": BASELINE_HOLDOUT_NET,
            "max_dd_usd": BASELINE_HOLDOUT_MAXDD,
            "source": "FUTURES_FILL_CALIBRATION.md",
        },
        "families": families,
        "side_by_side": side_by_side,
        "gate_passers": [c["label"] for c in gate_passers],
        "best_holdout_non_baseline": (
            {
                "label": best_holdout["label"],
                "family": best_holdout["family"],
                "holdout": best_holdout["holdout"],
            }
            if best_holdout
            else None
        ),
        "scores": main_scores,
        "gate": main_gate,
        "ledger_extra": ledger_extra,
        "load_notes": load_notes,
        "summary": {
            "note": note,
            "any_gate_pass": bool(gate_passers) or any_promote,
            "promote": bool(any_promote),
        },
        "note": note,
        "report_md": OUT_MD.name,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_JSON}", flush=True)
    write_md(payload)

    if append_ledger:
        for extra in ledger_extra:
            harness.append_ledger_row(
                exp=str(extra["exp"]),
                note=str(extra["note"]),
                scores=extra["scores"],
                gate=extra.get("gate"),
                artifact=str(extra["artifact"]),
                date_utc=extra.get("date_utc"),
            )
        harness.append_ledger_row(
            exp="depth_vol_exit_flow",
            note=note.replace("|", "/"),
            scores=main_scores,
            gate=main_gate,
            artifact=f"{OUT_MD.name} / {OUT_JSON.relative_to(RESEARCH)}",
            date_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        )
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args(argv)
    run(append_ledger=not args.no_ledger)


if __name__ == "__main__":
    main()
