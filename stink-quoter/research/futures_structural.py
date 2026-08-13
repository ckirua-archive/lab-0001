#!/usr/bin/env python3
"""Structural product packs vs live10 baseline (fallback track).

Closer camps / inventory+max_pos / capital scale / optional fixed-depth sibling.
Always score calibrated + live_like. Offline only — does not touch live deploy.

Promotion framing:
- Primary gate: live_like holdout **net > 0** (clearly positive) with acceptable DD
  and calibrated OK.
- Default **NO LIVE PROMOTE**. Structural is a fallback only if EV-skip /
  exit-micro sibling studies fail to make live_like green.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv(Path.home() / ".env")
except Exception:
    pass

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.experiments import slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF, futures_live_params
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import (
    prepare_fut_pair,
    resolve_fill_profile,
    run_futures_backtest,
)

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_structural.json"
OUT_EQUITY = OUT_DIR / "futures_structural_equity.npz"
OUT_MD = RESEARCH / "FUTURES_STRUCTURAL.md"
OUT_NB = RESEARCH / "notebooks" / "futures_structural.ipynb"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

FILL_PROFILES = ("calibrated", "live_like")
SENSITIVITY_P = (0.5, 0.7, 0.9)

# Closer camps: shallower / tighter than live [0.01, 0.03] — more fills, less lottery.
CLOSER_MIN = (0.004, 0.005, 0.006, 0.008)
CLOSER_MAX = (0.01, 0.012, 0.015, 0.02)

# Absolute live_like positivity for structural live-promote consideration.
LL_POS_EPS = 0.50  # need holdout live_like net ≥ this to call "clearly positive"
CLEAR_LL_NET_VS_BASE = 0.50


def _metrics(res) -> dict[str, Any]:
    return harness._metrics(res)


def _downsample_equity(ts: np.ndarray, eq: np.ndarray, *, max_points: int = 2500):
    n = int(len(ts))
    if n <= max_points:
        return np.asarray(ts, dtype=np.int64), np.asarray(eq, dtype=np.float64)
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return np.asarray(ts, dtype=np.int64)[idx], np.asarray(eq, dtype=np.float64)[idx]


def _run(
    states,
    params,
    *,
    fill_profile: str,
    max_pos: int | None = None,
    maker_touch_p: float | None = None,
):
    mp = int(params.max_positions if max_pos is None else max_pos)
    pp = params.with_updates(max_positions=mp)
    if maker_touch_p is not None:
        fp = resolve_fill_profile("calibrated", maker_touch_p=float(maker_touch_p))
    else:
        fp = fill_profile
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=mp,
        fill_profile=fp,
    )


def _gate(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    if cand.get("status") != "ok" or base.get("status") != "ok":
        return {
            "promote": False,
            "net_beats": False,
            "maxdd_beats": False,
            "reason": "missing ok scores",
        }
    fills = int(cand.get("fills") or 0)
    if fills <= 0:
        return {
            "promote": False,
            "net_beats": False,
            "maxdd_beats": False,
            "holdout_net_candidate": float(cand.get("net_pnl_usd") or 0.0),
            "holdout_net_baseline": float(base.get("net_pnl_usd") or 0.0),
            "holdout_maxdd_candidate": float(cand.get("max_dd_usd") or 0.0),
            "holdout_maxdd_baseline": float(base.get("max_dd_usd") or 0.0),
            "delta_net": float(cand.get("net_pnl_usd") or 0.0)
            - float(base.get("net_pnl_usd") or 0.0),
            "delta_maxdd": float(cand.get("max_dd_usd") or 0.0)
            - float(base.get("max_dd_usd") or 0.0),
            "ll_positive": False,
            "reason": "zero fills — not a valid structural candidate",
        }
    c_net = float(cand["net_pnl_usd"])
    b_net = float(base["net_pnl_usd"])
    c_dd = float(cand["max_dd_usd"])
    b_dd = float(base["max_dd_usd"])
    net_ok = c_net > b_net
    dd_ok = c_dd > b_dd
    return {
        "promote": bool(net_ok and dd_ok),
        "net_beats": net_ok,
        "maxdd_beats": dd_ok,
        "holdout_net_candidate": c_net,
        "holdout_net_baseline": b_net,
        "holdout_maxdd_candidate": c_dd,
        "holdout_maxdd_baseline": b_dd,
        "delta_net": c_net - b_net,
        "delta_maxdd": c_dd - b_dd,
        "ll_positive": c_net > 0.0,
        "reason": (
            "holdout net and maxDD beat baseline"
            if (net_ok and dd_ok)
            else "holdout net and/or maxDD does not beat baseline"
        ),
    }


def live_baseline_params(*, equity_usd: float = 100.0, **overlays: Any):
    p = futures_live_params(equity_usd=float(equity_usd))
    p = p.with_updates(
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_horizon_m=30,
        profile_min_depth=0.01,
        profile_max_depth=0.03,
        fee_bps=0.0,
    )
    if overlays:
        p = p.with_updates(**overlays)
    return p


def proportional_capital_params(equity_usd: float, **overlays: Any):
    """True proportional scale: notional/loss grow with equity (no $40 hard cap)."""
    eq = float(equity_usd)
    p = live_baseline_params(
        equity_usd=eq,
        max_notional=eq * 0.4,
        max_loss_usd=eq * 0.01,
        max_open_risk=eq,
        max_positions=1,
    )
    if overlays:
        p = p.with_updates(**overlays)
    return p


class StateCache:
    """Cache FutPairState by (symbol, min_depth, max_depth, placement)."""

    def __init__(self, params, *, btc_mid: float):
        self.params = params
        self.btc_mid = btc_mid
        self._cache: dict[tuple[str, float, float, str], Any] = {}

    def get(
        self,
        symbol: str,
        *,
        min_depth: float,
        max_depth: float = 0.03,
        placement_mode: str = "lvn",
    ):
        mode = str(placement_mode).lower().strip()
        key = (symbol, float(min_depth), float(max_depth), mode)
        if key in self._cache:
            return self._cache[key]
        bars, funding = load_pf_dense_bars(
            symbol, start=TRAIN_START, end=HOLDOUT_END
        )
        pp = self.params.with_updates(
            profile_min_depth=float(min_depth),
            profile_max_depth=float(max_depth),
            placement_mode=mode,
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
        min_depth: float = 0.01,
        max_depth: float = 0.03,
        placement_mode: str = "lvn",
    ):
        states = [
            self.get(
                sym,
                min_depth=float(min_depth),
                max_depth=float(max_depth),
                placement_mode=placement_mode,
            )
            for sym in symbols
        ]
        train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
        hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]
        return train, hold


def score_cell(
    train_st,
    hold_st,
    params,
    *,
    max_pos: int | None = None,
    fill_profiles: tuple[str, ...] = FILL_PROFILES,
    save_equity: bool = False,
    equity_fps: tuple[str, ...] = FILL_PROFILES,
) -> dict[str, Any]:
    mp = int(params.max_positions if max_pos is None else max_pos)
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    equity: dict[str, Any] = {}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        for fp in fill_profiles:
            res = _run(split_states, params, fill_profile=fp, max_pos=mp)
            m = _metrics(res)
            m["status"] = "ok"
            scores[split_name][fp] = m
            print(
                f"       {split_name}/{fp}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"maxDD={m['max_dd_usd']:.2f} fees=${m['fees_usd']:.2f}",
                flush=True,
            )
            if save_equity and fp in equity_fps and split_name == "holdout":
                ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
                equity[fp] = {"ts": ts, "equity_usd": eq}
    out: dict[str, Any] = {"scores": scores, "max_positions": mp}
    if equity:
        out["equity"] = equity
    return out


def _train_net(cell: dict[str, Any], fp: str = "calibrated") -> float:
    block = (cell.get("scores") or {}).get("train", {}).get(fp) or {}
    if block.get("status") != "ok":
        return float("-inf")
    return float(block["net_pnl_usd"])


def _hold_block(cell: dict[str, Any], fp: str) -> dict[str, Any]:
    return (cell.get("scores") or {}).get("holdout", {}).get(fp) or {}


def apply_gates(
    cell: dict[str, Any], baseline_scores: dict[str, Any]
) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for fp in FILL_PROFILES:
        gates[fp] = _gate(
            _hold_block(cell, fp),
            (baseline_scores.get("holdout") or {}).get(fp) or {},
        )
    cell["gates"] = gates
    cell["dual_pass"] = bool(
        gates["calibrated"].get("promote") and gates["live_like"].get("promote")
    )
    ll_net = float(_hold_block(cell, "live_like").get("net_pnl_usd") or float("nan"))
    cal_net = float(_hold_block(cell, "calibrated").get("net_pnl_usd") or float("nan"))
    cell["ll_holdout_positive"] = bool(np.isfinite(ll_net) and ll_net > 0.0)
    cell["ll_clearly_positive"] = bool(
        np.isfinite(ll_net) and ll_net >= LL_POS_EPS
    )
    cell["calibrated_ok"] = bool(np.isfinite(cal_net) and cal_net > 0.0)
    cell["structural_promote_eligible"] = bool(
        cell["ll_clearly_positive"]
        and cell["calibrated_ok"]
        and float(_hold_block(cell, "live_like").get("max_dd_usd") or -1e9)
        > float(
            (baseline_scores.get("holdout") or {})
            .get("live_like", {})
            .get("max_dd_usd")
            or -1e9
        )
        - 1e-9  # DD not worse than baseline (allow equal)
    )
    return cell


def _fmt_nd(block: dict[str, Any] | None) -> str:
    if not block or block.get("status") != "ok":
        return "pending"
    return f"{block['net_pnl_usd']:.2f} / {block['max_dd_usd']:.2f}"


def _yn(ok: bool) -> str:
    return "Y" if ok else "N"


# ---------------------------------------------------------------------------
# Packs
# ---------------------------------------------------------------------------


def score_baseline(cache: StateCache, symbols: tuple[str, ...], params) -> dict[str, Any]:
    print("\n=== Baseline live twin (depth [0.01,0.03], max_pos=1, eq=$100) ===", flush=True)
    train, hold = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    cell = score_cell(train, hold, params, save_equity=True)
    cell.update(
        {
            "label": "baseline_live10",
            "family": "baseline",
            "pass": 0,
            "knobs": {
                "equity_usd": 100.0,
                "max_positions": 1,
                "max_notional": float(params.max_notional),
                "max_loss_usd": float(params.max_loss_usd),
                "profile_min_depth": 0.01,
                "profile_max_depth": 0.03,
                "placement_mode": "lvn",
                "exit_horizon_m": 30,
            },
            "is_baseline": True,
        }
    )
    return cell


def sweep_closer(
    cache: StateCache, symbols: tuple[str, ...], params, *, pass_id: int = 1
) -> list[dict[str, Any]]:
    print("\n=== Closer camps (shallower / tighter band) ===", flush=True)
    cells: list[dict[str, Any]] = []
    for dmin in CLOSER_MIN:
        for dmax in CLOSER_MAX:
            if dmax <= dmin:
                continue
            label = f"closer_min={dmin:g}_max={dmax:g}"
            print(f"  → {label}", flush=True)
            train, hold = cache.book(symbols, min_depth=dmin, max_depth=dmax)
            run_p = params.with_updates(
                profile_min_depth=float(dmin), profile_max_depth=float(dmax)
            )
            cell = score_cell(train, hold, run_p)
            cell.update(
                {
                    "label": label,
                    "family": "closer",
                    "pass": pass_id,
                    "knobs": {
                        "profile_min_depth": float(dmin),
                        "profile_max_depth": float(dmax),
                    },
                }
            )
            cells.append(cell)
    return cells


def sweep_inventory(
    cache: StateCache, symbols: tuple[str, ...], params, *, pass_id: int = 1
) -> list[dict[str, Any]]:
    """max_pos 2–3 with smaller per-slot size; same $100 total risk budget."""
    print("\n=== Inventory / max_pos / notional caps ===", flush=True)
    train, hold = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    cells: list[dict[str, Any]] = []

    packs: list[tuple[str, dict[str, Any]]] = [
        # Equal per-slot budgets; inventory scale off so each slot uses full (shrunk) budget.
        (
            "inv_maxpos2_half_slot_eq",
            {
                "max_positions": 2,
                "max_loss_usd": 0.5,
                "max_notional": 20.0,
                "max_open_risk": 100.0,
                "inventory_size_scale": False,
            },
        ),
        (
            "inv_maxpos3_third_slot_eq",
            {
                "max_positions": 3,
                "max_loss_usd": round(1.0 / 3.0, 6),
                "max_notional": round(40.0 / 3.0, 6),
                "max_open_risk": 100.0,
                "inventory_size_scale": False,
            },
        ),
        # inventory_size_scale on (default): first slot full budget, later slots shrink.
        (
            "inv_maxpos2_half_slot_invscale",
            {
                "max_positions": 2,
                "max_loss_usd": 0.5,
                "max_notional": 20.0,
                "max_open_risk": 100.0,
                "inventory_size_scale": True,
            },
        ),
        (
            "inv_maxpos2_notional20_loss1",
            {
                "max_positions": 2,
                "max_loss_usd": 1.0,
                "max_notional": 20.0,
                "max_open_risk": 100.0,
                "inventory_size_scale": False,
            },
        ),
        # Notional / loss caps alone (max_pos=1).
        (
            "cap_notional20_maxpos1",
            {"max_positions": 1, "max_notional": 20.0},
        ),
        (
            "cap_notional30_maxpos1",
            {"max_positions": 1, "max_notional": 30.0},
        ),
        (
            "cap_loss0.5_maxpos1",
            {"max_positions": 1, "max_loss_usd": 0.5},
        ),
        (
            "cap_loss0.5_notional20_maxpos1",
            {"max_positions": 1, "max_loss_usd": 0.5, "max_notional": 20.0},
        ),
    ]

    for label, knobs in packs:
        print(f"  → {label}", flush=True)
        run_p = params.with_updates(**knobs)
        cell = score_cell(train, hold, run_p, max_pos=int(knobs["max_positions"]))
        cell.update(
            {
                "label": label,
                "family": "inventory",
                "pass": pass_id,
                "knobs": dict(knobs),
            }
        )
        cells.append(cell)
    return cells


def sweep_capital(
    cache: StateCache, symbols: tuple[str, ...], *, pass_id: int = 1
) -> list[dict[str, Any]]:
    """Same knobs at $100 / $250 / $500 — live_fn vs proportional scaling."""
    print("\n=== Capital scale sensitivity ===", flush=True)
    train, hold = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    cells: list[dict[str, Any]] = []

    for eq in (250.0, 500.0):
        label = f"capital_eq{int(eq)}_live_fn"
        print(f"  → {label}", flush=True)
        # futures_live_params: max_notional=min(40, eq*0.4), max_loss=1 fixed.
        run_p = live_baseline_params(equity_usd=eq)
        cell = score_cell(train, hold, run_p)
        cell.update(
            {
                "label": label,
                "family": "capital",
                "pass": pass_id,
                "knobs": {
                    "equity_usd": eq,
                    "scale_mode": "live_fn",
                    "max_notional": float(run_p.max_notional),
                    "max_loss_usd": float(run_p.max_loss_usd),
                    "max_open_risk": float(run_p.max_open_risk),
                },
            }
        )
        cells.append(cell)

    for eq in (100.0, 250.0, 500.0):
        label = f"capital_eq{int(eq)}_proportional"
        # eq=100 proportional ≈ live baseline sizing; still score for comparison.
        print(f"  → {label}", flush=True)
        run_p = proportional_capital_params(eq)
        cell = score_cell(train, hold, run_p)
        cell.update(
            {
                "label": label,
                "family": "capital",
                "pass": pass_id,
                "knobs": {
                    "equity_usd": eq,
                    "scale_mode": "proportional",
                    "max_notional": float(run_p.max_notional),
                    "max_loss_usd": float(run_p.max_loss_usd),
                    "max_open_risk": float(run_p.max_open_risk),
                },
            }
        )
        cells.append(cell)
    return cells


def sweep_sibling(
    cache: StateCache, symbols: tuple[str, ...], params, *, pass_id: int = 1
) -> list[dict[str, Any]]:
    """Light non-stink: fixed-depth mid-touch / shallower maker, same trail."""
    print("\n=== Non-stink sibling (fixed_depth, 1–2 packs) ===", flush=True)
    cells: list[dict[str, Any]] = []
    # fixed_depth ignores LVN limits; reuse prepared bars via any placement cache.
    train, hold = cache.book(
        symbols, min_depth=0.01, max_depth=0.03, placement_mode="fixed_depth"
    )
    for label, depth in (
        ("sibling_fixed_depth_0.01", 0.01),
        ("sibling_fixed_depth_0.005", 0.005),
    ):
        print(f"  → {label}", flush=True)
        run_p = params.with_updates(
            placement_mode="fixed_depth",
            depths=(float(depth),),
            size_fractions=(1.0,),
        )
        cell = score_cell(train, hold, run_p)
        cell.update(
            {
                "label": label,
                "family": "sibling",
                "pass": pass_id,
                "knobs": {
                    "placement_mode": "fixed_depth",
                    "depths": [float(depth)],
                },
            }
        )
        cells.append(cell)
    return cells


def sweep_combos(
    cache: StateCache,
    symbols: tuple[str, ...],
    params,
    cells: list[dict[str, Any]],
    *,
    pass_id: int = 2,
) -> list[dict[str, Any]]:
    """Cheap combos: best closer × best inventory (train-selected)."""
    print("\n=== Pass-2 light combos ===", flush=True)
    closer = [c for c in cells if c.get("family") == "closer"]
    inv = [c for c in cells if c.get("family") == "inventory"]
    if not closer or not inv:
        return []

    best_closer = max(closer, key=lambda c: _train_net(c))
    # Prefer inventory packs that improve train live_like DD or net.
    def _inv_key(c: dict[str, Any]) -> tuple[float, float]:
        tr = (c.get("scores") or {}).get("train", {}).get("live_like") or {}
        return (
            float(tr.get("net_pnl_usd") or float("-inf")),
            float(tr.get("max_dd_usd") or float("-inf")),
        )

    best_inv = max(inv, key=_inv_key)
    out: list[dict[str, Any]] = []

    ck = dict(best_closer.get("knobs") or {})
    ik = dict(best_inv.get("knobs") or {})
    dmin = float(ck.get("profile_min_depth", 0.01))
    dmax = float(ck.get("profile_max_depth", 0.03))
    label = f"combo_{best_closer['label']}__{best_inv['label']}"
    print(f"  → {label}", flush=True)
    train, hold = cache.book(symbols, min_depth=dmin, max_depth=dmax)
    knobs = {**ik, "profile_min_depth": dmin, "profile_max_depth": dmax}
    run_p = params.with_updates(**knobs)
    cell = score_cell(train, hold, run_p, max_pos=int(ik.get("max_positions", 1)))
    cell.update(
        {
            "label": label,
            "family": "combo",
            "pass": pass_id,
            "knobs": knobs,
        }
    )
    out.append(cell)

    # Also: best closer + half notional alone (max_pos=1).
    label2 = f"combo_{best_closer['label']}__notional20"
    print(f"  → {label2}", flush=True)
    knobs2 = {
        "profile_min_depth": dmin,
        "profile_max_depth": dmax,
        "max_notional": 20.0,
        "max_positions": 1,
    }
    run_p2 = params.with_updates(**knobs2)
    cell2 = score_cell(train, hold, run_p2)
    cell2.update(
        {
            "label": label2,
            "family": "combo",
            "pass": pass_id,
            "knobs": knobs2,
        }
    )
    out.append(cell2)
    return out


def sensitivity_near_promote(
    cache: StateCache,
    symbols: tuple[str, ...],
    params,
    candidates: list[dict[str, Any]],
    baseline_scores: dict[str, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in candidates:
        knobs = dict(c.get("knobs") or {})
        dmin = float(knobs.get("profile_min_depth", 0.01))
        dmax = float(knobs.get("profile_max_depth", 0.03))
        mode = str(knobs.get("placement_mode", "lvn"))
        depths = knobs.get("depths")
        print(f"\n=== Sensitivity maker_touch_p @ {c['label']} ===", flush=True)
        train, hold = cache.book(
            symbols,
            min_depth=dmin,
            max_depth=dmax,
            placement_mode=mode if mode in ("fixed_depth", "fixed") else "lvn",
        )
        run_kwargs = {k: v for k, v in knobs.items() if k != "depths"}
        if depths is not None:
            run_kwargs["depths"] = tuple(float(x) for x in depths)
        run_p = params.with_updates(**run_kwargs)
        mp = int(knobs.get("max_positions", 1))
        sens_rows = []
        all_pass = True
        for p_touch in SENSITIVITY_P:
            res = _run(
                hold,
                run_p,
                fill_profile="calibrated",
                max_pos=mp,
                maker_touch_p=float(p_touch),
            )
            m = _metrics(res)
            m["status"] = "ok"
            g = _gate(m, (baseline_scores.get("holdout") or {}).get("calibrated") or {})
            sens_rows.append(
                {"maker_touch_p": float(p_touch), "holdout": m, "gate": g}
            )
            print(
                f"  p={p_touch:g}: net=${m['net_pnl_usd']:.2f} maxDD={m['max_dd_usd']:.2f} "
                f"gate={_yn(bool(g.get('promote')))}",
                flush=True,
            )
            if not g.get("promote"):
                all_pass = False
        out.append(
            {
                "label": c["label"],
                "knobs": knobs,
                "rows": sens_rows,
                "all_p_pass": all_pass,
            }
        )
    return out


def pick_best(cells: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Prefer ll-positive structural-eligible; else dual-pass; else best ll Δnet."""
    if not cells:
        return None
    eligible = [c for c in cells if c.get("structural_promote_eligible")]
    if eligible:
        return max(
            eligible,
            key=lambda c: float(_hold_block(c, "live_like").get("net_pnl_usd") or 0),
        )
    ll_pos = [c for c in cells if c.get("ll_holdout_positive")]
    if ll_pos:
        return max(
            ll_pos,
            key=lambda c: float(_hold_block(c, "live_like").get("net_pnl_usd") or 0),
        )
    dual = [c for c in cells if c.get("dual_pass")]
    if dual:
        return max(
            dual,
            key=lambda c: float(
                (c["gates"]["calibrated"].get("delta_net") or 0)
                + (c["gates"]["live_like"].get("delta_net") or 0)
            ),
        )
    # Best live_like holdout net (least negative) among packs with DD improve.
    dd_imp = [
        c
        for c in cells
        if float((c.get("gates") or {}).get("live_like", {}).get("delta_maxdd") or -1e9)
        > 0
    ]
    pool = dd_imp or cells
    return max(
        pool,
        key=lambda c: float(_hold_block(c, "live_like").get("net_pnl_usd") or float("-inf")),
    )


def write_md(payload: dict[str, Any]) -> None:
    base = payload["baseline"]
    b_cal = base["scores"]["holdout"]["calibrated"]
    b_ll = base["scores"]["holdout"]["live_like"]
    best = payload.get("best_candidate")
    verdict = payload["verdict_live"]
    lines: list[str] = [
        "# Futures structural (fallback track)",
        "",
        f"**Generated:** {payload['generated_at']}",
        f"**Elapsed:** {payload['elapsed_s']:.1f}s",
        "",
        "## Setup",
        "",
        "- **Book:** live10 `DEFAULT_LIVE_PF`",
        "- **Trail:** +8/−4 (fixed)",
        "- **Exit:** `exit_horizon_m=30` (current live baseline)",
        "- **Capital (baseline):** equity $100, max_positions=1, max_notional≈40",
        "- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01",
        "- **Fill profiles:** `calibrated` + `live_like` (always)",
        "- **Live deploy:** unchanged (this track does not edit systemd)",
        "",
        "## Framing",
        "",
        "Structural packs are the **fallback** track. Recommend a live structural "
        "change **only if** sibling EV-skip / exit-micro studies fail to make "
        "`live_like` holdout green. Primary structural gate: `live_like` holdout "
        f"**net ≥ ${LL_POS_EPS:g}** with calibrated OK and DD not worse than baseline. "
        "Default **NO LIVE PROMOTE**.",
        "",
        "## Baseline (live twin)",
        "",
        "| fill | holdout net | maxDD | fills | fees |",
        "|------|------------:|------:|------:|-----:|",
        (
            f"| calibrated | {b_cal['net_pnl_usd']:.2f} | {b_cal['max_dd_usd']:.2f} | "
            f"{b_cal['fills']} | {b_cal['fees_usd']:.2f} |"
        ),
        (
            f"| live_like | {b_ll['net_pnl_usd']:.2f} | {b_ll['max_dd_usd']:.2f} | "
            f"{b_ll['fills']} | {b_ll['fees_usd']:.2f} |"
        ),
        "",
        (
            f"Train calibrated: {_fmt_nd(base['scores']['train']['calibrated'])}; "
            f"train live_like: {_fmt_nd(base['scores']['train']['live_like'])}."
        ),
        "",
        "## PROMOTION",
        "",
        f"**{verdict}**",
        "",
        payload.get("interpretation", ""),
        "",
        payload.get("promotion_paragraph", ""),
        "",
    ]

    if best:
        lines += [
            "### Best structural pack",
            "",
            f"- **label:** `{best['label']}`",
            f"- **family / pass:** {best.get('family')} / {best.get('pass')}",
            f"- **knobs:** `{json.dumps(best.get('knobs') or {}, sort_keys=True)}`",
            f"- **dual_pass (vs baseline):** {best.get('dual_pass')}",
            f"- **ll_holdout_positive:** {best.get('ll_holdout_positive')}",
            f"- **structural_promote_eligible:** {best.get('structural_promote_eligible')}",
            "",
            "| fill | holdout net/dd | fills | fees | Δnet | ΔmaxDD | gate |",
            "|------|---------------:|------:|-----:|-----:|-------:|:----:|",
        ]
        for fp in FILL_PROFILES:
            g = (best.get("gates") or {}).get(fp) or {}
            ho = _hold_block(best, fp)
            lines.append(
                f"| {fp} | {_fmt_nd(ho)} | {ho.get('fills', '—')} | "
                f"{ho.get('fees_usd', float('nan')):.2f} | "
                f"{g.get('delta_net', float('nan')):+.2f} | "
                f"{g.get('delta_maxdd', float('nan')):+.2f} | "
                f"{_yn(bool(g.get('promote')))} |"
            )
        lines.append("")

    def table_family(fam: str, title: str) -> None:
        xs = [c for c in payload["cells"] if c.get("family") == fam]
        if not xs:
            return
        lines.extend(
            [
                f"## {title}",
                "",
                "| label | train cal | holdout cal | holdout ll | fills cal/ll | cal gate | ll gate | ll>0 | dual |",
                "|-------|----------:|------------:|-----------:|-------------:|:--------:|:-------:|:----:|:----:|",
            ]
        )
        for c in sorted(
            xs,
            key=lambda z: float(
                _hold_block(z, "live_like").get("net_pnl_usd") or float("-inf")
            ),
            reverse=True,
        ):
            g = c.get("gates") or {}
            hc = _hold_block(c, "calibrated")
            hl = _hold_block(c, "live_like")
            lines.append(
                f"| `{c['label']}` | {_fmt_nd(c['scores']['train'].get('calibrated'))} | "
                f"{_fmt_nd(hc)} | {_fmt_nd(hl)} | "
                f"{hc.get('fills', '—')}/{hl.get('fills', '—')} | "
                f"{_yn(bool(g.get('calibrated', {}).get('promote')))} | "
                f"{_yn(bool(g.get('live_like', {}).get('promote')))} | "
                f"{_yn(bool(c.get('ll_holdout_positive')))} | "
                f"{_yn(bool(c.get('dual_pass')))} |"
            )
        lines.append("")

    table_family("closer", "Closer camps")
    table_family("inventory", "Inventory / max_pos / notional")
    table_family("capital", "Capital scale sensitivity")
    table_family("sibling", "Non-stink sibling (fixed_depth)")
    table_family("combo", "Pass-2 combinations")

    # Capital illusion note
    cap = [c for c in payload["cells"] if c.get("family") == "capital"]
    if cap:
        lines += [
            "### Capital scaling note",
            "",
            "`futures_live_params(equity)` keeps `max_notional=min(40, eq·0.4)` and "
            "`max_loss_usd=1.0` fixed — so $250/$500 under `live_fn` mostly expands "
            "`max_open_risk` without larger per-fill size. `proportional` scales "
            "notional and max_loss with equity (true capital sensitivity).",
            "",
        ]

    sens = payload.get("sensitivity") or []
    if sens:
        lines += ["## Sensitivity (maker_touch_p, calibrated)", ""]
        for s in sens:
            lines.append(
                f"### `{s['label']}` — all_p_pass={s.get('all_p_pass')}"
            )
            lines.append("")
            lines.append("| p | holdout net/dd | gate |")
            lines.append("|--:|---------------:|:----:|")
            for r in s.get("rows") or []:
                lines.append(
                    f"| {r['maker_touch_p']:g} | {_fmt_nd(r.get('holdout'))} | "
                    f"{_yn(bool((r.get('gate') or {}).get('promote')))} |"
                )
            lines.append("")

    lines += [
        "## Artifacts",
        "",
        f"- JSON: [`out/{OUT_JSON.name}`](out/{OUT_JSON.name})",
        f"- Equity: [`out/{OUT_EQUITY.name}`](out/{OUT_EQUITY.name})",
        f"- Notebook: [`notebooks/{OUT_NB.name}`](notebooks/{OUT_NB.name})",
        "",
        "**Related:** EV-skip / exit-micro siblings remain the preferred path to "
        "green `live_like`; structural stays fallback-only unless those fail.",
        "",
        "**Live decision:** see [`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))
    print(f"Wrote {OUT_MD}", flush=True)


def write_notebook(payload: dict[str, Any]) -> None:
    best = payload.get("best_candidate_label")
    verdict = payload.get("verdict_live", "")
    interp = payload.get("interpretation", "")
    promo = payload.get("promotion_paragraph", "")
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Futures structural (fallback track)\n",
                    "\n",
                    "Closer camps / inventory / capital scale / fixed-depth sibling "
                    "vs live10 baseline (trail +8/−4, exit 30m).\n",
                    "\n",
                    "- Fill profiles: `calibrated` + `live_like`\n",
                    "- Artifacts: [`FUTURES_STRUCTURAL.md`](../FUTURES_STRUCTURAL.md), "
                    "[`out/futures_structural.json`](../out/futures_structural.json)\n",
                    "\n",
                    "**Fallback only:** recommend live structural change only if "
                    "EV-skip / exit-micro fail to make `live_like` green. "
                    "**Live deploy unchanged** by default.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [
                            f"generated: {payload.get('generated_at')}\n",
                            f"elapsed_s: {payload.get('elapsed_s')}\n",
                            f"verdict: {verdict}\n",
                            f"best: {best}\n",
                            "\n",
                            f"{interp}\n",
                            "\n",
                            f"{promo}\n",
                        ],
                    }
                ],
                "source": [
                    "from pathlib import Path\n",
                    "import json\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "from IPython.display import display\n",
                    "\n",
                    "ROOT = Path('..').resolve()\n",
                    "OUT = ROOT / 'out'\n",
                    "payload = json.loads((OUT / 'futures_structural.json').read_text())\n",
                    "eq = np.load(OUT / 'futures_structural_equity.npz')\n",
                    "\n",
                    "print('generated:', payload['generated_at'])\n",
                    "print('elapsed_s:', payload['elapsed_s'])\n",
                    "print('verdict:', payload['verdict_live'])\n",
                    "print('best:', payload.get('best_candidate_label'))\n",
                    "print()\n",
                    "print(payload.get('interpretation', ''))\n",
                    "print()\n",
                    "print(payload.get('promotion_paragraph', ''))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Holdout scoreboard by family\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "outputs": [],
                "source": [
                    "rows = []\n",
                    "for c in [payload['baseline']] + payload['cells']:\n",
                    "    for fp in ('calibrated', 'live_like'):\n",
                    "        ho = c['scores']['holdout'][fp]\n",
                    "        g = (c.get('gates') or {}).get(fp) or {}\n",
                    "        rows.append({\n",
                    "            'label': c['label'],\n",
                    "            'family': c.get('family'),\n",
                    "            'fill': fp,\n",
                    "            'net': ho['net_pnl_usd'],\n",
                    "            'maxDD': ho['max_dd_usd'],\n",
                    "            'fills': ho['fills'],\n",
                    "            'fees': ho['fees_usd'],\n",
                    "            'gate': bool(g.get('promote')) if g else c.get('is_baseline'),\n",
                    "            'll_pos': c.get('ll_holdout_positive'),\n",
                    "            'dual': c.get('dual_pass'),\n",
                    "        })\n",
                    "df = pd.DataFrame(rows)\n",
                    "piv = df.pivot_table(\n",
                    "    index=['family', 'label'],\n",
                    "    columns='fill',\n",
                    "    values=['net', 'maxDD', 'fills'],\n",
                    "    aggfunc='first',\n",
                    ")\n",
                    "display(piv.sort_values(('net', 'live_like'), ascending=False).head(50))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Holdout equity: baseline vs best (calibrated + live_like)\n"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 3,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)\n",
                    "for ax, fp in zip(axes, ('calibrated', 'live_like')):\n",
                    "    for prefix, lab in (('baseline', 'baseline'), ('best', 'best')):\n",
                    "        ts_k, eq_k = f'{prefix}__{fp}_ts', f'{prefix}__{fp}_eq'\n",
                    "        if ts_k not in eq.files:\n",
                    "            continue\n",
                    "        ts = eq[ts_k]\n",
                    "        y = eq[eq_k]\n",
                    "        ax.plot(np.arange(len(y)), y, label=lab, lw=1.2)\n",
                    "    ax.set_title(f'holdout equity ({fp})')\n",
                    "    ax.set_xlabel('bar idx (downsampled)')\n",
                    "    ax.set_ylabel('equity USD')\n",
                    "    ax.legend()\n",
                    "    ax.axhline(0, color='k', lw=0.5, alpha=0.4)\n",
                    "fig.tight_layout()\n",
                    "plt.show()\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Best pack detail\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 4,
                "metadata": {},
                "outputs": [],
                "source": [
                    "best = payload.get('best_candidate')\n",
                    "if best:\n",
                    "    print('label:', best['label'])\n",
                    "    print('knobs:', json.dumps(best.get('knobs'), indent=2, sort_keys=True))\n",
                    "    print('dual_pass:', best.get('dual_pass'))\n",
                    "    print('ll_holdout_positive:', best.get('ll_holdout_positive'))\n",
                    "    print('structural_promote_eligible:', best.get('structural_promote_eligible'))\n",
                    "    for fp in ('calibrated', 'live_like'):\n",
                    "        ho = best['scores']['holdout'][fp]\n",
                    "        g = best['gates'][fp]\n",
                    "        print(\n",
                    "            f\"  {fp}: net={ho['net_pnl_usd']:.2f} dd={ho['max_dd_usd']:.2f} \"\n",
                    "            f\"fills={ho['fills']} fees={ho['fees_usd']:.2f} \"\n",
                    "            f\"Δnet={g['delta_net']:+.2f} Δdd={g['delta_maxdd']:+.2f} gate={g['promote']}\"\n",
                    "        )\n",
                    "else:\n",
                    "    print('no best candidate')\n",
                ],
            },
        ],
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))
    print(f"Wrote {OUT_NB}", flush=True)


def run(*, quick: bool = False) -> dict[str, Any]:
    t_wall = time.time()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    params = live_baseline_params(equity_usd=100.0)
    # BTC mid for profile scaling
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(btc_bars.close)) if len(btc_bars) else 1.0
    cache = StateCache(params, btc_mid=btc_mid)

    baseline = score_baseline(cache, symbols, params)
    baseline_scores = baseline["scores"]
    # Baseline gates vs itself → False; mark flags explicitly
    apply_gates(baseline, baseline_scores)
    baseline["dual_pass"] = False
    baseline["ll_holdout_positive"] = bool(
        float(_hold_block(baseline, "live_like").get("net_pnl_usd") or 0) > 0
    )
    baseline["structural_promote_eligible"] = False

    cells: list[dict[str, Any]] = []
    if quick:
        # Smoke: 2 closer + 2 inventory + 1 capital + 1 sibling
        for label, dmin, dmax in (
            ("closer_min=0.005_max=0.015", 0.005, 0.015),
            ("closer_min=0.008_max=0.02", 0.008, 0.02),
        ):
            print(f"  → quick {label}", flush=True)
            tr, ho = cache.book(symbols, min_depth=dmin, max_depth=dmax)
            run_p = params.with_updates(
                profile_min_depth=dmin, profile_max_depth=dmax
            )
            cell = score_cell(tr, ho, run_p)
            cell.update(
                {
                    "label": label,
                    "family": "closer",
                    "pass": 1,
                    "knobs": {
                        "profile_min_depth": dmin,
                        "profile_max_depth": dmax,
                    },
                }
            )
            cells.append(cell)
        train0, hold0 = cache.book(symbols, min_depth=0.01, max_depth=0.03)
        for label, knobs in (
            (
                "inv_maxpos2_half_slot_eq",
                {
                    "max_positions": 2,
                    "max_loss_usd": 0.5,
                    "max_notional": 20.0,
                    "max_open_risk": 100.0,
                    "inventory_size_scale": False,
                },
            ),
            ("cap_notional20_maxpos1", {"max_positions": 1, "max_notional": 20.0}),
        ):
            print(f"  → quick {label}", flush=True)
            run_p = params.with_updates(**knobs)
            cell = score_cell(
                train0, hold0, run_p, max_pos=int(knobs["max_positions"])
            )
            cell.update(
                {
                    "label": label,
                    "family": "inventory",
                    "pass": 1,
                    "knobs": dict(knobs),
                }
            )
            cells.append(cell)
        print("  → quick capital_eq250_live_fn", flush=True)
        run_p = live_baseline_params(equity_usd=250.0)
        cell = score_cell(train0, hold0, run_p)
        cell.update(
            {
                "label": "capital_eq250_live_fn",
                "family": "capital",
                "pass": 1,
                "knobs": {
                    "equity_usd": 250.0,
                    "scale_mode": "live_fn",
                    "max_notional": float(run_p.max_notional),
                    "max_loss_usd": float(run_p.max_loss_usd),
                    "max_open_risk": float(run_p.max_open_risk),
                },
            }
        )
        cells.append(cell)
        cells.extend(sweep_sibling(cache, symbols, params)[:1])
    else:
        cells.extend(sweep_closer(cache, symbols, params))
        cells.extend(sweep_inventory(cache, symbols, params))
        cells.extend(sweep_capital(cache, symbols))
        cells.extend(sweep_sibling(cache, symbols, params))

    for c in cells:
        apply_gates(c, baseline_scores)

    if not quick:
        combos = sweep_combos(cache, symbols, params, cells)
        for c in combos:
            apply_gates(c, baseline_scores)
        cells.extend(combos)

    ll_positive = [c for c in cells if c.get("ll_holdout_positive")]
    eligible = [c for c in cells if c.get("structural_promote_eligible")]
    dual_passers = [c for c in cells if c.get("dual_pass")]
    clear_dual = [
        c
        for c in dual_passers
        if float(c["gates"]["live_like"].get("delta_net") or 0) >= CLEAR_LL_NET_VS_BASE
        and float(c["gates"]["calibrated"].get("delta_net") or 0) > 0
    ]

    best = pick_best(cells)
    sens: list[dict[str, Any]] = []
    if best is not None and not quick and (
        best.get("structural_promote_eligible")
        or best.get("dual_pass")
        or best.get("ll_holdout_positive")
    ):
        sens = sensitivity_near_promote(
            cache, symbols, params, [best], baseline_scores
        )

    # Equity payload
    eq_payload: dict[str, Any] = {}
    for fp in FILL_PROFILES:
        block = (baseline.get("equity") or {}).get(fp)
        if block:
            eq_payload[f"baseline__{fp}_ts"] = np.asarray(block["ts"])
            eq_payload[f"baseline__{fp}_eq"] = np.asarray(block["equity_usd"])

    if best is not None:
        knobs = dict(best.get("knobs") or {})
        dmin = float(knobs.get("profile_min_depth", 0.01))
        dmax = float(knobs.get("profile_max_depth", 0.03))
        mode = str(knobs.get("placement_mode", "lvn"))
        depths = knobs.get("depths")
        _, hold = cache.book(
            symbols,
            min_depth=dmin,
            max_depth=dmax,
            placement_mode=mode if mode in ("fixed_depth", "fixed") else "lvn",
        )
        run_kwargs = {k: v for k, v in knobs.items() if k not in ("depths", "scale_mode")}
        if depths is not None:
            run_kwargs["depths"] = tuple(float(x) for x in depths)
        # Capital packs rebuild params from knobs
        if best.get("family") == "capital":
            eq = float(knobs.get("equity_usd", 100))
            if knobs.get("scale_mode") == "proportional":
                run_p = proportional_capital_params(eq)
            else:
                run_p = live_baseline_params(equity_usd=eq)
        else:
            run_p = params.with_updates(**run_kwargs)
        mp = int(knobs.get("max_positions", 1))
        for fp in FILL_PROFILES:
            res = _run(hold, run_p, fill_profile=fp, max_pos=mp)
            ts, eqa = _downsample_equity(res.equity_ts, res.equity_usd)
            eq_payload[f"best__{fp}_ts"] = ts
            eq_payload[f"best__{fp}_eq"] = eqa

    # Verdict
    any_ll_pos = bool(ll_positive)
    any_eligible = bool(eligible)
    live_promote = False  # never auto-promote from this harness
    if any_eligible:
        sens_ok = all(bool(s.get("all_p_pass")) for s in sens) if sens else True
        if sens_ok:
            live_note = (
                "NO LIVE PROMOTE — structural pack(s) clear ll-positive gate in sim, "
                "but structural remains FALLBACK ONLY; promote live structural change "
                "only if EV-skip / exit-micro siblings fail to make live_like green "
                "(deploy frozen; paper soak still required)"
            )
        else:
            live_note = (
                "NO LIVE PROMOTE — ll-positive structural candidate failed "
                "maker_touch_p sensitivity"
            )
    elif any_ll_pos:
        live_note = (
            "NO LIVE PROMOTE — some packs have live_like holdout net > 0 but fail "
            "DD / calibrated eligibility; keep structural as scored fallback only"
        )
    elif dual_passers:
        live_note = (
            "NO LIVE PROMOTE — dual-pass vs baseline exists but live_like holdout "
            "stays non-positive; structural does not clear primary positivity gate"
        )
    else:
        live_note = (
            "NO LIVE PROMOTE — no structural pack makes live_like holdout positive; "
            "nothing clears primary gate. Keep as fallback scorecard only."
        )

    if best is None:
        interp = "No candidate cells produced."
    else:
        gcal = best["gates"]["calibrated"]
        gll = best["gates"]["live_like"]
        hc = _hold_block(best, "calibrated")
        hl = _hold_block(best, "live_like")
        interp = (
            f"Best structural `{best['label']}` knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)}. "
            f"Holdout calibrated {_fmt_nd(hc)} fills={hc.get('fills')} "
            f"(Δnet {gcal.get('delta_net', 0):+.2f}, ΔDD {gcal.get('delta_maxdd', 0):+.2f}, "
            f"gate={_yn(gcal.get('promote'))}); "
            f"live_like {_fmt_nd(hl)} fills={hl.get('fills')} "
            f"(Δnet {gll.get('delta_net', 0):+.2f}, ΔDD {gll.get('delta_maxdd', 0):+.2f}, "
            f"gate={_yn(gll.get('promote'))}). "
            f"ll_positive={best.get('ll_holdout_positive')}; "
            f"eligible={best.get('structural_promote_eligible')}. "
            f"Baseline holdout cal {_fmt_nd(baseline_scores['holdout']['calibrated'])}, "
            f"ll {_fmt_nd(baseline_scores['holdout']['live_like'])}. {live_note}"
        )

    promo_para = (
        "**PROMOTION:** Do **not** change live deploy from this structural study. "
        "Structural is scored fully now as a **fallback** catalog. Recommend a live "
        "structural change **only if** EV-skip / exit-micro (sibling studies) fail to "
        "make `live_like` holdout green. "
    )
    if any_eligible and best is not None:
        promo_para += (
            f"Best eligible pack `{best['label']}` has live_like holdout "
            f"{_fmt_nd(_hold_block(best, 'live_like'))} — paper/fallback candidate "
            "only, not a live promote."
        )
    elif best is not None and best.get("ll_holdout_positive"):
        promo_para += (
            f"Best pack `{best['label']}` is ll>0 but not fully eligible "
            f"({_fmt_nd(_hold_block(best, 'live_like'))}); keep fallback-only."
        )
    else:
        promo_para += (
            "No structural pack turned live_like holdout clearly positive with "
            "acceptable DD — document as cleared-negative fallback scorecard."
        )

    elapsed = time.time() - t_wall
    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed, 1),
        "windows": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "fixed": {
            "pairs": list(symbols),
            "trail": [8.0, 4.0],
            "exit_horizon_m": 30,
            "equity_usd_baseline": 100.0,
            "fill_profiles": list(FILL_PROFILES),
            "primary_gate": "live_like holdout net clearly positive",
            "framing": "fallback if EV-skip/exit-micro fail",
        },
        "baseline": {k: v for k, v in baseline.items() if k != "equity"},
        "cells": [{k: v for k, v in c.items() if k != "equity"} for c in cells],
        "best_candidate_label": None if best is None else best["label"],
        "best_candidate": None
        if best is None
        else {k: v for k, v in best.items() if k != "equity"},
        "ll_positive_labels": [c["label"] for c in ll_positive],
        "structural_eligible_labels": [c["label"] for c in eligible],
        "dual_pass_labels": [c["label"] for c in dual_passers],
        "clear_dual_pass_labels": [c["label"] for c in clear_dual],
        "sensitivity": sens,
        "verdict_live": live_note,
        "live_promote": live_promote,
        "interpretation": interp,
        "promotion_paragraph": promo_para,
        "note": live_note,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_JSON}", flush=True)
    if eq_payload:
        np.savez_compressed(OUT_EQUITY, **eq_payload)
        print(f"Wrote {OUT_EQUITY}", flush=True)

    write_md(payload)
    write_notebook(payload)

    scores = best["scores"] if best is not None else baseline_scores
    gate = {
        "promote": False,
        "ll_positive_any": any_ll_pos,
        "structural_eligible_any": any_eligible,
        "sim_dual_pass": bool(dual_passers),
        "calibrated": (best or baseline).get("gates", {}).get("calibrated")
        if best
        else {"promote": False},
        "live_like": (best or baseline).get("gates", {}).get("live_like")
        if best
        else {"promote": False},
        "reason": live_note,
    }
    return {
        "elapsed_s": payload["elapsed_s"],
        "scores": scores,
        "baseline_scores": baseline_scores,
        "gate": gate,
        "note": (
            f"best={payload['best_candidate_label']}; "
            f"ll_pos={any_ll_pos}; eligible={any_eligible}; {live_note}"
        ),
        "report_md": OUT_MD.name,
        "payload_path": OUT_JSON.name,
        "ledger_extra": [],
        "payload": payload,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="smoke subset of packs")
    args = ap.parse_args(argv)
    out = run(quick=args.quick)
    print("\n=== DONE ===", flush=True)
    print(out["note"], flush=True)
    print(f"verdict: {out['gate']['reason']}", flush=True)


if __name__ == "__main__":
    main()
