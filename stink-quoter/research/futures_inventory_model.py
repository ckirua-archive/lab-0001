#!/usr/bin/env python3
"""Real inventory model for futures stink-quoter (AS-style, not crude scale-in).

Implements / scores exponential inventory sizing + reservation skew under a
hard |q|≤q_max clip-notional cap. Always reports calibrated + live_like.

Baseline: live10, trail +8/−4, exit 30m, depth [0.01,0.03], flow on,
max_pos=1, $100.

Windows: train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01.

NO LIVE PROMOTE unless dual-clear: calibrated healthy (not crushed vs
baseline) AND live_like clearly better (ideally ≥0). Default research/paper.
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
from stink_quoter.futures.inventory import InventoryPolicy, size_curve
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import (
    ScaleInPolicy,
    prepare_fut_pair,
    resolve_fill_profile,
    run_futures_backtest,
)

import futures_ev_skip as ev
import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_inventory_model.json"
OUT_EQUITY = OUT_DIR / "futures_inventory_model_equity.npz"
OUT_MD = RESEARCH / "FUTURES_INVENTORY_MODEL.md"
OUT_NB = RESEARCH / "notebooks" / "futures_inventory_model.ipynb"
PROMOTION_MD = RESEARCH / "FUTURES_PROMOTION_DECISION.md"
LEDGER = RESEARCH / "FUTURES_RESEARCH_LEDGER.md"

EXP_ID = "futures_inventory_model"
TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

FILL_FPS = ("calibrated", "live_like")
SENSITIVITY_P = (0.5, 0.7, 0.9)

ENTRY_PACK = {
    "profile_min_depth": 0.012,
    "profile_max_depth": 0.03,
    "sell_flow_arm": False,
}

# Dual-clear promote: cal healthy + ll clearly better AND ideally ≥0.
CAL_REGRESS_TOL = 0.0
LL_CLEAR_DELTA = 2.0
LL_POS_TARGET = 0.0
PAPER_LL_NEAR = -5.0

KAPPA_GRID = (0.5, 1.0, 1.5, 2.0)
QMAX_GRID = (1.5, 2.0)
GAMMA_GRID = (0.0, 0.5, 1.0)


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
    max_pos: int = 1,
    inventory: InventoryPolicy | None = None,
    scale_in: ScaleInPolicy | None = None,
    maker_touch_p: float | None = None,
):
    mp = int(max_pos)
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
        inventory=inventory,
        scale_in=scale_in,
    )


def _gate(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    return ev._gate(cand, base)


def _fmt_nd(block: dict[str, Any] | None) -> str:
    return ev._fmt_nd(block)


def _yn(ok: bool) -> str:
    return "Y" if ok else "N"


class BookCache:
    def __init__(self, params, *, btc_mid: float):
        self.params = params
        self.btc_mid = btc_mid
        self._cache: dict[tuple[str, float, float], Any] = {}

    def get(self, symbol: str, *, min_depth: float, max_depth: float):
        key = (symbol, float(min_depth), float(max_depth))
        if key in self._cache:
            return self._cache[key]
        bars, funding = load_pf_dense_bars(symbol, start=TRAIN_START, end=HOLDOUT_END)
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

    def book(self, symbols, *, min_depth: float, max_depth: float):
        train, hold = [], []
        for sym in symbols:
            st = self.get(sym, min_depth=min_depth, max_depth=max_depth)
            train.append(slice_fut_pair(st, TRAIN_START, TRAIN_END))
            hold.append(slice_fut_pair(st, TRAIN_END, HOLDOUT_END))
        return train, hold


def score_cell(
    train_st,
    hold_st,
    params,
    *,
    max_pos: int = 1,
    inventory: InventoryPolicy | None = None,
    scale_in: ScaleInPolicy | None = None,
    save_equity: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {"train": {}, "holdout": {}, "status": "ok"}
    equity: dict[str, Any] = {}
    for split, states in (("train", train_st), ("holdout", hold_st)):
        for fp in FILL_FPS:
            try:
                res = _run(
                    states,
                    params,
                    fill_profile=fp,
                    max_pos=max_pos,
                    inventory=inventory,
                    scale_in=scale_in,
                )
                m = _metrics(res)
                m["status"] = "ok"
                out[split][fp] = m
                if save_equity and split == "holdout":
                    ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
                    equity[f"{fp}_ts"] = ts
                    equity[f"{fp}_eq"] = eq
            except Exception as e:
                out[split][fp] = {
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                    "net_pnl_usd": 0.0,
                    "max_dd_usd": 0.0,
                    "fills": 0,
                    "fees_usd": 0.0,
                }
                out["status"] = "error"
    if save_equity:
        out["_equity"] = equity
    return out


def annotate_gates(cell: dict[str, Any], baseline_scores: dict[str, Any]) -> None:
    scores = cell["scores"]
    gates: dict[str, Any] = {}
    for fp in FILL_FPS:
        g = _gate(
            scores.get("holdout", {}).get(fp) or {},
            baseline_scores.get("holdout", {}).get(fp) or {},
        )
        gates[fp] = g
    cell["gates"] = gates
    cell["dual_pass"] = bool(
        gates.get("calibrated", {}).get("promote")
        and gates.get("live_like", {}).get("promote")
    )
    ll = scores.get("holdout", {}).get("live_like") or {}
    cell["ll_positive"] = bool(
        ll.get("status") == "ok" and float(ll.get("net_pnl_usd") or -1e9) >= LL_POS_TARGET
    )
    cal = scores.get("holdout", {}).get("calibrated") or {}
    base_cal = baseline_scores.get("holdout", {}).get("calibrated") or {}
    base_ll = baseline_scores.get("holdout", {}).get("live_like") or {}
    cal_ok = (
        cal.get("status") == "ok"
        and base_cal.get("status") == "ok"
        and float(cal["net_pnl_usd"]) >= float(base_cal["net_pnl_usd"]) - CAL_REGRESS_TOL
        and float(cal["max_dd_usd"]) >= float(base_cal["max_dd_usd"])
    )
    ll_clear = (
        ll.get("status") == "ok"
        and base_ll.get("status") == "ok"
        and float(ll["net_pnl_usd"]) - float(base_ll["net_pnl_usd"]) >= LL_CLEAR_DELTA
        and float(ll["max_dd_usd"]) >= float(base_ll["max_dd_usd"])
    )
    cell["promote_eligible"] = bool(cal_ok and ll_clear and cell.get("ll_positive"))
    cell["paper_worthy"] = bool(
        cell["dual_pass"]
        or (
            cal_ok
            and ll.get("status") == "ok"
            and float(ll.get("net_pnl_usd") or -1e9) >= PAPER_LL_NEAR
            and ll_clear
        )
    )


def _rank_train_ll(cell: dict[str, Any]) -> tuple[float, float, float]:
    tr = cell.get("scores", {}).get("train", {})
    ll = tr.get("live_like") or {}
    cal = tr.get("calibrated") or {}
    if ll.get("status") != "ok":
        return (-1e18, -1e18, -1e18)
    return (
        float(ll.get("net_pnl_usd") or -1e18),
        float(ll.get("max_dd_usd") or -1e18),
        float(cal.get("net_pnl_usd") or -1e18),
    )


def _rank_holdout(cell: dict[str, Any]) -> tuple[float, float, float, float]:
    ho = cell.get("scores", {}).get("holdout", {})
    ll = ho.get("live_like") or {}
    cal = ho.get("calibrated") or {}
    return (
        1.0 if cell.get("promote_eligible") else 0.0,
        1.0 if cell.get("dual_pass") else 0.0,
        float(ll.get("net_pnl_usd") or -1e18) if ll.get("status") == "ok" else -1e18,
        float(cal.get("net_pnl_usd") or -1e18) if cal.get("status") == "ok" else -1e18,
    )


def _make_inv(
    *,
    kappa: float,
    q_max: float,
    gamma: float = 0.0,
    skip_same_side: bool = True,
    apply_skew: bool | None = None,
) -> InventoryPolicy:
    skew = bool(gamma > 0.0) if apply_skew is None else bool(apply_skew)
    return InventoryPolicy(
        kappa=float(kappa),
        gamma=float(gamma),
        q_max=float(q_max),
        skip_same_side=bool(skip_same_side),
        apply_size=True,
        apply_skew=skew,
    )


def _make_scale(start: float = 0.4, add: float = 0.6, confirm: str = "not_underwater"):
    return ScaleInPolicy(
        start_frac=float(start),
        add_frac=float(add),
        max_frac=1.0,
        confirm=confirm,
        min_bars=1,
        require_touch=True,
    )


def _apply_params(base, knobs: dict[str, Any]):
    known = {
        "profile_min_depth",
        "profile_max_depth",
        "sell_flow_arm",
        "exit_horizon_m",
        "max_positions",
        "inventory_size_scale",
        "max_notional",
        "max_loss_usd",
    }
    upd = {k: v for k, v in knobs.items() if k in known}
    return base.with_updates(**upd) if upd else base


def run_experiment(*, quick: bool = False) -> dict[str, Any]:
    t0 = time.time()
    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    print(f"=== {EXP_ID} ===", flush=True)
    print(f"  windows {TRAIN_START}→{TRAIN_END} / {TRAIN_END}→{HOLDOUT_END}", flush=True)
    bars0, _ = load_pf_dense_bars(symbols[0], start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(bars0.close))
    cache = BookCache(params, btc_mid=btc_mid)

    train0, hold0 = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    print("=== Baseline live twin ===", flush=True)
    baseline_scores = score_cell(train0, hold0, params, max_pos=1, save_equity=True)
    baseline_eq = baseline_scores.pop("_equity", {})
    baseline = {
        "label": "baseline_live",
        "family": "baseline",
        "pass": 0,
        "knobs": {
            "profile_min_depth": 0.01,
            "profile_max_depth": 0.03,
            "sell_flow_arm": True,
            "exit_horizon_m": 30,
            "max_positions": 1,
        },
        "scores": baseline_scores,
        "is_baseline": True,
    }
    annotate_gates(baseline, baseline_scores)
    cells: list[dict[str, Any]] = [baseline]

    # Entry-pack substrate (reference, not inventory).
    print("=== Entry-pack substrate ===", flush=True)
    ep = params.with_updates(**ENTRY_PACK)
    train_ep, hold_ep = cache.book(
        symbols,
        min_depth=float(ENTRY_PACK["profile_min_depth"]),
        max_depth=float(ENTRY_PACK["profile_max_depth"]),
    )
    sc_ep = score_cell(train_ep, hold_ep, ep, max_pos=1)
    cell_ep = {
        "label": "entry_pack_flow_off_min012",
        "family": "entry_substrate",
        "pass": 0,
        "knobs": dict(ENTRY_PACK),
        "scores": sc_ep,
    }
    annotate_gates(cell_ep, baseline_scores)
    cells.append(cell_ep)

    kappa_grid = KAPPA_GRID[:2] if quick else KAPPA_GRID
    qmax_grid = (2.0,) if quick else QMAX_GRID
    gamma_grid = (0.0, 0.5) if quick else GAMMA_GRID

    def _score_spec(spec: dict[str, Any], *, pass_n: int) -> dict[str, Any]:
        knobs = dict(spec.get("knobs") or {})
        use_entry = bool(spec.get("entry_pack"))
        if use_entry:
            tr, ho = train_ep, hold_ep
            pp = _apply_params(ep, knobs)
        else:
            tr, ho = train0, hold0
            pp = _apply_params(params, knobs)
        # Multi-clip: turn off crude inventory_scale so AS sizing owns the path.
        mp = int(knobs.get("max_positions") or spec.get("max_pos") or 1)
        if mp > 1:
            pp = pp.with_updates(inventory_size_scale=False, max_positions=mp)
        inv = spec.get("inventory")
        scale = spec.get("scale")
        sc = score_cell(
            tr,
            ho,
            pp,
            max_pos=mp,
            inventory=inv,
            scale_in=scale,
            save_equity=bool(spec.get("save_equity")),
        )
        eq = sc.pop("_equity", None)
        cell = {
            "label": spec["label"],
            "family": spec["family"],
            "pass": pass_n,
            "knobs": knobs,
            "scores": sc,
        }
        if eq:
            cell["_equity"] = eq
        annotate_gates(cell, baseline_scores)
        return cell

    # ========== PASS 1: size-only + virtual vs multi ==========
    print("=== Pass 1: size / virtual / multi ===", flush=True)
    pass1: list[dict[str, Any]] = []

    # Crude scale-in control (no AS inventory) for comparison.
    pass1.append(
        {
            "label": "scale_in_0.4_not_uw_control",
            "family": "scale_control",
            "knobs": {"scale_start": 0.4, "scale_confirm": "not_underwater", "max_positions": 1},
            "scale": _make_scale(0.4, 0.6, "not_underwater"),
            "max_pos": 1,
        }
    )

    for kappa in kappa_grid:
        # Virtual q: max_pos=1 + scale-in; inventory sizes the add via q.
        pass1.append(
            {
                "label": f"virtual_q_k{kappa:.1f}_scale0.4",
                "family": "virtual_q",
                "knobs": {
                    "kappa": float(kappa),
                    "gamma": 0.0,
                    "q_max": 1.0,
                    "max_positions": 1,
                    "mode": "virtual_partial_scale",
                    "scale_start": 0.4,
                },
                "inventory": _make_inv(kappa=kappa, q_max=1.0, gamma=0.0, apply_skew=False),
                "scale": _make_scale(0.4, 0.6, "not_underwater"),
                "max_pos": 1,
            }
        )
        for q_max in qmax_grid:
            pass1.append(
                {
                    "label": f"multi_size_k{kappa:.1f}_q{q_max:.1f}_mp2",
                    "family": "multi_size",
                    "knobs": {
                        "kappa": float(kappa),
                        "gamma": 0.0,
                        "q_max": float(q_max),
                        "max_positions": 2,
                        "skip_same_side": True,
                        "inventory_size_scale": False,
                        "mode": "multi_clip",
                    },
                    "inventory": _make_inv(
                        kappa=kappa, q_max=q_max, gamma=0.0, skip_same_side=True, apply_skew=False
                    ),
                    "max_pos": 2,
                }
            )

    if not quick:
        # One no-skip multi variant at mid kappa.
        pass1.append(
            {
                "label": "multi_size_k1.0_q2.0_mp2_noskip",
                "family": "multi_size",
                "knobs": {
                    "kappa": 1.0,
                    "gamma": 0.0,
                    "q_max": 2.0,
                    "max_positions": 2,
                    "skip_same_side": False,
                    "inventory_size_scale": False,
                    "mode": "multi_clip",
                },
                "inventory": _make_inv(
                    kappa=1.0, q_max=2.0, gamma=0.0, skip_same_side=False, apply_skew=False
                ),
                "max_pos": 2,
            }
        )

    for spec in pass1:
        print(f"  P1 {spec['label']} …", flush=True)
        cell = _score_spec(spec, pass_n=1)
        cells.append(cell)
        ho_cal = cell["scores"].get("holdout", {}).get("calibrated") or {}
        ho_ll = cell["scores"].get("holdout", {}).get("live_like") or {}
        print(
            f"    cal={_fmt_nd(ho_cal)} ll={_fmt_nd(ho_ll)} "
            f"dual={_yn(cell['dual_pass'])} paper={_yn(cell['paper_worthy'])}",
            flush=True,
        )

    # ========== PASS 2: reservation skew on train survivors ==========
    print("=== Pass 2: gamma skew on train-best ===", flush=True)
    by_fam: dict[str, list] = {}
    for c in cells:
        if c.get("is_baseline") or int(c.get("pass") or 0) != 1:
            continue
        by_fam.setdefault(str(c["family"]), []).append(c)
    for fam, lst in by_fam.items():
        lst.sort(key=_rank_train_ll, reverse=True)

    best_multi = (by_fam.get("multi_size") or [None])[0]
    best_virt = (by_fam.get("virtual_q") or [None])[0]

    pass2: list[dict[str, Any]] = []
    if best_multi is not None:
        bk = best_multi.get("knobs") or {}
        k0 = float(bk.get("kappa") or 1.0)
        q0 = float(bk.get("q_max") or 2.0)
        for gamma in gamma_grid:
            if gamma <= 0.0:
                continue
            pass2.append(
                {
                    "label": f"multi_skew_k{k0:.1f}_q{q0:.1f}_g{gamma:.1f}_mp2",
                    "family": "multi_skew",
                    "knobs": {
                        "kappa": k0,
                        "gamma": float(gamma),
                        "q_max": q0,
                        "max_positions": 2,
                        "skip_same_side": True,
                        "inventory_size_scale": False,
                        "mode": "multi_clip_skew",
                    },
                    "inventory": _make_inv(
                        kappa=k0, q_max=q0, gamma=gamma, skip_same_side=True
                    ),
                    "max_pos": 2,
                }
            )
        # Also sweep gamma on a second kappa if not quick.
        if not quick:
            for kappa in kappa_grid:
                if abs(kappa - k0) < 1e-9:
                    continue
                for gamma in (0.5, 1.0):
                    pass2.append(
                        {
                            "label": f"multi_skew_k{kappa:.1f}_q{q0:.1f}_g{gamma:.1f}_mp2",
                            "family": "multi_skew",
                            "knobs": {
                                "kappa": float(kappa),
                                "gamma": float(gamma),
                                "q_max": q0,
                                "max_positions": 2,
                                "skip_same_side": True,
                                "inventory_size_scale": False,
                                "mode": "multi_clip_skew",
                            },
                            "inventory": _make_inv(
                                kappa=kappa, q_max=q0, gamma=gamma, skip_same_side=True
                            ),
                            "max_pos": 2,
                        }
                    )

    if best_virt is not None:
        bk = best_virt.get("knobs") or {}
        k0 = float(bk.get("kappa") or 1.0)
        for gamma in (0.5,) if quick else (0.5, 1.0):
            pass2.append(
                {
                    "label": f"virtual_skew_k{k0:.1f}_g{gamma:.1f}_scale0.4",
                    "family": "virtual_skew",
                    "knobs": {
                        "kappa": k0,
                        "gamma": float(gamma),
                        "q_max": 1.0,
                        "max_positions": 1,
                        "mode": "virtual_partial_scale_skew",
                        "scale_start": 0.4,
                    },
                    "inventory": _make_inv(kappa=k0, q_max=1.0, gamma=gamma),
                    "scale": _make_scale(0.4, 0.6, "not_underwater"),
                    "max_pos": 1,
                }
            )

    for spec in pass2:
        print(f"  P2 {spec['label']} …", flush=True)
        cell = _score_spec(spec, pass_n=2)
        cells.append(cell)
        ho_cal = cell["scores"].get("holdout", {}).get("calibrated") or {}
        ho_ll = cell["scores"].get("holdout", {}).get("live_like") or {}
        print(
            f"    cal={_fmt_nd(ho_cal)} ll={_fmt_nd(ho_ll)} "
            f"dual={_yn(cell['dual_pass'])} paper={_yn(cell['paper_worthy'])}",
            flush=True,
        )

    # ========== PASS 3: stack with entry pack ==========
    print("=== Pass 3: entry-pack stacks ===", flush=True)
    # Train-select best inventory cell (any family except baseline/entry).
    inv_cands = [
        c
        for c in cells
        if not c.get("is_baseline") and c.get("family") not in ("entry_substrate", "scale_control")
    ]
    inv_cands.sort(key=_rank_train_ll, reverse=True)
    top_train = inv_cands[:3] if not quick else inv_cands[:2]

    pass3: list[dict[str, Any]] = []
    for src in top_train:
        sk = dict(src.get("knobs") or {})
        kappa = float(sk.get("kappa") or 1.0)
        gamma = float(sk.get("gamma") or 0.0)
        q_max = float(sk.get("q_max") or 1.0)
        mp = int(sk.get("max_positions") or 1)
        skip = bool(sk.get("skip_same_side", True))
        label = f"entry_{src['label']}"
        spec: dict[str, Any] = {
            "label": label,
            "family": "entry_stack",
            "entry_pack": True,
            "knobs": {**ENTRY_PACK, **sk, "substrate": "entry_pack"},
            "inventory": _make_inv(
                kappa=kappa,
                q_max=q_max,
                gamma=gamma,
                skip_same_side=skip if mp > 1 else True,
                apply_skew=gamma > 0.0,
            ),
            "max_pos": mp,
        }
        if mp <= 1 and sk.get("scale_start") is not None:
            spec["scale"] = _make_scale(
                float(sk.get("scale_start") or 0.4), 0.6, "not_underwater"
            )
        # Also stack best multi even if virtual ranked higher.
        pass3.append(spec)

    # Always stack train-best multi + entry if not already.
    if best_multi is not None:
        lab = f"entry_{best_multi['label']}"
        if lab not in {s["label"] for s in pass3}:
            sk = dict(best_multi.get("knobs") or {})
            pass3.append(
                {
                    "label": lab,
                    "family": "entry_stack",
                    "entry_pack": True,
                    "knobs": {**ENTRY_PACK, **sk, "substrate": "entry_pack"},
                    "inventory": _make_inv(
                        kappa=float(sk.get("kappa") or 1.0),
                        q_max=float(sk.get("q_max") or 2.0),
                        gamma=float(sk.get("gamma") or 0.0),
                        skip_same_side=bool(sk.get("skip_same_side", True)),
                        apply_skew=float(sk.get("gamma") or 0.0) > 0.0,
                    ),
                    "max_pos": 2,
                }
            )

    if quick:
        pass3 = pass3[:2]

    for spec in pass3:
        print(f"  P3 {spec['label']} …", flush=True)
        cell = _score_spec(spec, pass_n=3)
        cells.append(cell)
        ho_cal = cell["scores"].get("holdout", {}).get("calibrated") or {}
        ho_ll = cell["scores"].get("holdout", {}).get("live_like") or {}
        print(
            f"    cal={_fmt_nd(ho_cal)} ll={_fmt_nd(ho_ll)} "
            f"dual={_yn(cell['dual_pass'])} paper={_yn(cell['paper_worthy'])}",
            flush=True,
        )

    # ========== Rank + sensitivity ==========
    # Prefer real inventory packs for this experiment's "best"; entry substrate
    # is a reference dual-pass stack, not the inventory model itself.
    inv_families = {
        "virtual_q",
        "multi_size",
        "multi_skew",
        "virtual_skew",
        "entry_stack",
        "scale_control",
    }
    cand = [c for c in cells if not c.get("is_baseline")]
    inv_cand = [c for c in cand if c.get("family") in inv_families]
    cand.sort(key=_rank_holdout, reverse=True)
    inv_cand.sort(key=_rank_holdout, reverse=True)
    best = inv_cand[0] if inv_cand else (cand[0] if cand else baseline)
    best_overall = cand[0] if cand else baseline

    sensitivity = None
    near = bool(best.get("dual_pass") or best.get("paper_worthy") or best.get("promote_eligible"))
    # Also run sensitivity if overall dual-pass is an inventory entry_stack
    if not near and best_overall.get("family") == "entry_stack" and best_overall.get("dual_pass"):
        best = best_overall
        near = True
    if near and not quick:
        print("=== Sensitivity maker_touch_p ===", flush=True)
        bk = best.get("knobs") or {}
        use_entry = str(bk.get("substrate") or "") == "entry_pack" or best.get("family") == "entry_stack"
        tr = train_ep if use_entry else train0
        ho = hold_ep if use_entry else hold0
        pp = _apply_params(ep if use_entry else params, bk)
        mp = int(bk.get("max_positions") or 1)
        if mp > 1:
            pp = pp.with_updates(inventory_size_scale=False, max_positions=mp)
        inv = _make_inv(
            kappa=float(bk.get("kappa") or 1.0),
            q_max=float(bk.get("q_max") or 1.0),
            gamma=float(bk.get("gamma") or 0.0),
            skip_same_side=bool(bk.get("skip_same_side", True)),
            apply_skew=float(bk.get("gamma") or 0.0) > 0.0,
        ) if bk.get("kappa") is not None else None
        scale = None
        if mp <= 1 and bk.get("scale_start") is not None:
            scale = _make_scale(float(bk["scale_start"]), 0.6, "not_underwater")
        sensitivity = {"maker_touch_p": {}}
        for p_touch in SENSITIVITY_P:
            try:
                res = _run(
                    ho,
                    pp,
                    fill_profile="calibrated",
                    max_pos=mp,
                    inventory=inv,
                    scale_in=scale,
                    maker_touch_p=float(p_touch),
                )
                m = _metrics(res)
                m["status"] = "ok"
                # Compare to baseline at same p
                res_b = _run(
                    hold0,
                    params,
                    fill_profile="calibrated",
                    max_pos=1,
                    maker_touch_p=float(p_touch),
                )
                mb = _metrics(res_b)
                mb["status"] = "ok"
                g = _gate(m, mb)
                sensitivity["maker_touch_p"][str(p_touch)] = {
                    "candidate": m,
                    "baseline": mb,
                    "gate": g,
                }
                print(
                    f"  p={p_touch}: cand={m['net_pnl_usd']:.2f}/{m['max_dd_usd']:.2f} "
                    f"base={mb['net_pnl_usd']:.2f}/{mb['max_dd_usd']:.2f} "
                    f"gate={_yn(g['promote'])}",
                    flush=True,
                )
            except Exception as e:
                sensitivity["maker_touch_p"][str(p_touch)] = {
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                }
        sensitivity["all_pass"] = all(
            (v.get("gate") or {}).get("promote")
            for v in sensitivity["maker_touch_p"].values()
            if "gate" in v
        )
    elif near and quick:
        sensitivity = {"skipped": "quick mode"}

    # Equity for best vs baseline
    print("=== Equity dump ===", flush=True)
    eq_payload: dict[str, Any] = {
        "baseline_calibrated_ts": baseline_eq.get("calibrated_ts"),
        "baseline_calibrated_eq": baseline_eq.get("calibrated_eq"),
        "baseline_live_like_ts": baseline_eq.get("live_like_ts"),
        "baseline_live_like_eq": baseline_eq.get("live_like_eq"),
    }
    # Re-run best with equity save
    bk = best.get("knobs") or {}
    use_entry = (
        str(bk.get("substrate") or "") == "entry_pack"
        or best.get("family") == "entry_stack"
        or best.get("family") == "entry_substrate"
    )
    if best.get("family") != "entry_substrate" and bk.get("kappa") is not None:
        tr = train_ep if use_entry else train0
        ho = hold_ep if use_entry else hold0
        pp = _apply_params(ep if use_entry else params, bk)
        mp = int(bk.get("max_positions") or 1)
        if mp > 1:
            pp = pp.with_updates(inventory_size_scale=False, max_positions=mp)
        inv = _make_inv(
            kappa=float(bk.get("kappa") or 1.0),
            q_max=float(bk.get("q_max") or 1.0),
            gamma=float(bk.get("gamma") or 0.0),
            skip_same_side=bool(bk.get("skip_same_side", True)),
            apply_skew=float(bk.get("gamma") or 0.0) > 0.0,
        )
        scale = None
        if mp <= 1 and bk.get("scale_start") is not None:
            scale = _make_scale(float(bk["scale_start"]), 0.6, "not_underwater")
        sc_eq = score_cell(
            tr, ho, pp, max_pos=mp, inventory=inv, scale_in=scale, save_equity=True
        )
        beq = sc_eq.pop("_equity", {})
        eq_payload["best_calibrated_ts"] = beq.get("calibrated_ts")
        eq_payload["best_calibrated_eq"] = beq.get("calibrated_eq")
        eq_payload["best_live_like_ts"] = beq.get("live_like_ts")
        eq_payload["best_live_like_eq"] = beq.get("live_like_eq")
    elif best.get("family") == "entry_substrate":
        sc_eq = score_cell(train_ep, hold_ep, ep, max_pos=1, save_equity=True)
        beq = sc_eq.pop("_equity", {})
        eq_payload["best_calibrated_ts"] = beq.get("calibrated_ts")
        eq_payload["best_calibrated_eq"] = beq.get("calibrated_eq")
        eq_payload["best_live_like_ts"] = beq.get("live_like_ts")
        eq_payload["best_live_like_eq"] = beq.get("live_like_eq")

    # Size-vs-q curve for notebook (best kappa or default 1.0)
    k_plot = float((best.get("knobs") or {}).get("kappa") or 1.0)
    q_plot = np.linspace(-2.0, 2.0, 81)
    bid_c, ask_c = size_curve(q_plot, kappa=k_plot)
    eq_payload["size_curve_q"] = q_plot
    eq_payload["size_curve_bid"] = bid_c
    eq_payload["size_curve_ask"] = ask_c
    eq_payload["size_curve_kappa"] = k_plot

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_EQUITY,
        **{
            k: v
            for k, v in eq_payload.items()
            if v is not None and not isinstance(v, (str, float, int))
        },
        size_curve_kappa=np.asarray([k_plot], dtype=np.float64),
    )

    any_promote = any(c.get("promote_eligible") for c in cand)
    sens_ok = bool((sensitivity or {}).get("all_pass")) if isinstance(sensitivity, dict) else False
    if any_promote and sens_ok:
        verdict = (
            "DUAL-CLEAR + sensitivity OK on sim — still NO LIVE PROMOTE without "
            "paper soak / Phase 7. Deploy frozen by default."
        )
        promote_live = False
    elif best.get("paper_worthy"):
        verdict = (
            f"NO LIVE PROMOTE — best `{best['label']}` is paper-worthy "
            "(dual-pass or near-BE live_like with healthy cal) but does not clear "
            "live_like≥0 promote bar. Deploy frozen."
        )
        promote_live = False
    else:
        verdict = (
            f"NO LIVE PROMOTE — best `{best['label']}` does not dual-pass holdout "
            "vs live baseline under calibrated + live_like. Deploy frozen."
        )
        promote_live = False

    elapsed = time.time() - t0
    top3 = []
    for c in (inv_cand[:3] if inv_cand else cand[:3]):
        sc = c.get("scores") or {}
        top3.append(
            {
                "label": c["label"],
                "family": c["family"],
                "knobs": c.get("knobs"),
                "holdout_calibrated": (sc.get("holdout") or {}).get("calibrated"),
                "holdout_live_like": (sc.get("holdout") or {}).get("live_like"),
                "train_calibrated": (sc.get("train") or {}).get("calibrated"),
                "train_live_like": (sc.get("train") or {}).get("live_like"),
                "dual_pass": c.get("dual_pass"),
                "ll_positive": c.get("ll_positive"),
                "paper_worthy": c.get("paper_worthy"),
                "promote_eligible": c.get("promote_eligible"),
            }
        )

    # Strip equity blobs from cells for JSON
    cells_out = []
    for c in cells:
        cc = {k: v for k, v in c.items() if k != "_equity"}
        cells_out.append(cc)

    payload = {
        "experiment_id": EXP_ID,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed, 1),
        "windows": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "baseline": {
            "label": baseline["label"],
            "knobs": baseline["knobs"],
            "scores": baseline_scores,
        },
        "best_candidate_label": best.get("label"),
        "best_overall_label": best_overall.get("label"),
        "best": {
            "label": best.get("label"),
            "family": best.get("family"),
            "knobs": best.get("knobs"),
            "scores": best.get("scores"),
            "dual_pass": best.get("dual_pass"),
            "ll_positive": best.get("ll_positive"),
            "paper_worthy": best.get("paper_worthy"),
            "promote_eligible": best.get("promote_eligible"),
            "gates": best.get("gates"),
        },
        "best_overall": {
            "label": best_overall.get("label"),
            "family": best_overall.get("family"),
            "dual_pass": best_overall.get("dual_pass"),
            "paper_worthy": best_overall.get("paper_worthy"),
        },
        "top3": top3,
        "cells": cells_out,
        "sensitivity": sensitivity,
        "promote_live": promote_live,
        "verdict": verdict,
        "size_curve_kappa": k_plot,
        "notes": {
            "model": "AS-style exp size + reservation depth skew; |q|≤q_max clip units",
            "clip_usd": "params.max_notional (~$40)",
            "risk_budget": "$100 equity; max_open_risk=$100; multi uses inventory_size_scale=False",
            "promote": False,
            "reason": verdict,
        },
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(f"Wrote {OUT_JSON}", flush=True)

    write_markdown(payload)
    write_notebook(payload)
    update_promotion(payload)
    update_ledger(payload)

    print(f"\n=== VERDICT ===\n{verdict}", flush=True)
    print(f"best={best.get('label')} paper={best.get('paper_worthy')} "
          f"dual={best.get('dual_pass')} promote_elig={best.get('promote_eligible')}", flush=True)
    print(f"elapsed={elapsed:.1f}s", flush=True)
    return payload


def write_markdown(payload: dict[str, Any]) -> None:
    base = payload["baseline"]["scores"]
    best = payload["best"]
    lines = [
        f"# Futures inventory model (`{payload['experiment_id']}`)",
        "",
        f"**Generated:** {payload['generated_at']}",
        f"**Elapsed:** {payload['elapsed_s']}s",
        "",
        "## Setup",
        "",
        "- **Model:** AS-style exponential inventory sizing + reservation/depth skew",
        "- **Book:** live10 `DEFAULT_LIVE_PF`",
        "- **Baseline:** trail +8/−4, exit 30m, depth [0.01,0.03], flow on, max_pos=1, $100",
        f"- **Windows:** train {TRAIN_START}→{TRAIN_END} / holdout {TRAIN_END}→{HOLDOUT_END}",
        "- **Fill profiles:** calibrated + live_like (always)",
        "- **Inventory:** `q` = signed open notional / clip_usd (`max_notional`≈$40); hard `|q|≤q_max`",
        "- **Size:** bid∝exp(−κq), ask∝exp(+κq), capped at 1.0 (= live clip at q=0)",
        "- **Skew:** depth' = depth·(1±γ·q/q_max); optional skip same-side when |q|≥0.15",
        "- **Live deploy:** unchanged unless dual-clear + paper soak (default: frozen)",
        "",
        "## Ideas screened",
        "",
        "1. Virtual q (max_pos=1 + scale-in 0.4) with AS size on adds",
        "2. True multi-clip (max_pos=2) under `|q|≤q_max` + exp size",
        "3. Reservation / depth skew (gamma)",
        "4. Optional stack on entry pack `flow_off` + `min_depth=0.012`",
        "5. Crude scale-in control (no AS) for comparison",
        "",
        "## Baseline (live twin)",
        "",
        "| fill | holdout net | maxDD | fills | fees |",
        "|------|------------:|------:|------:|-----:|",
    ]
    for fp in FILL_FPS:
        b = (base.get("holdout") or {}).get(fp) or {}
        if b.get("status") != "ok":
            lines.append(f"| {fp} | pending | | | |")
        else:
            lines.append(
                f"| {fp} | {b['net_pnl_usd']:.2f} | {b['max_dd_usd']:.2f} | "
                f"{b['fills']} | {b['fees_usd']:.2f} |"
            )

    lines += [
        "",
        "## Verdict",
        "",
        f"**{payload['verdict']}**",
        "",
        f"Best `{best.get('label')}` knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)}. "
        f"dual_pass={best.get('dual_pass')}; ll_positive={best.get('ll_positive')}; "
        f"promote_eligible={best.get('promote_eligible')}; paper_worthy={best.get('paper_worthy')}. "
        f"{payload['verdict']}",
        "",
        "## Top 3 packs (holdout)",
        "",
        "| rank | label | family | holdout cal | holdout ll | dual | ll≥0 | paper |",
        "|-----:|-------|--------|------------:|-----------:|:----:|:----:|:-----:|",
    ]
    for i, t in enumerate(payload.get("top3") or [], 1):
        lines.append(
            f"| {i} | `{t['label']}` | {t['family']} | {_fmt_nd(t.get('holdout_calibrated'))} | "
            f"{_fmt_nd(t.get('holdout_live_like'))} | {_yn(bool(t.get('dual_pass')))} | "
            f"{_yn(bool(t.get('ll_positive')))} | {_yn(bool(t.get('paper_worthy')))} |"
        )

    lines += ["", "### Top-3 detail", ""]
    for i, t in enumerate(payload.get("top3") or [], 1):
        lines.append(
            f"{i}. **`{t['label']}`** — knobs=`{json.dumps(t.get('knobs') or {}, sort_keys=True)}`"
        )
        lines.append(
            f"   - train cal/ll: {_fmt_nd(t.get('train_calibrated'))} / {_fmt_nd(t.get('train_live_like'))}"
        )
        lines.append(
            f"   - holdout cal/ll: {_fmt_nd(t.get('holdout_calibrated'))} / {_fmt_nd(t.get('holdout_live_like'))}"
        )
        lines.append(
            f"   - dual={_yn(bool(t.get('dual_pass')))} ll+={_yn(bool(t.get('ll_positive')))} "
            f"paper={_yn(bool(t.get('paper_worthy')))} promote_elig={_yn(bool(t.get('promote_eligible')))}"
        )
        lines.append("")

    sens = payload.get("sensitivity")
    if isinstance(sens, dict) and sens.get("maker_touch_p"):
        lines += [
            "## Sensitivity (maker_touch_p on holdout calibrated)",
            "",
            "| p | candidate | baseline | gate |",
            "|--:|----------:|---------:|:----:|",
        ]
        for p_s, block in sorted(sens["maker_touch_p"].items(), key=lambda x: float(x[0])):
            if "gate" not in block:
                lines.append(f"| {p_s} | error | | N |")
                continue
            c = block["candidate"]
            b = block["baseline"]
            lines.append(
                f"| {p_s} | {c['net_pnl_usd']:.2f} / {c['max_dd_usd']:.2f} | "
                f"{b['net_pnl_usd']:.2f} / {b['max_dd_usd']:.2f} | "
                f"{_yn(bool(block['gate'].get('promote')))} |"
            )
        lines.append("")
        lines.append(f"all_pass={_yn(bool(sens.get('all_pass')))}")
        lines.append("")

    lines += [
        "## Full leaderboard",
        "",
        "| label | family | pass | train cal | holdout cal | holdout ll | dual | ll≥0 | paper |",
        "|-------|--------|-----:|----------:|------------:|-----------:|:----:|:----:|:-----:|",
    ]
    ranked = [c for c in payload.get("cells") or [] if not c.get("is_baseline")]
    ranked.sort(key=_rank_holdout, reverse=True)
    for c in ranked:
        sc = c.get("scores") or {}
        lines.append(
            f"| `{c['label']}` | {c['family']} | {c['pass']} | "
            f"{_fmt_nd((sc.get('train') or {}).get('calibrated'))} | "
            f"{_fmt_nd((sc.get('holdout') or {}).get('calibrated'))} | "
            f"{_fmt_nd((sc.get('holdout') or {}).get('live_like'))} | "
            f"{_yn(bool(c.get('dual_pass')))} | {_yn(bool(c.get('ll_positive')))} | "
            f"{_yn(bool(c.get('paper_worthy')))} |"
        )

    lines += [
        "",
        "## Process notes",
        "",
        "- Pass 1: virtual q (scale-in) vs true multi-clip size-only κ×q_max.",
        "- Pass 2: gamma reservation skew on train-best size packs.",
        "- Pass 3: stack survivors on entry pack `flow_off`+`min_depth=0.012`.",
        "- Hot paths: numba inventory math (`stink_quoter/futures/inventory.py`) + numpy sim.",
        "- PROMOTION: research/paper only unless dual-clear + sensitivity + paper soak.",
        "",
        "## Artifacts",
        "",
        "- JSON: [`out/futures_inventory_model.json`](out/futures_inventory_model.json)",
        "- Equity: [`out/futures_inventory_model_equity.npz`](out/futures_inventory_model_equity.npz)",
        "- Notebook: [`notebooks/futures_inventory_model.ipynb`](notebooks/futures_inventory_model.ipynb)",
        "- Code: `research/futures_inventory_model.py`, `InventoryPolicy` in `stink_quoter/futures/inventory.py`",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD}", flush=True)


def write_notebook(payload: dict[str, Any]) -> None:
    top_rows = []
    for i, t in enumerate(payload.get("top3") or [], 1):
        top_rows.append(
            f"| {i} | {t['label']} | {_fmt_nd(t.get('holdout_calibrated'))} | "
            f"{_fmt_nd(t.get('holdout_live_like'))} | {t.get('dual_pass')} |"
        )
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# Futures inventory model (`{payload['experiment_id']}`)\n",
                    "\n",
                    f"**Verdict:** {payload['verdict']}\n",
                    "\n",
                    "Loads [`out/futures_inventory_model.json`](../out/futures_inventory_model.json) "
                    "+ equity NPZ. Tables, equity curves, size-vs-q plot.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": [
                            f"exp={payload['experiment_id']} elapsed={payload['elapsed_s']}s\n",
                            f"verdict={payload['verdict']}\n",
                            f"best={payload.get('best_candidate_label')}\n",
                            f"top3={[t['label'] for t in payload.get('top3') or []]}\n",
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
                    "payload = json.loads((OUT / 'futures_inventory_model.json').read_text())\n",
                    "eq = np.load(OUT / 'futures_inventory_model_equity.npz')\n",
                    "\n",
                    "print('exp:', payload['experiment_id'])\n",
                    "print('elapsed_s:', payload['elapsed_s'])\n",
                    "print('verdict:', payload['verdict'])\n",
                    "print('best:', payload.get('best_candidate_label'))\n",
                    "print('top3:', [t['label'] for t in payload.get('top3') or []])\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Leaderboard (holdout)\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "outputs": [],
                "source": [
                    "rows = []\n",
                    "for c in payload.get('cells') or []:\n",
                    "    if c.get('is_baseline'):\n",
                    "        continue\n",
                    "    ho = (c.get('scores') or {}).get('holdout') or {}\n",
                    "    cal = ho.get('calibrated') or {}\n",
                    "    ll = ho.get('live_like') or {}\n",
                    "    rows.append({\n",
                    "        'label': c['label'],\n",
                    "        'family': c['family'],\n",
                    "        'pass': c.get('pass'),\n",
                    "        'cal_net': cal.get('net_pnl_usd'),\n",
                    "        'cal_dd': cal.get('max_dd_usd'),\n",
                    "        'll_net': ll.get('net_pnl_usd'),\n",
                    "        'll_dd': ll.get('max_dd_usd'),\n",
                    "        'dual': c.get('dual_pass'),\n",
                    "        'paper': c.get('paper_worthy'),\n",
                    "    })\n",
                    "df = pd.DataFrame(rows).sort_values(['dual', 'll_net', 'cal_net'], ascending=[False, False, False])\n",
                    "display(df.head(25))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Holdout equity (baseline vs best)\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 3,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)\n",
                    "for ax, fp in zip(axes, ('calibrated', 'live_like')):\n",
                    "    bts = eq.get(f'baseline_{fp}_ts')\n",
                    "    beq = eq.get(f'baseline_{fp}_eq')\n",
                    "    ats = eq.get(f'best_{fp}_ts')\n",
                    "    aeq = eq.get(f'best_{fp}_eq')\n",
                    "    if bts is not None and beq is not None:\n",
                    "        ax.plot(pd.to_datetime(bts, unit='s'), beq, label='baseline', lw=1.2)\n",
                    "    if ats is not None and aeq is not None:\n",
                    "        ax.plot(pd.to_datetime(ats, unit='s'), aeq, label='best', lw=1.2)\n",
                    "    ax.set_title(fp)\n",
                    "    ax.legend()\n",
                    "    ax.grid(True, alpha=0.3)\n",
                    "fig.suptitle('Holdout equity')\n",
                    "fig.tight_layout()\n",
                    "plt.show()\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Size vs inventory q (analytical)\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 4,
                "metadata": {},
                "outputs": [],
                "source": [
                    "q = eq['size_curve_q']\n",
                    "bid = eq['size_curve_bid']\n",
                    "ask = eq['size_curve_ask']\n",
                    "kappa = float(eq['size_curve_kappa'][0]) if 'size_curve_kappa' in eq.files else payload.get('size_curve_kappa')\n",
                    "fig, ax = plt.subplots(figsize=(7, 4))\n",
                    "ax.plot(q, bid, label='bid / long size mult')\n",
                    "ax.plot(q, ask, label='ask / short size mult')\n",
                    "ax.axhline(1.0, color='gray', ls='--', lw=0.8)\n",
                    "ax.axvline(0.0, color='gray', ls='--', lw=0.8)\n",
                    "ax.set_xlabel('q (clip units)')\n",
                    "ax.set_ylabel('size multiplier')\n",
                    "ax.set_title(f'AS inventory size curve (κ={kappa})')\n",
                    "ax.legend()\n",
                    "ax.grid(True, alpha=0.3)\n",
                    "fig.tight_layout()\n",
                    "plt.show()\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Top packs\n",
                    "\n",
                    "| rank | label | holdout cal | holdout ll | dual |\n",
                    "|-----:|-------|------------:|-----------:|:----:|\n",
                    *[r + "\n" for r in top_rows],
                ],
            },
        ],
    }
    OUT_NB.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Wrote {OUT_NB}", flush=True)


def update_promotion(payload: dict[str, Any]) -> None:
    best = payload.get("best") or {}
    note = (
        f"\n## Inventory model (`{payload['experiment_id']}`)\n\n"
        f"**{payload['verdict']}**\n\n"
        f"Best `{best.get('label')}` knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)}. "
        f"dual_pass={best.get('dual_pass')}; ll_positive={best.get('ll_positive')}; "
        f"promote_eligible={best.get('promote_eligible')}; paper_worthy={best.get('paper_worthy')}. "
        f"See [`FUTURES_INVENTORY_MODEL.md`](FUTURES_INVENTORY_MODEL.md).\n"
    )
    if PROMOTION_MD.exists():
        text = PROMOTION_MD.read_text()
        marker = f"## Inventory model (`{payload['experiment_id']}`)"
        if marker in text:
            # Replace existing section through next ## or EOF
            pre, _, rest = text.partition(marker)
            # drop until next top-level ## after first line of section
            lines = rest.splitlines()
            # rest starts without marker; we partitioned marker away — rebuild
            idx = None
            for i, ln in enumerate(lines):
                if i > 0 and ln.startswith("## "):
                    idx = i
                    break
            tail = "\n".join(lines[idx:]) if idx is not None else ""
            # Actually partition left marker in `pre` and we need to rewrite
            text = pre.rstrip() + "\n" + note + (("\n" + tail) if tail else "")
        else:
            text = text.rstrip() + "\n" + note
        PROMOTION_MD.write_text(text if text.endswith("\n") else text + "\n")
    else:
        PROMOTION_MD.write_text("# Futures promotion decision\n" + note)
    print(f"Updated {PROMOTION_MD}", flush=True)


def update_ledger(payload: dict[str, Any]) -> None:
    best = payload.get("best") or {}
    ho_cal = ((best.get("scores") or {}).get("holdout") or {}).get("calibrated") or {}
    ho_ll = ((best.get("scores") or {}).get("holdout") or {}).get("live_like") or {}
    row = (
        f"| `{payload['experiment_id']}` | inventory AS κ/γ/q_max | "
        f"{_fmt_nd(ho_cal)} | {_fmt_nd(ho_ll)} | "
        f"{'paper' if best.get('paper_worthy') else 'reject'} | "
        f"best=`{best.get('label')}`; promote_live={payload.get('promote_live')} |\n"
    )
    if not LEDGER.exists():
        LEDGER.write_text(
            "# Futures research ledger\n\n"
            "| id | idea | holdout cal | holdout ll | gate | notes |\n"
            "|----|------|------------:|-----------:|------|-------|\n"
            + row
        )
    else:
        text = LEDGER.read_text()
        if payload["experiment_id"] in text:
            # replace line containing experiment id
            out_lines = []
            for ln in text.splitlines(keepends=True):
                if f"`{payload['experiment_id']}`" in ln:
                    out_lines.append(row)
                else:
                    out_lines.append(ln)
            LEDGER.write_text("".join(out_lines))
        else:
            if not text.endswith("\n"):
                text += "\n"
            LEDGER.write_text(text + row)
    print(f"Updated {LEDGER}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="Smaller grid for smoke")
    args = ap.parse_args(argv)
    run_experiment(quick=bool(args.quick))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
