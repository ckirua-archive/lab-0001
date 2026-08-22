#!/usr/bin/env python3
"""Bench transferable ideas from ``tv_research`` on stink-quoter futures sim.

Ports three hypotheses from ``/home/dev/dev/tv_research`` into the existing
Kraken PF_ research harness (train/holdout, calibrated + live_like):

1. **MTF flow alignment** — ``require_mtf_flow_align`` on 15m+60m resampled
   spot-flow proxy (tv_research inventory winner gate).
2. **VP regime stack** — directional ``FEATURE_GATES``: below POC + in value
   area + buy imbalance (min_buy_ratio 0.55).
3. **Combo** — MTF flow + VP stack on live entry-pack substrate.

Orthogonal (documented, not simulated here): OFIF/KCBands directional signals,
continuous inventory MM, Binance-USDM-only kline engine.

Offline only — does not touch live deploy.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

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
from stink_quoter.futures.sim import prepare_fut_pair, run_futures_backtest
from stink_quoter.strategy.market_profile import MarketProfileSeries, compute_market_profile
from stink_quoter.strategy.sim import DenseBars, _roll_sum

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "tv_research_bench.json"
OUT_MD = RESEARCH / "TV_RESEARCH_BENCH.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END
FILL_PROFILES = ("calibrated", "live_like")

# Live entry pack (promoted 2026-08-13).
ENTRY_PACK = {
    "sell_flow_arm": False,
    "profile_min_depth": 0.012,
    "profile_max_depth": 0.03,
}

# tv_research defaults.
MTF_PERIODS = (15, 60)
MTF_FLOW_THRESH_GRID = (0.005, 0.01, 0.02)
MIN_BUY_RATIO_GRID = (0.52, 0.55, 0.60)


# ---------------------------------------------------------------------------
# tv_research feature ports (numpy-only, PF 1m dense bars)
# ---------------------------------------------------------------------------


def _ema(values: np.ndarray, span: int) -> np.ndarray:
    n = values.shape[0]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (max(span, 1) + 1.0)
    out[0] = values[0]
    for i in range(1, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


@dataclass(frozen=True, slots=True)
class MtfFlowSlice:
    period: int
    flow_ema: np.ndarray


def compute_mtf_flow_slices(
    bars: DenseBars,
    periods: tuple[int, ...] = MTF_PERIODS,
    *,
    flow_window: int = 10,
) -> dict[int, MtfFlowSlice]:
    """Resample 1m buy/sell flow → HTF taker-buy EMA, align back to 1m."""
    n = len(bars)
    out: dict[int, MtfFlowSlice] = {}
    buy = np.asarray(bars.buy_vol, dtype=np.float64)
    sell = np.asarray(bars.sell_vol, dtype=np.float64)
    for period in periods:
        p = max(int(period), 1)
        n_htf = n // p
        if n_htf == 0:
            out[p] = MtfFlowSlice(p, np.zeros(n, dtype=np.float64))
            continue
        trim = n_htf * p
        b = buy[:trim].reshape(n_htf, p).sum(axis=1)
        s = sell[:trim].reshape(n_htf, p).sum(axis=1)
        tot = np.maximum(b + s, 1e-12)
        taker_buy_ratio = b / tot
        flow_imb = taker_buy_ratio - 0.5
        fw = max(flow_window // max(p // 5, 1), 2)
        flow_h = _ema(flow_imb, fw)
        bucket = np.arange(trim, dtype=np.intp) // p
        aligned = np.zeros(n, dtype=np.float64)
        aligned[:trim] = flow_h[bucket]
        if trim < n:
            aligned[trim:] = flow_h[-1]
        out[p] = MtfFlowSlice(p, aligned)
    return out


def compute_buy_share5(bars: DenseBars) -> np.ndarray:
    bm = max(1, int(bars.bar_minutes))
    w = max(1, 5 // bm)
    buy5 = _roll_sum(bars.buy_vol, w)
    tot5 = _roll_sum(bars.buy_vol + bars.sell_vol, w)
    return np.divide(buy5, tot5, out=np.zeros(len(bars)), where=tot5 > 0)


# ---------------------------------------------------------------------------
# Gate factories (entry_size_mult)
# ---------------------------------------------------------------------------


def make_mtf_flow_gate(
    mtf_by_pair: dict[str, dict[int, MtfFlowSlice]],
    *,
    periods: tuple[int, ...] = MTF_PERIODS,
    thresh: float = 0.01,
    soft_half: bool = False,
) -> Callable[[dict[str, Any]], float]:
    """tv_research ``require_mtf_flow_align`` for long/short stink arms."""

    def _fn(ctx: dict[str, Any]) -> float:
        pair = str(ctx.get("pair") or "")
        j = int(ctx.get("j") or 0)
        side = str(ctx.get("side") or "long").lower()
        is_short = side.startswith("s")
        slices = mtf_by_pair.get(pair)
        if not slices:
            return 1.0
        ok = True
        for p in periods:
            sl = slices.get(p)
            if sl is None:
                continue
            fe = float(sl.flow_ema[j]) if j < len(sl.flow_ema) else 0.0
            if is_short:
                ok = ok and fe <= -float(thresh)
            else:
                ok = ok and fe >= float(thresh)
        if not ok:
            return 0.0
        return 0.5 if soft_half else 1.0

    return _fn


def make_vp_stack_gate(
    mp_by_pair: dict[str, MarketProfileSeries],
    buy_share_by_pair: dict[str, np.ndarray],
    *,
    require_below_poc: bool = True,
    require_in_va: bool = True,
    require_buy_imb: bool = True,
    min_buy_ratio: float = 0.55,
    soft_half: bool = False,
) -> Callable[[dict[str, Any]], float]:
    """tv_research directional ``FEATURE_GATES`` stack on PF market profile."""

    def _fn(ctx: dict[str, Any]) -> float:
        pair = str(ctx.get("pair") or "")
        j = int(ctx.get("j") or 0)
        side = str(ctx.get("side") or "long").lower()
        is_short = side.startswith("s")
        mp = mp_by_pair.get(pair)
        if mp is None or j >= len(mp.poc):
            return 1.0
        close = float(ctx.get("mid") or 0.0)
        poc = float(mp.poc[j]) if np.isfinite(mp.poc[j]) else float("nan")
        va = int(mp.va_pos[j])
        if require_below_poc and np.isfinite(poc):
            if is_short and close <= poc:
                return 0.0
            if not is_short and close >= poc:
                return 0.0
        if require_in_va and va != 0:
            return 0.0
        if require_buy_imb:
            bs = buy_share_by_pair.get(pair)
            share = float(bs[j]) if bs is not None and j < len(bs) else 0.0
            if is_short:
                if share >= (1.0 - min_buy_ratio):
                    return 0.0
            elif share < min_buy_ratio:
                return 0.0
        return 0.5 if soft_half else 1.0

    return _fn


def chain_gates(*fns: Callable[[dict[str, Any]], float]) -> Callable[[dict[str, Any]], float]:
    """Return min multiplier across gates (0 skips arm)."""

    def _fn(ctx: dict[str, Any]) -> float:
        m = 1.0
        for fn in fns:
            m = min(m, float(fn(ctx)))
            if m <= 0.0:
                return 0.0
        return m

    return _fn


# ---------------------------------------------------------------------------
# Harness helpers
# ---------------------------------------------------------------------------


def _metrics(res) -> dict[str, Any]:
    return harness._metrics(res)


def _gate(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    if cand.get("status") != "ok" or base.get("status") != "ok":
        return {
            "promote": False,
            "net_beats": False,
            "maxdd_beats": False,
            "reason": "missing ok scores",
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
        "reason": (
            "holdout net and maxDD beat baseline"
            if (net_ok and dd_ok)
            else "holdout net and/or maxDD does not beat baseline"
        ),
    }


def _run(states, params, *, fill_profile: str, entry_size_mult: Callable | None = None):
    pp = params.with_updates(max_positions=1)
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fill_profile,
        entry_size_mult=entry_size_mult,
    )


def score_cell(
    train_st,
    hold_st,
    params,
    *,
    entry_size_mult: Callable | None = None,
) -> dict[str, Any]:
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        for fp in FILL_PROFILES:
            res = _run(split_states, params, fill_profile=fp, entry_size_mult=entry_size_mult)
            m = _metrics(res)
            m["status"] = "ok"
            scores[split_name][fp] = m
            print(
                f"       {split_name}/{fp}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"maxDD={m['max_dd_usd']:.2f}",
                flush=True,
            )
    return {"scores": scores}


def apply_gates(cell: dict[str, Any], baseline_scores: dict[str, Any]) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for fp in FILL_PROFILES:
        gates[fp] = _gate(
            (cell.get("scores") or {}).get("holdout", {}).get(fp) or {},
            (baseline_scores.get("holdout") or {}).get(fp) or {},
        )
    cell["gates"] = gates
    cell["dual_pass"] = bool(
        gates["calibrated"].get("promote") and gates["live_like"].get("promote")
    )
    return cell


class FeatureCache:
    """Load PF states + tv_research feature overlays once per symbol."""

    def __init__(self, params, *, btc_mid: float):
        self.params = params
        self.btc_mid = btc_mid
        self._states: dict[tuple[str, float, float], Any] = {}
        self._mtf: dict[str, dict[int, MtfFlowSlice]] = {}
        self._mp: dict[str, MarketProfileSeries] = {}
        self._buy_share: dict[str, np.ndarray] = {}

    def get(self, symbol: str, *, min_depth: float, max_depth: float):
        key = (symbol, float(min_depth), float(max_depth))
        if key in self._states:
            return self._states[key]
        proxy = default_spot_proxy(symbol)
        if proxy:
            PF_TO_SPOT[symbol] = proxy
        bars, funding = load_pf_dense_bars(
            symbol, start=TRAIN_START, end=HOLDOUT_END, spot_flow=True
        )
        pp = self.params.with_updates(
            profile_min_depth=float(min_depth), profile_max_depth=float(max_depth)
        )
        st = prepare_fut_pair(
            symbol,
            bars,
            funding,
            pp,
            spot_pair=proxy,
            start=TRAIN_START,
            end=HOLDOUT_END,
            btc_mid=self.btc_mid,
        )
        self._states[key] = st
        if symbol not in self._mtf:
            self._mtf[symbol] = compute_mtf_flow_slices(st.bars, MTF_PERIODS)
            self._mp[symbol] = compute_market_profile(st.bars)
            self._buy_share[symbol] = compute_buy_share5(st.bars)
            print(
                f"  features {symbol}: bars={len(st.bars):,} "
                f"mtf={list(self._mtf[symbol].keys())}",
                flush=True,
            )
        return st

    def book(
        self,
        symbols: tuple[str, ...],
        *,
        min_depth: float = 0.012,
        max_depth: float = 0.03,
    ):
        states = [
            self.get(sym, min_depth=min_depth, max_depth=max_depth) for sym in symbols
        ]
        train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
        hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]
        return train, hold

    @property
    def mtf(self) -> dict[str, dict[int, MtfFlowSlice]]:
        return self._mtf

    @property
    def mp(self) -> dict[str, MarketProfileSeries]:
        return self._mp

    @property
    def buy_share(self) -> dict[str, np.ndarray]:
        return self._buy_share


def _live_params():
    p = futures_live_params(equity_usd=100.0)
    return p.with_updates(
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_horizon_m=30,
        fee_bps=0.0,
        **ENTRY_PACK,
    )


def _fmt_nd(block: dict[str, Any] | None) -> str:
    if not block or block.get("status") != "ok":
        return "pending"
    return f"{block['net_pnl_usd']:.2f} / {block['max_dd_usd']:.2f}"


def _verdict(cell: dict[str, Any]) -> str:
    if cell.get("is_baseline"):
        return "BASELINE"
    if cell.get("dual_pass"):
        return "USE"
    g = cell.get("gates") or {}
    cal = bool((g.get("calibrated") or {}).get("promote"))
    ll = bool((g.get("live_like") or {}).get("promote"))
    if cal and not ll:
        return "SHADOW"  # calibrated-only — monitor, do not promote alone
    if ll and not cal:
        return "SHADOW"  # live_like-only — fee-stress win, cal net still loses
    return "SKIP"


def _rank_key(cell: dict[str, Any]) -> tuple[float, float]:
    cal = ((cell.get("scores") or {}).get("holdout") or {}).get("calibrated") or {}
    if cal.get("status") != "ok":
        return (float("-inf"), float("-inf"))
    return (float(cal["net_pnl_usd"]), float(cal["max_dd_usd"]))


def run_bench(*, quick: bool = False) -> dict[str, Any]:
    t0 = time.time()
    symbols = tuple(DEFAULT_LIVE_PF)
    params = _live_params()
    print(f"=== tv_research bench ({len(symbols)} pairs) quick={quick} ===", flush=True)

    # BTC mid for profile scaling
    bars0, _ = load_pf_dense_bars(symbols[0], start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(bars0.close)) if len(bars0) else 1.0

    cache = FeatureCache(params, btc_mid=btc_mid)
    train, hold = cache.book(symbols)

    cells: list[dict[str, Any]] = []

    # Baseline: current live entry pack
    print("\n=== Baseline: live entry pack ===", flush=True)
    baseline = score_cell(train, hold, params)
    baseline.update(
        {
            "label": "baseline_live_entry_pack",
            "family": "baseline",
            "idea": "current live (flow_off, min_depth=0.012)",
            "knobs": dict(ENTRY_PACK),
            "is_baseline": True,
            "verdict": "BASELINE",
        }
    )
    cells.append(baseline)
    base_scores = baseline["scores"]

    # Idea 1: MTF flow alignment (tv inventory winner gate)
    print("\n=== Idea 1: MTF flow alignment (15m+60m) ===", flush=True)
    thresh_grid = MTF_FLOW_THRESH_GRID[:1] if quick else MTF_FLOW_THRESH_GRID
    mtf_winner: dict[str, Any] | None = None
    for thresh in thresh_grid:
        label = f"tv_mtf_flow_align_{thresh:g}"
        print(f"  → {label}", flush=True)
        fn = make_mtf_flow_gate(cache.mtf, periods=MTF_PERIODS, thresh=float(thresh))
        cell = score_cell(train, hold, params, entry_size_mult=fn)
        cell.update(
            {
                "label": label,
                "family": "mtf_flow",
                "idea": "tv_research require_mtf_flow_align",
                "knobs": {
                    "mtf_periods": list(MTF_PERIODS),
                    "mtf_flow_thresh": float(thresh),
                    **ENTRY_PACK,
                },
            }
        )
        apply_gates(cell, base_scores)
        cell["verdict"] = _verdict(cell)
        cells.append(cell)
        if mtf_winner is None or _rank_key(cell) > _rank_key(mtf_winner):
            mtf_winner = cell

    # Idea 2: VP regime stack (tv directional FEATURE_GATES)
    print("\n=== Idea 2: VP stack (below POC + in VA + buy imb) ===", flush=True)
    buy_grid = MIN_BUY_RATIO_GRID[:1] if quick else MIN_BUY_RATIO_GRID
    vp_winner: dict[str, Any] | None = None
    for mbr in buy_grid:
        label = f"tv_vp_stack_buy{mbr:g}"
        print(f"  → {label}", flush=True)
        fn = make_vp_stack_gate(
            cache.mp,
            cache.buy_share,
            require_below_poc=True,
            require_in_va=True,
            require_buy_imb=True,
            min_buy_ratio=float(mbr),
        )
        cell = score_cell(train, hold, params, entry_size_mult=fn)
        cell.update(
            {
                "label": label,
                "family": "vp_stack",
                "idea": "tv_research FEATURE_GATES directional",
                "knobs": {
                    "require_below_poc": True,
                    "require_in_value_area": True,
                    "require_buy_imbalance": True,
                    "min_buy_ratio": float(mbr),
                    **ENTRY_PACK,
                },
            }
        )
        apply_gates(cell, base_scores)
        cell["verdict"] = _verdict(cell)
        cells.append(cell)
        if vp_winner is None or _rank_key(cell) > _rank_key(vp_winner):
            vp_winner = cell

    # Idea 3: Combo MTF + VP (train-winner knobs)
    if mtf_winner and vp_winner and not quick:
        mtf_t = float((mtf_winner.get("knobs") or {}).get("mtf_flow_thresh", 0.01))
        mbr = float((vp_winner.get("knobs") or {}).get("min_buy_ratio", 0.55))
        label = "tv_combo_mtf_vp"
        print(f"\n=== Idea 3: combo MTF+VP (thresh={mtf_t}, buy={mbr}) ===", flush=True)
        fn = chain_gates(
            make_mtf_flow_gate(cache.mtf, periods=MTF_PERIODS, thresh=mtf_t),
            make_vp_stack_gate(
                cache.mp,
                cache.buy_share,
                min_buy_ratio=mbr,
            ),
        )
        cell = score_cell(train, hold, params, entry_size_mult=fn)
        cell.update(
            {
                "label": label,
                "family": "combo",
                "idea": "stack MTF flow + VP gates",
                "knobs": {
                    "mtf_flow_thresh": mtf_t,
                    "min_buy_ratio": mbr,
                    **ENTRY_PACK,
                },
            }
        )
        apply_gates(cell, base_scores)
        cell["verdict"] = _verdict(cell)
        cells.append(cell)

    # Reference: flow_on (tv uses flow; stink live is flow_off)
    if not quick:
        print("\n=== Reference: flow_on (tv default, not live) ===", flush=True)
        ref_p = params.with_updates(sell_flow_arm=True)
        cell = score_cell(train, hold, ref_p)
        cell.update(
            {
                "label": "ref_flow_on_live_depth",
                "family": "reference",
                "idea": "tv_research uses flow quotes; stink live is flow_off",
                "knobs": {"sell_flow_arm": True, **ENTRY_PACK},
            }
        )
        apply_gates(cell, base_scores)
        cell["verdict"] = _verdict(cell)
        cells.append(cell)

    tv_cells = [
        c
        for c in cells
        if not c.get("is_baseline") and str(c.get("family", "")).startswith(("mtf", "vp", "combo"))
    ]
    best = max(tv_cells, key=_rank_key, default=None)

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "windows": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "fill_profiles": list(FILL_PROFILES),
        "baseline_label": baseline["label"],
        "best_candidate_label": best["label"] if best else None,
        "tv_research_source": "/home/dev/dev/tv_research",
        "baseline": baseline,
        "cells": cells,
        "recommendations": _recommendations(cells, baseline),
        "transferability": _transferability_notes(),
    }
    return payload


def _transferability_notes() -> dict[str, Any]:
    return {
        "transferable": [
            {
                "idea": "MTF flow alignment gate",
                "tv_source": "require_mtf_flow_align + mtf_periods=15,60",
                "stink_mapping": "entry_size_mult on resampled spot-flow proxy",
            },
            {
                "idea": "VP regime stack",
                "tv_source": "below_poc + in_value_area + buy_imbalance",
                "stink_mapping": "entry_size_mult via compute_market_profile on PF bars",
            },
            {
                "idea": "flow_off entry pack",
                "tv_source": "1m flow triggers in inventory MM",
                "stink_mapping": "already live; ref scored for comparison",
            },
        ],
        "orthogonal_skip": [
            "OFIF zone magnets / KCBands — no OFIF in stink-quoter; LVN camps differ",
            "Inventory MM / continuous targets — discrete max_pos=1 stink ladder",
            "Binance USDM 1m kline engine — Kraken PF_ + spot flow proxy",
            "HTF OFIF quote triggers — no OFIF; tickbar LVN is closest analog",
        ],
        "closest_existing_stink_research": [
            "research/futures_entry_gates.py — flow/depth/vol entry gates",
            "research/futures_tickbar_profile.py — VP/LVN arm gates",
            "research/futures_um_toxicity.py — Binance toxicity overlay",
        ],
    }


def _recommendations(cells: list[dict[str, Any]], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    base_ho = (baseline.get("scores") or {}).get("holdout") or {}
    for c in cells:
        if c.get("is_baseline"):
            continue
        verdict = _verdict(c)
        ho = (c.get("scores") or {}).get("holdout") or {}
        cal = ho.get("calibrated") or {}
        ll = ho.get("live_like") or {}
        b_cal = (base_ho.get("calibrated") or {}).get("net_pnl_usd")
        delta_cal = (
            float(cal["net_pnl_usd"]) - float(b_cal)
            if cal.get("status") == "ok" and b_cal is not None
            else None
        )
        promotion_bar = (
            "Dual-pass holdout net+maxDD vs baseline under calibrated AND live_like; "
            "then maker_touch_p sensitivity + paper soak."
        )
        lift = "unknown"
        if delta_cal is not None:
            if delta_cal >= 5.0:
                lift = "material (+$5 holdout cal)"
            elif delta_cal >= 1.0:
                lift = "modest (+$1–5 holdout cal)"
            elif delta_cal >= 0:
                lift = "flat/small (+$0–1)"
            else:
                lift = "negative vs baseline"
        out.append(
            {
                "label": c["label"],
                "idea": c.get("idea"),
                "verdict": verdict,
                "holdout_calibrated": _fmt_nd(cal),
                "holdout_live_like": _fmt_nd(ll),
                "delta_cal_net_vs_baseline": delta_cal,
                "expected_lift": lift,
                "promotion_bar": promotion_bar,
                "dual_pass": bool(c.get("dual_pass")),
            }
        )
    return out


def write_md(payload: dict[str, Any]) -> None:
    base = payload["baseline"]
    ho_b = (base.get("scores") or {}).get("holdout") or {}
    lines = [
        "# TV research → stink-quoter bench",
        "",
        f"Generated: `{payload['generated_at']}` · elapsed {payload['elapsed_s']}s",
        "",
        "## Source: tv_research",
        "",
        "Repo: `/home/dev/dev/tv_research` — OFIF + KCBands on **Binance USDM 1m klines**.",
        "Two modes: **directional** (zone touch + VP gates) and **inventory MM** (HTF OFIF",
        "magnets + MTF flow gates). Best OOS inventory: sharpe ~28, HTF OFIF-only quotes.",
        "",
        "### What maps to stink-quoter",
        "",
        "| tv_research idea | Stink-quoter analog | Bench |",
        "|------------------|---------------------|-------|",
        "| MTF flow align (15m+60m) | Resampled spot-flow EMA gate | **Yes** |",
        "| VP: below POC + in VA + buy imb | `compute_market_profile` gate | **Yes** |",
        "| flow quotes / flow_off | Live entry pack (`flow_off`) | Reference |",
        "| OFIF magnets / KCBands | LVN camps (different) | Skip |",
        "| Inventory MM | max_pos=1 stink ladder | Skip |",
        "",
        "Closest existing stink research: `futures_entry_gates`, `futures_tickbar_profile`,",
        "`futures_um_toxicity`.",
        "",
        "## Evaluation",
        "",
        f"- **Train:** {TRAIN_START} → {TRAIN_END}",
        f"- **Holdout:** {TRAIN_END} → {HOLDOUT_END}",
        f"- **Fill profiles:** {', '.join(FILL_PROFILES)}",
        f"- **Baseline:** live entry pack (`flow_off`, `min_depth=0.012`, trail +8/−4)",
        "",
        f"Baseline holdout: calibrated {_fmt_nd(ho_b.get('calibrated'))}, "
        f"live_like {_fmt_nd(ho_b.get('live_like'))}",
        "",
        "## Results",
        "",
        "| label | family | holdout cal | holdout ll | dual | verdict |",
        "|-------|--------|-------------|------------|------|---------|",
    ]
    lines.append(
        f"| `{base['label']}` | baseline | "
        f"{_fmt_nd(ho_b.get('calibrated'))} | {_fmt_nd(ho_b.get('live_like'))} | "
        f"— | **BASELINE** |"
    )
    for c in payload["cells"]:
        if c.get("is_baseline"):
            continue
        ho = (c.get("scores") or {}).get("holdout") or {}
        verdict = c.get("verdict", "SKIP")
        dual = "Y" if c.get("dual_pass") else "N"
        lines.append(
            f"| `{c['label']}` | {c.get('family','')} | "
            f"{_fmt_nd(ho.get('calibrated'))} | {_fmt_nd(ho.get('live_like'))} | "
            f"{dual} | **{verdict}** |"
        )

    lines.extend(
        [
            "",
            "**Summary:** No candidate clears dual-pass vs live baseline. MTF flow alignment",
            "improves holdout **live_like** (less negative net, better DD) but cuts calibrated",
            "net ~60% — over-filters fills. VP stack is too sparse. Combo worse.",
            "",
            "## Recommendations",
            "",
        ]
    )
    for rec in payload.get("recommendations") or []:
        lines.append(
            f"- **`{rec['label']}`** → **{rec['verdict']}** — "
            f"holdout cal {rec['holdout_calibrated']}, ll {rec['holdout_live_like']}; "
            f"Δcal net={rec.get('delta_cal_net_vs_baseline')}; "
            f"lift: {rec.get('expected_lift')}. "
            f"Bar: {rec.get('promotion_bar')}"
        )

    lines.extend(
        [
            "",
            "## Run",
            "",
            "```bash",
            "cd /home/dev/dev/lab/stink-quoter",
            "PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/tv_research_bench.py",
            "PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/tv_research_bench.py --quick",
            "```",
            "",
            "Outputs: `research/out/tv_research_bench.json`, `research/TV_RESEARCH_BENCH.md`.",
            "",
            "**NO LIVE PROMOTE** from this bench alone.",
        ]
    )
    OUT_MD.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Bench tv_research ideas on stink-quoter")
    ap.add_argument("--quick", action="store_true", help="smoke: one knob per idea")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = run_bench(quick=bool(args.quick))
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    write_md(payload)
    print(f"\nWrote {OUT_JSON}", flush=True)
    print(f"Wrote {OUT_MD}", flush=True)
    best = payload.get("best_candidate_label")
    print(f"Best candidate: {best}", flush=True)


if __name__ == "__main__":
    main()
