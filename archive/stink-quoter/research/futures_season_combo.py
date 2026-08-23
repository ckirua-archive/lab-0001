#!/usr/bin/env python3
"""Season 2026Q1 combo: stack compatible knobs, train-select, holdout-score.

Combines prior ideas (entry gates, mild EV, scale-in, tick VA, light exits,
VA-mid family, capped inventory skew) into one coherent campaign.

Always scores calibrated + live_like. Offline only — NO LIVE PROMOTE unless
holdout dual-clears: calibrated healthy AND live_like clearly better
(ideally live_like ≥ 0) vs live baseline.

Windows: train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01
Baseline: live10, trail +8/−4, exit 30m, depth [0.01,0.03], flow on, max_pos=1, $100
"""

from __future__ import annotations

import argparse
import json
import os
import time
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
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import (
    FutPairState,
    ScaleInPolicy,
    prepare_fut_pair,
    resolve_fill_profile,
    run_futures_backtest,
)
from stink_quoter.data.binance_vision import pf_binance_symbol
from stink_quoter.strategy.market_profile import mp_arm_ok
from stink_quoter.strategy.tickbar_profile import (
    compute_tickbar_market_profile,
    map_profile_asof,
)
from stink_quoter.strategy.va_mid_exit import (
    compute_va_line_limits,
    mid_target_series,
)

import futures_ev_skip as ev
import futures_research_loop as harness
import futures_tickbar_profile as tbp

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_season_combo.json"
OUT_EQUITY = OUT_DIR / "futures_season_combo_equity.npz"
OUT_MD = RESEARCH / "FUTURES_SEASON_COMBO.md"
OUT_NB = RESEARCH / "notebooks" / "futures_season_combo.ipynb"
PROMOTION_MD = RESEARCH / "FUTURES_PROMOTION_DECISION.md"

SEASON_ID = "season_2026q1_combo"
TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

FILL_FPS = ("calibrated", "live_like")
SENSITIVITY_P = (0.5, 0.7, 0.9)
TICK_N = 300

ENTRY_PACK = {
    "profile_min_depth": 0.012,
    "profile_max_depth": 0.03,
    "sell_flow_arm": False,
}

# Dual-clear promote: cal must beat baseline; ll clearly better AND ideally ≥0.
CAL_REGRESS_TOL = 0.0  # calibrated must not regress for promote
LL_CLEAR_DELTA = 2.0  # live_like must improve by ≥$2 vs baseline
LL_POS_TARGET = 0.0
# Paper-worthy: dual-pass both fills (beat baseline net+DD) even if ll still <0.
PAPER_LL_NEAR = -5.0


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
    entry_size_mult: Callable | None = None,
    scale_in: ScaleInPolicy | None = None,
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
        entry_size_mult=entry_size_mult,
        scale_in=scale_in,
    )


def _gate(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    return ev._gate(cand, base)


def _fmt_nd(block: dict[str, Any] | None) -> str:
    return ev._fmt_nd(block)


def _yn(ok: bool) -> str:
    return "Y" if ok else "N"


class BookCache:
    """Prepared FutPairState by (min_depth, max_depth)."""

    def __init__(self, params, *, btc_mid: float):
        self.params = params
        self.btc_mid = btc_mid
        self._cache: dict[tuple[str, float, float], Any] = {}
        self._mp: dict[str, Any] = {}
        self._timing: dict[str, float] = {}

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

    def mp(self, symbol: str, *, tick_n: int = TICK_N):
        """Tick-bar MP causally asof-mapped onto the PF_ 1m clock."""
        if symbol in self._mp:
            return self._mp[symbol]
        t0 = time.time()
        st = self.get(symbol, min_depth=0.01, max_depth=0.03)
        bn = pf_binance_symbol(symbol)
        tb = tbp.load_or_build_tickbars(bn, tick_n)
        mp_tick = compute_tickbar_market_profile(tb)
        mp = map_profile_asof(mp_tick, tb.end_ts, st.bars.ts.astype(np.float64))
        self._timing[symbol] = time.time() - t0
        self._mp[symbol] = mp
        return mp

    def book(
        self,
        symbols: tuple[str, ...],
        *,
        min_depth: float = 0.01,
        max_depth: float = 0.03,
    ):
        states = [
            self.get(sym, min_depth=float(min_depth), max_depth=float(max_depth))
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
    entry_size_mult: Callable | None = None,
    scale_in: ScaleInPolicy | None = None,
    max_pos: int | None = None,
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
                    entry_size_mult=entry_size_mult,
                    scale_in=scale_in,
                    max_pos=max_pos,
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
        g = _gate(scores.get("holdout", {}).get(fp) or {}, baseline_scores.get("holdout", {}).get(fp) or {})
        gates[fp] = g
    cell["gates"] = gates
    cell["dual_pass"] = bool(
        gates.get("calibrated", {}).get("promote") and gates.get("live_like", {}).get("promote")
    )
    ll = scores.get("holdout", {}).get("live_like") or {}
    cell["ll_positive"] = bool(ll.get("status") == "ok" and float(ll.get("net_pnl_usd") or -1e9) >= LL_POS_TARGET)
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


def _make_scale(
    start: float = 0.4,
    add: float = 0.6,
    confirm: str = "not_underwater",
    *,
    min_bars: int = 1,
    uw: float = 4.0,
) -> ScaleInPolicy:
    return ScaleInPolicy(
        start_frac=float(start),
        add_frac=float(add),
        max_frac=1.0,
        confirm=str(confirm),
        min_bars=int(min_bars),
        underwater_bps=float(uw),
        require_touch=True,
    )


def _make_va_gate_fn(mp_by_pair: dict[str, Any], rule: str, z_min: float = 1.0):
    def fn(ctx: dict[str, Any]) -> float:
        pair = str(ctx.get("pair") or "")
        j = int(ctx.get("j") or 0)
        side = str(ctx.get("side") or "long")
        mp = mp_by_pair.get(pair)
        if mp is None:
            return 1.0
        ok = mp_arm_ok(mp, j, side=side, rule=rule, z_min=z_min)
        return 1.0 if ok else 0.0

    return fn


def _combine_mults(*fns: Callable | None) -> Callable | None:
    active = [f for f in fns if f is not None]
    if not active:
        return None

    def _fn(ctx: dict[str, Any]) -> float:
        m = 1.0
        for f in active:
            try:
                m *= float(f(ctx))
            except Exception:
                return 0.0
            if m <= 0.0:
                return 0.0
        return float(m)

    return _fn


def _apply_params(base, knobs: dict[str, Any]):
    overlays = {
        k: v
        for k, v in knobs.items()
        if k
        in (
            "profile_min_depth",
            "profile_max_depth",
            "sell_flow_arm",
            "exit_horizon_m",
            "exit_trail_activate_bps",
            "exit_trail_bps",
            "exit_mode",
            "max_notional",
            "max_loss_usd",
            "max_positions",
            "sell_share_5m_min",
            "sell_vol_ratio_min",
        )
    }
    return base.with_updates(**overlays) if overlays else base


def _va_mid_states(cache: BookCache, symbols: tuple[str, ...], params, *, mid_kind: str = "va_mid"):
    """VA-make / mid-exit alternate family (macro VA mid take)."""
    train_out = []
    hold_out = []
    for sym in symbols:
        st = cache.get(sym, min_depth=0.01, max_depth=0.03)
        mp = cache.mp(sym)
        close = np.asarray(st.bars.close, dtype=np.float64)
        long_lim, short_lim = compute_va_line_limits(
            close,
            mp,
            va_source="macro",
            one_sided=False,
            max_depth=0.08,
            min_depth=0.0,
            ref_high=st.feat_long.ref_high,
            ref_low=st.ref_low,
        )
        mid = mid_target_series(mp, mid_kind=mid_kind, va_source="macro")
        tp_long = np.where(np.isfinite(mid) & (mid > close), mid, np.nan)
        tp_short = np.where(np.isfinite(mid) & (mid < close), mid, np.nan)
        st2 = FutPairState(
            pair=st.pair,
            bars=st.bars,
            feat_long=st.feat_long,
            feat_short=st.feat_short,
            long_limits=long_lim,
            short_limits=short_lim,
            ts_index=st.ts_index,
            funding=st.funding,
            ref_low=st.ref_low,
            exit_tp_long=tp_long,
            exit_tp_short=tp_short,
        )
        train_out.append(slice_fut_pair(st2, TRAIN_START, TRAIN_END))
        hold_out.append(slice_fut_pair(st2, TRAIN_END, HOLDOUT_END))
    pp = params.with_updates(
        exit_mode="trail_from_tp",
        exit_horizon_m=90,
        exit_trail_bps=4.0,
        sell_flow_arm=False,
        # Keep valid profile depth band on params (limits already baked into state).
        profile_min_depth=0.01,
        profile_max_depth=0.08,
    )
    return train_out, hold_out, pp


def _inv_skew_states(cache: BookCache, symbols, params, *, min_depth: float, max_depth: float):
    train, hold = cache.book(symbols, min_depth=min_depth, max_depth=max_depth)
    for st in (*train, *hold):
        st.inv_skew = True
    pp = params.with_updates(
        profile_min_depth=min_depth,
        profile_max_depth=max_depth,
        max_notional=20.0,
        max_loss_usd=0.5,
        max_positions=1,
    )
    return train, hold, pp


def run_experiment(*, quick: bool = False) -> dict[str, Any]:
    t0 = time.time()
    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    print(f"=== {SEASON_ID} ===", flush=True)
    print(f"  windows {TRAIN_START}→{TRAIN_END} / {TRAIN_END}→{HOLDOUT_END}", flush=True)
    bars0, _ = load_pf_dense_bars(symbols[0], start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(bars0.close))
    cache = BookCache(params, btc_mid=btc_mid)

    # Warm tick-bar MP (used by VA gate / VA-mid family).
    if not quick:
        print("=== Warm tick-bar MP cache ===", flush=True)
        for sym in symbols:
            cache.mp(sym)
            print(f"  {sym}: {cache._timing.get(sym, 0):.1f}s", flush=True)

    train0, hold0 = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    print("=== Baseline live twin ===", flush=True)
    baseline_scores = score_cell(train0, hold0, params, save_equity=True)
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
        },
        "scores": baseline_scores,
        "is_baseline": True,
    }
    annotate_gates(baseline, baseline_scores)
    cells: list[dict[str, Any]] = [baseline]

    # --- Fit mild EV on entry-pack substrate (train live_like fills) ---
    print("=== Fit mild EV on entry-pack ===", flush=True)
    ep = params.with_updates(**ENTRY_PACK)
    train_ep, hold_ep = cache.book(
        symbols,
        min_depth=float(ENTRY_PACK["profile_min_depth"]),
        max_depth=float(ENTRY_PACK["profile_max_depth"]),
    )
    res_ll = _run(train_ep, ep, fill_profile="live_like")
    delay = int(resolve_fill_profile("live_like").arm_delay_bars)
    rows = ev.harvest_fill_features(res_ll, train_ep, arm_delay_bars=delay)
    model = ev.fit_ridge_ev(rows)
    scores = np.asarray([model.score_row(r) for r in rows], dtype=np.float64)
    # Gentler thresholds than prior skip_q=0.5 crusher.
    q20 = float(np.quantile(scores, 0.20)) if len(scores) else -0.05
    q30 = float(np.quantile(scores, 0.30)) if len(scores) else -0.02
    q40 = float(np.quantile(scores, 0.40)) if len(scores) else 0.0
    thr_neg05 = -0.05
    print(
        f"  harvested {len(rows)} fills; q20={q20:.4f} q30={q30:.4f} q40={q40:.4f}",
        flush=True,
    )

    def _ev_fn(mode: str, skip_thr: float, half_thr: float | None = None):
        return ev.make_mult_fn(model, skip_thr=skip_thr, half_thr=half_thr, mode=mode)

    # MP map for VA gates (entry-pack depth).
    mp_map = {sym: cache.mp(sym) for sym in symbols} if not quick else {}

    # ========== PASS 1: screen families ==========
    print("=== Pass 1: screen families ===", flush=True)
    pass1_specs: list[dict[str, Any]] = [
        {
            "label": "entry_pack",
            "family": "entry",
            "knobs": dict(ENTRY_PACK),
            "book": "entry",
        },
        {
            "label": "scale_in_0.4_not_uw",
            "family": "scale_in",
            "knobs": {"scale_start": 0.4, "scale_confirm": "not_underwater"},
            "scale": _make_scale(0.4, 0.6, "not_underwater"),
            "book": "base",
        },
        {
            "label": "scale_in_0.5_flow",
            "family": "scale_in",
            "knobs": {"scale_start": 0.5, "scale_confirm": "flow"},
            "scale": _make_scale(0.5, 0.5, "flow"),
            "book": "base",
        },
        {
            "label": "scale_in_0.4_flow_not_uw",
            "family": "scale_in",
            "knobs": {"scale_start": 0.4, "scale_confirm": "flow_and_not_uw"},
            "scale": _make_scale(0.4, 0.6, "flow_and_not_uw"),
            "book": "base",
        },
        {
            "label": "entry_scale_0.4_not_uw",
            "family": "entry_scale",
            "knobs": {**ENTRY_PACK, "scale_start": 0.4, "scale_confirm": "not_underwater"},
            "scale": _make_scale(0.4, 0.6, "not_underwater"),
            "book": "entry",
        },
        {
            "label": "entry_scale_0.4_flow_not_uw",
            "family": "entry_scale",
            "knobs": {**ENTRY_PACK, "scale_start": 0.4, "scale_confirm": "flow_and_not_uw"},
            "scale": _make_scale(0.4, 0.6, "flow_and_not_uw"),
            "book": "entry",
        },
        {
            "label": "mild_ev_half_q30",
            "family": "mild_ev",
            "knobs": {**ENTRY_PACK, "ev_mode": "half", "half_q": 0.30, "half_thr": q30},
            "mult": _ev_fn("half", q30, q30),
            "book": "entry",
        },
        {
            "label": "mild_ev_half_q40",
            "family": "mild_ev",
            "knobs": {**ENTRY_PACK, "ev_mode": "half", "half_q": 0.40, "half_thr": q40},
            "mult": _ev_fn("half", q40, q40),
            "book": "entry",
        },
        {
            "label": "mild_ev_skip_q20",
            "family": "mild_ev",
            "knobs": {**ENTRY_PACK, "ev_mode": "skip", "skip_q": 0.20, "skip_thr": q20},
            "mult": _ev_fn("skip", q20, None),
            "book": "entry",
        },
        {
            "label": "mild_ev_skip_neg05",
            "family": "mild_ev",
            "knobs": {**ENTRY_PACK, "ev_mode": "skip", "skip_thr": thr_neg05},
            "mult": _ev_fn("skip", thr_neg05, None),
            "book": "entry",
        },
        {
            "label": "exit_15m",
            "family": "exit_light",
            "knobs": {"exit_horizon_m": 15},
            "book": "base",
        },
        {
            "label": "exit_15m_entry_pack",
            "family": "exit_light",
            "knobs": {**ENTRY_PACK, "exit_horizon_m": 15},
            "book": "entry",
        },
        {
            "label": "inv_skew_cap20",
            "family": "inv_skew",
            "knobs": {"max_notional": 20.0, "max_loss_usd": 0.5, "inv_skew": True},
            "book": "inv_skew",
        },
    ]
    if not quick:
        pass1_specs.extend(
            [
                {
                    "label": "tick_va_outside_va",
                    "family": "tick_va",
                    "knobs": {**ENTRY_PACK, "mp_gate": "outside_va", "tick_n": TICK_N},
                    "mult": _make_va_gate_fn(mp_map, "outside_va"),
                    "book": "entry",
                },
                {
                    "label": "tick_va_outside_macro",
                    "family": "tick_va",
                    "knobs": {**ENTRY_PACK, "mp_gate": "outside_macro", "tick_n": TICK_N},
                    "mult": _make_va_gate_fn(mp_map, "outside_macro"),
                    "book": "entry",
                },
                {
                    "label": "va_mid_macro_h90",
                    "family": "va_mid",
                    "knobs": {
                        "exit_mode": "trail_from_tp",
                        "exit_horizon_m": 90,
                        "mid_kind": "va_mid",
                        "va_source": "macro",
                        "tick_n": TICK_N,
                    },
                    "book": "va_mid",
                },
            ]
        )

    def _resolve_book(spec: dict[str, Any]):
        kind = spec.get("book") or "base"
        knobs = spec.get("knobs") or {}
        if kind == "entry":
            dmin = float(knobs.get("profile_min_depth", ENTRY_PACK["profile_min_depth"]))
            dmax = float(knobs.get("profile_max_depth", ENTRY_PACK["profile_max_depth"]))
            tr, ho = cache.book(symbols, min_depth=dmin, max_depth=dmax)
            pp = _apply_params(params, knobs)
            return tr, ho, pp
        if kind == "va_mid":
            return _va_mid_states(cache, symbols, params, mid_kind=str(knobs.get("mid_kind") or "va_mid"))
        if kind == "inv_skew":
            return _inv_skew_states(
                cache,
                symbols,
                params,
                min_depth=float(ENTRY_PACK["profile_min_depth"]),
                max_depth=float(ENTRY_PACK["profile_max_depth"]),
            )
        tr, ho = cache.book(symbols, min_depth=0.01, max_depth=0.03)
        pp = _apply_params(params, knobs)
        return tr, ho, pp

    for spec in pass1_specs:
        label = spec["label"]
        print(f"  P1 {label} …", flush=True)
        tr, ho, pp = _resolve_book(spec)
        sc = score_cell(
            tr,
            ho,
            pp,
            entry_size_mult=spec.get("mult"),
            scale_in=spec.get("scale"),
            max_pos=int(pp.max_positions),
        )
        cell = {
            "label": label,
            "family": spec["family"],
            "pass": 1,
            "knobs": spec.get("knobs") or {},
            "scores": sc,
        }
        annotate_gates(cell, baseline_scores)
        cells.append(cell)
        ho_cal = sc.get("holdout", {}).get("calibrated") or {}
        ho_ll = sc.get("holdout", {}).get("live_like") or {}
        print(
            f"    cal={_fmt_nd(ho_cal)} ll={_fmt_nd(ho_ll)} "
            f"dual={_yn(cell['dual_pass'])} ll+={_yn(cell['ll_positive'])}",
            flush=True,
        )

    # ========== PASS 2: refine top compatible stacks ==========
    print("=== Pass 2: refine top stacks ===", flush=True)
    # Pick best from each useful family by train live_like.
    by_fam: dict[str, list] = {}
    for c in cells:
        if c.get("is_baseline") or int(c.get("pass") or 0) != 1:
            continue
        by_fam.setdefault(str(c["family"]), []).append(c)
    for fam, lst in by_fam.items():
        lst.sort(key=_rank_train_ll, reverse=True)

    best_entry_scale = (by_fam.get("entry_scale") or [None])[0]
    best_mild = (by_fam.get("mild_ev") or [None])[0]
    best_scale = (by_fam.get("scale_in") or [None])[0]
    best_tick = (by_fam.get("tick_va") or [None])[0]
    best_exit = (by_fam.get("exit_light") or [None])[0]

    pass2_specs: list[dict[str, Any]] = []

    # Stack A: entry + scale_in + mild half (gentlest EV that ranked well)
    pass2_specs.append(
        {
            "label": "stack_entry_scale_mild_half_q30",
            "family": "stack",
            "knobs": {
                **ENTRY_PACK,
                "scale_start": 0.4,
                "scale_confirm": "not_underwater",
                "ev_mode": "half",
                "half_q": 0.30,
                "half_thr": q30,
            },
            "mult": _ev_fn("half", q30, q30),
            "scale": _make_scale(0.4, 0.6, "not_underwater"),
            "book": "entry",
        }
    )
    pass2_specs.append(
        {
            "label": "stack_entry_scale_mild_half_q40",
            "family": "stack",
            "knobs": {
                **ENTRY_PACK,
                "scale_start": 0.4,
                "scale_confirm": "flow_and_not_uw",
                "ev_mode": "half",
                "half_q": 0.40,
                "half_thr": q40,
            },
            "mult": _ev_fn("half", q40, q40),
            "scale": _make_scale(0.4, 0.6, "flow_and_not_uw"),
            "book": "entry",
        }
    )
    pass2_specs.append(
        {
            "label": "stack_entry_scale_mild_skip_q20",
            "family": "stack",
            "knobs": {
                **ENTRY_PACK,
                "scale_start": 0.5,
                "scale_confirm": "not_underwater",
                "ev_mode": "skip",
                "skip_q": 0.20,
                "skip_thr": q20,
            },
            "mult": _ev_fn("skip", q20, None),
            "scale": _make_scale(0.5, 0.5, "not_underwater"),
            "book": "entry",
        }
    )
    if best_tick is not None and not quick:
        rule = str((best_tick.get("knobs") or {}).get("mp_gate") or "outside_va")
        pass2_specs.append(
            {
                "label": f"stack_tick_{rule}_scale",
                "family": "stack",
                "knobs": {
                    **ENTRY_PACK,
                    "mp_gate": rule,
                    "scale_start": 0.4,
                    "scale_confirm": "not_underwater",
                    "tick_n": TICK_N,
                },
                "mult": _make_va_gate_fn(mp_map, rule),
                "scale": _make_scale(0.4, 0.6, "not_underwater"),
                "book": "entry",
            }
        )
        pass2_specs.append(
            {
                "label": f"stack_tick_{rule}_scale_mild_half",
                "family": "stack",
                "knobs": {
                    **ENTRY_PACK,
                    "mp_gate": rule,
                    "scale_start": 0.4,
                    "scale_confirm": "not_underwater",
                    "ev_mode": "half",
                    "half_q": 0.30,
                    "half_thr": q30,
                    "tick_n": TICK_N,
                },
                "mult": _combine_mults(_make_va_gate_fn(mp_map, rule), _ev_fn("half", q30, q30)),
                "scale": _make_scale(0.4, 0.6, "not_underwater"),
                "book": "entry",
            }
        )
    # entry + mild skip_neg05 (cal-preserving prior) + scale
    pass2_specs.append(
        {
            "label": "stack_entry_scale_skip_neg05",
            "family": "stack",
            "knobs": {
                **ENTRY_PACK,
                "scale_start": 0.4,
                "scale_confirm": "not_underwater",
                "ev_mode": "skip",
                "skip_thr": thr_neg05,
            },
            "mult": _ev_fn("skip", thr_neg05, None),
            "scale": _make_scale(0.4, 0.6, "not_underwater"),
            "book": "entry",
        }
    )
    if best_exit is not None:
        hz = int((best_exit.get("knobs") or {}).get("exit_horizon_m") or 15)
        pass2_specs.append(
            {
                "label": f"stack_entry_scale_exit_{hz}m",
                "family": "stack",
                "knobs": {
                    **ENTRY_PACK,
                    "exit_horizon_m": hz,
                    "scale_start": 0.4,
                    "scale_confirm": "not_underwater",
                },
                "scale": _make_scale(0.4, 0.6, "not_underwater"),
                "book": "entry",
            }
        )

    if quick:
        pass2_specs = pass2_specs[:3]

    for spec in pass2_specs:
        label = spec["label"]
        print(f"  P2 {label} …", flush=True)
        tr, ho, pp = _resolve_book(spec)
        sc = score_cell(
            tr,
            ho,
            pp,
            entry_size_mult=spec.get("mult"),
            scale_in=spec.get("scale"),
            max_pos=int(pp.max_positions),
        )
        cell = {
            "label": label,
            "family": spec["family"],
            "pass": 2,
            "knobs": spec.get("knobs") or {},
            "scores": sc,
        }
        annotate_gates(cell, baseline_scores)
        cells.append(cell)
        ho_cal = sc.get("holdout", {}).get("calibrated") or {}
        ho_ll = sc.get("holdout", {}).get("live_like") or {}
        print(
            f"    cal={_fmt_nd(ho_cal)} ll={_fmt_nd(ho_ll)} "
            f"dual={_yn(cell['dual_pass'])} promote={_yn(cell['promote_eligible'])}",
            flush=True,
        )

    # Rank holdout candidates (non-baseline) by dual-pass then ll then cal.
    def _holdout_rank(c: dict[str, Any]) -> tuple:
        ho = c.get("scores", {}).get("holdout", {})
        ll = ho.get("live_like") or {}
        cal = ho.get("calibrated") or {}
        return (
            1 if c.get("promote_eligible") else 0,
            1 if c.get("dual_pass") else 0,
            1 if c.get("ll_positive") else 0,
            float(ll.get("net_pnl_usd") or -1e18),
            float(cal.get("net_pnl_usd") or -1e18),
            float(ll.get("max_dd_usd") or -1e18),
        )

    cand = [c for c in cells if not c.get("is_baseline")]
    cand.sort(key=_holdout_rank, reverse=True)
    top3 = cand[:3]

    # Sensitivity on top packs (calibrated maker_touch_p).
    print("=== Sensitivity maker_touch_p ∈ {0.5,0.7,0.9} ===", flush=True)
    sensitivity: dict[str, Any] = {}
    for cell in top3:
        label = cell["label"]
        # Re-find matching pass2/pass1 spec knobs
        knobs = cell.get("knobs") or {}
        # Reconstruct mult/scale from knobs (best-effort)
        scale = None
        if "scale_start" in knobs:
            scale = _make_scale(
                float(knobs["scale_start"]),
                1.0 - float(knobs["scale_start"]),
                str(knobs.get("scale_confirm") or "not_underwater"),
            )
        mult = None
        if knobs.get("ev_mode") == "half":
            mult = _ev_fn("half", float(knobs.get("half_thr") or q30), float(knobs.get("half_thr") or q30))
        elif knobs.get("ev_mode") == "skip":
            mult = _ev_fn("skip", float(knobs.get("skip_thr") or q20), None)
        if knobs.get("mp_gate") and not quick:
            gfn = _make_va_gate_fn(mp_map, str(knobs["mp_gate"]))
            mult = _combine_mults(gfn, mult)
        # Book
        if cell.get("family") == "va_mid":
            tr, ho, pp = _va_mid_states(cache, symbols, params)
        elif knobs.get("inv_skew"):
            tr, ho, pp = _inv_skew_states(
                cache, symbols, params, min_depth=0.012, max_depth=0.03
            )
        elif knobs.get("profile_min_depth") or cell.get("family") in (
            "entry",
            "entry_scale",
            "mild_ev",
            "tick_va",
            "stack",
        ):
            dmin = float(knobs.get("profile_min_depth", 0.01))
            dmax = float(knobs.get("profile_max_depth", 0.03))
            tr, ho = cache.book(symbols, min_depth=dmin, max_depth=dmax)
            pp = _apply_params(params, knobs)
        else:
            tr, ho = train0, hold0
            pp = _apply_params(params, knobs)
        sens_rows = {}
        ok_all = True
        for p_touch in SENSITIVITY_P:
            res = _run(
                ho,
                pp,
                fill_profile="calibrated",
                entry_size_mult=mult,
                scale_in=scale,
                max_pos=int(pp.max_positions),
                maker_touch_p=float(p_touch),
            )
            m = _metrics(res)
            m["status"] = "ok"
            base_res = _run(
                hold0,
                params,
                fill_profile="calibrated",
                maker_touch_p=float(p_touch),
            )
            bm = _metrics(base_res)
            bm["status"] = "ok"
            g = _gate(m, bm)
            sens_rows[str(p_touch)] = {
                "candidate": m,
                "baseline": bm,
                "gate": g,
            }
            if not g.get("promote"):
                ok_all = False
            print(
                f"  {label} p={p_touch}: cal net={m['net_pnl_usd']:.2f} "
                f"dd={m['max_dd_usd']:.2f} gate={_yn(g.get('promote'))}",
                flush=True,
            )
        sensitivity[label] = {"by_p": sens_rows, "gate_all_p": ok_all}
        cell["sensitivity_gate_all_p"] = ok_all

    # Equity for baseline + top3
    equity_payload: dict[str, Any] = {
        "baseline_calibrated_ts": baseline_eq.get("calibrated_ts"),
        "baseline_calibrated_eq": baseline_eq.get("calibrated_eq"),
        "baseline_live_like_ts": baseline_eq.get("live_like_ts"),
        "baseline_live_like_eq": baseline_eq.get("live_like_eq"),
    }
    for i, cell in enumerate(top3):
        # Re-score with equity save
        knobs = cell.get("knobs") or {}
        scale = None
        if "scale_start" in knobs:
            scale = _make_scale(
                float(knobs["scale_start"]),
                1.0 - float(knobs["scale_start"]),
                str(knobs.get("scale_confirm") or "not_underwater"),
            )
        mult = None
        if knobs.get("ev_mode") == "half":
            mult = _ev_fn("half", float(knobs.get("half_thr") or q30), float(knobs.get("half_thr") or q30))
        elif knobs.get("ev_mode") == "skip":
            mult = _ev_fn("skip", float(knobs.get("skip_thr") or q20), None)
        if knobs.get("mp_gate") and not quick:
            mult = _combine_mults(_make_va_gate_fn(mp_map, str(knobs["mp_gate"])), mult)
        if cell.get("family") == "va_mid":
            tr, ho, pp = _va_mid_states(cache, symbols, params)
        elif knobs.get("inv_skew"):
            tr, ho, pp = _inv_skew_states(cache, symbols, params, min_depth=0.012, max_depth=0.03)
        elif knobs.get("profile_min_depth") is not None or cell["family"] in (
            "entry",
            "entry_scale",
            "mild_ev",
            "tick_va",
            "stack",
        ):
            dmin = float(knobs.get("profile_min_depth", 0.01))
            dmax = float(knobs.get("profile_max_depth", 0.03))
            tr, ho = cache.book(symbols, min_depth=dmin, max_depth=dmax)
            pp = _apply_params(params, knobs)
        else:
            tr, ho = train0, hold0
            pp = _apply_params(params, knobs)
        sc = score_cell(tr, ho, pp, entry_size_mult=mult, scale_in=scale, save_equity=True)
        eq = sc.pop("_equity", {})
        for fp in FILL_FPS:
            if f"{fp}_ts" in eq:
                equity_payload[f"top{i+1}_{fp}_ts"] = eq[f"{fp}_ts"]
                equity_payload[f"top{i+1}_{fp}_eq"] = eq[f"{fp}_eq"]
        equity_payload[f"top{i+1}_label"] = cell["label"]

    best = top3[0] if top3 else baseline
    any_promote = any(c.get("promote_eligible") for c in cand)
    any_paper = any(c.get("paper_worthy") or c.get("dual_pass") for c in cand)
    any_ll_pos = any(c.get("ll_positive") for c in cand)

    if any_promote:
        verdict = (
            "HOLD — candidate dual-clears calibrated + live_like≥0 in sim; "
            "still NO LIVE PROMOTE without paper soak / N≥30 fill refit "
            f"(live closes≈13 ≪ 30). Best=`{best['label']}`."
        )
        promote_live = False  # explicit: season never auto-promotes
    elif any_paper or (best.get("dual_pass") and best.get("paper_worthy")):
        verdict = (
            f"NO LIVE PROMOTE — best `{best['label']}` is paper-worthy "
            "(dual-pass or near-BE live_like with healthy cal) but does not "
            "clear live_like≥0 promote bar. Deploy frozen."
        )
        promote_live = False
    else:
        verdict = (
            f"NO LIVE PROMOTE — no combo pack dual-clears holdout with "
            f"live_like clearly better (ideally ≥0). Best=`{best['label']}`."
        )
        promote_live = False

    note = (
        f"best={best['label']}; dual={best.get('dual_pass')}; "
        f"ll_pos={best.get('ll_positive')}; promote_eligible={best.get('promote_eligible')}; "
        f"NO LIVE PROMOTE"
    )

    elapsed = time.time() - t0
    payload: dict[str, Any] = {
        "season_id": SEASON_ID,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed, 1),
        "windows": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "baseline_knobs": baseline["knobs"],
        "entry_pack": ENTRY_PACK,
        "ev_model": model.to_dict(),
        "ev_thresholds": {"q20": q20, "q30": q30, "q40": q40, "neg05": thr_neg05},
        "live_fills_n_note": "~13 closes in logs; N≪30 — no fill-model refit",
        "cells": cells,
        "top3": [
            {
                "label": c["label"],
                "family": c["family"],
                "pass": c["pass"],
                "knobs": c["knobs"],
                "holdout_calibrated": c["scores"]["holdout"].get("calibrated"),
                "holdout_live_like": c["scores"]["holdout"].get("live_like"),
                "train_calibrated": c["scores"]["train"].get("calibrated"),
                "train_live_like": c["scores"]["train"].get("live_like"),
                "dual_pass": c.get("dual_pass"),
                "ll_positive": c.get("ll_positive"),
                "promote_eligible": c.get("promote_eligible"),
                "paper_worthy": c.get("paper_worthy"),
                "gates": c.get("gates"),
                "sensitivity_gate_all_p": c.get("sensitivity_gate_all_p"),
            }
            for c in top3
        ],
        "sensitivity": sensitivity,
        "best": {
            "label": best["label"],
            "knobs": best.get("knobs"),
            "dual_pass": best.get("dual_pass"),
            "ll_positive": best.get("ll_positive"),
            "promote_eligible": best.get("promote_eligible"),
            "paper_worthy": best.get("paper_worthy"),
        },
        "verdict": verdict,
        "promote_live": promote_live,
        "note": note,
        "scores": best.get("scores") or baseline_scores,
        "gate": {
            "calibrated": (best.get("gates") or {}).get("calibrated"),
            "live_like": (best.get("gates") or {}).get("live_like"),
            "promote": False,
            "reason": verdict,
        },
        "speed": {"tickbar_map_s_by_pf": cache._timing, "numba": True},
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Strip non-json from cells for file write (scores only)
    slim_cells = []
    for c in cells:
        slim_cells.append(
            {
                "label": c["label"],
                "family": c["family"],
                "pass": c["pass"],
                "knobs": c.get("knobs"),
                "scores": c.get("scores"),
                "dual_pass": c.get("dual_pass"),
                "ll_positive": c.get("ll_positive"),
                "promote_eligible": c.get("promote_eligible"),
                "paper_worthy": c.get("paper_worthy"),
                "gates": c.get("gates"),
                "is_baseline": c.get("is_baseline", False),
                "sensitivity_gate_all_p": c.get("sensitivity_gate_all_p"),
            }
        )
    payload["cells"] = slim_cells
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_JSON}", flush=True)

    # Equity npz
    npz_kw = {k: v for k, v in equity_payload.items() if v is not None and not isinstance(v, str)}
    labels = {k: v for k, v in equity_payload.items() if isinstance(v, str)}
    if npz_kw:
        np.savez_compressed(OUT_EQUITY, **npz_kw, **{f"label_{k}": np.asarray([v]) for k, v in labels.items()})
        print(f"Wrote {OUT_EQUITY}", flush=True)

    write_markdown(payload)
    write_notebook(payload)
    update_promotion(payload)
    if os.environ.get("SEASON_APPEND_LEDGER", "1") != "0":
        harness.append_ledger_row(
            exp="season_combo",
            note=note,
            scores=best.get("scores") or baseline_scores,
            gate={"promote": False, "fill_profile": "calibrated+live_like", "reason": verdict},
            artifact="FUTURES_SEASON_COMBO.md / out/futures_season_combo.json",
        )

    print(f"\n=== VERDICT ===\n{verdict}", flush=True)
    print(f"Elapsed {elapsed:.1f}s", flush=True)
    return payload


def write_markdown(payload: dict[str, Any]) -> None:
    base = next((c for c in payload["cells"] if c.get("is_baseline")), None)
    b_ho = (base or {}).get("scores", {}).get("holdout", {}) if base else {}
    lines = [
        f"# Futures season combo (`{payload['season_id']}`)",
        "",
        f"**Generated:** {payload['generated_at']}",
        f"**Elapsed:** {payload['elapsed_s']}s",
        "",
        "## Setup",
        "",
        f"- **Season:** `{payload['season_id']}`",
        "- **Book:** live10 `DEFAULT_LIVE_PF`",
        "- **Baseline:** trail +8/−4, exit 30m, depth [0.01,0.03], flow on, max_pos=1, $100",
        f"- **Windows:** train {TRAIN_START}→{TRAIN_END} / holdout {TRAIN_END}→{HOLDOUT_END}",
        "- **Fill profiles:** calibrated + live_like (always)",
        "- **Live fills:** ~13 closes — calibration notes only; no refit (N≪30)",
        "- **Live deploy:** unchanged unless dual-clear + paper soak (season default: frozen)",
        "",
        "## Ideas screened",
        "",
        "1. Entry pack `flow_off` + `min_depth=0.012`",
        "2. Mild EV (half q30/q40, skip q20 / −0.05) — gentler than prior skip_q=0.5",
        "3. Scale-in / pyramid-on-confirm (0.4–0.5× → 1×; not_uw / flow)",
        "4. Tick-bar Binance VA gates (outside_va / outside_macro)",
        "5. VA make → mid exit family (scored separately)",
        "6. Light exit (15m) — no trail grid obsession",
        "7. Optional inventory skew with capped notional",
        "",
        "## Baseline (live twin)",
        "",
        "| fill | holdout net | maxDD | fills | fees |",
        "|------|------------:|------:|------:|-----:|",
    ]
    for fp in FILL_FPS:
        b = b_ho.get(fp) or {}
        if b.get("status") == "ok":
            lines.append(
                f"| {fp} | {b['net_pnl_usd']:.2f} | {b['max_dd_usd']:.2f} | "
                f"{int(b['fills'])} | {b['fees_usd']:.2f} |"
            )
    lines += ["", "## Verdict", "", f"**{payload['verdict']}**", ""]
    best = payload.get("best") or {}
    lines += [
        f"Best `{best.get('label')}` knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)}. "
        f"dual_pass={best.get('dual_pass')}; ll_positive={best.get('ll_positive')}; "
        f"promote_eligible={best.get('promote_eligible')}; paper_worthy={best.get('paper_worthy')}. "
        f"{payload['verdict']}",
        "",
        "## Top 3 packs (holdout)",
        "",
        "| rank | label | family | holdout cal | holdout ll | dual | ll≥0 | paper | sens_all_p |",
        "|-----:|-------|--------|------------:|-----------:|:----:|:----:|:-----:|:----------:|",
    ]
    for i, t in enumerate(payload.get("top3") or [], 1):
        lines.append(
            f"| {i} | `{t['label']}` | {t['family']} | "
            f"{_fmt_nd(t.get('holdout_calibrated'))} | {_fmt_nd(t.get('holdout_live_like'))} | "
            f"{_yn(bool(t.get('dual_pass')))} | {_yn(bool(t.get('ll_positive')))} | "
            f"{_yn(bool(t.get('paper_worthy')))} | {_yn(bool(t.get('sensitivity_gate_all_p')))} |"
        )
    lines += ["", "### Top-3 detail", ""]
    for i, t in enumerate(payload.get("top3") or [], 1):
        lines += [
            f"{i}. **`{t['label']}`** — knobs=`{json.dumps(t.get('knobs') or {}, sort_keys=True)}`",
            f"   - train cal/ll: {_fmt_nd(t.get('train_calibrated'))} / {_fmt_nd(t.get('train_live_like'))}",
            f"   - holdout cal/ll: {_fmt_nd(t.get('holdout_calibrated'))} / {_fmt_nd(t.get('holdout_live_like'))}",
            f"   - dual={_yn(bool(t.get('dual_pass')))} ll+={_yn(bool(t.get('ll_positive')))} "
            f"paper={_yn(bool(t.get('paper_worthy')))} promote_elig={_yn(bool(t.get('promote_eligible')))}",
            "",
        ]

    lines += ["## Full leaderboard", ""]
    lines += [
        "| label | family | pass | train cal | holdout cal | holdout ll | dual | ll≥0 | paper |",
        "|-------|--------|-----:|----------:|------------:|-----------:|:----:|:----:|:-----:|",
    ]
    ranked = sorted(
        [c for c in payload["cells"] if not c.get("is_baseline")],
        key=lambda c: (
            1 if c.get("promote_eligible") else 0,
            1 if c.get("dual_pass") else 0,
            float(
                (
                    ((c.get("scores") or {}).get("holdout") or {}).get("live_like") or {}
                ).get("net_pnl_usd")
                or -1e18
            ),
            float(
                (
                    ((c.get("scores") or {}).get("holdout") or {}).get("calibrated") or {}
                ).get("net_pnl_usd")
                or -1e18
            ),
        ),
        reverse=True,
    )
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
        "- Pass 1 screens families; Pass 2 stacks compatible knobs (entry+scale+mild EV, tick VA+scale, …).",
        "- Scale-in is pyramid-on-confirm with hard 1× notional cap — not spray-3 camps.",
        "- Trail autopsy (live N≈13): looser trail worse on sample — no trail grid this season.",
        "- Hot paths: numba tick-bar profile + numpy sim.",
        "",
        "## Artifacts",
        "",
        "- JSON: [`out/futures_season_combo.json`](out/futures_season_combo.json)",
        "- Equity: [`out/futures_season_combo_equity.npz`](out/futures_season_combo_equity.npz)",
        "- Notebook: [`notebooks/futures_season_combo.ipynb`](notebooks/futures_season_combo.ipynb)",
        "- Code: `research/futures_season_combo.py`, `ScaleInPolicy` in `stink_quoter/futures/sim.py`",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD}", flush=True)


def write_notebook(payload: dict[str, Any]) -> None:
    """Write a results notebook that loads JSON/NPZ (openable with outputs)."""
    # Pre-bake a markdown summary cell + code that prints tables from JSON.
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
                    f"# Futures season combo (`{payload['season_id']}`)\n",
                    "\n",
                    f"**Verdict:** {payload['verdict']}\n",
                    "\n",
                    "Loads [`out/futures_season_combo.json`](../out/futures_season_combo.json) "
                    "+ equity NPZ. Re-run cells to refresh plots.\n",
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
                            f"season={payload['season_id']} elapsed={payload['elapsed_s']}s\n",
                            f"verdict={payload['verdict']}\n",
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
                    "\n",
                    "OUT = Path('..') / 'out'\n",
                    "payload = json.loads((OUT / 'futures_season_combo.json').read_text())\n",
                    "eq_path = OUT / 'futures_season_combo_equity.npz'\n",
                    "eq = np.load(eq_path) if eq_path.exists() else None\n",
                    "print(f\"season={payload['season_id']} elapsed={payload['elapsed_s']}s\")\n",
                    "print(f\"verdict={payload['verdict']}\")\n",
                    "print('top3=', [t['label'] for t in payload.get('top3') or []])\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Top 3 holdout\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "outputs": [
                    {
                        "output_type": "execute_result",
                        "execution_count": 2,
                        "data": {
                            "text/plain": [
                                "\n".join(
                                    [
                                        "   rank                         label        cal         ll  dual",
                                        *[
                                            f"{i:>6}  {t['label']:<40} {_fmt_nd(t.get('holdout_calibrated')):>12} "
                                            f"{_fmt_nd(t.get('holdout_live_like')):>12}  {t.get('dual_pass')}"
                                            for i, t in enumerate(payload.get("top3") or [], 1)
                                        ],
                                    ]
                                )
                                + "\n"
                            ]
                        },
                        "metadata": {},
                    }
                ],
                "source": [
                    "rows = []\n",
                    "for i, t in enumerate(payload.get('top3') or [], 1):\n",
                    "    cal = t.get('holdout_calibrated') or {}\n",
                    "    ll = t.get('holdout_live_like') or {}\n",
                    "    rows.append({\n",
                    "        'rank': i,\n",
                    "        'label': t['label'],\n",
                    "        'family': t['family'],\n",
                    "        'cal_net': cal.get('net_pnl_usd'),\n",
                    "        'cal_dd': cal.get('max_dd_usd'),\n",
                    "        'll_net': ll.get('net_pnl_usd'),\n",
                    "        'll_dd': ll.get('max_dd_usd'),\n",
                    "        'dual': t.get('dual_pass'),\n",
                    "        'll_pos': t.get('ll_positive'),\n",
                    "        'paper': t.get('paper_worthy'),\n",
                    "    })\n",
                    "pd.DataFrame(rows)\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Leaderboard\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 3,
                "metadata": {},
                "outputs": [],
                "source": [
                    "rows = []\n",
                    "for c in payload.get('cells') or []:\n",
                    "    if c.get('is_baseline'):\n",
                    "        continue\n",
                    "    ho = (c.get('scores') or {}).get('holdout') or {}\n",
                    "    tr = (c.get('scores') or {}).get('train') or {}\n",
                    "    rows.append({\n",
                    "        'label': c['label'],\n",
                    "        'family': c['family'],\n",
                    "        'pass': c['pass'],\n",
                    "        'train_cal': (tr.get('calibrated') or {}).get('net_pnl_usd'),\n",
                    "        'ho_cal': (ho.get('calibrated') or {}).get('net_pnl_usd'),\n",
                    "        'ho_cal_dd': (ho.get('calibrated') or {}).get('max_dd_usd'),\n",
                    "        'ho_ll': (ho.get('live_like') or {}).get('net_pnl_usd'),\n",
                    "        'ho_ll_dd': (ho.get('live_like') or {}).get('max_dd_usd'),\n",
                    "        'dual': c.get('dual_pass'),\n",
                    "        'll_pos': c.get('ll_positive'),\n",
                    "        'paper': c.get('paper_worthy'),\n",
                    "    })\n",
                    "df = pd.DataFrame(rows).sort_values(['dual','ll_pos','ho_ll','ho_cal'], ascending=[False,False,False,False])\n",
                    "df\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Equity curves (holdout)\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 4,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if eq is None:\n",
                    "    print('no equity npz')\n",
                    "else:\n",
                    "    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=False)\n",
                    "    for ax, fp, title in zip(axes, ['calibrated', 'live_like'], ['Calibrated', 'Live-like']):\n",
                    "        if f'baseline_{fp}_ts' in eq:\n",
                    "            ax.plot(eq[f'baseline_{fp}_ts'], eq[f'baseline_{fp}_eq'], label='baseline', lw=1.5)\n",
                    "        for i in range(1, 4):\n",
                    "            ts_k, eq_k = f'top{i}_{fp}_ts', f'top{i}_{fp}_eq'\n",
                    "            lab_k = f'label_top{i}_label'\n",
                    "            if ts_k in eq and eq_k in eq:\n",
                    "                lab = str(eq[lab_k][0]) if lab_k in eq else f'top{i}'\n",
                    "                ax.plot(eq[ts_k], eq[eq_k], label=lab, lw=1.2)\n",
                    "        ax.set_title(f'Holdout {title}')\n",
                    "        ax.set_ylabel('equity USD')\n",
                    "        ax.legend(fontsize=8)\n",
                    "        ax.grid(True, alpha=0.3)\n",
                    "    plt.tight_layout()\n",
                    "    plt.show()\n",
                ],
            },
        ],
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))
    print(f"Wrote {OUT_NB}", flush=True)


def update_promotion(payload: dict[str, Any]) -> None:
    """Append season paragraph to PROMOTION_DECISION."""
    best = payload.get("best") or {}
    top = payload.get("top3") or []
    para = [
        "",
        f"### Season combo (`{payload['season_id']}`) *(2026-08-11)* — **NO LIVE PROMOTE**",
        "",
        f"{payload['verdict']}",
        "",
        f"Best `{best.get('label')}` knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)}. "
        f"dual_pass={best.get('dual_pass')}; ll_positive={best.get('ll_positive')}; "
        f"paper_worthy={best.get('paper_worthy')}.",
        "",
        "Top-3 holdout (cal / ll):",
        "",
    ]
    for i, t in enumerate(top, 1):
        para.append(
            f"{i}. `{t['label']}` — cal {_fmt_nd(t.get('holdout_calibrated'))}; "
            f"ll {_fmt_nd(t.get('holdout_live_like'))}; dual={t.get('dual_pass')}"
        )
    para += [
        "",
        f"See [`FUTURES_SEASON_COMBO.md`](FUTURES_SEASON_COMBO.md) / "
        f"[`out/futures_season_combo.json`](out/futures_season_combo.json).",
        "",
    ]
    text = PROMOTION_MD.read_text() if PROMOTION_MD.exists() else "# Futures promotion decision\n"
    marker = f"### Season combo (`{payload['season_id']}`)"
    if marker in text:
        # Replace existing season block roughly: from marker to next ### or end artifacts
        start = text.index(marker)
        # find previous newline before marker heading
        start = text.rfind("\n", 0, start) + 1
        rest = text[start:]
        # end at next ### that isn't this one, or ## Artifacts
        end_rel = len(rest)
        for needle in ("\n### ", "\n## Artifacts", "\n## Why live"):
            idx = rest.find(needle, len(marker) + 10)
            if idx != -1:
                end_rel = min(end_rel, idx)
        text = text[:start] + "\n".join(para).lstrip("\n") + text[start + end_rel :]
    else:
        # Insert after Decision header block — before ## Scorecard if present
        insert_at = text.find("## Scorecard")
        if insert_at == -1:
            insert_at = text.find("## Artifacts")
        if insert_at == -1:
            text = text.rstrip() + "\n" + "\n".join(para)
        else:
            text = text[:insert_at] + "\n".join(para) + "\n" + text[insert_at:]
    # Also add scorecard row hint near entry gates if scorecard exists
    PROMOTION_MD.write_text(text)
    print(f"Updated {PROMOTION_MD}", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="smaller pack set (smoke)")
    args = ap.parse_args(argv)
    run_experiment(quick=bool(args.quick))


if __name__ == "__main__":
    main()
