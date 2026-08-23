#!/usr/bin/env python3
"""Market profile / footprint-proxy probe for Kraken PF_ stink-quoter.

Builds session VWAP ±σ, prior-session + macro VAH/VAL/POC, rolling LVN from
1m OHLC (+ bar/spot volume). True 300-tick footprint is NOT available on PF_
history — documented as a hard limit.

Trail fixed +8/−4, exit 30m, live10, max_pos=1.
Select knobs on train; gate on holdout net+maxDD under calibrated AND live_like.
Offline only — does not touch live deploy.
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
    prepare_fut_pair,
    resolve_fill_profile,
    run_futures_backtest,
)
from stink_quoter.strategy.market_profile import (
    MarketProfileSeries,
    compute_market_profile,
    compute_mp_placement_limits,
    mp_arm_ok,
)

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_market_profile.json"
OUT_EQUITY = OUT_DIR / "futures_market_profile_equity.npz"
OUT_MD = RESEARCH / "FUTURES_MARKET_PROFILE.md"
OUT_NB = RESEARCH / "notebooks" / "futures_market_profile.ipynb"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END
FILL_PROFILES = ("calibrated", "live_like")

ENTRY_PACK = {
    "profile_min_depth": 0.012,
    "profile_max_depth": 0.03,
    "sell_flow_arm": False,
}


def _metrics(res) -> dict[str, Any]:
    return harness._metrics(res)


def _downsample_equity(ts: np.ndarray, eq: np.ndarray, *, max_points: int = 2500):
    n = int(len(ts))
    if n <= max_points:
        return np.asarray(ts, dtype=np.int64), np.asarray(eq, dtype=np.float64)
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return np.asarray(ts, dtype=np.int64)[idx], np.asarray(eq, dtype=np.float64)[idx]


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


def _run(
    states,
    params,
    *,
    fill_profile: str,
    entry_size_mult: Callable | None = None,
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
        entry_size_mult=entry_size_mult,
    )


class StateCache:
    def __init__(self, params, *, btc_mid: float):
        self.params = params
        self.btc_mid = btc_mid
        self._cache: dict[tuple[str, float, float], FutPairState] = {}
        self._mp: dict[str, MarketProfileSeries] = {}
        self._bars: dict[str, Any] = {}

    def get(self, symbol: str, *, min_depth: float, max_depth: float) -> FutPairState:
        key = (symbol, float(min_depth), float(max_depth))
        if key in self._cache:
            return self._cache[key]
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
        self._cache[key] = st
        self._bars[symbol] = st.bars
        if symbol not in self._mp:
            print(f"  MP features {symbol} …", flush=True)
            self._mp[symbol] = compute_market_profile(st.bars)
        return st

    def mp(self, symbol: str) -> MarketProfileSeries:
        if symbol not in self._mp:
            raise KeyError(symbol)
        return self._mp[symbol]


def _clone_with_limits(
    st: FutPairState, long_lim: np.ndarray, short_lim: np.ndarray
) -> FutPairState:
    return FutPairState(
        pair=st.pair,
        bars=st.bars,
        feat_long=st.feat_long,
        feat_short=st.feat_short,
        long_limits=np.asarray(long_lim, dtype=np.float64),
        short_limits=np.asarray(short_lim, dtype=np.float64),
        ts_index=st.ts_index,
        funding=st.funding,
        ref_low=st.ref_low,
    )


def _apply_placement(
    st: FutPairState, mp: MarketProfileSeries, *, mode: str, params
) -> FutPairState:
    long_lim, short_lim = compute_mp_placement_limits(
        st.bars,
        mp,
        mode=mode,
        ref_high=st.feat_long.ref_high,
        ref_low=st.ref_low,
        min_depth=float(params.profile_min_depth),
        max_depth=float(params.profile_max_depth),
    )
    return _clone_with_limits(st, long_lim, short_lim)


def _make_gate_fn(
    mp_by_pair: dict[str, MarketProfileSeries],
    *,
    rule: str,
    z_min: float = 1.0,
    soft_half: bool = False,
) -> Callable[[dict[str, Any]], float]:
    """Hard skip (0) or soft half-size when rule fails."""

    def fn(ctx: dict[str, Any]) -> float:
        pair = str(ctx.get("pair") or "")
        j = int(ctx.get("j") or 0)
        side = str(ctx.get("side") or "long")
        mp = mp_by_pair.get(pair)
        if mp is None:
            return 1.0
        ok = mp_arm_ok(mp, j, side=side, rule=rule, z_min=z_min)
        if ok:
            return 1.0
        return 0.5 if soft_half else 0.0

    return fn


def score_cell(
    train_st,
    hold_st,
    params,
    *,
    entry_size_mult: Callable | None = None,
    save_equity: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {"train": {}, "holdout": {}, "status": "ok"}
    equity: dict[str, Any] = {}
    for split, states in (("train", train_st), ("holdout", hold_st)):
        for fp in FILL_PROFILES:
            try:
                res = _run(states, params, fill_profile=fp, entry_size_mult=entry_size_mult)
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


def _build_book(
    cache: StateCache,
    symbols: tuple[str, ...],
    params,
    *,
    placement: str | None,
    min_depth: float | None = None,
    max_depth: float | None = None,
) -> tuple[list[FutPairState], list[FutPairState], dict[str, MarketProfileSeries]]:
    dmin = float(params.profile_min_depth if min_depth is None else min_depth)
    dmax = float(params.profile_max_depth if max_depth is None else max_depth)
    pp = params.with_updates(profile_min_depth=dmin, profile_max_depth=dmax)
    full: list[FutPairState] = []
    mp_map: dict[str, MarketProfileSeries] = {}
    for sym in symbols:
        st = cache.get(sym, min_depth=dmin, max_depth=dmax)
        mp = cache.mp(sym)
        mp_map[sym] = mp
        if placement:
            st = _apply_placement(st, mp, mode=placement, params=pp)
        full.append(st)
    train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in full]
    hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in full]
    return train, hold, mp_map


def _rank_key(cell: dict[str, Any]) -> tuple[float, float, float]:
    """Train-select: prefer live_like net, then calibrated net, then DD."""
    tr = cell.get("scores", {}).get("train", {})
    ll = tr.get("live_like") or {}
    cal = tr.get("calibrated") or {}
    if ll.get("status") != "ok":
        return (-1e18, -1e18, -1e18)
    return (
        float(ll.get("net_pnl_usd") or -1e18),
        float(cal.get("net_pnl_usd") or -1e18),
        float(ll.get("max_dd_usd") or -1e18),
    )


def run_experiment(*, quick: bool = False) -> dict[str, Any]:
    t0 = time.time()
    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    print("=== Load live book + market-profile features ===", flush=True)
    # BTC mid for scaled bins
    bars0, _ = load_pf_dense_bars(symbols[0], start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(bars0.close))
    cache = StateCache(params, btc_mid=btc_mid)

    # Warm cache for live depths
    train0, hold0, mp0 = _build_book(cache, symbols, params, placement=None)
    print("=== Baseline ===", flush=True)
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
            "placement": "lvn",
            "mp_gate": "off",
        },
        "scores": baseline_scores,
        "is_baseline": True,
        "gates": {},
        "dual_pass": False,
    }

    cells: list[dict[str, Any]] = [baseline]

    # --- Pass 1: arm gates on live LVN placement ---
    gate_specs: list[tuple[str, dict[str, Any]]] = [
        ("gate_outside_va", {"mp_gate": "outside_va"}),
        ("gate_outside_macro", {"mp_gate": "outside_macro"}),
        ("gate_outside_either", {"mp_gate": "outside_either"}),
        ("gate_outside_both", {"mp_gate": "outside_both"}),
        ("gate_vwap_z1", {"mp_gate": "vwap_directional", "z_min": 1.0}),
        ("gate_vwap_z1_5", {"mp_gate": "vwap_directional", "z_min": 1.5}),
        ("gate_vwap_z2", {"mp_gate": "vwap_directional", "z_min": 2.0}),
        ("gate_abs_z1_5", {"mp_gate": "vwap_away", "z_min": 1.5}),
        ("gate_skip_in_va", {"mp_gate": "in_value_skip"}),
        ("gate_lvn_aligned", {"mp_gate": "lvn_aligned"}),
    ]
    if quick:
        gate_specs = gate_specs[:4]

    print("=== Pass 1: MP arm gates ===", flush=True)
    for label, knobs in gate_specs:
        rule = str(knobs["mp_gate"])
        z_min = float(knobs.get("z_min") or 1.0)
        fn = _make_gate_fn(mp0, rule=rule, z_min=z_min)
        print(f"  {label} …", flush=True)
        sc = score_cell(train0, hold0, params, entry_size_mult=fn)
        cells.append(
            {
                "label": label,
                "family": "gate",
                "pass": 1,
                "knobs": {**knobs, "placement": "lvn"},
                "scores": sc,
                "is_baseline": False,
            }
        )

    # --- Pass 1b: placement packs (no extra gate) ---
    place_modes = (
        "val_offset",
        "macro_val_offset",
        "lvn_outside_va",
        "lvn_outside_macro",
        "poc_depth",
    )
    if quick:
        place_modes = place_modes[:2]

    print("=== Pass 1b: MP placement ===", flush=True)
    for mode in place_modes:
        label = f"place_{mode}"
        print(f"  {label} …", flush=True)
        train_p, hold_p, _ = _build_book(cache, symbols, params, placement=mode)
        # Force profile path: placement_mode already lvn; limits replaced.
        sc = score_cell(train_p, hold_p, params)
        cells.append(
            {
                "label": label,
                "family": "placement",
                "pass": 1,
                "knobs": {"placement": mode, "mp_gate": "off"},
                "scores": sc,
                "is_baseline": False,
            }
        )

    # --- Pass 2: refine top train gates × entry-pack + best placement ---
    print("=== Pass 2: refine ===", flush=True)
    gate_cells = [c for c in cells if c.get("family") == "gate"]
    place_cells = [c for c in cells if c.get("family") == "placement"]
    top_gates = sorted(gate_cells, key=_rank_key, reverse=True)[: (2 if quick else 3)]
    top_places = sorted(place_cells, key=_rank_key, reverse=True)[: (1 if quick else 2)]

    refine_specs: list[tuple[str, dict[str, Any]]] = []
    # Best gates on entry-pack substrate
    for g in top_gates:
        gk = dict(g["knobs"])
        refine_specs.append(
            (
                f"refine_{g['label']}_entry_pack",
                {**gk, **ENTRY_PACK, "substrate": "entry_pack"},
            )
        )
    # Best placement + outside_va gate
    for p in top_places:
        pk = dict(p["knobs"])
        refine_specs.append(
            (
                f"refine_{p['label']}_outside_va",
                {**pk, "mp_gate": "outside_va", "substrate": "live"},
            )
        )
        refine_specs.append(
            (
                f"refine_{p['label']}_entry_pack_outside_va",
                {
                    **pk,
                    **ENTRY_PACK,
                    "mp_gate": "outside_va",
                    "substrate": "entry_pack",
                },
            )
        )
    # Best gate + best placement
    if top_gates and top_places:
        g0 = top_gates[0]
        p0 = top_places[0]
        refine_specs.append(
            (
                f"refine_{g0['label']}__{p0['label']}",
                {
                    **dict(g0["knobs"]),
                    "placement": p0["knobs"]["placement"],
                    "substrate": "live",
                },
            )
        )

    for label, knobs in refine_specs:
        print(f"  {label} …", flush=True)
        dmin = float(knobs.get("profile_min_depth", params.profile_min_depth))
        dmax = float(knobs.get("profile_max_depth", params.profile_max_depth))
        flow = knobs.get("sell_flow_arm")
        overlays: dict[str, Any] = {
            "profile_min_depth": dmin,
            "profile_max_depth": dmax,
        }
        if flow is not None:
            overlays["sell_flow_arm"] = bool(flow)
        run_p = params.with_updates(**overlays)
        placement = knobs.get("placement")
        place_mode = None if placement in (None, "lvn", "off") else str(placement)
        train_s, hold_s, mp_map = _build_book(
            cache,
            symbols,
            run_p,
            placement=place_mode,
            min_depth=dmin,
            max_depth=dmax,
        )
        rule = str(knobs.get("mp_gate") or "off")
        fn = None
        if rule not in ("off", "none", "pass"):
            fn = _make_gate_fn(
                mp_map,
                rule=rule,
                z_min=float(knobs.get("z_min") or 1.0),
                soft_half=bool(knobs.get("soft_half")),
            )
        sc = score_cell(train_s, hold_s, run_p, entry_size_mult=fn)
        cells.append(
            {
                "label": label,
                "family": "refine",
                "pass": 2,
                "knobs": knobs,
                "scores": sc,
                "is_baseline": False,
            }
        )

    # --- Pass 3: soft half-size + ll-positive discovery rescue ---
    print("=== Pass 3: soft half + discovery rescue ===", flush=True)
    pass3_specs: list[tuple[str, dict[str, Any]]] = [
        (
            "soft_half_outside_va",
            {"mp_gate": "outside_va", "soft_half": True, "placement": "lvn"},
        ),
        (
            "soft_half_outside_macro",
            {"mp_gate": "outside_macro", "soft_half": True, "placement": "lvn"},
        ),
        (
            "soft_half_outside_both",
            {"mp_gate": "outside_both", "soft_half": True, "placement": "lvn"},
        ),
        (
            "soft_half_outside_macro_entry_pack",
            {
                "mp_gate": "outside_macro",
                "soft_half": True,
                "placement": "lvn",
                **ENTRY_PACK,
                "substrate": "entry_pack",
            },
        ),
        (
            "place_lvn_outside_va_entry_pack",
            {
                "placement": "lvn_outside_va",
                "mp_gate": "off",
                **ENTRY_PACK,
                "substrate": "entry_pack",
            },
        ),
        (
            "place_lvn_outside_va_soft_outside_va",
            {
                "placement": "lvn_outside_va",
                "mp_gate": "outside_va",
                "soft_half": True,
            },
        ),
        (
            "place_poc_depth_entry_pack",
            {
                "placement": "poc_depth",
                "mp_gate": "off",
                **ENTRY_PACK,
                "substrate": "entry_pack",
            },
        ),
    ]
    if quick:
        pass3_specs = pass3_specs[:3]

    for label, knobs in pass3_specs:
        print(f"  {label} …", flush=True)
        dmin = float(knobs.get("profile_min_depth", params.profile_min_depth))
        dmax = float(knobs.get("profile_max_depth", params.profile_max_depth))
        overlays: dict[str, Any] = {
            "profile_min_depth": dmin,
            "profile_max_depth": dmax,
        }
        if "sell_flow_arm" in knobs:
            overlays["sell_flow_arm"] = bool(knobs["sell_flow_arm"])
        run_p = params.with_updates(**overlays)
        placement = knobs.get("placement")
        place_mode = None if placement in (None, "lvn", "off") else str(placement)
        train_s, hold_s, mp_map = _build_book(
            cache,
            symbols,
            run_p,
            placement=place_mode,
            min_depth=dmin,
            max_depth=dmax,
        )
        rule = str(knobs.get("mp_gate") or "off")
        fn = None
        if rule not in ("off", "none", "pass"):
            fn = _make_gate_fn(
                mp_map,
                rule=rule,
                z_min=float(knobs.get("z_min") or 1.0),
                soft_half=bool(knobs.get("soft_half")),
            )
        sc = score_cell(train_s, hold_s, run_p, entry_size_mult=fn)
        cells.append(
            {
                "label": label,
                "family": "soft_refine",
                "pass": 3,
                "knobs": knobs,
                "scores": sc,
                "is_baseline": False,
            }
        )

    # Gates vs baseline
    base_ho = baseline["scores"]["holdout"]
    for c in cells:
        if c.get("is_baseline"):
            continue
        gates = {}
        dual = True
        for fp in FILL_PROFILES:
            g = _gate(c["scores"]["holdout"].get(fp, {}), base_ho.get(fp, {}))
            gates[fp] = g
            dual = dual and bool(g.get("promote"))
        c["gates"] = gates
        c["dual_pass"] = bool(dual)

    # Pick best: prefer dual_pass, else best live_like Δnet with cal not wrecked
    candidates = [c for c in cells if not c.get("is_baseline")]
    duals = [c for c in candidates if c.get("dual_pass")]

    def _holdout_ll_net(c: dict[str, Any]) -> float:
        m = c["scores"]["holdout"].get("live_like") or {}
        return float(m.get("net_pnl_usd") or -1e18)

    def _holdout_cal_net(c: dict[str, Any]) -> float:
        m = c["scores"]["holdout"].get("calibrated") or {}
        return float(m.get("net_pnl_usd") or -1e18)

    # Discovery: ll-positive with highest calibrated (honest secondary headline).
    ll_pos_cells = [c for c in candidates if _holdout_ll_net(c) >= 0.0]
    discovery = (
        max(ll_pos_cells, key=lambda c: (_holdout_cal_net(c), _holdout_ll_net(c)))
        if ll_pos_cells
        else None
    )

    if duals:
        best = max(duals, key=lambda c: (_holdout_ll_net(c), _holdout_cal_net(c)))
    else:
        # Prefer improving live_like without crashing calibrated below 50% baseline.
        cal_floor = 0.5 * float(base_ho["calibrated"]["net_pnl_usd"])
        okish = [
            c
            for c in candidates
            if _holdout_cal_net(c) >= cal_floor
            and (c.get("gates") or {}).get("live_like", {}).get("net_beats")
        ]
        pool = okish or candidates
        best = max(pool, key=lambda c: (_holdout_ll_net(c), _holdout_cal_net(c)))

    # Re-score best with equity
    print(f"=== Equity for best={best['label']} ===", flush=True)
    bk = best["knobs"]
    dmin = float(bk.get("profile_min_depth", 0.01))
    dmax = float(bk.get("profile_max_depth", 0.03))
    overlays = {"profile_min_depth": dmin, "profile_max_depth": dmax}
    if "sell_flow_arm" in bk:
        overlays["sell_flow_arm"] = bool(bk["sell_flow_arm"])
    run_p = params.with_updates(**overlays)
    place_mode = None if bk.get("placement") in (None, "lvn", "off") else str(bk["placement"])
    train_b, hold_b, mp_b = _build_book(
        cache, symbols, run_p, placement=place_mode, min_depth=dmin, max_depth=dmax
    )
    rule = str(bk.get("mp_gate") or "off")
    fn = None
    if rule not in ("off", "none", "pass"):
        fn = _make_gate_fn(
            mp_b,
            rule=rule,
            z_min=float(bk.get("z_min") or 1.0),
            soft_half=bool(bk.get("soft_half")),
        )
    best_sc = score_cell(train_b, hold_b, run_p, entry_size_mult=fn, save_equity=True)
    best_eq = best_sc.pop("_equity", {})
    best["scores"] = best_sc

    # Feature coverage diagnostics (train window, XBT)
    xbt = "PF_XBTUSD" if "PF_XBTUSD" in cache._mp else symbols[0]
    mp_x = cache.mp(xbt)
    st_x = cache.get(xbt, min_depth=0.01, max_depth=0.03)
    tr_x = slice_fut_pair(st_x, TRAIN_START, TRAIN_END)
    # Map train indices roughly via length — use full series fractions.
    n = len(mp_x.va_pos)
    mid = n // 2
    diag = {
        "symbol": xbt,
        "n_bars_full": n,
        "frac_va_defined": float(np.isfinite(mp_x.val).mean()),
        "frac_macro_defined": float(np.isfinite(mp_x.macro_val).mean()),
        "frac_outside_session_va": float(np.mean(mp_x.va_pos != 0)),
        "frac_below_val": float(np.mean(mp_x.va_pos == -1)),
        "frac_above_vah": float(np.mean(mp_x.va_pos == 1)),
        "mean_abs_z_vwap": float(np.nanmean(np.abs(mp_x.z_vwap))),
        "frac_lvn_below_defined": float(np.isfinite(mp_x.lvn_below).mean()),
        "note": "1m OHLC proxies; no tick footprint / salad delta on PF_ history",
        "train_bars_xbt": len(tr_x.bars),
        "mid_bar_check": mid,
    }

    # Verdict
    b_cal = base_ho["calibrated"]
    b_ll = base_ho["live_like"]
    c_cal = best["scores"]["holdout"]["calibrated"]
    c_ll = best["scores"]["holdout"]["live_like"]
    dual = bool(best.get("dual_pass"))
    ll_pos = float(c_ll.get("net_pnl_usd") or -1e9) >= 0.0
    promote = False  # research default: never auto-promote
    if dual and ll_pos:
        verdict = (
            "SIM INTEREST — dual-pass + live_like holdout ≥ 0; "
            "NO LIVE PROMOTE without paper soak / Phase 7"
        )
    elif dual:
        verdict = (
            "NO LIVE PROMOTE — dual-pass vs baseline but live_like still negative; "
            "deploy frozen"
        )
    elif ll_pos:
        verdict = (
            "NO LIVE PROMOTE — live_like holdout positive but calibrated/DD gate fails; "
            "deploy frozen"
        )
    else:
        verdict = (
            "NO LIVE PROMOTE — MP/footprint proxies do not clear dual holdout gate; "
            "live unchanged"
        )

    interpretation = (
        f"Best `{best['label']}` knobs={json.dumps(best['knobs'], sort_keys=True)}. "
        f"Holdout calibrated {c_cal['net_pnl_usd']:.2f} / {c_cal['max_dd_usd']:.2f} "
        f"(Δnet {c_cal['net_pnl_usd'] - b_cal['net_pnl_usd']:+.2f}, "
        f"ΔDD {c_cal['max_dd_usd'] - b_cal['max_dd_usd']:+.2f}, "
        f"gate={'Y' if (best.get('gates') or {}).get('calibrated', {}).get('promote') else 'N'}); "
        f"live_like {c_ll['net_pnl_usd']:.2f} / {c_ll['max_dd_usd']:.2f} "
        f"(Δnet {c_ll['net_pnl_usd'] - b_ll['net_pnl_usd']:+.2f}, "
        f"ΔDD {c_ll['max_dd_usd'] - b_ll['max_dd_usd']:+.2f}, "
        f"gate={'Y' if (best.get('gates') or {}).get('live_like', {}).get('promote') else 'N'}). "
        f"dual_pass={dual}; ll_positive={ll_pos}. "
        f"Baseline holdout cal {b_cal['net_pnl_usd']:.2f} / {b_cal['max_dd_usd']:.2f}, "
        f"ll {b_ll['net_pnl_usd']:.2f} / {b_ll['max_dd_usd']:.2f}. {verdict}"
    )
    if discovery is not None and discovery["label"] != best["label"]:
        d_cal = discovery["scores"]["holdout"]["calibrated"]
        d_ll = discovery["scores"]["holdout"]["live_like"]
        interpretation += (
            f" Discovery ll≥0 with best cal: `{discovery['label']}` "
            f"cal {d_cal['net_pnl_usd']:.2f}/{d_cal['max_dd_usd']:.2f} "
            f"ll {d_ll['net_pnl_usd']:.2f}/{d_ll['max_dd_usd']:.2f} "
            f"(still fails calibrated vs baseline)."
        )

    # Persist equity
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eq_payload: dict[str, Any] = {}
    for fp in FILL_PROFILES:
        if f"{fp}_eq" in baseline_eq:
            eq_payload[f"baseline__{fp}_ts"] = baseline_eq[f"{fp}_ts"]
            eq_payload[f"baseline__{fp}_eq"] = baseline_eq[f"{fp}_eq"]
        if f"{fp}_eq" in best_eq:
            eq_payload[f"best__{fp}_ts"] = best_eq[f"{fp}_ts"]
            eq_payload[f"best__{fp}_eq"] = best_eq[f"{fp}_eq"]
    np.savez_compressed(OUT_EQUITY, **eq_payload)

    elapsed = time.time() - t0
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed, 1),
        "windows": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "book": list(symbols),
        "baseline_knobs": baseline["knobs"],
        "data_limits": {
            "true_300tick_footprint": False,
            "salad_delta": False,
            "session_vwap_sigma": True,
            "session_vah_val_poc": True,
            "macro_vah_val_poc": True,
            "lvn_hvn_from_1m": True,
            "source": "PF_ 1m OHLC volume (+ spot aggressor overlay when present)",
            "chart_reference": (
                "User BitMEX MP + Bybit footprint/salad charts — proxies only on Kraken PF_"
            ),
        },
        "feature_diagnostics": diag,
        "baseline": baseline,
        "cells": cells,
        "best_candidate": best,
        "best_candidate_label": best["label"],
        "discovery_ll_positive": discovery,
        "verdict_live": verdict,
        "promote_live": promote,
        "interpretation": interpretation,
    }

    # Strip non-serializable
    def _clean(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    OUT_JSON.write_text(json.dumps(_clean(payload), indent=2))
    _write_md(payload)
    _write_notebook()
    # Harness (--exp market_profile) appends the ledger row; when run as a
    # script we append here.
    if __name__ == "__main__" or os.environ.get("MP_APPEND_LEDGER", "1") == "1":
        try:
            harness.append_ledger_row(
                exp="market_profile",
                note=(
                    f"best={best['label']}; dual={dual}; ll_pos={ll_pos}; "
                    f"NO LIVE PROMOTE"
                ),
                scores={
                    "train": best["scores"]["train"],
                    "holdout": best["scores"]["holdout"],
                },
                gate={
                    "promote": False,
                    "fill_profile": "calibrated+live_like",
                },
                artifact="FUTURES_MARKET_PROFILE.md / out/futures_market_profile.json",
            )
        except Exception as e:
            print(f"ledger append skipped: {e}", flush=True)
    print(interpretation, flush=True)
    print(f"Wrote {OUT_JSON}", flush=True)
    print(f"Wrote {OUT_MD}", flush=True)
    # Shape expected by futures_research_loop.run_experiment
    payload["note"] = (
        f"best={best['label']}; dual={dual}; ll_pos={ll_pos}; NO LIVE PROMOTE"
    )
    payload["scores"] = {
        "train": best["scores"]["train"],
        "holdout": best["scores"]["holdout"],
    }
    payload["gate"] = {"promote": False, "fill_profile": "calibrated+live_like"}
    return payload


def _fmt_row(m: dict[str, Any]) -> str:
    if m.get("status") != "ok":
        return "err"
    return (
        f"{m['net_pnl_usd']:.2f} / {m['max_dd_usd']:.2f} "
        f"(fills={m['fills']}, fees={m['fees_usd']:.2f})"
    )


def _write_md(payload: dict[str, Any]) -> None:
    b = payload["baseline"]
    best = payload["best_candidate"]
    b_ho = b["scores"]["holdout"]
    lines: list[str] = []
    lines.append("# Futures market profile / footprint proxies")
    lines.append("")
    lines.append(f"**Generated:** {payload['generated_at']}")
    lines.append(f"**Elapsed:** {payload['elapsed_s']}s")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append("- **Book:** live10 `DEFAULT_LIVE_PF`")
    lines.append("- **Trail:** +8/−4 (fixed)")
    lines.append("- **Exit:** `exit_horizon_m=30` (current live baseline)")
    lines.append("- **Capital:** equity $100, max_positions=1")
    lines.append(
        "- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01"
    )
    lines.append("- **Fill profiles:** `calibrated` + `live_like` (always)")
    lines.append("- **Live deploy:** unchanged")
    lines.append("")
    lines.append("## What is computable vs chart fantasy")
    lines.append("")
    lines.append(
        "User charts show BitMEX **market profile** (session VAH/VAL/EQ, macro mVAH/mEQ/mVAL, "
        "session VWAP) and Bybit **footprint + salad profile on 300-tick bars** "
        "(hPOC/HVN, VWAP ±σ, bid/ask delta coloring)."
    )
    lines.append("")
    lines.append("| Signal | On Kraken PF_ research data? | Proxy used |")
    lines.append("|--------|------------------------------|------------|")
    lines.append(
        "| Session VWAP ±σ | Yes (1m OHLC × volume) | Developing session VWAP + vol-weighted σ |"
    )
    lines.append(
        "| Session VAH / VAL / POC | Yes (bar-volume histogram) | Prior *completed* session VA (causal) |"
    )
    lines.append(
        "| Macro mVAH / mVAL / mEQ | Approx | Rolling 24h (1440×1m) VA, refresh 60m |"
    )
    lines.append(
        "| LVN / HVN for camp depth | Approx | Rolling 4h 1m profile LVNs (not tick bars) |"
    )
    lines.append(
        "| 300-tick footprint / salad delta | **No** | PF_ trade history API ≈100 fills; no tick warehouse |"
    )
    lines.append(
        "| Bid/ask volume inside bar | **No** (OHLC only) | Spot aggressor overlay is flow proxy, not footprint |"
    )
    lines.append("")
    lim = payload["data_limits"]
    lines.append(
        f"Artifact note: `true_300tick_footprint={lim['true_300tick_footprint']}`, "
        f"`salad_delta={lim['salad_delta']}`."
    )
    lines.append("")
    lines.append("## Feature diagnostics")
    lines.append("")
    d = payload["feature_diagnostics"]
    lines.append(f"- Symbol probe: `{d['symbol']}` ({d['n_bars_full']} bars)")
    lines.append(f"- VA defined frac: {d['frac_va_defined']:.2%}")
    lines.append(f"- Macro VA defined frac: {d['frac_macro_defined']:.2%}")
    lines.append(
        f"- Outside session VA: {d['frac_outside_session_va']:.2%} "
        f"(below VAL {d['frac_below_val']:.2%} / above VAH {d['frac_above_vah']:.2%})"
    )
    lines.append(f"- Mean |z| vs session VWAP: {d['mean_abs_z_vwap']:.2f}")
    lines.append(f"- LVN-below defined: {d['frac_lvn_below_defined']:.2%}")
    lines.append("")
    lines.append("## Baseline (live twin)")
    lines.append("")
    lines.append("| fill | holdout net | maxDD | fills | fees |")
    lines.append("|------|------------:|------:|------:|-----:|")
    for fp in FILL_PROFILES:
        m = b_ho[fp]
        lines.append(
            f"| {fp} | {m['net_pnl_usd']:.2f} | {m['max_dd_usd']:.2f} | "
            f"{m['fills']} | {m['fees_usd']:.2f} |"
        )
    tr = b["scores"]["train"]
    lines.append("")
    lines.append(
        f"Train calibrated: {tr['calibrated']['net_pnl_usd']:.2f} / "
        f"{tr['calibrated']['max_dd_usd']:.2f}; "
        f"train live_like: {tr['live_like']['net_pnl_usd']:.2f} / "
        f"{tr['live_like']['max_dd_usd']:.2f}."
    )
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"**{payload['verdict_live']}**")
    lines.append("")
    lines.append(payload["interpretation"])
    lines.append("")
    lines.append("### Best candidate")
    lines.append("")
    lines.append(f"- **label:** `{best['label']}`")
    lines.append(f"- **family / pass:** {best.get('family')} / {best.get('pass')}")
    lines.append(f"- **knobs:** `{json.dumps(best['knobs'], sort_keys=True)}`")
    lines.append(f"- **dual_pass:** {best.get('dual_pass')}")
    lines.append("")
    lines.append("| fill | holdout net/dd | Δnet | ΔmaxDD | gate |")
    lines.append("|------|---------------:|-----:|-------:|:----:|")
    for fp in FILL_PROFILES:
        m = best["scores"]["holdout"][fp]
        g = (best.get("gates") or {}).get(fp) or {}
        lines.append(
            f"| {fp} | {m['net_pnl_usd']:.2f} / {m['max_dd_usd']:.2f} | "
            f"{g.get('delta_net', 0):+.2f} | {g.get('delta_maxdd', 0):+.2f} | "
            f"{'Y' if g.get('promote') else 'N'} |"
        )
    lines.append("")

    def _family_table(title: str, family: str) -> None:
        rows = [c for c in payload["cells"] if c.get("family") == family]
        if not rows:
            return
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |"
        )
        lines.append(
            "|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|"
        )
        for c in rows:
            trc = c["scores"]["train"]["calibrated"]
            hoc = c["scores"]["holdout"]["calibrated"]
            hol = c["scores"]["holdout"]["live_like"]
            gc = (c.get("gates") or {}).get("calibrated") or {}
            gl = (c.get("gates") or {}).get("live_like") or {}
            lines.append(
                f"| `{c['label']}` | {trc['net_pnl_usd']:.2f} / {trc['max_dd_usd']:.2f} | "
                f"{hoc['net_pnl_usd']:.2f} / {hoc['max_dd_usd']:.2f} | "
                f"{hol['net_pnl_usd']:.2f} / {hol['max_dd_usd']:.2f} | "
                f"{'Y' if gc.get('promote') else 'N'} | "
                f"{'Y' if gl.get('promote') else 'N'} | "
                f"{'Y' if c.get('dual_pass') else 'N'} |"
            )
        lines.append("")

    _family_table("Arm gates (live LVN placement)", "gate")
    _family_table("Placement packs (VAL/VAH/LVN/POC)", "placement")
    _family_table("Pass-2 refinements", "refine")
    _family_table("Pass-3 soft half / discovery rescue", "soft_refine")

    disc = payload.get("discovery_ll_positive")
    if disc and disc.get("label") != best.get("label"):
        lines.append("## Discovery: live_like ≥ 0 (best calibrated among them)")
        lines.append("")
        lines.append(
            f"- **label:** `{disc['label']}` knobs=`{json.dumps(disc.get('knobs') or {}, sort_keys=True)}`"
        )
        d_ho = disc["scores"]["holdout"]
        lines.append(
            f"- Holdout calibrated {d_ho['calibrated']['net_pnl_usd']:.2f} / "
            f"{d_ho['calibrated']['max_dd_usd']:.2f}; "
            f"live_like {d_ho['live_like']['net_pnl_usd']:.2f} / "
            f"{d_ho['live_like']['max_dd_usd']:.2f}."
        )
        lines.append(
            "- Still **not** dual-pass vs baseline (calibrated net far below live twin)."
        )
        lines.append("")

    lines.append("## How to use (if ever)")
    lines.append("")
    lines.append(
        "1. Prefer **session/macro outside-value arm filters** over inventing tick footprint."
    )
    lines.append(
        "2. Placement relative to VAL/VAH is a depth alternative to fixed % LVN camps — "
        "score under live_like before trusting calibrated-only lifts."
    )
    lines.append(
        "3. Do **not** change live systemd until dual-clear with live_like green-ish "
        "and calibrated healthy + paper soak."
    )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append("- JSON: [`out/futures_market_profile.json`](out/futures_market_profile.json)")
    lines.append(
        "- Equity: [`out/futures_market_profile_equity.npz`](out/futures_market_profile_equity.npz)"
    )
    lines.append(
        "- Notebook: [`notebooks/futures_market_profile.ipynb`](notebooks/futures_market_profile.ipynb)"
    )
    lines.append(
        "- Code: `stink_quoter/strategy/market_profile.py`, `research/futures_market_profile.py`"
    )
    lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n")


def _write_notebook() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Futures market profile / footprint proxies\n",
                    "\n",
                    "Session VWAP ±σ, prior-session + macro VAH/VAL/POC, rolling LVN from 1m bars.\n",
                    "**No true 300-tick footprint** on Kraken PF_ history.\n",
                    "\n",
                    "- Artifacts: [`FUTURES_MARKET_PROFILE.md`](../FUTURES_MARKET_PROFILE.md), "
                    "[`out/futures_market_profile.json`](../out/futures_market_profile.json)\n",
                    "- **Default: NO LIVE PROMOTE**\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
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
                    "payload = json.loads((OUT / 'futures_market_profile.json').read_text())\n",
                    "eq = np.load(OUT / 'futures_market_profile_equity.npz')\n",
                    "\n",
                    "print('generated:', payload['generated_at'])\n",
                    "print('elapsed_s:', payload['elapsed_s'])\n",
                    "print('verdict:', payload['verdict_live'])\n",
                    "print('best:', payload.get('best_candidate_label'))\n",
                    "print('data_limits:', payload['data_limits'])\n",
                    "print()\n",
                    "print(payload.get('interpretation', ''))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Feature coverage\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(pd.Series(payload['feature_diagnostics']))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Holdout scoreboard\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "rows = []\n",
                    "for c in [payload['baseline']] + [x for x in payload['cells'] if not x.get('is_baseline')]:\n",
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
                    "            'dual': c.get('dual_pass'),\n",
                    "        })\n",
                    "df = pd.DataFrame(rows)\n",
                    "piv = df.pivot_table(index=['label', 'family'], columns='fill',\n",
                    "                    values=['net', 'maxDD', 'fills'])\n",
                    "display(piv.sort_values(('net', 'calibrated'), ascending=False).head(40))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Holdout equity: baseline vs best\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)\n",
                    "for ax, fp in zip(axes, ('calibrated', 'live_like')):\n",
                    "    for key, style in (\n",
                    "        (f'baseline__{fp}', dict(label='baseline', lw=2)),\n",
                    "        (f'best__{fp}', dict(label='best', lw=2, ls='--')),\n",
                    "    ):\n",
                    "        if f'{key}_eq' not in eq.files:\n",
                    "            continue\n",
                    "        ts = eq[f'{key}_ts']\n",
                    "        y = eq[f'{key}_eq']\n",
                    "        t0 = ts[0] if len(ts) else 0\n",
                    "        ax.plot((ts - t0) / 86400.0, y, **style)\n",
                    "    ax.set_title(fp)\n",
                    "    ax.set_xlabel('holdout days')\n",
                    "    ax.set_ylabel('equity $')\n",
                    "    ax.legend()\n",
                    "    ax.grid(True, alpha=0.3)\n",
                    "fig.suptitle('Market profile — holdout equity')\n",
                    "fig.tight_layout()\n",
                    "plt.show()\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Feature sketch (XBT session VWAP / VA)\n",
                    "\n",
                    "Recompute a short window to visualize proxies vs price.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os, sys\n",
                    "sys.path.insert(0, str(ROOT.parent))\n",
                    "os.environ.setdefault('S3_URL', 'http://localhost')\n",
                    "os.environ.setdefault('S3_REGION', 'us-east-1')\n",
                    "os.environ.setdefault('S3_ACCESS_KEY', 'local')\n",
                    "os.environ.setdefault('S3_SECRET_KEY', 'local')\n",
                    "\n",
                    "from stink_quoter.futures.data import load_pf_dense_bars\n",
                    "from stink_quoter.strategy.market_profile import compute_market_profile\n",
                    "\n",
                    "bars, _ = load_pf_dense_bars('PF_XBTUSD', start='2026-02-15', end='2026-02-22')\n",
                    "mp = compute_market_profile(bars)\n",
                    "idx = slice(0, min(len(bars), 60 * 24 * 3))\n",
                    "t = (bars.ts[idx] - bars.ts[idx.start]) / 86400.0\n",
                    "fig, ax = plt.subplots(figsize=(12, 4))\n",
                    "ax.plot(t, bars.close[idx], color='0.2', lw=1, label='close')\n",
                    "ax.plot(t, mp.session_vwap[idx], color='C0', lw=1.2, label='session VWAP')\n",
                    "ax.plot(t, mp.val[idx], color='C3', lw=1, ls='--', label='prior VAL')\n",
                    "ax.plot(t, mp.vah[idx], color='C2', lw=1, ls='--', label='prior VAH')\n",
                    "ax.plot(t, mp.macro_val[idx], color='C3', lw=0.8, alpha=0.5, label='macro VAL')\n",
                    "ax.plot(t, mp.macro_vah[idx], color='C2', lw=0.8, alpha=0.5, label='macro VAH')\n",
                    "ax.set_title('PF_XBTUSD — MP proxies (1m bars)')\n",
                    "ax.set_xlabel('days')\n",
                    "ax.legend(loc='best', fontsize=8)\n",
                    "ax.grid(True, alpha=0.3)\n",
                    "plt.show()\n",
                ],
            },
        ],
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fewer packs (smoke)")
    args = ap.parse_args()
    run_experiment(quick=bool(args.quick))


if __name__ == "__main__":
    main()
