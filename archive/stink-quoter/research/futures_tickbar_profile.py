#!/usr/bin/env python3
"""Futures stink research: Binance Vision tick-bar LVN / salad profile.

Correct path (supersedes 1m timed-bar LVN in ``futures_market_profile``):

1. Load Binance Vision USD-M daily ``aggTrades`` (S3 ``mercat-binance-vision``).
2. Build N-aggTrade tick bars with numba (default 300; also 100/500).
3. Session/macro VA + LVN + VWAP on the **tick-bar clock**, then causal asof
   map onto Kraken PF_ 1m decision bars.
4. Arm gates / placement relative to tick-bar LVN/VA; score vs live baseline
   under ``calibrated`` AND ``live_like``.

Honest cross-venue note: Binance tape → Kraken PF_ execution is a proxy
(basis / lead-lag). Research-only; no live promote unless dual-clear.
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

from stink_quoter.data.binance_vision import (
    DEFAULT_CACHE as BV_CACHE,
    coverage_report,
    ensure_range,
    load_agg_trades,
    pf_binance_symbol,
)
from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.experiments import slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import (
    FutPairState,
    prepare_fut_pair,
    run_futures_backtest,
)
from stink_quoter.strategy.market_profile import (
    MarketProfileSeries,
    compute_mp_placement_limits,
    mp_arm_ok,
)
from stink_quoter.strategy.tickbar_profile import (
    DEFAULT_TICK_N,
    TickBars,
    build_tick_bars,
    compute_tickbar_market_profile,
    map_profile_asof,
)

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_tickbar_profile.json"
OUT_EQUITY = OUT_DIR / "futures_tickbar_profile_equity.npz"
OUT_MD = RESEARCH / "FUTURES_TICKBAR_PROFILE.md"
OUT_NB = RESEARCH / "notebooks" / "futures_tickbar_profile.ipynb"
TICKBAR_CACHE = Path.home() / ".cache" / "stink-quoter" / "tickbars"

# Warmup so prior-session VA exists at train start.
TAPE_START = "2025-12-25"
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


def _tickbar_cache_path(symbol: str, tick_n: int) -> Path:
    return TICKBAR_CACHE / f"{symbol}_n{tick_n}_{TAPE_START}_{HOLDOUT_END}.npz"


def _save_tickbars(path: Path, tb: TickBars) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        symbol=np.asarray(tb.symbol),
        tick_n=np.asarray(tb.tick_n),
        start_ts=tb.start_ts,
        end_ts=tb.end_ts,
        open=tb.open,
        high=tb.high,
        low=tb.low,
        close=tb.close,
        volume=tb.volume,
        buy_vol=tb.buy_vol,
        sell_vol=tb.sell_vol,
        delta=tb.delta,
        cum_delta=tb.cum_delta,
        n_trades=tb.n_trades,
        vwap=tb.vwap,
    )


def _load_tickbars(path: Path) -> TickBars:
    z = np.load(path, allow_pickle=False)
    return TickBars(
        symbol=str(z["symbol"]),
        tick_n=int(z["tick_n"]),
        start_ts=z["start_ts"],
        end_ts=z["end_ts"],
        open=z["open"],
        high=z["high"],
        low=z["low"],
        close=z["close"],
        volume=z["volume"],
        buy_vol=z["buy_vol"],
        sell_vol=z["sell_vol"],
        delta=z["delta"],
        cum_delta=z["cum_delta"],
        n_trades=z["n_trades"],
        vwap=z["vwap"],
    )


def load_or_build_tickbars(bn_sym: str, tick_n: int) -> TickBars:
    path = _tickbar_cache_path(bn_sym, tick_n)
    if path.exists():
        return _load_tickbars(path)
    print(f"  build tick bars {bn_sym} n={tick_n} …", flush=True)
    t0 = time.time()
    ensure_range(bn_sym, TAPE_START, HOLDOUT_END)
    # Stream day-by-day to avoid holding ~100M+ trades in RAM; carry incomplete
    # N-trade group across UTC day boundaries (salad/footprint convention).
    from stink_quoter.data.binance_vision import (
        AggTrades,
        date_range,
        local_day_path,
        _read_day_arrays,
    )

    n = int(tick_n)
    rem_px = np.empty(0, dtype=np.float64)
    rem_qty = np.empty(0, dtype=np.float64)
    rem_ts = np.empty(0, dtype=np.int64)
    rem_ibm = np.empty(0, dtype=np.bool_)
    parts: list[TickBars] = []
    total_trades = 0
    for day in date_range(TAPE_START, HOLDOUT_END):
        _ids, px, qty, ts, ibm = _read_day_arrays(local_day_path(bn_sym, day))
        total_trades += int(px.size)
        if rem_px.size:
            px = np.concatenate([rem_px, px])
            qty = np.concatenate([rem_qty, qty])
            ts = np.concatenate([rem_ts, ts])
            ibm = np.concatenate([rem_ibm, ibm])
        m = int(px.size)
        usable = (m // n) * n
        if usable:
            chunk = AggTrades(
                bn_sym,
                np.arange(usable, dtype=np.int64),
                px[:usable],
                qty[:usable],
                ts[:usable],
                ibm[:usable],
            )
            parts.append(build_tick_bars(chunk, n))
        rem_px = px[usable:]
        rem_qty = qty[usable:]
        rem_ts = ts[usable:]
        rem_ibm = ibm[usable:]

    if not parts:
        empty = TickBars(
            symbol=bn_sym,
            tick_n=n,
            start_ts=np.empty(0, dtype=np.float64),
            end_ts=np.empty(0, dtype=np.float64),
            open=np.empty(0, dtype=np.float64),
            high=np.empty(0, dtype=np.float64),
            low=np.empty(0, dtype=np.float64),
            close=np.empty(0, dtype=np.float64),
            volume=np.empty(0, dtype=np.float64),
            buy_vol=np.empty(0, dtype=np.float64),
            sell_vol=np.empty(0, dtype=np.float64),
            delta=np.empty(0, dtype=np.float64),
            cum_delta=np.empty(0, dtype=np.float64),
            n_trades=np.empty(0, dtype=np.int64),
            vwap=np.empty(0, dtype=np.float64),
        )
        _save_tickbars(path, empty)
        return empty

    def cat(name: str) -> np.ndarray:
        return np.concatenate([getattr(p, name) for p in parts])

    delta = cat("delta")
    tb = TickBars(
        symbol=bn_sym,
        tick_n=n,
        start_ts=cat("start_ts"),
        end_ts=cat("end_ts"),
        open=cat("open"),
        high=cat("high"),
        low=cat("low"),
        close=cat("close"),
        volume=cat("volume"),
        buy_vol=cat("buy_vol"),
        sell_vol=cat("sell_vol"),
        delta=delta,
        cum_delta=np.cumsum(delta),
        n_trades=cat("n_trades"),
        vwap=cat("vwap"),
    )
    _save_tickbars(path, tb)
    print(
        f"    {bn_sym}: trades={total_trades:,} bars={len(tb):,} "
        f"in {time.time() - t0:.1f}s → {path.name}",
        flush=True,
    )
    return tb


class StateCache:
    def __init__(self, params, *, btc_mid: float, tick_n: int = DEFAULT_TICK_N):
        self.params = params
        self.btc_mid = btc_mid
        self.tick_n = int(tick_n)
        self._cache: dict[tuple[str, float, float], FutPairState] = {}
        self._mp: dict[str, MarketProfileSeries] = {}
        self._tb: dict[str, TickBars] = {}
        self._timing: dict[str, float] = {}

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
        if symbol not in self._mp:
            self._build_mp(symbol, st)
        return st

    def _build_mp(self, symbol: str, st: FutPairState) -> None:
        bn = pf_binance_symbol(symbol)
        t0 = time.time()
        tb = load_or_build_tickbars(bn, self.tick_n)
        mp_tick = compute_tickbar_market_profile(tb)
        mp_pf = map_profile_asof(mp_tick, tb.end_ts, st.bars.ts.astype(np.float64))
        self._tb[symbol] = tb
        self._mp[symbol] = mp_pf
        self._timing[symbol] = time.time() - t0
        print(
            f"  tickbar MP {symbol}←{bn}: bars={len(tb):,} "
            f"mapped={len(mp_pf.val):,} in {self._timing[symbol]:.1f}s",
            flush=True,
        )

    def mp(self, symbol: str) -> MarketProfileSeries:
        return self._mp[symbol]

    def tickbars(self, symbol: str) -> TickBars:
        return self._tb[symbol]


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


def run_experiment(*, quick: bool = False, tick_n: int = DEFAULT_TICK_N) -> dict[str, Any]:
    t0 = time.time()
    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    bn_syms = sorted({pf_binance_symbol(s) for s in symbols})
    print("=== Binance Vision tape coverage (local cache) ===", flush=True)
    cov = coverage_report(bn_syms, TAPE_START, HOLDOUT_END)
    for sym, row in cov.items():
        print(
            f"  {sym}: {row['present']}/{row['expected']} days "
            f"({row['bytes']/1e9:.2f} GB) missing={row['missing_n']}",
            flush=True,
        )
        if int(row["missing_n"]) > 0:
            print(f"  ensuring {sym} …", flush=True)
            ensure_range(sym, TAPE_START, HOLDOUT_END)

    print(f"=== Load live book + tick-bar profile (n={tick_n}) ===", flush=True)
    bars0, _ = load_pf_dense_bars(symbols[0], start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(bars0.close))
    cache = StateCache(params, btc_mid=btc_mid, tick_n=tick_n)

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
            "tick_n": tick_n,
        },
        "scores": baseline_scores,
        "is_baseline": True,
        "gates": {},
        "dual_pass": False,
    }
    cells: list[dict[str, Any]] = [baseline]

    gate_specs: list[tuple[str, dict[str, Any]]] = [
        ("gate_outside_va", {"mp_gate": "outside_va"}),
        ("gate_outside_macro", {"mp_gate": "outside_macro"}),
        ("gate_outside_either", {"mp_gate": "outside_either"}),
        ("gate_outside_both", {"mp_gate": "outside_both"}),
        ("gate_vwap_z1", {"mp_gate": "vwap_directional", "z_min": 1.0}),
        ("gate_vwap_z1_5", {"mp_gate": "vwap_directional", "z_min": 1.5}),
        ("gate_abs_z1_5", {"mp_gate": "vwap_away", "z_min": 1.5}),
        ("gate_skip_in_va", {"mp_gate": "in_value_skip"}),
        ("gate_lvn_aligned", {"mp_gate": "lvn_aligned"}),
    ]
    if quick:
        gate_specs = gate_specs[:4]

    print("=== Pass 1: tick-bar MP arm gates ===", flush=True)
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
                "knobs": {**knobs, "placement": "lvn", "tick_n": tick_n},
                "scores": sc,
                "is_baseline": False,
            }
        )

    place_modes = (
        "val_offset",
        "macro_val_offset",
        "lvn_outside_va",
        "lvn_outside_macro",
        "poc_depth",
    )
    if quick:
        place_modes = place_modes[:2]

    print("=== Pass 1b: tick-bar MP placement ===", flush=True)
    for mode in place_modes:
        label = f"place_{mode}"
        print(f"  {label} …", flush=True)
        train_p, hold_p, _ = _build_book(cache, symbols, params, placement=mode)
        sc = score_cell(train_p, hold_p, params)
        cells.append(
            {
                "label": label,
                "family": "placement",
                "pass": 1,
                "knobs": {"placement": mode, "mp_gate": "off", "tick_n": tick_n},
                "scores": sc,
                "is_baseline": False,
            }
        )

    print("=== Pass 2: refine ===", flush=True)
    gate_cells = [c for c in cells if c.get("family") == "gate"]
    place_cells = [c for c in cells if c.get("family") == "placement"]
    top_gates = sorted(gate_cells, key=_rank_key, reverse=True)[: (2 if quick else 3)]
    top_places = sorted(place_cells, key=_rank_key, reverse=True)[: (1 if quick else 2)]

    refine_specs: list[tuple[str, dict[str, Any]]] = []
    for g in top_gates:
        gk = dict(g["knobs"])
        refine_specs.append(
            (f"refine_{g['label']}_entry_pack", {**gk, **ENTRY_PACK, "substrate": "entry_pack"})
        )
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
                {**pk, **ENTRY_PACK, "mp_gate": "outside_va", "substrate": "entry_pack"},
            )
        )
    if top_gates and top_places:
        g0, p0 = top_gates[0], top_places[0]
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
        overlays: dict[str, Any] = {
            "profile_min_depth": dmin,
            "profile_max_depth": dmax,
        }
        if knobs.get("sell_flow_arm") is not None:
            overlays["sell_flow_arm"] = bool(knobs["sell_flow_arm"])
        run_p = params.with_updates(**overlays)
        placement = knobs.get("placement")
        place_mode = None if placement in (None, "lvn", "off") else str(placement)
        train_s, hold_s, mp_map = _build_book(
            cache, symbols, run_p, placement=place_mode, min_depth=dmin, max_depth=dmax
        )
        rule = str(knobs.get("mp_gate") or "off")
        fn = None
        if rule not in ("off", "none", "pass"):
            fn = _make_gate_fn(
                mp_map, rule=rule, z_min=float(knobs.get("z_min") or 1.0)
            )
        sc = score_cell(train_s, hold_s, run_p, entry_size_mult=fn)
        cells.append(
            {
                "label": label,
                "family": "refine",
                "pass": 2,
                "knobs": {**knobs, "tick_n": tick_n},
                "scores": sc,
                "is_baseline": False,
            }
        )

    print("=== Pass 3: soft half + discovery ===", flush=True)
    pass3_specs: list[tuple[str, dict[str, Any]]] = [
        ("soft_half_outside_va", {"mp_gate": "outside_va", "soft_half": True, "placement": "lvn"}),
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
    ]
    if quick:
        pass3_specs = pass3_specs[:3]

    for label, knobs in pass3_specs:
        print(f"  {label} …", flush=True)
        dmin = float(knobs.get("profile_min_depth", params.profile_min_depth))
        dmax = float(knobs.get("profile_max_depth", params.profile_max_depth))
        overlays = {"profile_min_depth": dmin, "profile_max_depth": dmax}
        if "sell_flow_arm" in knobs:
            overlays["sell_flow_arm"] = bool(knobs["sell_flow_arm"])
        run_p = params.with_updates(**overlays)
        placement = knobs.get("placement")
        place_mode = None if placement in (None, "lvn", "off") else str(placement)
        train_s, hold_s, mp_map = _build_book(
            cache, symbols, run_p, placement=place_mode, min_depth=dmin, max_depth=dmax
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
                "knobs": {**knobs, "tick_n": tick_n},
                "scores": sc,
                "is_baseline": False,
            }
        )

    # Sensitivity: alternate tick sizes on top train gate (not quick).
    sens_cells: list[dict[str, Any]] = []
    if not quick and top_gates:
        g0 = top_gates[0]
        for alt_n in (100, 500):
            if alt_n == tick_n:
                continue
            label = f"sens_n{alt_n}_{g0['label']}"
            print(f"=== Sensitivity {label} ===", flush=True)
            alt_cache = StateCache(params, btc_mid=btc_mid, tick_n=alt_n)
            tr_a, ho_a, mp_a = _build_book(alt_cache, symbols, params, placement=None)
            fn = _make_gate_fn(
                mp_a,
                rule=str(g0["knobs"]["mp_gate"]),
                z_min=float(g0["knobs"].get("z_min") or 1.0),
            )
            sc = score_cell(tr_a, ho_a, params, entry_size_mult=fn)
            sens_cells.append(
                {
                    "label": label,
                    "family": "tick_sensitivity",
                    "pass": 4,
                    "knobs": {**dict(g0["knobs"]), "tick_n": alt_n, "placement": "lvn"},
                    "scores": sc,
                    "is_baseline": False,
                }
            )
        cells.extend(sens_cells)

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

    candidates = [c for c in cells if not c.get("is_baseline")]
    duals = [c for c in candidates if c.get("dual_pass")]

    def _holdout_ll_net(c: dict[str, Any]) -> float:
        m = c["scores"]["holdout"].get("live_like") or {}
        return float(m.get("net_pnl_usd") or -1e18)

    def _holdout_cal_net(c: dict[str, Any]) -> float:
        m = c["scores"]["holdout"].get("calibrated") or {}
        return float(m.get("net_pnl_usd") or -1e18)

    ll_pos_cells = [c for c in candidates if _holdout_ll_net(c) >= 0.0]
    discovery = (
        max(ll_pos_cells, key=lambda c: (_holdout_cal_net(c), _holdout_ll_net(c)))
        if ll_pos_cells
        else None
    )

    if duals:
        best = max(duals, key=lambda c: (_holdout_ll_net(c), _holdout_cal_net(c)))
    else:
        cal_floor = 0.5 * float(base_ho["calibrated"]["net_pnl_usd"])
        okish = [
            c
            for c in candidates
            if _holdout_cal_net(c) >= cal_floor
            and (c.get("gates") or {}).get("live_like", {}).get("net_beats")
        ]
        pool = okish or candidates
        best = max(pool, key=lambda c: (_holdout_ll_net(c), _holdout_cal_net(c)))

    print(f"=== Equity for best={best['label']} ===", flush=True)
    bk = best["knobs"]
    best_tick = int(bk.get("tick_n") or tick_n)
    use_cache = cache if best_tick == tick_n else StateCache(params, btc_mid=btc_mid, tick_n=best_tick)
    dmin = float(bk.get("profile_min_depth", 0.01))
    dmax = float(bk.get("profile_max_depth", 0.03))
    overlays = {"profile_min_depth": dmin, "profile_max_depth": dmax}
    if "sell_flow_arm" in bk:
        overlays["sell_flow_arm"] = bool(bk["sell_flow_arm"])
    run_p = params.with_updates(**overlays)
    place_mode = None if bk.get("placement") in (None, "lvn", "off") else str(bk["placement"])
    train_b, hold_b, mp_b = _build_book(
        use_cache, symbols, run_p, placement=place_mode, min_depth=dmin, max_depth=dmax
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

    xbt = "PF_XBTUSD" if "PF_XBTUSD" in use_cache._mp else symbols[0]
    mp_x = use_cache.mp(xbt)
    tb_x = use_cache.tickbars(xbt)
    diag = {
        "symbol": xbt,
        "binance_symbol": pf_binance_symbol(xbt),
        "tick_n": best_tick,
        "n_tick_bars": len(tb_x),
        "n_pf_bars": len(mp_x.val),
        "frac_va_defined": float(np.isfinite(mp_x.val).mean()),
        "frac_macro_defined": float(np.isfinite(mp_x.macro_val).mean()),
        "frac_outside_session_va": float(np.mean(mp_x.va_pos != 0)),
        "frac_below_val": float(np.mean(mp_x.va_pos == -1)),
        "frac_above_vah": float(np.mean(mp_x.va_pos == 1)),
        "mean_abs_z_vwap": float(np.nanmean(np.abs(mp_x.z_vwap))),
        "frac_lvn_below_defined": float(np.isfinite(mp_x.lvn_below).mean()),
        "mean_bar_delta": float(np.mean(tb_x.delta)),
        "note": (
            "Binance Vision USD-M aggTrades → N-tick bars → salad/footprint VA/LVN; "
            "asof-mapped to PF_ 1m decision clock"
        ),
    }

    b_cal = base_ho["calibrated"]
    b_ll = base_ho["live_like"]
    c_cal = best["scores"]["holdout"]["calibrated"]
    c_ll = best["scores"]["holdout"]["live_like"]
    dual = bool(best.get("dual_pass"))
    ll_pos = float(c_ll.get("net_pnl_usd") or -1e9) >= 0.0
    if dual and ll_pos:
        verdict = (
            "SIM INTEREST — dual-pass + live_like holdout ≥ 0; "
            "NO LIVE PROMOTE without paper soak"
        )
    elif dual:
        verdict = (
            "NO LIVE PROMOTE — dual-pass vs baseline but live_like still negative"
        )
    elif ll_pos:
        verdict = (
            "NO LIVE PROMOTE — live_like holdout positive but calibrated/DD gate fails"
        )
    else:
        verdict = (
            "NO LIVE PROMOTE — tick-bar Binance profile does not clear dual holdout gate"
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
            f" Discovery ll≥0: `{discovery['label']}` "
            f"cal {d_cal['net_pnl_usd']:.2f}/{d_cal['max_dd_usd']:.2f} "
            f"ll {d_ll['net_pnl_usd']:.2f}/{d_ll['max_dd_usd']:.2f}."
        )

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
            "tape": [TAPE_START, HOLDOUT_END],
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "book": list(symbols),
        "tick_n_default": tick_n,
        "data": {
            "source": "Binance Vision USD-M daily aggTrades",
            "bucket": os.environ.get("S3_BINANCE_VISION_BUCKET", "mercat-binance-vision"),
            "cache": str(BV_CACHE),
            "prefix": "data/futures/um/daily/aggTrades/{SYMBOL}/",
            "schema": [
                "agg_trade_id",
                "price",
                "qty|quantity",
                "first_trade_id",
                "last_trade_id",
                "timestamp_ms|transact_time",
                "is_buyer_maker",
            ],
            "schema_note": (
                "S3 warehouse parquet uses qty + timestamp_ms; "
                "official Vision ZIP/CSV uses quantity + transact_time"
            ),
            "aggressor_rule": (
                "is_buyer_maker=false → buy (taker buy); true → sell (taker sell)"
            ),
            "pf_map": {s: pf_binance_symbol(s) for s in symbols},
            "coverage": cov,
            "cross_venue": (
                "Binance USD-M tape levels are a proxy for Kraken PF_ execution; "
                "basis and lead-lag are unhedged research risk"
            ),
        },
        "causality": (
            "Features from completed tick bars only; asof-joined to PF 1m bars with "
            "end_ts(tick_bar) <= decision_ts. Incomplete trailing aggTrade groups dropped."
        ),
        "speed": {
            "tickbar_build_s_by_pf": cache._timing,
            "numba": True,
            "note": "Hot loops: numba tick-bar pack + hist VA/LVN; parquet→numpy load outside jit",
        },
        "baseline_knobs": baseline["knobs"],
        "feature_diagnostics": diag,
        "baseline": baseline,
        "cells": cells,
        "best_candidate": best,
        "discovery_ll_positive": discovery,
        "verdict": verdict,
        "interpretation": interpretation,
        "promote_live": False,
    }

    # Strip non-JSON from cells for dump
    def _clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items() if not str(k).startswith("_")}
        if isinstance(obj, list):
            return [_clean(x) for x in obj]
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj) if isinstance(obj, np.floating) else int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    OUT_JSON.write_text(json.dumps(_clean(payload), indent=2, default=str))
    write_md(payload)
    write_notebook(payload)
    print(f"Wrote {OUT_JSON}", flush=True)
    print(f"Wrote {OUT_MD}", flush=True)
    print(verdict, flush=True)

    # Shape expected by futures_research_loop.run_experiment
    payload["note"] = (
        f"best={best['label']}; dual={dual}; ll_pos={ll_pos}; "
        f"tick_n={tick_n}; NO LIVE PROMOTE"
    )
    payload["scores"] = {
        "train": best["scores"]["train"],
        "holdout": best["scores"]["holdout"],
    }
    payload["gate"] = {
        "promote": False,
        "fill_profile": "calibrated+live_like",
        "reason": verdict,
    }

    if os.environ.get("MP_APPEND_LEDGER", "1") != "0":
        try:
            harness.append_ledger_row(
                exp="tickbar_profile",
                note=payload["note"],
                scores=payload["scores"],
                gate=payload["gate"],
                artifact="FUTURES_TICKBAR_PROFILE.md / out/futures_tickbar_profile.json",
            )
        except Exception as e:
            print(f"ledger append skipped: {e}", flush=True)

    return payload


def write_md(payload: dict[str, Any]) -> None:
    d = payload["feature_diagnostics"]
    base = payload["baseline"]
    best = payload["best_candidate"]
    b_ho = base["scores"]["holdout"]
    lines: list[str] = []
    lines.append("# Futures tick-bar Binance Vision profile")
    lines.append("")
    lines.append(f"**Generated:** {payload['generated_at']}")
    lines.append(f"**Elapsed:** {payload['elapsed_s']}s")
    lines.append("")
    lines.append("## Why not 1m timed-bar LVN")
    lines.append("")
    lines.append(
        "The prior [`FUTURES_MARKET_PROFILE.md`](FUTURES_MARKET_PROFILE.md) probe used "
        "**PF_ 1m OHLC volume histograms** as a market-profile / footprint stand-in. "
        "That is the wrong proxy for salad/footprint charts: timed bars smear trade "
        "intensity and invent LVNs from OHLC sampling. **This study is the correct path:** "
        "Binance Vision USD-M `aggTrades` → N-tick bars (default 300) → volume profile / "
        "LVN / VA / session VWAP / delta, causally asof-mapped onto the Kraken PF_ "
        "decision clock."
    )
    lines.append("")
    lines.append("## Data")
    lines.append("")
    data = payload["data"]
    lines.append(f"- **Source:** {data['source']}")
    lines.append(f"- **Bucket:** `{data['bucket']}`")
    lines.append(f"- **Local cache:** `{data['cache']}`")
    lines.append(f"- **Prefix:** `{data['prefix']}`")
    lines.append(f"- **Schema:** `{', '.join(data['schema'])}`")
    lines.append(f"- **Aggressor:** {data['aggressor_rule']}")
    lines.append(f"- **Tape window:** {payload['windows']['tape'][0]} → {payload['windows']['tape'][1]}")
    lines.append(
        f"- **Train / holdout:** {payload['windows']['train'][0]}→{payload['windows']['train'][1]} / "
        f"{payload['windows']['holdout'][0]}→{payload['windows']['holdout'][1]}"
    )
    lines.append(f"- **Tick size:** {payload['tick_n_default']} aggTrades/bar (sensitivity 100/500)")
    lines.append(f"- **Cross-venue:** {data['cross_venue']}")
    lines.append(f"- **Causality:** {payload['causality']}")
    lines.append("")
    lines.append("| PF_ | Binance UM | days present |")
    lines.append("|-----|------------|-------------:|")
    for pf, bn in data["pf_map"].items():
        row = data["coverage"].get(bn) or {}
        lines.append(
            f"| `{pf}` | `{bn}` | {row.get('present', '?')}/{row.get('expected', '?')} |"
        )
    lines.append("")
    lines.append("## Feature diagnostics")
    lines.append("")
    lines.append(f"- Probe: `{d['symbol']}` ← `{d['binance_symbol']}` @ {d['tick_n']}-tick")
    lines.append(f"- Tick bars: {d['n_tick_bars']:,}; PF bars mapped: {d['n_pf_bars']:,}")
    lines.append(f"- VA defined: {d['frac_va_defined']:.2%}")
    lines.append(f"- Macro VA defined: {d['frac_macro_defined']:.2%}")
    lines.append(
        f"- Outside session VA: {d['frac_outside_session_va']:.2%} "
        f"(below VAL {d['frac_below_val']:.2%} / above VAH {d['frac_above_vah']:.2%})"
    )
    lines.append(f"- Mean |z| VWAP: {d['mean_abs_z_vwap']:.2f}")
    lines.append(f"- LVN-below defined: {d['frac_lvn_below_defined']:.2%}")
    lines.append(f"- Mean tick-bar delta: {d['mean_bar_delta']:.4f}")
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
    tr = base["scores"]["train"]
    lines.append("")
    lines.append(
        f"Train calibrated: {tr['calibrated']['net_pnl_usd']:.2f} / {tr['calibrated']['max_dd_usd']:.2f}; "
        f"train live_like: {tr['live_like']['net_pnl_usd']:.2f} / {tr['live_like']['max_dd_usd']:.2f}."
    )
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"**{payload['verdict']}**")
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
        g = (best.get("gates") or {}).get(fp) or {}
        c = best["scores"]["holdout"][fp]
        b = b_ho[fp]
        lines.append(
            f"| {fp} | {c['net_pnl_usd']:.2f} / {c['max_dd_usd']:.2f} | "
            f"{c['net_pnl_usd'] - b['net_pnl_usd']:+.2f} | "
            f"{c['max_dd_usd'] - b['max_dd_usd']:+.2f} | "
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
            trc = c["scores"]["train"].get("calibrated") or {}
            hoc = c["scores"]["holdout"].get("calibrated") or {}
            hol = c["scores"]["holdout"].get("live_like") or {}
            gc = (c.get("gates") or {}).get("calibrated") or {}
            gl = (c.get("gates") or {}).get("live_like") or {}
            lines.append(
                f"| `{c['label']}` | "
                f"{trc.get('net_pnl_usd', float('nan')):.2f} / {trc.get('max_dd_usd', float('nan')):.2f} | "
                f"{hoc.get('net_pnl_usd', float('nan')):.2f} / {hoc.get('max_dd_usd', float('nan')):.2f} | "
                f"{hol.get('net_pnl_usd', float('nan')):.2f} / {hol.get('max_dd_usd', float('nan')):.2f} | "
                f"{'Y' if gc.get('promote') else 'N'} | "
                f"{'Y' if gl.get('promote') else 'N'} | "
                f"{'Y' if c.get('dual_pass') else 'N'} |"
            )
        lines.append("")

    _family_table("Arm gates (live LVN placement + tick-bar MP)", "gate")
    _family_table("Placement packs (VAL/VAH/LVN/POC from tick bars)", "placement")
    _family_table("Refine", "refine")
    _family_table("Soft / discovery", "soft_refine")
    _family_table("Tick-size sensitivity", "tick_sensitivity")

    lines.append("## Speed")
    lines.append("")
    spd = payload.get("speed") or {}
    lines.append(f"- Numba JIT: {spd.get('numba')}")
    lines.append(f"- Note: {spd.get('note')}")
    for pf, sec in (spd.get("tickbar_build_s_by_pf") or {}).items():
        lines.append(f"- `{pf}` profile map: {sec:.1f}s")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append("- JSON: [`out/futures_tickbar_profile.json`](out/futures_tickbar_profile.json)")
    lines.append("- Equity: [`out/futures_tickbar_profile_equity.npz`](out/futures_tickbar_profile_equity.npz)")
    lines.append("- Notebook: [`notebooks/futures_tickbar_profile.ipynb`](notebooks/futures_tickbar_profile.ipynb)")
    lines.append(
        "- Code: `stink_quoter/data/binance_vision.py`, "
        "`stink_quoter/strategy/tickbar_profile.py`, "
        "`research/futures_tickbar_profile.py`"
    )
    lines.append("")
    lines.append("## Live deploy")
    lines.append("")
    lines.append("**Unchanged.** Research-only; `promote_live=false`.")
    OUT_MD.write_text("\n".join(lines) + "\n")


def write_notebook(payload: dict[str, Any]) -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Futures tick-bar Binance Vision profile\n",
                    "\n",
                    "N-tick bars from Binance Vision USD-M aggTrades → salad/footprint VA/LVN,\n",
                    "asof-mapped onto Kraken PF_ 1m decision clock. **Not** 1m OHLC LVN.\n",
                    "\n",
                    f"Verdict: **{payload['verdict']}**\n",
                    "\n",
                    "[`out/futures_tickbar_profile.json`](../out/futures_tickbar_profile.json)\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "import json\n",
                    "from pathlib import Path\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "\n",
                    "OUT = Path('..') / 'out'\n",
                    "payload = json.loads((OUT / 'futures_tickbar_profile.json').read_text())\n",
                    "eq = np.load(OUT / 'futures_tickbar_profile_equity.npz')\n",
                    "print(payload['verdict'])\n",
                    "print('best', payload['best_candidate']['label'])\n",
                    "print(payload['feature_diagnostics'])\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "fig, ax = plt.subplots(figsize=(10, 4))\n",
                    "for fp, color in (('calibrated', 'C0'), ('live_like', 'C1')):\n",
                    "    ts = eq[f'baseline__{fp}_ts']\n",
                    "    ax.plot(ts, eq[f'baseline__{fp}_eq'], color=color, alpha=0.35, label=f'base {fp}')\n",
                    "    if f'best__{fp}_eq' in eq:\n",
                    "        ax.plot(eq[f'best__{fp}_ts'], eq[f'best__{fp}_eq'], color=color, label=f'best {fp}')\n",
                    "ax.set_title('Holdout equity — tick-bar profile vs baseline')\n",
                    "ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "import sys\n",
                    "from pathlib import Path\n",
                    "ROOT = Path('../..').resolve()\n",
                    "sys.path.insert(0, str(ROOT))\n",
                    "from stink_quoter.data.binance_vision import load_agg_trades, pf_binance_symbol\n",
                    "from stink_quoter.strategy.tickbar_profile import build_tick_bars, compute_tickbar_market_profile\n",
                    "\n",
                    "tr = load_agg_trades('BTCUSDT', '2026-01-15', '2026-01-16')\n",
                    "tb = build_tick_bars(tr, 300)\n",
                    "mp = compute_tickbar_market_profile(tb)\n",
                    "print(len(tr), 'aggTrades →', len(tb), 'tick bars')\n",
                    "print('delta mean', float(tb.delta.mean()), 'VA defined', float(np.isfinite(mp.val).mean()))\n",
                ],
            },
        ],
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tick-n", type=int, default=DEFAULT_TICK_N)
    args = ap.parse_args(argv)
    run_experiment(quick=bool(args.quick), tick_n=int(args.tick_n))


if __name__ == "__main__":
    main()
