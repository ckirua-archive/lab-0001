#!/usr/bin/env python3
"""Futures research: VA-line make / mid-exit (tick-bar Binance Vision primary).

User idea from MP chart: rest at VAL/VAH, exit at mid (VA midpoint / VWAP / POC);
optional one-sided outside-value arm; optional inventory skew toward mid to flatten.

Primary path: Binance Vision → 300-tick bars → VA (same substrate as
``futures_tickbar_profile``). Optional 1m OHLC VA shown for chart comparison only.

Score under calibrated AND live_like; train 2026-01-01→02-15 / holdout 02-15→04-01.
NO LIVE PROMOTE unless dual-clear.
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

from stink_quoter.data.binance_vision import coverage_report, ensure_range, pf_binance_symbol
from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.experiments import slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import FutPairState, prepare_fut_pair, run_futures_backtest
from stink_quoter.strategy.market_profile import MarketProfileSeries, compute_market_profile
from stink_quoter.strategy.tickbar_profile import (
    DEFAULT_TICK_N,
    compute_tickbar_market_profile,
    map_profile_asof,
)
from stink_quoter.strategy.va_mid_exit import (
    compute_va_line_limits,
    lean_limits_toward_mid,
    mid_target_series,
)

import futures_research_loop as harness
import futures_tickbar_profile as tbp

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_va_mid_exit.json"
OUT_EQUITY = OUT_DIR / "futures_va_mid_exit_equity.npz"
OUT_PLOT = OUT_DIR / "futures_va_mid_exit_levels.npz"
OUT_MD = RESEARCH / "FUTURES_VA_MID_EXIT.md"
OUT_NB = RESEARCH / "notebooks" / "futures_va_mid_exit.ipynb"

TAPE_START = tbp.TAPE_START
TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END
FILL_PROFILES = ("calibrated", "live_like")

VA_MAX_DEPTH = 0.08
VA_MIN_DEPTH = 0.0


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


def _run(states, params, *, fill_profile: str, max_pos: int = 1):
    pp = params.with_updates(max_positions=int(max_pos))
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=int(max_pos),
        fill_profile=fill_profile,
    )


class StateCache:
    def __init__(self, params, *, btc_mid: float, tick_n: int = DEFAULT_TICK_N):
        self.params = params
        self.btc_mid = btc_mid
        self.tick_n = int(tick_n)
        self._base: dict[str, FutPairState] = {}
        self._mp_tick: dict[str, MarketProfileSeries] = {}
        self._mp_1m: dict[str, MarketProfileSeries] = {}
        self._timing: dict[str, float] = {}

    def base(self, symbol: str) -> FutPairState:
        if symbol in self._base:
            return self._base[symbol]
        proxy = default_spot_proxy(symbol)
        if proxy:
            PF_TO_SPOT[symbol] = proxy
        bars, funding = load_pf_dense_bars(
            symbol, start=TRAIN_START, end=HOLDOUT_END, spot_flow=True
        )
        st = prepare_fut_pair(
            symbol,
            bars,
            funding,
            self.params,
            spot_pair=proxy,
            start=TRAIN_START,
            end=HOLDOUT_END,
            btc_mid=self.btc_mid,
        )
        self._base[symbol] = st
        t0 = time.time()
        tb = tbp.load_or_build_tickbars(pf_binance_symbol(symbol), self.tick_n)
        mp_tick = compute_tickbar_market_profile(tb)
        self._mp_tick[symbol] = map_profile_asof(
            mp_tick, tb.end_ts, st.bars.ts.astype(np.float64)
        )
        self._mp_1m[symbol] = compute_market_profile(st.bars)
        self._timing[symbol] = time.time() - t0
        print(
            f"  VA levels {symbol}: tick-map {self._timing[symbol]:.1f}s "
            f"(n={self.tick_n})",
            flush=True,
        )
        return st

    def mp(self, symbol: str, *, substrate: str = "tick") -> MarketProfileSeries:
        self.base(symbol)
        return self._mp_tick[symbol] if substrate == "tick" else self._mp_1m[symbol]


def _clone_va_state(
    st: FutPairState,
    mp: MarketProfileSeries,
    *,
    mid_kind: str,
    va_source: str,
    one_sided: bool,
    inv_skew: bool,
    lean_frac: float,
    max_depth: float = VA_MAX_DEPTH,
) -> FutPairState:
    close = np.asarray(st.bars.close, dtype=np.float64)
    long_lim, short_lim = compute_va_line_limits(
        close,
        mp,
        va_source=va_source,
        one_sided=one_sided,
        max_depth=max_depth,
        min_depth=VA_MIN_DEPTH,
        ref_high=st.feat_long.ref_high,
        ref_low=st.ref_low,
    )
    mid = mid_target_series(mp, mid_kind=mid_kind, va_source=va_source)
    # Favorable mid for each side: long TP above fill, short TP below fill.
    tp_long = np.where(np.isfinite(mid) & (mid > close), mid, np.nan)
    tp_short = np.where(np.isfinite(mid) & (mid < close), mid, np.nan)
    lean_l = lean_s = None
    if inv_skew:
        lean_l, lean_s = lean_limits_toward_mid(
            long_lim, short_lim, mid, close, lean_frac=lean_frac
        )
    return FutPairState(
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
        lean_long_limits=lean_l,
        lean_short_limits=lean_s,
        inv_skew=bool(inv_skew),
    )


def _build_book(
    cache: StateCache,
    symbols: tuple[str, ...],
    *,
    mid_kind: str,
    va_source: str,
    one_sided: bool = False,
    inv_skew: bool = False,
    lean_frac: float = 0.5,
    substrate: str = "tick",
    max_depth: float = VA_MAX_DEPTH,
) -> tuple[list[FutPairState], list[FutPairState]]:
    full: list[FutPairState] = []
    for sym in symbols:
        st0 = cache.base(sym)
        mp = cache.mp(sym, substrate=substrate)
        full.append(
            _clone_va_state(
                st0,
                mp,
                mid_kind=mid_kind,
                va_source=va_source,
                one_sided=one_sided,
                inv_skew=inv_skew,
                lean_frac=lean_frac,
                max_depth=max_depth,
            )
        )
    train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in full]
    hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in full]
    return train, hold


def score_cell(
    train_st,
    hold_st,
    params,
    *,
    max_pos: int = 1,
    save_equity: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {"train": {}, "holdout": {}, "status": "ok"}
    equity: dict[str, Any] = {}
    for split, states in (("train", train_st), ("holdout", hold_st)):
        for fp in FILL_PROFILES:
            try:
                res = _run(states, params, fill_profile=fp, max_pos=max_pos)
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


def _rank_train(cell: dict[str, Any]) -> tuple[float, float]:
    tr = cell.get("scores", {}).get("train", {})
    ll = tr.get("live_like") or {}
    cal = tr.get("calibrated") or {}
    if ll.get("status") != "ok":
        return (-1e18, -1e18)
    return (
        float(ll.get("net_pnl_usd") or -1e18),
        float(cal.get("net_pnl_usd") or -1e18),
    )


def run_experiment(*, quick: bool = False, tick_n: int = DEFAULT_TICK_N) -> dict[str, Any]:
    t0 = time.time()
    params_base = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    bn_syms = sorted({pf_binance_symbol(s) for s in symbols})
    print("=== Tape coverage ===", flush=True)
    cov = coverage_report(bn_syms, TAPE_START, HOLDOUT_END)
    for sym, row in cov.items():
        if int(row["missing_n"]) > 0:
            ensure_range(sym, TAPE_START, HOLDOUT_END)

    print(f"=== Load book + tick-bar VA (n={tick_n}) ===", flush=True)
    bars0, _ = load_pf_dense_bars(symbols[0], start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(bars0.close))
    cache = StateCache(params_base, btc_mid=btc_mid, tick_n=tick_n)

    # Baseline: live LVN trail (no VA overlays).
    base_full = [cache.base(s) for s in symbols]
    train0 = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in base_full]
    hold0 = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in base_full]
    print("=== Baseline live trail +8/−4 ===", flush=True)
    baseline_scores = score_cell(train0, hold0, params_base, save_equity=True)
    baseline_eq = baseline_scores.pop("_equity", {})
    baseline = {
        "label": "baseline_live",
        "family": "baseline",
        "knobs": {
            "exit_mode": "trail",
            "exit_trail_activate_bps": 8.0,
            "exit_trail_bps": 4.0,
            "exit_horizon_m": 30,
            "placement": "lvn",
        },
        "scores": baseline_scores,
        "is_baseline": True,
        "gates": {},
        "dual_pass": False,
    }
    cells: list[dict[str, Any]] = [baseline]

    mid_kinds = ("va_mid", "vwap", "poc")
    va_sources = ("session", "macro")
    if quick:
        mid_kinds = ("va_mid", "vwap")
        va_sources = ("session",)

    print("=== Pass 1: VA make / mid take (mid sweep) ===", flush=True)
    for mid_kind in mid_kinds:
        for va_source in va_sources:
            label = f"va_make_mid_{mid_kind}_{va_source}"
            print(f"  {label} …", flush=True)
            params = params_base.with_updates(
                exit_mode="fixed_tp",
                exit_horizon_m=60,
                sell_flow_arm=False,
            )
            tr, ho = _build_book(
                cache,
                symbols,
                mid_kind=mid_kind,
                va_source=va_source,
                one_sided=False,
            )
            sc = score_cell(tr, ho, params)
            cells.append(
                {
                    "label": label,
                    "family": "va_make_mid",
                    "pass": 1,
                    "knobs": {
                        "mid_kind": mid_kind,
                        "va_source": va_source,
                        "exit_mode": "fixed_tp",
                        "exit_horizon_m": 60,
                        "one_sided": False,
                        "substrate": "tick",
                        "tick_n": tick_n,
                        "max_depth": VA_MAX_DEPTH,
                    },
                    "scores": sc,
                    "is_baseline": False,
                }
            )

    # Trail-to-mid on best train mid from pass 1.
    make_cells = [c for c in cells if c.get("family") == "va_make_mid"]
    best_mid = max(make_cells, key=_rank_train) if make_cells else None
    if best_mid is not None:
        bk = best_mid["knobs"]
        for horizon in ((45, 90) if not quick else (60,)):
            label = f"trail_from_mid_{bk['mid_kind']}_{bk['va_source']}_h{horizon}"
            print(f"  {label} …", flush=True)
            params = params_base.with_updates(
                exit_mode="trail_from_tp",
                exit_horizon_m=int(horizon),
                exit_trail_bps=4.0,
                sell_flow_arm=False,
            )
            tr, ho = _build_book(
                cache,
                symbols,
                mid_kind=str(bk["mid_kind"]),
                va_source=str(bk["va_source"]),
            )
            sc = score_cell(tr, ho, params)
            cells.append(
                {
                    "label": label,
                    "family": "trail_from_mid",
                    "pass": 1,
                    "knobs": {
                        **bk,
                        "exit_mode": "trail_from_tp",
                        "exit_horizon_m": int(horizon),
                        "exit_trail_bps": 4.0,
                    },
                    "scores": sc,
                    "is_baseline": False,
                }
            )

    print("=== Pass 2: one-sided mean reversion into value ===", flush=True)
    onesided_mids = mid_kinds if not quick else ("va_mid",)
    for mid_kind in onesided_mids:
        for va_source in va_sources:
            label = f"onesided_{mid_kind}_{va_source}"
            print(f"  {label} …", flush=True)
            params = params_base.with_updates(
                exit_mode="fixed_tp",
                exit_horizon_m=60,
                sell_flow_arm=False,
            )
            tr, ho = _build_book(
                cache,
                symbols,
                mid_kind=mid_kind,
                va_source=va_source,
                one_sided=True,
            )
            sc = score_cell(tr, ho, params)
            cells.append(
                {
                    "label": label,
                    "family": "onesided",
                    "pass": 2,
                    "knobs": {
                        "mid_kind": mid_kind,
                        "va_source": va_source,
                        "exit_mode": "fixed_tp",
                        "exit_horizon_m": 60,
                        "one_sided": True,
                        "substrate": "tick",
                        "tick_n": tick_n,
                    },
                    "scores": sc,
                    "is_baseline": False,
                }
            )

    print("=== Pass 3: inventory / VA skew (max_pos=2, $100 budget) ===", flush=True)
    inv_fracs = (0.35, 0.5, 0.65) if not quick else (0.5,)
    # Pick mid from best train make or onesided.
    pool = [c for c in cells if c.get("family") in ("va_make_mid", "onesided")]
    seed = max(pool, key=_rank_train) if pool else best_mid
    if seed is not None:
        sk = seed["knobs"]
        for frac in inv_fracs:
            label = f"inv_skew_{sk['mid_kind']}_{sk['va_source']}_f{frac:.2f}"
            print(f"  {label} …", flush=True)
            # Halve max_notional per slot so 2 slots ≈ $100 risk.
            base_n = float(params_base.max_notional or 40.0)
            params = params_base.with_updates(
                exit_mode="fixed_tp",
                exit_horizon_m=60,
                sell_flow_arm=False,
                max_positions=2,
                max_notional=0.5 * base_n,
                inventory_size_scale=True,
            )
            tr, ho = _build_book(
                cache,
                symbols,
                mid_kind=str(sk["mid_kind"]),
                va_source=str(sk["va_source"]),
                one_sided=bool(sk.get("one_sided")),
                inv_skew=True,
                lean_frac=float(frac),
            )
            sc = score_cell(tr, ho, params, max_pos=2)
            cells.append(
                {
                    "label": label,
                    "family": "inventory",
                    "pass": 3,
                    "knobs": {
                        "mid_kind": sk["mid_kind"],
                        "va_source": sk["va_source"],
                        "one_sided": bool(sk.get("one_sided")),
                        "exit_mode": "fixed_tp",
                        "exit_horizon_m": 60,
                        "inv_skew": True,
                        "lean_frac": float(frac),
                        "max_positions": 2,
                        "max_notional": 0.5 * base_n,
                        "substrate": "tick",
                        "tick_n": tick_n,
                    },
                    "scores": sc,
                    "is_baseline": False,
                }
            )

    # Optional 1m VA ablation (chart path) — secondary, not primary score driver.
    if not quick and best_mid is not None:
        bk = best_mid["knobs"]
        label = f"ablation_1m_{bk['mid_kind']}_{bk['va_source']}"
        print(f"=== Ablation 1m VA: {label} ===", flush=True)
        params = params_base.with_updates(
            exit_mode="fixed_tp", exit_horizon_m=60, sell_flow_arm=False
        )
        tr, ho = _build_book(
            cache,
            symbols,
            mid_kind=str(bk["mid_kind"]),
            va_source=str(bk["va_source"]),
            substrate="1m",
        )
        sc = score_cell(tr, ho, params)
        cells.append(
            {
                "label": label,
                "family": "ablation_1m",
                "pass": 4,
                "knobs": {
                    **dict(bk),
                    "substrate": "1m",
                    "note": "1m OHLC VA proxy — not primary",
                },
                "scores": sc,
                "is_baseline": False,
            }
        )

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

    def _ho_ll(c):
        return float((c["scores"]["holdout"].get("live_like") or {}).get("net_pnl_usd") or -1e18)

    def _ho_cal(c):
        return float((c["scores"]["holdout"].get("calibrated") or {}).get("net_pnl_usd") or -1e18)

    duals = [c for c in candidates if c.get("dual_pass")]
    if duals:
        best = max(duals, key=lambda c: (_ho_ll(c), _ho_cal(c)))
    else:
        best = max(candidates, key=lambda c: (_ho_ll(c), _ho_cal(c)))

    # Re-score best for equity.
    print(f"=== Equity best={best['label']} ===", flush=True)
    bk = best["knobs"]
    params = params_base.with_updates(
        exit_mode=str(bk.get("exit_mode") or "fixed_tp"),
        exit_horizon_m=int(bk.get("exit_horizon_m") or 60),
        exit_trail_bps=float(bk.get("exit_trail_bps") or 4.0),
        sell_flow_arm=False,
        max_positions=int(bk.get("max_positions") or 1),
        max_notional=float(bk["max_notional"])
        if bk.get("max_notional") is not None
        else params_base.max_notional,
        inventory_size_scale=bool(bk.get("max_positions", 1) > 1),
    )
    tr_b, ho_b = _build_book(
        cache,
        symbols,
        mid_kind=str(bk.get("mid_kind") or "va_mid"),
        va_source=str(bk.get("va_source") or "session"),
        one_sided=bool(bk.get("one_sided")),
        inv_skew=bool(bk.get("inv_skew")),
        lean_frac=float(bk.get("lean_frac") or 0.5),
        substrate=str(bk.get("substrate") or "tick"),
    )
    best_sc = score_cell(
        tr_b, ho_b, params, max_pos=int(bk.get("max_positions") or 1), save_equity=True
    )
    best_eq = best_sc.pop("_equity", {})
    best["scores"] = best_sc

    # Plot payload: XBT VA lines + quotes idea (holdout window sample).
    xbt = "PF_XBTUSD" if "PF_XBTUSD" in symbols else symbols[0]
    st_x = cache.base(xbt)
    mp_x = cache.mp(xbt, substrate="tick")
    mp_1m = cache.mp(xbt, substrate="1m")
    mid_k = str(bk.get("mid_kind") or "va_mid")
    va_s = str(bk.get("va_source") or "session")
    long_lim, short_lim = compute_va_line_limits(
        st_x.bars.close,
        mp_x,
        va_source=va_s,
        one_sided=bool(bk.get("one_sided")),
        max_depth=VA_MAX_DEPTH,
        ref_high=st_x.feat_long.ref_high,
        ref_low=st_x.ref_low,
    )
    mid = mid_target_series(mp_x, mid_kind=mid_k, va_source=va_s)
    # Downsample ~5 days around mid-holdout for chart.
    ts = st_x.bars.ts.astype(np.int64)
    t0u = int(np.datetime64("2026-02-20", "s").astype(np.int64))
    t1u = int(np.datetime64("2026-02-25", "s").astype(np.int64))
    m = (ts >= t0u) & (ts < t1u)
    step = max(1, int(m.sum() // 800))
    idx = np.flatnonzero(m)[::step]
    np.savez_compressed(
        OUT_PLOT,
        ts=ts[idx],
        close=st_x.bars.close[idx],
        val=mp_x.val[idx],
        vah=mp_x.vah[idx],
        mid=mid[idx],
        long_lim=long_lim[idx],
        short_lim=short_lim[idx],
        val_1m=mp_1m.val[idx],
        vah_1m=mp_1m.vah[idx],
        mid_kind=np.asarray(mid_k),
        va_source=np.asarray(va_s),
        symbol=np.asarray(xbt),
    )

    diag = {
        "symbol": xbt,
        "binance_symbol": pf_binance_symbol(xbt),
        "tick_n": tick_n,
        "frac_va_defined": float(np.isfinite(mp_x.val).mean()),
        "frac_mid_defined": float(np.isfinite(mid).mean()),
        "frac_long_armed": float(np.isfinite(long_lim).mean()),
        "frac_short_armed": float(np.isfinite(short_lim).mean()),
        "mean_va_width_bps": float(
            np.nanmean((mp_x.vah - mp_x.val) / st_x.bars.close * 1e4)
        ),
        "primary_substrate": "tickbar_300",
        "note": "Primary scores use Binance Vision tick-bar VA; 1m VA is ablation/chart only",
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
        verdict = "NO LIVE PROMOTE — dual-pass vs baseline but live_like still negative"
    elif ll_pos:
        verdict = (
            "NO LIVE PROMOTE — live_like holdout positive but calibrated/DD gate fails"
        )
    else:
        verdict = "NO LIVE PROMOTE — VA make / mid-exit does not clear dual holdout gate"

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

    # Train-selected mid winner (among make packs).
    mid_winner = max(make_cells, key=_rank_train) if make_cells else None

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
        "tick_n": tick_n,
        "idea": (
            "Quote at tick-bar VAL/VAH; exit at mid=(VAL+VAH)/2 or session VWAP or POC; "
            "optional one-sided outside-value; optional inventory lean toward mid"
        ),
        "feature_diagnostics": diag,
        "train_mid_winner": mid_winner,
        "baseline": baseline,
        "cells": cells,
        "best_candidate": best,
        "verdict": verdict,
        "interpretation": interpretation,
        "promote_live": False,
        "speed": {"tickbar_map_s_by_pf": cache._timing, "numba": True},
        "data": {
            "source": "Binance Vision USD-M aggTrades → tick bars",
            "coverage": cov,
            "pf_map": {s: pf_binance_symbol(s) for s in symbols},
        },
    }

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
    print(verdict, flush=True)

    payload["note"] = (
        f"best={best['label']}; dual={dual}; ll_pos={ll_pos}; NO LIVE PROMOTE"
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
                exp="va_mid_exit",
                note=payload["note"],
                scores=payload["scores"],
                gate=payload["gate"],
                artifact="FUTURES_VA_MID_EXIT.md / out/futures_va_mid_exit.json",
            )
        except Exception as e:
            print(f"ledger append skipped: {e}", flush=True)
    return payload


def _row(m: dict[str, Any]) -> str:
    return (
        f"{m.get('net_pnl_usd', 0):.2f} / {m.get('max_dd_usd', 0):.2f}"
        if m.get("status") == "ok"
        else "err"
    )


def write_md(payload: dict[str, Any]) -> None:
    base = payload["baseline"]
    best = payload["best_candidate"]
    b_ho = base["scores"]["holdout"]
    lines: list[str] = []
    lines.append("# Futures VA make / mid-exit")
    lines.append("")
    lines.append(f"**Generated:** {payload['generated_at']}")
    lines.append(f"**Elapsed:** {payload['elapsed_s']}s")
    lines.append("")
    lines.append("## Idea")
    lines.append("")
    lines.append(payload["idea"])
    lines.append("")
    lines.append(
        "Primary substrate: **Binance Vision → 300-tick bars → VA** "
        "(not 1m OHLC LVN). See [`FUTURES_TICKBAR_PROFILE.md`](FUTURES_TICKBAR_PROFILE.md)."
    )
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append("- **Book:** live10 `DEFAULT_LIVE_PF`")
    lines.append("- **Baseline:** trail +8/−4, exit_horizon_m=30, LVN camps")
    lines.append("- **VA packs:** exit_mode=`fixed_tp` / `trail_from_tp`, horizon 45–90m")
    lines.append("- **Capital:** equity $100 (inventory packs: max_pos=2, half notional/slot)")
    lines.append(
        f"- **Windows:** train {payload['windows']['train'][0]}→{payload['windows']['train'][1]} / "
        f"holdout {payload['windows']['holdout'][0]}→{payload['windows']['holdout'][1]}"
    )
    lines.append("- **Fill profiles:** calibrated + live_like")
    lines.append("- **Live deploy:** unchanged (`promote_live=false`)")
    lines.append("")
    d = payload["feature_diagnostics"]
    lines.append("## Feature diagnostics (tick-bar)")
    lines.append("")
    lines.append(f"- Probe: `{d['symbol']}` ← `{d['binance_symbol']}` @ {d['tick_n']}-tick")
    lines.append(f"- VA defined: {d['frac_va_defined']:.2%}")
    lines.append(f"- Mid defined: {d['frac_mid_defined']:.2%}")
    lines.append(
        f"- Quote armed: long {d['frac_long_armed']:.2%} / short {d['frac_short_armed']:.2%}"
    )
    lines.append(f"- Mean VA width: {d['mean_va_width_bps']:.1f} bps")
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
    lines.append(
        f"\nTrain calibrated: {tr['calibrated']['net_pnl_usd']:.2f} / "
        f"{tr['calibrated']['max_dd_usd']:.2f}; "
        f"train live_like: {tr['live_like']['net_pnl_usd']:.2f} / "
        f"{tr['live_like']['max_dd_usd']:.2f}."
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
    lines.append(f"- **family:** {best.get('family')}")
    lines.append(f"- **knobs:** `{json.dumps(best['knobs'], sort_keys=True)}`")
    lines.append(f"- **dual_pass:** {best.get('dual_pass')}")
    lines.append("")
    lines.append("| fill | holdout net/dd | Δnet | ΔmaxDD | gate |")
    lines.append("|------|---------------:|-----:|-------:|:----:|")
    for fp in FILL_PROFILES:
        g = (best.get("gates") or {}).get(fp) or {}
        m = best["scores"]["holdout"][fp]
        lines.append(
            f"| {fp} | {m['net_pnl_usd']:.2f} / {m['max_dd_usd']:.2f} | "
            f"{g.get('delta_net', 0):+.2f} | {g.get('delta_maxdd', 0):+.2f} | "
            f"{'Y' if g.get('promote') else 'N'} |"
        )
    lines.append("")

    tw = payload.get("train_mid_winner")
    if tw:
        lines.append("## Train mid-definition winner (make pack)")
        lines.append("")
        lines.append(
            f"`{tw['label']}` — train cal {_row(tw['scores']['train']['calibrated'])}, "
            f"ll {_row(tw['scores']['train']['live_like'])}; "
            f"holdout cal {_row(tw['scores']['holdout']['calibrated'])}, "
            f"ll {_row(tw['scores']['holdout']['live_like'])}."
        )
        lines.append("")

    def table_family(fam: str, title: str) -> None:
        rows = [c for c in payload["cells"] if c.get("family") == fam]
        if not rows:
            return
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| label | train cal | holdout cal | holdout ll | cal gate | ll gate | dual |"
        )
        lines.append(
            "|-------|----------:|------------:|-----------:|:--------:|:-------:|:----:|"
        )
        for c in rows:
            g = c.get("gates") or {}
            lines.append(
                f"| `{c['label']}` | {_row(c['scores']['train']['calibrated'])} | "
                f"{_row(c['scores']['holdout']['calibrated'])} | "
                f"{_row(c['scores']['holdout']['live_like'])} | "
                f"{'Y' if g.get('calibrated', {}).get('promote') else 'N'} | "
                f"{'Y' if g.get('live_like', {}).get('promote') else 'N'} | "
                f"{'Y' if c.get('dual_pass') else 'N'} |"
            )
        lines.append("")

    table_family("va_make_mid", "VA make / mid take")
    table_family("trail_from_mid", "Trail-from-mid")
    table_family("onesided", "One-sided mean reversion into value")
    table_family("inventory", "Inventory / VA skew")
    table_family("ablation_1m", "Ablation: 1m OHLC VA (not primary)")

    lines.append("## Artifacts")
    lines.append("")
    lines.append("- JSON: [`out/futures_va_mid_exit.json`](out/futures_va_mid_exit.json)")
    lines.append("- Equity: [`out/futures_va_mid_exit_equity.npz`](out/futures_va_mid_exit_equity.npz)")
    lines.append("- Levels plot: [`out/futures_va_mid_exit_levels.npz`](out/futures_va_mid_exit_levels.npz)")
    lines.append("- Notebook: [`notebooks/futures_va_mid_exit.ipynb`](notebooks/futures_va_mid_exit.ipynb)")
    lines.append(
        "- Code: `stink_quoter/strategy/va_mid_exit.py`, "
        "`research/futures_va_mid_exit.py` (+ `fixed_tp` / `trail_from_tp` exit hooks)"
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
                    "# Futures VA make / mid-exit\n",
                    "\n",
                    "Tick-bar VAL/VAH quotes → exit at mid (VA midpoint / VWAP / POC).\n",
                    f"\nVerdict: **{payload['verdict']}**\n",
                    "\n",
                    "[`out/futures_va_mid_exit.json`](../out/futures_va_mid_exit.json)\n",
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
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "from IPython.display import display\n",
                    "\n",
                    "OUT = Path('..') / 'out'\n",
                    "payload = json.loads((OUT / 'futures_va_mid_exit.json').read_text())\n",
                    "eq = np.load(OUT / 'futures_va_mid_exit_equity.npz')\n",
                    "print(payload['verdict'])\n",
                    "print('best', payload['best_candidate']['label'])\n",
                    "print(payload['interpretation'])\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Holdout scorecard\n"],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "rows = []\n",
                    "for c in payload['cells']:\n",
                    "    for fp in ('calibrated', 'live_like'):\n",
                    "        m = c['scores']['holdout'][fp]\n",
                    "        g = (c.get('gates') or {}).get(fp) or {}\n",
                    "        rows.append({\n",
                    "            'label': c['label'], 'family': c.get('family'), 'fill': fp,\n",
                    "            'net': m.get('net_pnl_usd'), 'maxDD': m.get('max_dd_usd'),\n",
                    "            'fills': m.get('fills'), 'Δnet': g.get('delta_net'),\n",
                    "            'gate': g.get('promote'), 'dual': c.get('dual_pass'),\n",
                    "        })\n",
                    "df = pd.DataFrame(rows)\n",
                    "display(df.sort_values(['family', 'fill', 'net'], ascending=[True, True, False]))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Holdout equity vs baseline\n"],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "fig, ax = plt.subplots(figsize=(10, 4))\n",
                    "for fp, color in (('calibrated', 'C0'), ('live_like', 'C1')):\n",
                    "    ax.plot(eq[f'baseline__{fp}_ts'], eq[f'baseline__{fp}_eq'],\n",
                    "            color=color, alpha=0.35, label=f'base {fp}')\n",
                    "    if f'best__{fp}_eq' in eq:\n",
                    "        ax.plot(eq[f'best__{fp}_ts'], eq[f'best__{fp}_eq'],\n",
                    "                color=color, label=f'best {fp}')\n",
                    "ax.set_title('Holdout equity — VA mid-exit vs live trail baseline')\n",
                    "ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## VA lines vs quotes idea (PF_XBTUSD)\n",
                    "\n",
                    "Tick-bar VAL/VAH with mid exit target; faint 1m VA for chart comparison.\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "lv = np.load(OUT / 'futures_va_mid_exit_levels.npz', allow_pickle=True)\n",
                    "ts = lv['ts']\n",
                    "fig, ax = plt.subplots(figsize=(11, 5))\n",
                    "ax.plot(ts, lv['close'], color='0.25', lw=1.0, label='close')\n",
                    "ax.plot(ts, lv['val'], color='C0', lw=1.2, label='tick VAL')\n",
                    "ax.plot(ts, lv['vah'], color='C3', lw=1.2, label='tick VAH')\n",
                    "ax.plot(ts, lv['mid'], color='C2', lw=1.2, ls='--', label=f\"mid ({lv['mid_kind']})\")\n",
                    "ax.plot(ts, lv['val_1m'], color='C0', lw=0.8, alpha=0.35, label='1m VAL')\n",
                    "ax.plot(ts, lv['vah_1m'], color='C3', lw=0.8, alpha=0.35, label='1m VAH')\n",
                    "armed_l = np.isfinite(lv['long_lim'])\n",
                    "armed_s = np.isfinite(lv['short_lim'])\n",
                    "ax.scatter(ts[armed_l], lv['long_lim'][armed_l], s=8, c='C0',\n",
                    "           alpha=0.5, label='bid@VAL')\n",
                    "ax.scatter(ts[armed_s], lv['short_lim'][armed_s], s=8, c='C3',\n",
                    "           alpha=0.5, label='ask@VAH')\n",
                    "ax.set_title(f\"{lv['symbol']} — VA make / mid-exit idea\")\n",
                    "ax.legend(loc='best', fontsize=8); ax.grid(True, alpha=0.3)\n",
                    "plt.tight_layout()\n",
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
