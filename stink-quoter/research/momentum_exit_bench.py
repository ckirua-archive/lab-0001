#!/usr/bin/env python3
"""Holdout bench: fixed timeout vs momentum-aware exits (research only).

Replays futures stink exits on the **same entries** as a baseline sim, then
scores counterfactual exit paths (trail/stop preserved; timeout replaced or
supplemented by flow/momentum triggers). Does not touch live services.

Outputs: ``research/out/momentum_exit_bench.json``
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import load_pf_dense_bars  # noqa: E402
from stink_quoter.futures.experiments import slice_fut_pair  # noqa: E402
from stink_quoter.futures.fees import default_cost_model  # noqa: E402
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF, futures_live_params  # noqa: E402
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy  # noqa: E402
from stink_quoter.futures.sim import prepare_fut_pair, resolve_fill_profile, run_futures_backtest  # noqa: E402
from stink_quoter.strategy.exit_logic import ExitBook, evaluate_exit_with_fill, init_exit_book  # noqa: E402
from stink_quoter.futures.exit_short import evaluate_short_exit, init_short_exit_book  # noqa: E402
from stink_quoter.strategy.sim import DenseBars, _compute_features  # noqa: E402

import futures_research_loop as harness  # noqa: E402

OUT_JSON = RESEARCH / "out" / "momentum_exit_bench.json"
HOLDOUT_START = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    v = float(x[0]) if np.isfinite(x[0]) else 0.0
    out[0] = v
    for i in range(1, n):
        xi = float(x[i]) if np.isfinite(x[i]) else 0.0
        v = alpha * xi + (1.0 - alpha) * v
        out[i] = v
    return out


def flow_ema_from_bars(bars: DenseBars, *, span: int = 20) -> np.ndarray:
    buy = np.asarray(bars.buy_vol, dtype=np.float64)
    sell = np.asarray(bars.sell_vol, dtype=np.float64)
    tot = buy + sell
    imb = np.divide(buy - sell, tot, out=np.zeros(len(tot)), where=tot > 0)
    return _ema(imb, span)


def buy_share5_from_bars(bars: DenseBars) -> np.ndarray:
    sell5 = np.zeros(len(bars), dtype=np.float64)
    tot5 = np.zeros(len(bars), dtype=np.float64)
    w = 5
    sell = np.asarray(bars.sell_vol, dtype=np.float64)
    buy = np.asarray(bars.buy_vol, dtype=np.float64)
    for i in range(len(bars)):
        i0 = max(0, i - w + 1)
        sell5[i] = float(np.nansum(sell[i0 : i + 1]))
        tot5[i] = float(np.nansum((sell + buy)[i0 : i + 1]))
    return np.divide(tot5 - sell5, tot5, out=np.zeros(len(tot5)), where=tot5 > 0)


@dataclass(frozen=True)
class MomExitPolicy:
    name: str
    use_timeout: bool = True
    timeout_m: int = 30
    flow_rev_thresh: float | None = None  # long: flow_ema < -thresh; short: > +thresh
    trail_fade_thresh: float | None = None  # |flow_ema| < thresh when trail armed
    share_rev_long: float | None = None  # buy_share5 < x → long exit
    share_rev_short: float | None = None  # buy_share5 > x → short exit


POLICIES: tuple[MomExitPolicy, ...] = (
    MomExitPolicy("baseline_timeout_30m", use_timeout=True, timeout_m=30),
    MomExitPolicy("trail_only_no_timeout", use_timeout=False),
    MomExitPolicy(
        "mom_flow_rev_005",
        use_timeout=False,
        flow_rev_thresh=0.05,
    ),
    MomExitPolicy(
        "mom_flow_rev_003",
        use_timeout=False,
        flow_rev_thresh=0.03,
    ),
    MomExitPolicy(
        "mom_trail_fade_003",
        use_timeout=False,
        trail_fade_thresh=0.03,
    ),
    MomExitPolicy(
        "mom_combo_rev_fade",
        use_timeout=False,
        flow_rev_thresh=0.05,
        trail_fade_thresh=0.03,
    ),
    MomExitPolicy(
        "mom_share_rev",
        use_timeout=False,
        share_rev_long=0.45,
        share_rev_short=0.55,
    ),
    MomExitPolicy(
        "timeout_plus_flow_rev",
        use_timeout=True,
        timeout_m=30,
        flow_rev_thresh=0.05,
    ),
)


def _momentum_exit(
    policy: MomExitPolicy,
    *,
    side: str,
    book: ExitBook,
    flow_i: float,
    share_i: float,
) -> str | None:
    if policy.flow_rev_thresh is not None:
        t = float(policy.flow_rev_thresh)
        if side == "long" and flow_i < -t:
            return "flow_rev"
        if side == "short" and flow_i > t:
            return "flow_rev"
    if policy.share_rev_long is not None and side == "long":
        if share_i < float(policy.share_rev_long):
            return "flow_share_rev"
    if policy.share_rev_short is not None and side == "short":
        if share_i > float(policy.share_rev_short):
            return "flow_share_rev"
    if policy.trail_fade_thresh is not None and book.trail_armed:
        if abs(flow_i) < float(policy.trail_fade_thresh):
            return "trail_mom_fade"
    return None


def replay_trade_exit(
    *,
    params,
    bars: DenseBars,
    side: str,
    fill_i: int,
    fill_px: float,
    size: float,
    policy: MomExitPolicy,
    flow_ema: np.ndarray,
    buy_share5: np.ndarray,
    cost,
) -> dict[str, Any]:
    p = params
    n = len(bars)
    fill_ts = int(bars.ts[fill_i])
    timeout_ts = fill_ts + int(policy.timeout_m) * 60 if policy.use_timeout else fill_ts + 10**9
    ref = float(bars.high[fill_i]) if side == "long" else float(bars.low[fill_i])
    if side == "long":
        book = init_exit_book(p, fill_px=float(fill_px), ref_high=ref)
    else:
        book = init_short_exit_book(p, fill_px=float(fill_px), ref_low=ref)

    exit_i = fill_i
    exit_px = float(bars.close[fill_i])
    reason = "open"
    for j in range(fill_i + 1, n):
        tsi = int(bars.ts[j])
        hi = float(bars.high[j])
        lo = float(bars.low[j])
        cl = float(bars.close[j])
        timed_out = policy.use_timeout and tsi >= timeout_ts
        mom_reason = _momentum_exit(
            policy,
            side=side,
            book=book,
            flow_i=float(flow_ema[j]),
            share_i=float(buy_share5[j]),
        )
        if side == "long":
            slices = evaluate_exit_with_fill(
                p,
                book,
                fill_px=float(fill_px),
                high=hi,
                low=lo,
                close=cl,
                timed_out=timed_out and mom_reason is None,
            )
        else:
            slices = evaluate_short_exit(
                p,
                book,
                fill_px=float(fill_px),
                high=hi,
                low=lo,
                close=cl,
                timed_out=timed_out and mom_reason is None,
            )
        if slices:
            exit_i = j
            exit_px = float(slices[0].px)
            reason = str(slices[0].reason)
            break
        if mom_reason:
            exit_i = j
            exit_px = cl
            reason = mom_reason
            break
    else:
        exit_i = n - 1
        exit_px = float(bars.close[-1])
        reason = "eod"

    hold_m = (int(bars.ts[exit_i]) - fill_ts) / 60.0
    if side == "long":
        gross = (exit_px - fill_px) * size
    else:
        gross = (fill_px - exit_px) * size
    entry_notional = float(fill_px) * size
    exit_notional = float(exit_px) * size
    fees = cost.entry_fee_frac() * entry_notional + cost.exit_fee_frac() * exit_notional
    net = gross - fees
    return {
        "exit_i": exit_i,
        "exit_ts": int(bars.ts[exit_i]),
        "exit_px": exit_px,
        "reason": reason,
        "hold_m": hold_m,
        "gross_usd": gross,
        "net_usd": net,
        "trail_armed": bool(book.trail_armed),
    }


def _load_holdout_states(symbols: tuple[str, ...], params):
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=HOLDOUT_START, end=HOLDOUT_END)
    btc_mid = float(btc_bars.close[len(btc_bars) // 2]) if len(btc_bars) else 90_000.0
    states = []
    for sym in symbols:
        bars, funding = load_pf_dense_bars(sym, start=HOLDOUT_START, end=HOLDOUT_END)
        if len(bars) < 200:
            print(f"  skip {sym}: only {len(bars)} bars", flush=True)
            continue
        st = prepare_fut_pair(
            sym,
            bars,
            funding,
            params,
            start=HOLDOUT_START,
            end=HOLDOUT_END,
            btc_mid=btc_mid,
        )
        states.append(st)
    return states


def run_baseline(states, params, *, fill_profile: str):
    fp = resolve_fill_profile(fill_profile)
    return run_futures_backtest(
        states,
        params,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fp,
    )


def counterfactual_suite(states, params, *, fill_profile: str) -> dict[str, Any]:
    base = run_baseline(states, params, fill_profile=fill_profile)
    cost = default_cost_model()
    bar_by_pair = {st.pair: st.bars for st in states}
    flow_by_pair = {st.pair: flow_ema_from_bars(st.bars) for st in states}
    share_by_pair = {st.pair: buy_share5_from_bars(st.bars) for st in states}

    trades = list(getattr(base, "positions", []) or [])
    out: dict[str, Any] = {
        "fill_profile": fill_profile,
        "baseline_fills": len(trades),
        "baseline_net_usd": float(base.net_pnl_usd),
        "baseline_max_dd_usd": float(base.max_dd_usd),
        "baseline_avg_hold_m": float(base.avg_hold_m),
        "policies": {},
    }
    for pol in POLICIES:
        nets: list[float] = []
        holds: list[float] = []
        reasons: dict[str, int] = {}
        for t in trades:
            bars = bar_by_pair.get(t.pair)
            if bars is None:
                continue
            rep = replay_trade_exit(
                params=params,
                bars=bars,
                side=t.side,
                fill_i=int(t.fill_i),
                fill_px=float(t.fill_px),
                size=float(t.size),
                policy=pol,
                flow_ema=flow_by_pair[t.pair],
                buy_share5=share_by_pair[t.pair],
                cost=cost,
            )
            nets.append(float(rep["net_usd"]))
            holds.append(float(rep["hold_m"]))
            reasons[rep["reason"]] = reasons.get(rep["reason"], 0) + 1
        out["policies"][pol.name] = {
            "net_usd": float(sum(nets)),
            "delta_vs_baseline": float(sum(nets)) - float(base.net_pnl_usd),
            "avg_hold_m": float(np.mean(holds)) if holds else 0.0,
            "exit_reasons": reasons,
            "n": len(nets),
        }
    return out


def run_full_sim_no_timeout(states, params, *, fill_profile: str) -> dict[str, Any]:
    """Full backtest with very long horizon (trail/stop only)."""
    p = params.with_updates(exit_horizon_m=240)
    fp = resolve_fill_profile(fill_profile)
    res = run_futures_backtest(
        states,
        p,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fp,
    )
    return {
        "label": "full_sim_horizon_240m",
        "net_usd": float(res.net_pnl_usd),
        "max_dd_usd": float(res.max_dd_usd),
        "fills": int(res.fills),
        "avg_hold_m": float(res.avg_hold_m),
    }


def main() -> int:
    t0 = time.time()
    symbols = tuple(DEFAULT_LIVE_PF)
    params = futures_live_params(equity_usd=100.0)
    print(f"Loading holdout {HOLDOUT_START} → {HOLDOUT_END} …", flush=True)
    states = _load_holdout_states(symbols, params)
    if not states:
        print("No holdout states", flush=True)
        return 1

    payload: dict[str, Any] = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "holdout": [HOLDOUT_START, HOLDOUT_END],
        "symbols": [s.pair for s in states],
        "live_params": {
            "exit_mode": params.exit_mode,
            "exit_horizon_m": params.exit_horizon_m,
            "exit_trail_activate_bps": params.exit_trail_activate_bps,
            "exit_trail_bps": params.exit_trail_bps,
            "exit_early_flatten_m": params.exit_early_flatten_m,
        },
        "counterfactual": {},
        "full_sim": {},
    }

    for fp in ("calibrated", "live_like"):
        print(f"\n=== {fp} ===", flush=True)
        cf = counterfactual_suite(states, params, fill_profile=fp)
        payload["counterfactual"][fp] = cf
        base_net = cf["baseline_net_usd"]
        print(f"  baseline net={base_net:.2f} fills={cf['baseline_fills']}", flush=True)
        ranked = sorted(
            cf["policies"].items(),
            key=lambda kv: kv[1]["net_usd"],
            reverse=True,
        )
        for name, row in ranked[:5]:
            print(
                f"  {name}: net={row['net_usd']:.2f} Δ={row['delta_vs_baseline']:+.2f} "
                f"hold={row['avg_hold_m']:.1f}m reasons={row['exit_reasons']}",
                flush=True,
            )
        payload["full_sim"][fp] = run_full_sim_no_timeout(states, params, fill_profile=fp)

    payload["elapsed_s"] = time.time() - t0
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {OUT_JSON} ({payload['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
