"""Run PF_ futures stink experiments (long / short / both) vs spot baseline knobs.

Offline only — downloads public charts/funding; never places orders.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from stink_quoter.live.engine import vol5_lb48_lvn_params

from .data import DATA_GAPS, FundingSeries, ensure_research_cache, load_pf_dense_bars
from .fees import FuturesCostModel, default_cost_model
from .markets import (
    PF_TO_SPOT,
    PRIOR_RESEARCH_PF,
    RESEARCH_PF_SYMBOLS,
    default_spot_proxy,
    discover_liquid_pf,
    research_universe_status,
)
from .sim import FutPairState, prepare_fut_pair, run_futures_backtest

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research"
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_experiments_out.json"
OUT_MD = RESEARCH / "FUTURES_RESULTS.md"

# First-pass research set (kept for delta tables).
DEFAULT_SYMBOLS = PRIOR_RESEARCH_PF

# Cap expanded multipair runs (still liquid; keeps wall-clock sane).
MAX_EXPANDED = 18


def _params(**updates: Any):
    p = vol5_lb48_lvn_params(equity_usd=100.0).with_updates(
        fee_bps=0.0,  # futures fees applied via FuturesCostModel
        max_base_qty=None,
    )
    if updates:
        p = p.with_updates(**updates)
    return p


def _row(res) -> dict[str, Any]:
    return res.summary()


def _empty_funding(symbol: str) -> FundingSeries:
    return FundingSeries(
        symbol=symbol,
        ts=np.empty(0, dtype=np.int64),
        funding_rate=np.empty(0, dtype=np.float64),
        relative_rate=np.empty(0, dtype=np.float64),
    )


def _with_funding(states: Sequence[FutPairState], *, enabled: bool) -> list[FutPairState]:
    if enabled:
        return list(states)
    out: list[FutPairState] = []
    for st in states:
        out.append(
            FutPairState(
                pair=st.pair,
                bars=st.bars,
                feat_long=st.feat_long,
                feat_short=st.feat_short,
                long_limits=st.long_limits,
                short_limits=st.short_limits,
                ts_index=st.ts_index,
                funding=_empty_funding(st.pair),
                ref_low=st.ref_low,
                exit_tp_long=getattr(st, "exit_tp_long", None),
                exit_tp_short=getattr(st, "exit_tp_short", None),
                lean_long_limits=getattr(st, "lean_long_limits", None),
                lean_short_limits=getattr(st, "lean_short_limits", None),
                inv_skew=bool(getattr(st, "inv_skew", False)),
            )
        )
    return out


def _to_unix(ts: str) -> int:
    from datetime import datetime, timezone

    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def slice_fut_pair(st: FutPairState, start: str, end: str) -> FutPairState:
    """Time-slice a prepared pair state (for walk-forward without re-download)."""
    start_u = _to_unix(start)
    end_u = _to_unix(end)
    ts = st.bars.ts
    m = (ts >= start_u) & (ts < end_u)
    if not bool(m.any()):
        raise ValueError(f"{st.pair}: no bars in [{start}, {end})")

    def _sl_arr(a: np.ndarray | None) -> np.ndarray | None:
        if a is None:
            return None
        return a[m]

    bars = st.bars
    from stink_quoter.strategy.sim import DenseBars

    new_bars = DenseBars(
        pair=bars.pair,
        ts=bars.ts[m],
        open=bars.open[m],
        high=bars.high[m],
        low=bars.low[m],
        close=bars.close[m],
        volume=bars.volume[m],
        sell_vol=bars.sell_vol[m],
        buy_vol=bars.buy_vol[m],
        bar_minutes=bars.bar_minutes,
    )

    def _sl_obj(obj: Any) -> Any:
        if obj is None:
            return None
        fields = getattr(obj, "__dataclass_fields__", None)
        if not fields:
            return obj
        kwargs = {}
        n0 = len(ts)
        for name in fields:
            val = getattr(obj, name)
            if isinstance(val, np.ndarray) and val.shape[:1] == (n0,):
                kwargs[name] = val[m]
            else:
                kwargs[name] = val
        return type(obj)(**kwargs)

    long_limits = _sl_arr(st.long_limits)
    short_limits = _sl_arr(st.short_limits)
    ref_low = st.ref_low[m]
    funding = st.funding.slice(start_u, end_u)
    ts_index = {int(t): i for i, t in enumerate(new_bars.ts.tolist())}
    return FutPairState(
        pair=st.pair,
        bars=new_bars,
        feat_long=_sl_obj(st.feat_long),
        feat_short=_sl_obj(st.feat_short),
        long_limits=long_limits,
        short_limits=short_limits,
        ts_index=ts_index,
        funding=funding,
        ref_low=ref_low,
        exit_tp_long=_sl_arr(getattr(st, "exit_tp_long", None)),
        exit_tp_short=_sl_arr(getattr(st, "exit_tp_short", None)),
        lean_long_limits=_sl_arr(getattr(st, "lean_long_limits", None)),
        lean_short_limits=_sl_arr(getattr(st, "lean_short_limits", None)),
        inv_skew=bool(getattr(st, "inv_skew", False)),
    )


def select_expanded_symbols(
    *,
    max_n: int = MAX_EXPANDED,
    min_vol24h_usd: float = 500_000.0,
) -> dict[str, Any]:
    """Discover liquid PF_ names and register spot proxies."""
    disc = discover_liquid_pf(min_vol24h_usd=min_vol24h_usd)
    # Always keep prior majors first, then fill by volume.
    prior = list(PRIOR_RESEARCH_PF)
    ranked = [s for s in disc["included_symbols"] if s not in prior]
    chosen: list[str] = []
    for s in prior + ranked:
        if s not in chosen:
            chosen.append(s)
        if len(chosen) >= max_n:
            break
    # Ensure HYPE kept if liquid and within cap (replace lowest-vol add if needed)
    if "PF_HYPEUSD" in disc["included_symbols"] and "PF_HYPEUSD" not in chosen:
        # swap last non-prior
        for i in range(len(chosen) - 1, len(prior) - 1, -1):
            chosen[i] = "PF_HYPEUSD"
            break
        else:
            if len(chosen) < max_n:
                chosen.append("PF_HYPEUSD")
    for s in chosen:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy
    return {
        "symbols": tuple(chosen),
        "discovery": disc,
        "prior_symbols": list(PRIOR_RESEARCH_PF),
        "added": [s for s in chosen if s not in PRIOR_RESEARCH_PF],
    }


def _load_states(
    symbols: Sequence[str],
    *,
    start: str,
    end: str,
    params,
) -> tuple[list[FutPairState], dict[str, Any]]:
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=start, end=end)
    btc_mid = float(btc_bars.close[len(btc_bars) // 2]) if len(btc_bars) else 90_000.0
    states: list[FutPairState] = []
    load_notes: dict[str, Any] = {}
    for sym in symbols:
        try:
            bars, funding = load_pf_dense_bars(sym, start=start, end=end)
            if len(bars) < 1000:
                load_notes[sym] = {"ok": False, "n_bars": len(bars)}
                print(f"  skip {sym}: only {len(bars)} bars", flush=True)
                continue
            flow_sell = float(bars.sell_vol.sum())
            flow_buy = float(bars.buy_vol.sum())
            if flow_sell + flow_buy <= 0:
                load_notes[sym] = {
                    "ok": False,
                    "n_bars": len(bars),
                    "error": "no_spot_flow",
                }
                print(f"  skip {sym}: no spot flow overlay", flush=True)
                continue
            st = prepare_fut_pair(
                sym,
                bars,
                funding,
                params,
                start=start,
                end=end,
                btc_mid=btc_mid,
            )
            n_long = (
                int((~np.isnan(st.long_limits)).sum())
                if st.long_limits is not None
                else 0
            )
            n_short = (
                int((~np.isnan(st.short_limits)).sum())
                if st.short_limits is not None
                else 0
            )
            if n_long + n_short == 0:
                load_notes[sym] = {
                    "ok": False,
                    "n_bars": len(bars),
                    "n_funding": len(funding),
                    "error": "no_profile_limits",
                    "spot_proxy": PF_TO_SPOT.get(sym),
                }
                print(f"  skip {sym}: no profile limits (bin/scale fail)", flush=True)
                continue
            states.append(st)
            load_notes[sym] = {
                "ok": True,
                "n_bars": len(bars),
                "n_funding": len(funding),
                "flow_sell": flow_sell,
                "flow_buy": flow_buy,
                "has_long_limits": n_long,
                "has_short_limits": n_short,
                "spot_proxy": PF_TO_SPOT.get(sym),
            }
            print(
                f"  {sym}: bars={len(bars)} funding={len(funding)} "
                f"longL={n_long} shortL={n_short}",
                flush=True,
            )
        except Exception as e:
            load_notes[sym] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(f"  FAIL {sym}: {e}", flush=True)
    return states, load_notes


def run(
    *,
    symbols: tuple[str, ...] | None = None,
    start: str = "2026-01-01",
    end: str = "2026-04-01",
    leverages: tuple[float, ...] = (1.0, 2.0, 3.0),
    max_expanded: int = MAX_EXPANDED,
    deep: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    print("=== Discovering liquid PF_ universe ===", flush=True)
    selection = select_expanded_symbols(max_n=max_expanded)
    if symbols is None:
        symbols = selection["symbols"]
    else:
        for s in symbols:
            proxy = default_spot_proxy(s)
            if proxy:
                PF_TO_SPOT[s] = proxy
    disc = selection["discovery"]

    print(
        f"  included_liquid={len(disc['included'])} skipped={len(disc['skipped'])} "
        f"research_set={len(symbols)}",
        flush=True,
    )
    print(f"  research: {', '.join(symbols)}", flush=True)
    print(f"  added vs prior6: {selection['added']}", flush=True)

    print("\n=== PF_ universe status (research set) ===", flush=True)
    universe = research_universe_status(symbols)
    for u in universe:
        print(
            f"  {u['symbol']}: tradeable={u['tradeable']} last={u['last']} "
            f"vol24$={u.get('vol24h_usd')} min$={u.get('min_notional_usd')} "
            f"proxy={u.get('spot_proxy')} lev0={u['max_lev_tier0']}",
            flush=True,
        )

    print("\n=== Ensuring OHLC + funding cache ===", flush=True)
    cache_status = ensure_research_cache(symbols, start=start, end=end)

    print("\n=== Loading dense bars + spot flow/profile ===", flush=True)
    params = _params()
    costs = default_cost_model()
    states, load_notes = _load_states(symbols, start=start, end=end, params=params)
    if not states:
        raise RuntimeError("no pair states loaded")
    loaded_syms = [st.pair for st in states]

    # --- Prior-6 baseline on same code path ---
    prior_states = [st for st in states if st.pair in PRIOR_RESEARCH_PF]
    results: dict[str, Any] = {}
    print("\n=== Modes @ 1x fees+funding — EXPANDED ===", flush=True)
    for mode in ("long_only", "short_only", "both"):
        res = run_futures_backtest(
            states, params, mode=mode, costs=costs, leverage=1.0
        )
        results[mode] = _row(res)
        print(
            f"  {mode}: fills={res.fills} L/S={res.long_fills}/{res.short_fills} "
            f"net=${res.net_pnl_usd:.2f} fund=${res.funding_usd:.2f} "
            f"fees=${res.fees_usd:.2f} avg_bps={res.avg_pnl_bps:.1f} "
            f"sharpe={res.sharpe_like:.2f} maxDD={res.max_dd_usd:.2f} "
            f"liq={res.liq_hits}",
            flush=True,
        )

    print("\n=== Modes @ 1x — PRIOR 6 (delta baseline) ===", flush=True)
    prior_results: dict[str, Any] = {}
    for mode in ("long_only", "short_only", "both"):
        res = run_futures_backtest(
            prior_states, params, mode=mode, costs=costs, leverage=1.0
        )
        prior_results[mode] = _row(res)
        print(
            f"  prior_{mode}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
            f"avg_bps={res.avg_pnl_bps:.1f} sharpe={res.sharpe_like:.2f}",
            flush=True,
        )

    print("\n=== Leverage stress (both mode, expanded) ===", flush=True)
    lev_rows = {}
    for lev in leverages:
        res = run_futures_backtest(
            states, params, mode="both", costs=costs, leverage=float(lev)
        )
        lev_rows[f"both_{lev:g}x"] = _row(res)
        print(
            f"  both@{lev:g}x: net=${res.net_pnl_usd:.2f} liq_hits={res.liq_hits} "
            f"maxDD={res.max_dd_usd:.2f}",
            flush=True,
        )

    print("\n=== Fee / funding variants ===", flush=True)
    free = FuturesCostModel(maker_bps=0.0, taker_bps=0.0)
    maker_only = FuturesCostModel(maker_bps=2.0, taker_bps=2.0, exit_is_taker=False)
    cost_variants: dict[str, Any] = {}
    for mode in ("long_only", "short_only", "both"):
        res = run_futures_backtest(
            states, params, mode=mode, costs=free, leverage=1.0
        )
        results[f"{mode}_fee0"] = _row(res)
        print(
            f"  {mode}_fee0: fills={res.fills} net=${res.net_pnl_usd:.2f} "
            f"fund=${res.funding_usd:.2f} avg_bps={res.avg_pnl_bps:.1f}",
            flush=True,
        )
    if deep:
        for label, cst, fund_on in (
            ("fees_on_funding_on", costs, True),
            ("fees_on_funding_off", costs, False),
            ("fee0_funding_on", free, True),
            ("fee0_funding_off", free, False),
            ("maker_maker_funding_on", maker_only, True),
        ):
            st_use = _with_funding(states, enabled=fund_on)
            res = run_futures_backtest(
                st_use, params, mode="both", costs=cst, leverage=1.0
            )
            cost_variants[label] = _row(res)
            print(
                f"  both/{label}: net=${res.net_pnl_usd:.2f} fund=${res.funding_usd:.2f} "
                f"fees=${res.fees_usd:.2f}",
                flush=True,
            )

    sensitivity: dict[str, Any] = {}
    per_symbol: dict[str, Any] = {}
    walk_forward: dict[str, Any] = {}
    if deep:
        print("\n=== Trail sensitivity (both @1x fees+funding) ===", flush=True)
        trail_grid = (
            (8.0, 4.0),
            (12.0, 6.0),
            (16.0, 8.0),
            (20.0, 10.0),
            (12.0, 4.0),
            (12.0, 8.0),
        )
        trail_rows = {}
        for act, trail in trail_grid:
            pp = _params(exit_trail_activate_bps=act, exit_trail_bps=trail)
            res = run_futures_backtest(
                states, pp, mode="both", costs=costs, leverage=1.0
            )
            key = f"trail_{act:g}_{trail:g}"
            trail_rows[key] = _row(res)
            print(
                f"  {key}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
                f"bps={res.avg_pnl_bps:.1f} maxDD={res.max_dd_usd:.2f}",
                flush=True,
            )
        sensitivity["trail"] = trail_rows

        print("\n=== max_positions 1 vs 2 (both) ===", flush=True)
        maxpos_rows = {}
        for mp in (1, 2):
            res = run_futures_backtest(
                states,
                params,
                mode="both",
                costs=costs,
                leverage=1.0,
                max_positions_global=mp,
            )
            maxpos_rows[f"max_pos_{mp}"] = _row(res)
            print(
                f"  max_pos={mp}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
                f"sharpe={res.sharpe_like:.2f} maxDD={res.max_dd_usd:.2f}",
                flush=True,
            )
        sensitivity["max_positions"] = maxpos_rows

        print("\n=== Per-symbol solo (both @1x) ===", flush=True)
        solo = {}
        for st in states:
            res = run_futures_backtest(
                [st], params, mode="both", costs=costs, leverage=1.0
            )
            solo[st.pair] = _row(res)
            print(
                f"  {st.pair}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
                f"bps={res.avg_pnl_bps:.1f} L/S={res.long_fills}/{res.short_fills}",
                flush=True,
            )
        per_symbol["solo_both"] = solo
        per_symbol["multipair_both_contribution"] = results["both"].get("per_pair", {})

        print("\n=== Leave-one-out (both @1x) ===", flush=True)
        loo = {}
        base_net = float(results["both"]["net_pnl_usd"])
        for drop in loaded_syms:
            keep = [st for st in states if st.pair != drop]
            res = run_futures_backtest(
                keep, params, mode="both", costs=costs, leverage=1.0
            )
            delta = base_net - float(res.net_pnl_usd)
            loo[drop] = {
                "net_without": res.net_pnl_usd,
                "fills_without": res.fills,
                "marginal_net": delta,
            }
            print(
                f"  drop {drop}: net_without=${res.net_pnl_usd:.2f} "
                f"marginal≈${delta:.2f}",
                flush=True,
            )
        per_symbol["leave_one_out_both"] = loo

        print("\n=== Walk-forward (train Jan–midFeb / test midFeb–Apr) ===", flush=True)
        train_end = "2026-02-15"
        try:
            train_states = [slice_fut_pair(st, start, train_end) for st in states]
            test_states = [slice_fut_pair(st, train_end, end) for st in states]
            for split_name, split_states in (
                ("train", train_states),
                ("test", test_states),
            ):
                split_rows = {}
                for mode in ("long_only", "short_only", "both"):
                    res = run_futures_backtest(
                        split_states, params, mode=mode, costs=costs, leverage=1.0
                    )
                    split_rows[mode] = _row(res)
                    print(
                        f"  {split_name}/{mode}: fills={res.fills} "
                        f"net=${res.net_pnl_usd:.2f} bps={res.avg_pnl_bps:.1f} "
                        f"maxDD={res.max_dd_usd:.2f}",
                        flush=True,
                    )
                walk_forward[split_name] = {
                    "window": {
                        "start": start if split_name == "train" else train_end,
                        "end": train_end if split_name == "train" else end,
                    },
                    "results": split_rows,
                }
        except Exception as e:
            walk_forward["error"] = f"{type(e).__name__}: {e}"
            print(f"  walk-forward FAIL: {e}", flush=True)

    spot_baseline = {
        "source": "RESULTS.md profile multipair deep / exit trail",
        "config": "vol5_lb48_lvn trail_12_6 multipair global1 $100",
        "window": "2026Q1 spot trades",
        "fills": 467,
        "win_rate": 0.927,
        "net_usd_fee0": 35.88,
        "avg_bps": 21.4,
        "maxDD": -1.57,
        "note": "spot long-only; optimistic bar_low; no funding; includes HYPE",
    }

    # Live pair recommendation heuristic
    live_rec = _recommend_live_pairs(
        prior_results=prior_results,
        expanded_results=results,
        per_symbol=per_symbol,
        loaded_symbols=loaded_syms,
    )

    out = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "window": {"start": start, "end": end},
        "symbols": list(loaded_syms),
        "symbols_requested": list(symbols),
        "prior_symbols": list(PRIOR_RESEARCH_PF),
        "added_symbols": [s for s in loaded_syms if s not in PRIOR_RESEARCH_PF],
        "params": {
            "profile": "vol5_lb48_lvn",
            "exit": "trail +12/-6 bps else 15m",
            "equity_usd": 100.0,
            "max_positions": 1,
            "costs_default": {
                "maker_bps": costs.maker_bps,
                "taker_bps": costs.taker_bps,
            },
        },
        "data_gaps": list(DATA_GAPS),
        "discovery": {
            "min_vol24h_usd": disc["min_vol24h_usd"],
            "min_oi_usd": disc.get("min_oi_usd"),
            "max_min_notional_usd": disc["max_min_notional_usd"],
            "n_included": len(disc["included"]),
            "n_skipped": len(disc["skipped"]),
            "included": disc["included"][:40],
            "skipped_top": disc["skipped"][:40],
            "skipped_reasons_sample": _skip_reason_summary(disc["skipped"]),
        },
        "universe": universe,
        "cache_status": cache_status,
        "load_notes": load_notes,
        "spot_baseline": spot_baseline,
        "results": results,
        "prior_results": prior_results,
        "leverage_stress": lev_rows,
        "cost_variants": cost_variants,
        "sensitivity": sensitivity,
        "per_symbol": per_symbol,
        "walk_forward": walk_forward,
        "live_recommendation": live_rec,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str))
    _write_md(out)
    print(f"\nWrote {OUT_JSON} and {OUT_MD}", flush=True)
    return out


def _skip_reason_summary(skipped: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in skipped:
        for r in row.get("skip_reasons") or []:
            # bucket illiquid
            key = r.split("<")[0].split(">")[0]
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _recommend_live_pairs(
    *,
    prior_results: dict[str, Any],
    expanded_results: dict[str, Any],
    per_symbol: dict[str, Any],
    loaded_symbols: list[str],
) -> dict[str, Any]:
    """Heuristic: only widen live if expanded clearly helps without toxic names."""
    prior_both = float(prior_results.get("both", {}).get("net_pnl_usd", 0.0))
    exp_both = float(expanded_results.get("both", {}).get("net_pnl_usd", 0.0))
    prior_long = float(prior_results.get("long_only", {}).get("net_pnl_usd", 0.0))
    exp_long = float(expanded_results.get("long_only", {}).get("net_pnl_usd", 0.0))

    solo = per_symbol.get("solo_both") or {}
    loo = per_symbol.get("leave_one_out_both") or {}
    contrib = per_symbol.get("multipair_both_contribution") or {}

    helpers: list[str] = []
    hurt: list[str] = []
    helper_scores: list[tuple[float, str]] = []
    for sym in loaded_symbols:
        if sym in PRIOR_RESEARCH_PF:
            continue
        s_net = float((solo.get(sym) or {}).get("net_pnl_usd", 0.0))
        marg = float((loo.get(sym) or {}).get("marginal_net", 0.0))
        c_net = float((contrib.get(sym) or {}).get("net_pnl_usd", 0.0))
        if s_net > 0.5 and marg > 0.25 and c_net > 0:
            helper_scores.append((marg, sym))
        elif s_net < 0 or marg < -0.25 or c_net < -0.15:
            hurt.append(sym)
    helper_scores.sort(reverse=True)
    helpers = [s for _, s in helper_scores]

    research_edge = (
        exp_both >= prior_both + 2.0
        and exp_long >= prior_long - 1.0
        and len(helpers) >= 1
    )
    # Live bar is stricter: optimistic touch + spot-flow proxy is not enough to
    # change production pairs. Paper/dry-run candidates only.
    widen_live = False
    suggested = list(PRIOR_RESEARCH_PF) + helpers
    seen: set[str] = set()
    suggested_u = []
    for s in suggested:
        if s not in seen:
            seen.add(s)
            suggested_u.append(s)

    if research_edge:
        action = (
            "Keep live on DEFAULT_LIVE_PF (6 majors) — do **not** widen production yet "
            f"(spot-flow proxy + optimistic fills). Research edge is real "
            f"(expanded both Δnet=${exp_both - prior_both:.2f}), so paper/dry-run "
            f"add-ons in priority order: {helpers}. "
            f"Avoid dead/drag names: {hurt or ['(none)']}. "
            "ADA is in prior-6 but LOO-negative on expanded book — do not drop live "
            "without a dedicated prior-only check."
        )
    else:
        action = (
            "Do **not** widen `stink-quoter-futures-live` pairs — "
            f"expanded both Δnet=${exp_both - prior_both:.2f} vs prior6; "
            f"helpers={helpers or ['none']}, hurt={hurt or ['none']}. "
            "Keep DEFAULT_LIVE_PF (6 majors)."
        )

    return {
        "widen_live": widen_live,
        "research_supports_candidates": research_edge,
        "keep_pairs": list(PRIOR_RESEARCH_PF),
        "add_candidates": helpers,
        "drop_or_avoid": hurt,
        "suggested_if_paper": suggested_u,
        "prior_both_net": prior_both,
        "expanded_both_net": exp_both,
        "delta_both_net": exp_both - prior_both,
        "action": action,
    }


def _write_md(out: dict[str, Any]) -> None:
    r = out["results"]
    pr = out.get("prior_results") or {}
    lines = [
        "# Futures stink-quoter research (PF_ / EU)",
        "",
        "**Scope:** offline sim only — no live futures order changes from this report. "
        "Spot live + gateway untouched.",
        "",
        f"**Window:** {out['window']['start']} → {out['window']['end']}  ",
        f"**Symbols (loaded):** {', '.join(out['symbols'])}  ",
        f"**Prior-6 baseline:** {', '.join(out.get('prior_symbols') or [])}  ",
        f"**Added vs prior:** {', '.join(out.get('added_symbols') or []) or '(none)'}  ",
        f"**Config:** `{out['params']['profile']}`, exit `{out['params']['exit']}`, "
        f"equity ${out['params']['equity_usd']:.0f}, max_positions=1 global  ",
        f"**Costs (default):** maker {out['params']['costs_default']['maker_bps']} bps / "
        f"taker {out['params']['costs_default']['taker_bps']} bps "
        f"(Incentive Rebate MTF Linear tier-0) + hourly funding  ",
        f"**Generated:** unix {out['generated_unix']} ({out['elapsed_s']}s)",
        "",
        "## Universe discovery",
        "",
        f"Liquid-ish filter: 24h notional ≥ "
        f"${out['discovery']['min_vol24h_usd']:,.0f}, OI ≥ "
        f"${(out['discovery'].get('min_oi_usd') or 0):,.0f}, min order ≤ "
        f"${out['discovery']['max_min_notional_usd']:.0f}, crypto-only, "
        f"spot 2026Q1 zip proxy required.",
        "",
        f"- API tradeable PF_ passing filter: **{out['discovery']['n_included']}** "
        f"(research cap uses top by volume + prior majors)",
        f"- Skipped: **{out['discovery']['n_skipped']}** "
        f"(reason counts: `{out['discovery'].get('skipped_reasons_sample')}`)",
        "",
        "### Research set (loaded)",
        "",
        "| symbol | tradeable | max lev | min$ | vol24h$ | spot proxy |",
        "|--------|-----------|--------:|-----:|--------:|------------|",
    ]
    by_sym = {u["symbol"]: u for u in out["universe"]}
    for sym in out["symbols"]:
        u = by_sym.get(sym, {})
        lev = u.get("max_lev_tier0")
        lev_s = f"{lev:.0f}x" if isinstance(lev, (int, float)) and lev else "—"
        mn = u.get("min_notional_usd")
        mn_s = f"{mn:.2f}" if isinstance(mn, (int, float)) else "—"
        vol = u.get("vol24h_usd")
        vol_s = f"{vol:,.0f}" if isinstance(vol, (int, float)) else "—"
        lines.append(
            f"| {sym} | {u.get('tradeable')} | {lev_s} | {mn_s} | {vol_s} | "
            f"{u.get('spot_proxy')} |"
        )

    lines += [
        "",
        "### Notable skips (examples)",
        "",
        "| symbol | vol24h$ | reasons |",
        "|--------|--------:|---------|",
    ]
    for row in (out["discovery"].get("skipped_top") or [])[:15]:
        reasons = ",".join(row.get("skip_reasons") or [])
        vol = row.get("vol24h_usd") or 0
        lines.append(f"| {row['symbol']} | {vol:,.0f} | {reasons} |")

    lines += [
        "",
        "## Data status",
        "",
    ]
    for g in out["data_gaps"]:
        lines.append(f"- {g}")
    lines += [
        "",
        "| symbol | bars | funding | long limits | short limits | proxy |",
        "|--------|-----:|--------:|------------:|-------------:|-------|",
    ]
    for sym, note in out["load_notes"].items():
        if not note.get("ok"):
            err = note.get("error") or note.get("n_bars")
            lines.append(f"| {sym} | ERR | — | — | — | {err} |")
            continue
        lines.append(
            f"| {sym} | {note['n_bars']} | {note['n_funding']} | "
            f"{note.get('has_long_limits')} | {note.get('has_short_limits')} | "
            f"{note.get('spot_proxy')} |"
        )

    def _mode_row(x: dict[str, Any], label: str) -> str:
        return (
            f"| {label} | {x['fills']} | {x['long_fills']}/{x['short_fills']} | "
            f"{x['win_rate']*100:.1f} | {x['net_pnl_usd']:.2f} | {x['funding_usd']:.2f} | "
            f"{x['fees_usd']:.2f} | {x['avg_pnl_bps']:.1f} | {x['sharpe_like']:.2f} | "
            f"{x['max_dd_usd']:.2f} | {x['liq_hits']} |"
        )

    lines += [
        "",
        "## Results (optimistic bar-touch fills)",
        "",
        "### Expanded set — fees + funding @ 1x",
        "",
        "| mode | fills | L/S | win% | net_usd | funding | fees | avg_bps | sharpe | maxDD | liq |",
        "|------|------:|----:|-----:|--------:|--------:|-----:|--------:|-------:|------:|----:|",
    ]
    for mode in ("long_only", "short_only", "both"):
        if mode in r:
            lines.append(_mode_row(r[mode], mode))

    lines += [
        "",
        "### Prior-6 — same window / knobs (comparison)",
        "",
        "| mode | fills | L/S | win% | net_usd | funding | fees | avg_bps | sharpe | maxDD | liq |",
        "|------|------:|----:|-----:|--------:|--------:|-----:|--------:|-------:|------:|----:|",
    ]
    for mode in ("long_only", "short_only", "both"):
        if mode in pr:
            lines.append(_mode_row(pr[mode], mode))

    if pr.get("both") and r.get("both"):
        d_net = r["both"]["net_pnl_usd"] - pr["both"]["net_pnl_usd"]
        d_fills = r["both"]["fills"] - pr["both"]["fills"]
        lines += [
            "",
            f"**Expanded vs prior-6 (`both`):** Δnet=${d_net:.2f}, Δfills={d_fills:+d}.",
        ]

    lines += [
        "",
        "### Fee0 + funding (comparability to spot fee0 tables)",
        "",
        "| mode | fills | L/S | win% | net_usd | funding | avg_bps | sharpe | maxDD |",
        "|------|------:|----:|-----:|--------:|--------:|--------:|-------:|------:|",
    ]
    for key, label in (
        ("long_only_fee0", "long_only"),
        ("short_only_fee0", "short_only"),
        ("both_fee0", "both"),
    ):
        x = r.get(key)
        if not x:
            continue
        lines.append(
            f"| {label} | {x['fills']} | {x['long_fills']}/{x['short_fills']} | "
            f"{x['win_rate']*100:.1f} | {x['net_pnl_usd']:.2f} | {x['funding_usd']:.2f} | "
            f"{x['avg_pnl_bps']:.1f} | {x['sharpe_like']:.2f} | {x['max_dd_usd']:.2f} |"
        )

    sb = out["spot_baseline"]
    lines += [
        "",
        "### Spot baseline (from RESULTS.md — not re-simulated here)",
        "",
        f"- **{sb['config']}** on {sb['window']}: fills={sb['fills']}, "
        f"win%={sb['win_rate']*100:.1f}, net_usd(fee0)=**{sb['net_usd_fee0']:.2f}**, "
        f"avg_bps={sb['avg_bps']}, maxDD={sb['maxDD']}",
        f"- {sb['note']}",
    ]
    long_f0 = r.get("long_only_fee0") or {}
    if long_f0:
        lines.append(
            f"- **Futures long-only fee0+funding vs spot fee0:** "
            f"${long_f0.get('net_pnl_usd', 0):.2f} vs ${sb['net_usd_fee0']:.2f} "
            f"(Δ ${float(long_f0.get('net_pnl_usd', 0)) - sb['net_usd_fee0']:.2f})."
        )

    cv = out.get("cost_variants") or {}
    if cv:
        lines += [
            "",
            "## Fee / funding sensitivity (`both`)",
            "",
            "| variant | fills | net_usd | funding | fees | avg_bps | maxDD |",
            "|---------|------:|--------:|--------:|-----:|--------:|------:|",
        ]
        for k, x in cv.items():
            lines.append(
                f"| {k} | {x['fills']} | {x['net_pnl_usd']:.2f} | {x['funding_usd']:.2f} | "
                f"{x['fees_usd']:.2f} | {x['avg_pnl_bps']:.1f} | {x['max_dd_usd']:.2f} |"
            )

    sens = out.get("sensitivity") or {}
    if sens.get("trail"):
        lines += [
            "",
            "## Trail sensitivity (`both`, fees+funding)",
            "",
            "| trail | fills | net_usd | avg_bps | sharpe | maxDD |",
            "|-------|------:|--------:|--------:|-------:|------:|",
        ]
        for k, x in sens["trail"].items():
            lines.append(
                f"| {k} | {x['fills']} | {x['net_pnl_usd']:.2f} | {x['avg_pnl_bps']:.1f} | "
                f"{x['sharpe_like']:.2f} | {x['max_dd_usd']:.2f} |"
            )
    if sens.get("max_positions"):
        lines += [
            "",
            "## max_positions (`both`)",
            "",
            "| cap | fills | net_usd | sharpe | maxDD |",
            "|-----|------:|--------:|-------:|------:|",
        ]
        for k, x in sens["max_positions"].items():
            lines.append(
                f"| {k} | {x['fills']} | {x['net_pnl_usd']:.2f} | "
                f"{x['sharpe_like']:.2f} | {x['max_dd_usd']:.2f} |"
            )

    lines += [
        "",
        "## Leverage stress (`both` mode, expanded)",
        "",
        "| label | fills | net_usd | maxDD | liq_hits |",
        "|-------|------:|--------:|------:|---------:|",
    ]
    for k, x in out.get("leverage_stress", {}).items():
        lines.append(
            f"| {k} | {x['fills']} | {x['net_pnl_usd']:.2f} | {x['max_dd_usd']:.2f} | {x['liq_hits']} |"
        )

    ps = out.get("per_symbol") or {}
    if ps.get("solo_both"):
        lines += [
            "",
            "## Per-symbol contribution",
            "",
            "### Solo `both` (one symbol at a time)",
            "",
            "| symbol | fills | net_usd | avg_bps | L/S | win% |",
            "|--------|------:|--------:|--------:|----:|-----:|",
        ]
        for sym, x in sorted(
            ps["solo_both"].items(),
            key=lambda kv: -float(kv[1].get("net_pnl_usd", 0)),
        ):
            lines.append(
                f"| {sym} | {x['fills']} | {x['net_pnl_usd']:.2f} | {x['avg_pnl_bps']:.1f} | "
                f"{x['long_fills']}/{x['short_fills']} | {x['win_rate']*100:.1f} |"
            )
    if ps.get("leave_one_out_both"):
        lines += [
            "",
            "### Leave-one-out marginal (`both` multipair)",
            "",
            "| dropped | net without | marginal Δnet |",
            "|---------|------------:|--------------:|",
        ]
        for sym, x in sorted(
            ps["leave_one_out_both"].items(),
            key=lambda kv: -float(kv[1].get("marginal_net", 0)),
        ):
            lines.append(
                f"| {sym} | {x['net_without']:.2f} | {x['marginal_net']:.2f} |"
            )
    if ps.get("multipair_both_contribution"):
        lines += [
            "",
            "### Multipair book attribution (`both` expanded)",
            "",
            "| symbol | fills | net_usd | avg_bps |",
            "|--------|------:|--------:|--------:|",
        ]
        for sym, x in sorted(
            ps["multipair_both_contribution"].items(),
            key=lambda kv: -float(kv[1].get("net_pnl_usd", 0)),
        ):
            lines.append(
                f"| {sym} | {x['fills']} | {x['net_pnl_usd']:.2f} | {x['avg_pnl_bps']:.1f} |"
            )

    wf = out.get("walk_forward") or {}
    if wf.get("train") and wf.get("test"):
        lines += [
            "",
            "## Walk-forward",
            "",
            f"Train `{wf['train']['window']['start']}` → `{wf['train']['window']['end']}`; "
            f"test `{wf['test']['window']['start']}` → `{wf['test']['window']['end']}`.",
            "",
            "| split | mode | fills | net_usd | avg_bps | maxDD |",
            "|-------|------|------:|--------:|--------:|------:|",
        ]
        for split in ("train", "test"):
            for mode, x in wf[split]["results"].items():
                lines.append(
                    f"| {split} | {mode} | {x['fills']} | {x['net_pnl_usd']:.2f} | "
                    f"{x['avg_pnl_bps']:.1f} | {x['max_dd_usd']:.2f} |"
                )
    elif wf.get("error"):
        lines += ["", "## Walk-forward", "", f"Failed: `{wf['error']}`"]

    best_key = max(
        ("long_only", "short_only", "both"),
        key=lambda k: r.get(k, {}).get("net_pnl_usd", -1e18),
    )
    best = r.get(best_key, {})
    live = out.get("live_recommendation") or {}

    lines += [
        "",
        "## Verdict",
        "",
        f"- **Best expanded mode (fees+funding @1x):** `{best_key}` "
        f"net=${best.get('net_pnl_usd', 0):.2f} "
        f"({best.get('fills', 0)} fills, avg {best.get('avg_pnl_bps', 0):.1f} bps).",
        f"- **Prior-6 `both`:** net=${pr.get('both', {}).get('net_pnl_usd', 0):.2f}; "
        f"**expanded Δ:** ${live.get('delta_both_net', 0):.2f}.",
        f"- **Live pairs:** {live.get('action', 'n/a')}",
        f"- **Add candidates:** {', '.join(live.get('add_candidates') or []) or '(none)'}",
        f"- **Avoid / hurt:** {', '.join(live.get('drop_or_avoid') or []) or '(none)'}",
        "- **Caveats:** optimistic touch fills; spot aggressor-flow/profile proxy; "
        "no L2/queue; single Q1 window (+ mid-Q1 walk-forward); "
        "PF_ trade ticks not historically deep — **do not build WS poller yet**.",
        "- **Research next (not live):** if promoting names, dry-run only; "
        "keep ≤1–2x, post-only entries, same kill/day-loss rails.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "cd /home/dev/dev/lab/stink-quoter",
        "/home/dev/.venvs/dev/bin/python -m stink_quoter.futures.experiments",
        "# or:",
        "/home/dev/.venvs/dev/bin/python -m stink_quoter.futures --download-only",
        "```",
        "",
        "## Code paths",
        "",
        "| path | role |",
        "|------|------|",
        "| `stink_quoter/futures/markets.py` | PF_ discovery + liquidity filter |",
        "| `stink_quoter/futures/data.py` | charts OHLC + funding cache |",
        "| `stink_quoter/futures/fees.py` | maker/taker + funding + liq helper |",
        "| `stink_quoter/futures/sim.py` | long/short/both backtest |",
        "| `stink_quoter/futures/profile_short.py` | upside LVN offers |",
        "| `stink_quoter/futures/experiments.py` | runner |",
        "| `research/out/futures_experiments_out.json` | raw metrics |",
        "| `research/FUTURES_RESULTS.md` | this report |",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--download-only" in argv:
        sel = select_expanded_symbols()
        ensure_research_cache(sel["symbols"])
        return 0
    deep = "--quick" not in argv
    run(deep=deep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
