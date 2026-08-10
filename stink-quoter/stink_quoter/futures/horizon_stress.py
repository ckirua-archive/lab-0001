"""Exit-horizon stress: trail fixed +8/−4, vary timeout 15–60m.

Clean + Monte Carlo futures noise, maker+taker vs taker+taker fee models,
exit-reason attribution (incl. dead-flat timeouts), walk-forward split,
and a light spot USDC-book check. Offline only — does not touch live services.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from stink_quoter.futures.experiments import _load_states, _params, _row, slice_fut_pair
from stink_quoter.futures.fees import FuturesCostModel, default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.noise import PathNoiseConfig, noisy_book
from stink_quoter.futures.sim import run_futures_backtest

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research"
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_horizon_stress_out.json"
OUT_MD = RESEARCH / "FUTURES_HORIZON_STRESS.md"

HORIZONS = (15, 20, 30, 45, 60)
TRAIL_ACT = 8.0
TRAIL_GB = 4.0
TIMEOUT_ONLY_HS = (15, 30)
SPOT_HORIZONS = (15, 30, 45, 60)

# Live USDC bases (USD tape is the research proxy — same as SPOT_EXPAND_TRAIL).
USDC_LIVE_PAIRS = (
    "XBTUSD",
    "ETHUSD",
    "SOLUSD",
    "XRPUSD",
    "ADAUSD",
    "LINKUSD",
    "XDGUSD",
    "BCHUSD",
    "AVAXUSD",
)


def _cfg_key(*, mode: str, horizon_m: int) -> str:
    if mode == "timeout":
        return f"timeout_h{horizon_m}"
    return f"trail_8_4_h{horizon_m}"


def _configs() -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for h in HORIZONS:
        out.append(
            (
                _cfg_key(mode="trail", horizon_m=h),
                {
                    "exit_mode": "trail",
                    "exit_horizon_m": int(h),
                    "exit_trail_activate_bps": TRAIL_ACT,
                    "exit_trail_bps": TRAIL_GB,
                },
            )
        )
    for h in TIMEOUT_ONLY_HS:
        out.append(
            (
                _cfg_key(mode="timeout", horizon_m=h),
                {
                    "exit_mode": "timeout",
                    "exit_horizon_m": int(h),
                },
            )
        )
    return out


def _cost_models() -> dict[str, FuturesCostModel]:
    return {
        "maker_taker": default_cost_model(),  # 2 + 5 bps
        "taker_taker": FuturesCostModel(
            maker_bps=5.0, taker_bps=5.0, exit_is_taker=True
        ),
    }


def _price_pnl_bps(pos) -> float:
    fill = float(pos.fill_px)
    exit_px = float(pos.exit_px)
    if fill <= 0 or not np.isfinite(exit_px):
        return float("nan")
    if str(pos.side).lower().startswith("s"):
        return float((fill - exit_px) / fill * 1e4)
    return float((exit_px - fill) / fill * 1e4)


def _attribution(res, *, fee_rt_bps: float) -> dict[str, Any]:
    """Exit mix + dead-flat timeout rate from closed positions."""
    positions = list(getattr(res, "positions", []) or [])
    n = len(positions)
    if n == 0:
        return {
            "n": 0,
            "pct_trail": 0.0,
            "pct_timeout": 0.0,
            "pct_other": 0.0,
            "mean_pnl_timeout": 0.0,
            "mean_pnl_trail": 0.0,
            "dead_flat_timeout_n": 0,
            "dead_flat_timeout_rate": 0.0,
            "dead_flat_timeout_mean_pnl": 0.0,
            "exit_counts": {},
            "fee_rt_bps_threshold": float(fee_rt_bps),
        }

    counts: dict[str, int] = {}
    pnl_by: dict[str, list[float]] = {"trail": [], "timeout": [], "other": []}
    dead_flat_pnls: list[float] = []
    thr = float(fee_rt_bps)

    for pos in positions:
        reason = str(getattr(pos, "exit_reason", "") or "?")
        # Aggregate compound reasons like "trail+timeout" → primary token
        primary = reason.split("+")[0] if reason else "?"
        counts[reason] = counts.get(reason, 0) + 1
        bucket = primary if primary in ("trail", "timeout") else "other"
        pnl_by[bucket].append(float(pos.pnl_usd))
        if primary == "timeout":
            px_bps = _price_pnl_bps(pos)
            if np.isfinite(px_bps) and abs(px_bps) < thr:
                dead_flat_pnls.append(float(pos.pnl_usd))

    def _mean(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    n_trail = sum(1 for p in positions if str(p.exit_reason).split("+")[0] == "trail")
    n_timeout = sum(
        1 for p in positions if str(p.exit_reason).split("+")[0] == "timeout"
    )
    n_other = n - n_trail - n_timeout
    return {
        "n": n,
        "pct_trail": float(n_trail / n),
        "pct_timeout": float(n_timeout / n),
        "pct_other": float(n_other / n),
        "mean_pnl_timeout": _mean(pnl_by["timeout"]),
        "mean_pnl_trail": _mean(pnl_by["trail"]),
        "dead_flat_timeout_n": len(dead_flat_pnls),
        "dead_flat_timeout_rate": float(len(dead_flat_pnls) / n),
        "dead_flat_timeout_mean_pnl": _mean(dead_flat_pnls),
        "exit_counts": counts,
        "fee_rt_bps_threshold": thr,
    }


def _enrich(res, *, fee_rt_bps: float) -> dict[str, Any]:
    row = _row(res)
    row["attribution"] = _attribution(res, fee_rt_bps=fee_rt_bps)
    return row


def _mc_summary(rows: list[dict[str, Any]], clean: dict[str, Any]) -> dict[str, Any]:
    nets = np.array([r["net_pnl_usd"] for r in rows], dtype=np.float64)
    fills = np.array([r["fills"] for r in rows], dtype=np.float64)
    dds = np.array([r["max_dd_usd"] for r in rows], dtype=np.float64)
    dead = np.array(
        [r["attribution"]["dead_flat_timeout_rate"] for r in rows], dtype=np.float64
    )
    return {
        "clean": clean,
        "mc_n": len(rows),
        "net_mean": float(nets.mean()) if len(nets) else 0.0,
        "net_std": float(nets.std(ddof=1)) if len(nets) > 1 else 0.0,
        "net_p10": float(np.quantile(nets, 0.10)) if len(nets) else 0.0,
        "net_p50": float(np.quantile(nets, 0.50)) if len(nets) else 0.0,
        "net_p90": float(np.quantile(nets, 0.90)) if len(nets) else 0.0,
        "frac_positive": float(np.mean(nets > 0)) if len(nets) else 0.0,
        "fills_mean": float(fills.mean()) if len(fills) else 0.0,
        "maxDD_mean": float(dds.mean()) if len(dds) else 0.0,
        "dead_flat_timeout_rate_mean": float(dead.mean()) if len(dead) else 0.0,
    }


def _spot_horizon_check(
    *,
    start: str,
    end: str,
    fee_bps: float = 2.0,
) -> dict[str, Any]:
    """Trail 8/4 × horizons on USDC-live multipair book @ fee2 (USD tape proxy)."""
    from stink_quoter.live.engine import vol5_lb48_lvn_params
    from stink_quoter.strategy import build_dense_bars
    from stink_quoter.strategy.multipair import run_multipair_backtest
    from stink_quoter.strategy.profile_multipair_deep import (
        _build_pair_bundle,
        _metrics,
        _try_load,
    )

    print(f"\n=== Spot USDC-live check @ fee{fee_bps:g} ===", flush=True)
    loaded: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for pair in USDC_LIVE_PAIRS:
        tr, resolved, err = _try_load(pair, start, end)
        if err:
            skipped[pair] = err
            print(f"  SKIP {pair}: {err}", flush=True)
            continue
        bars = build_dense_bars(tr, interval=1)
        mid = float(bars.close[len(bars) // 2])
        loaded[resolved] = {"trades": tr, "bars": bars, "mid": mid}
        print(f"  OK {resolved}: trades={len(tr):,} bars={len(bars):,}", flush=True)

    if "XBTUSD" not in loaded:
        return {"error": "XBTUSD required", "skipped": skipped}

    pairs = [p for p in USDC_LIVE_PAIRS if p in loaded]
    btc_mid = float(loaded["XBTUSD"]["mid"])
    rows: dict[str, Any] = {}
    for h in SPOT_HORIZONS:
        key = f"trail_8_4_h{h}"
        base = vol5_lb48_lvn_params(equity_usd=100.0).with_updates(
            exit_mode="trail",
            exit_horizon_m=int(h),
            exit_trail_activate_bps=TRAIL_ACT,
            exit_trail_bps=TRAIL_GB,
            fee_bps=fee_bps,
            max_base_qty=None,
        )
        states = []
        for pair in pairs:
            b = _build_pair_bundle(
                pair,
                loaded,
                base,
                mode="lvn",
                kind="volume",
                tick_n=200,
                base_volume_v=5.0,
                lookback=48,
                bin_scale=1.0,
                btc_mid=btc_mid,
                fee_bps=fee_bps,
            )
            states.append(b["state"])
        res = run_multipair_backtest(states, base)
        m = _metrics(res)
        # Light attribution (+ hold from positions; multipair _metrics omits avg_hold_m)
        n = len(res.positions)
        n_to = sum(
            1 for p in res.positions if str(p.exit_reason).split("+")[0] == "timeout"
        )
        n_tr = sum(
            1 for p in res.positions if str(p.exit_reason).split("+")[0] == "trail"
        )
        holds = [
            (float(p.exit_ts) - float(p.fill_ts)) / 60.0
            for p in res.positions
            if float(p.exit_ts) > float(p.fill_ts)
        ]
        avg_hold_m = float(np.mean(holds)) if holds else 0.0
        thr = 2.0 * fee_bps  # fee each side → RT bps
        dead = 0
        for p in res.positions:
            if str(p.exit_reason).split("+")[0] != "timeout":
                continue
            fill = float(p.fill_px)
            if fill <= 0:
                continue
            px_bps = (float(p.exit_px) - fill) / fill * 1e4
            if abs(px_bps) < thr:
                dead += 1
        rows[key] = {
            **m,
            "avg_hold_m": avg_hold_m,
            "pct_trail": float(n_tr / n) if n else 0.0,
            "pct_timeout": float(n_to / n) if n else 0.0,
            "dead_flat_timeout_rate": float(dead / n) if n else 0.0,
        }
        print(
            f"  {key}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
            f"hold={avg_hold_m:.1f}m dead_flat={100*rows[key]['dead_flat_timeout_rate']:.1f}%",
            flush=True,
        )
    return {
        "pairs": pairs,
        "fee_bps": fee_bps,
        "note": "USD tape proxies USDC live books (same convention as SPOT_EXPAND_TRAIL)",
        "rows": rows,
        "skipped": skipped,
    }


def _decide(out: dict[str, Any]) -> dict[str, Any]:
    """Prefer longer H if taker+taker test net improves and dead-flat drops w/o DD blowup."""
    fee = "taker_taker"
    base_k = "trail_8_4_h15"
    tt = out["by_fee"][fee]
    base = tt["mc_summary"][base_k]
    base_clean_dd = abs(float(base["clean"]["max_dd_usd"]))
    base_dead = float(base["clean"]["attribution"]["dead_flat_timeout_rate"])
    base_test = (
        out.get("walk_forward", {})
        .get(fee, {})
        .get("test", {})
        .get(base_k, {})
        .get("net_pnl_usd")
    )

    candidates: list[dict[str, Any]] = []
    for h in HORIZONS:
        k = f"trail_8_4_h{h}"
        s = tt["mc_summary"][k]
        clean_net = float(s["clean"]["net_pnl_usd"])
        mc_mean = float(s["net_mean"])
        mc_p10 = float(s["net_p10"])
        dead = float(s["clean"]["attribution"]["dead_flat_timeout_rate"])
        dd = abs(float(s["clean"]["max_dd_usd"]))
        test_net = (
            out.get("walk_forward", {})
            .get(fee, {})
            .get("test", {})
            .get(k, {})
            .get("net_pnl_usd")
        )
        # Disagreement: clean and MC mean rank vs h15 should not flip badly
        clean_delta = clean_net - float(base["clean"]["net_pnl_usd"])
        mc_delta = mc_mean - float(base["net_mean"])
        disagree = (clean_delta > 1.0 and mc_delta < -1.0) or (
            clean_delta < -1.0 and mc_delta > 1.0
        )
        dd_ok = dd <= base_clean_dd * 1.35 + 0.5
        dead_ok = dead <= base_dead + 1e-9  # prefer drop or flat
        test_ok = True
        if base_test is not None and test_net is not None:
            test_ok = float(test_net) >= float(base_test) - 0.5
        p10_ok = mc_p10 >= float(base["net_p10"]) - abs(float(base["net_p10"])) * 0.15
        score = 0.0
        if test_net is not None:
            score += float(test_net)
        score += 0.25 * mc_p10
        score -= 50.0 * dead  # penalize dead-flat rate
        candidates.append(
            {
                "key": k,
                "horizon_m": h,
                "clean_net": clean_net,
                "mc_mean": mc_mean,
                "mc_p10": mc_p10,
                "test_net": test_net,
                "dead_flat_timeout_rate": dead,
                "max_dd_usd": float(s["clean"]["max_dd_usd"]),
                "dd_ok": dd_ok,
                "dead_improves": dead_ok and dead < base_dead - 1e-6,
                "test_ok": test_ok,
                "p10_ok": p10_ok,
                "disagree_clean_mc": disagree,
                "eligible": bool(
                    dd_ok and test_ok and p10_ok and not disagree and (h == 15 or dead_ok)
                ),
                "score": score,
            }
        )

    eligible = [c for c in candidates if c["eligible"]]
    # Prefer longer H among eligible if it clearly wins on test/p10 and dead-flat
    best = max(eligible, key=lambda c: (c["score"], c["horizon_m"])) if eligible else candidates[0]
    h15 = next(c for c in candidates if c["horizon_m"] == 15)
    bump = best["horizon_m"] > 15 and best["key"] != base_k
    # Clear win: test net up and dead-flat down (or MC p10 up) vs 15
    clear = False
    if bump:
        clear = bool(
            best["eligible"]
            and (
                (
                    best["test_net"] is not None
                    and h15["test_net"] is not None
                    and float(best["test_net"]) > float(h15["test_net"]) + 1.0
                )
                or float(best["mc_p10"]) > float(h15["mc_p10"]) + 1.0
            )
            and float(best["dead_flat_timeout_rate"])
            <= float(h15["dead_flat_timeout_rate"]) + 1e-9
        )
    if clear and best["horizon_m"] in (30, 45, 60):
        rec = (
            f"Bump live futures exit_horizon_m to {best['horizon_m']} "
            f"(keep trail +8/−4). Spot agrees if spot h{best['horizon_m']} "
            f"net ≥ spot h15. Do not cut over until approved."
        )
        action = f"bump_to_{best['horizon_m']}"
    elif bump and best["eligible"]:
        rec = (
            f"Mild edge for h={best['horizon_m']} under stress, but not a clear win "
            f"vs 15m — keep live exit_horizon_m=15 for now (trail +8/−4)."
        )
        action = "keep_15"
    else:
        rec = (
            "Keep live futures exit_horizon_m=15 (trail +8/−4). "
            "Longer horizons do not clearly improve taker+taker test net / MC p10 "
            "without DD or clean↔MC disagreement."
        )
        action = "keep_15"

    spot = out.get("spot_check") or {}
    if spot.get("rows") and best["horizon_m"] != 15:
        s15 = spot["rows"].get("trail_8_4_h15", {})
        sh = spot["rows"].get(f"trail_8_4_h{best['horizon_m']}", {})
        if s15 and sh:
            if float(sh.get("net_pnl_usd", 0)) >= float(s15.get("net_pnl_usd", 0)):
                rec = (
                    f"Bump live futures exit_horizon_m to {best['horizon_m']} "
                    f"(keep trail +8/−4). Spot USDC-proxy agrees "
                    f"(${sh['net_pnl_usd']:.2f} vs h15 ${s15['net_pnl_usd']:.2f}). "
                    f"Do not cut over until approved."
                )
                action = f"bump_to_{best['horizon_m']}"
            else:
                rec = (
                    f"Keep live exit_horizon_m=15 (trail +8/−4). "
                    f"Futures stress mildly favors h={best['horizon_m']} "
                    f"(taker+taker test ${float(best['test_net'] or 0):.2f} vs "
                    f"h15 ${float(h15['test_net'] or 0):.2f}), but spot USDC-proxy "
                    f"prefers h15 (${s15['net_pnl_usd']:.2f} vs "
                    f"h{best['horizon_m']} ${sh['net_pnl_usd']:.2f}). "
                    f"Optional futures-only bump only after explicit approval — "
                    f"no live cutover in this step."
                )
                action = "keep_15"

    rec_h = int(action.split("_")[-1]) if action.startswith("bump_to_") else 15
    return {
        "action": action,
        "best_stress_key": best["key"],
        "best_stress_horizon_m": best["horizon_m"],
        "recommended_horizon_m": rec_h,
        "best_key": f"trail_8_4_h{rec_h}",
        "best_horizon_m": rec_h,
        "baseline_key": base_k,
        "candidates": candidates,
        "recommendation": rec,
        "decision_rule": (
            "Rank by walk-forward test net under taker+taker + MC p10; "
            "require clean/MC not to disagree badly; prefer longer H only if "
            "test net improves and dead-flat-timeout rate/loss drops without "
            "large maxDD worsening. No live cutover in this step."
        ),
    }


def run(
    *,
    n_mc: int = 12,
    seed: int = 42,
    start: str = "2026-01-01",
    end: str = "2026-04-01",
    train_end: str = "2026-02-15",
    skip_spot: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    symbols = tuple(DEFAULT_LIVE_PF)
    params = _params()
    cfg = PathNoiseConfig()
    configs = _configs()
    costs = _cost_models()

    print(f"=== Load live book ({len(symbols)}) ===", flush=True)
    states, notes = _load_states(symbols, start=start, end=end, params=params)
    if not states:
        raise RuntimeError("no states")
    print(f"  loaded={[st.pair for st in states]}", flush=True)

    by_fee: dict[str, Any] = {}
    for fee_name, cost in costs.items():
        fee_rt = float(cost.round_trip_bps())
        print(f"\n======== Fee model: {fee_name} (RT={fee_rt:g} bps) ========", flush=True)
        clean: dict[str, Any] = {}
        print("--- Clean path ---", flush=True)
        for key, updates in configs:
            pp = _params(**updates)
            res = run_futures_backtest(
                states, pp, mode="both", costs=cost, leverage=1.0
            )
            clean[key] = _enrich(res, fee_rt_bps=fee_rt)
            attr = clean[key]["attribution"]
            print(
                f"  {key}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
                f"bps={res.avg_pnl_bps:.1f} hold={res.avg_hold_m:.1f}m "
                f"trail={100*attr['pct_trail']:.0f}% to={100*attr['pct_timeout']:.0f}% "
                f"dead_flat={100*attr['dead_flat_timeout_rate']:.1f}% "
                f"maxDD={res.max_dd_usd:.2f}",
                flush=True,
            )

        print(f"--- Noisy MC n={n_mc} ({cfg}) ---", flush=True)
        mc_rows: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in configs}
        base_rng = np.random.default_rng(seed)
        for i in range(n_mc):
            seed_i = int(base_rng.integers(0, 2**31 - 1))
            rng = np.random.default_rng(seed_i)
            noisy = noisy_book(states, params, rng, cfg)
            print(f"  -- seed={seed_i} ({i+1}/{n_mc}) --", flush=True)
            for key, updates in configs:
                pp = _params(**updates)
                fill_rng = np.random.default_rng(seed_i + 17)
                res = run_futures_backtest(
                    noisy,
                    pp,
                    mode="both",
                    costs=cost,
                    leverage=1.0,
                    rng=fill_rng,
                    touch_fill_prob=cfg.touch_fill_prob,
                    adverse_entry_bps=cfg.adverse_entry_bps,
                )
                row = _enrich(res, fee_rt_bps=fee_rt)
                row["seed"] = seed_i
                mc_rows[key].append(row)
                print(
                    f"    {key}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
                    f"bps={res.avg_pnl_bps:.1f}",
                    flush=True,
                )

        summary = {k: _mc_summary(mc_rows[k], clean[k]) for k, _ in configs}
        # Deltas vs h15 trail
        base_mean = summary["trail_8_4_h15"]["net_mean"]
        for k, s in summary.items():
            s["delta_vs_h15_mean"] = float(s["net_mean"] - base_mean)
        by_fee[fee_name] = {
            "cost": {
                "maker_bps": cost.maker_bps,
                "taker_bps": cost.taker_bps,
                "exit_is_taker": cost.exit_is_taker,
                "round_trip_bps": fee_rt,
            },
            "clean": clean,
            "mc_summary": summary,
        }

    # Walk-forward (clean) under both fees — rank on taker_taker test
    print("\n=== Walk-forward (train Jan–midFeb / test midFeb–Apr) ===", flush=True)
    walk_forward: dict[str, Any] = {}
    try:
        train_states = [slice_fut_pair(st, start, train_end) for st in states]
        test_states = [slice_fut_pair(st, train_end, end) for st in states]
        for fee_name, cost in costs.items():
            fee_rt = float(cost.round_trip_bps())
            splits: dict[str, Any] = {}
            for split_name, split_states, w0, w1 in (
                ("train", train_states, start, train_end),
                ("test", test_states, train_end, end),
            ):
                rows: dict[str, Any] = {}
                print(f"  [{fee_name}] {split_name} {w0}→{w1}", flush=True)
                for key, updates in configs:
                    if not key.startswith("trail_"):
                        continue  # WF focus on trail×horizon
                    pp = _params(**updates)
                    res = run_futures_backtest(
                        split_states, pp, mode="both", costs=cost, leverage=1.0
                    )
                    rows[key] = _enrich(res, fee_rt_bps=fee_rt)
                    print(
                        f"    {key}: net=${res.net_pnl_usd:.2f} fills={res.fills} "
                        f"dead_flat={100*rows[key]['attribution']['dead_flat_timeout_rate']:.1f}%",
                        flush=True,
                    )
                splits[split_name] = {"window": {"start": w0, "end": w1}, **rows}
            walk_forward[fee_name] = splits
    except Exception as e:  # noqa: BLE001
        walk_forward["error"] = f"{type(e).__name__}: {e}"
        print(f"  walk-forward FAIL: {e}", flush=True)

    spot_check: dict[str, Any] = {}
    if not skip_spot:
        try:
            spot_check = _spot_horizon_check(start=start, end=end, fee_bps=2.0)
        except Exception as e:  # noqa: BLE001
            spot_check = {"error": f"{type(e).__name__}: {e}"}
            print(f"  spot check FAIL: {e}", flush=True)

    out: dict[str, Any] = {
        "symbols": [st.pair for st in states],
        "window": {"start": start, "end": end},
        "trail": {"activate_bps": TRAIL_ACT, "giveback_bps": TRAIL_GB},
        "horizons": list(HORIZONS),
        "noise": {
            "range_inflate": cfg.range_inflate,
            "basis_bps_sigma": cfg.basis_bps_sigma,
            "basis_rho": cfg.basis_rho,
            "touch_fill_prob": cfg.touch_fill_prob,
            "adverse_entry_bps": cfg.adverse_entry_bps,
            "n_mc": n_mc,
            "seed": seed,
        },
        "by_fee": by_fee,
        "walk_forward": walk_forward,
        "spot_check": spot_check,
        "load_notes": notes,
        "elapsed_s": time.time() - t0,
    }
    decision = _decide(out)
    out["decision"] = decision
    out["recommendation"] = decision["recommendation"]

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str))
    _write_md(out)
    print(f"\n=== {out['recommendation']} ===", flush=True)
    print(f"wrote {OUT_JSON} and {OUT_MD}", flush=True)
    return out


def _write_md(out: dict[str, Any]) -> None:
    lines = [
        "# Futures exit-horizon stress (live 10-name book)",
        "",
        f"**Window:** {out['window']['start']} → {out['window']['end']}  ",
        f"**Symbols:** {', '.join(out['symbols'])}  ",
        f"**Trail (fixed):** +{out['trail']['activate_bps']:g}/−{out['trail']['giveback_bps']:g}  ",
        f"**Horizons:** {', '.join(str(h) for h in out['horizons'])} m "
        f"(+ timeout-only controls at 15/30)  ",
        f"**Mode:** both @1x fees+funding  ",
        f"**Noise:** range×{out['noise']['range_inflate']}, "
        f"basis σ={out['noise']['basis_bps_sigma']}bps, "
        f"touch_p={out['noise']['touch_fill_prob']}, "
        f"adverse_entry={out['noise']['adverse_entry_bps']}bps, "
        f"MC n={out['noise']['n_mc']}  ",
        f"**Recommendation:** {out['recommendation']}  ",
        "",
        "## Decision rule",
        "",
        out["decision"]["decision_rule"],
        "",
        f"- **Action:** `{out['decision']['action']}`  ",
        f"- **Best key:** `{out['decision']['best_key']}`  ",
        "",
    ]

    for fee_name, block in out["by_fee"].items():
        c = block["cost"]
        lines += [
            f"## Fee model: {fee_name} "
            f"(maker {c['maker_bps']:g} / taker {c['taker_bps']:g} → "
            f"RT {c['round_trip_bps']:g} bps)",
            "",
            "### Clean path",
            "",
            "| config | fills | net_usd | avg_bps | hold_m | win% | "
            "%trail | %timeout | dead-flat TO | mean PnL TO | mean PnL trail | "
            "sharpe | maxDD | fees |",
            "|--------|------:|--------:|--------:|-------:|-----:|"
            "-------:|---------:|-------------:|------------:|---------------:|"
            "-------:|------:|-----:|",
        ]
        for k, r in block["clean"].items():
            a = r["attribution"]
            lines.append(
                f"| {k} | {r['fills']} | {r['net_pnl_usd']:.2f} | "
                f"{r['avg_pnl_bps']:.1f} | {r['avg_hold_m']:.1f} | "
                f"{100*r['win_rate']:.0f}% | {100*a['pct_trail']:.0f}% | "
                f"{100*a['pct_timeout']:.0f}% | "
                f"{100*a['dead_flat_timeout_rate']:.1f}% | "
                f"{a['mean_pnl_timeout']:.3f} | {a['mean_pnl_trail']:.3f} | "
                f"{r['sharpe_like']:.2f} | {r['max_dd_usd']:.2f} | "
                f"{r['fees_usd']:.2f} |"
            )
        lines += [
            "",
            "### Noisy Monte Carlo",
            "",
            "| config | net mean | p10 | p50 | p90 | %>+0 | fills mean | "
            "dead-flat TO mean | Δ vs h15 |",
            "|--------|---------:|----:|----:|----:|-----:|-----------:|"
            "-----------------:|---------:|",
        ]
        for k, s in block["mc_summary"].items():
            lines.append(
                f"| {k} | {s['net_mean']:.2f} | {s['net_p10']:.2f} | "
                f"{s['net_p50']:.2f} | {s['net_p90']:.2f} | "
                f"{100*s['frac_positive']:.0f}% | {s['fills_mean']:.0f} | "
                f"{100*s['dead_flat_timeout_rate_mean']:.1f}% | "
                f"{s['delta_vs_h15_mean']:+.2f} |"
            )
        lines.append("")

    wf = out.get("walk_forward") or {}
    if wf.get("taker_taker") and not wf.get("error"):
        lines += [
            "## Walk-forward (taker+taker, trail×horizon)",
            "",
        ]
        for split in ("train", "test"):
            block = wf["taker_taker"][split]
            w = block["window"]
            lines += [
                f"### {split}: `{w['start']}` → `{w['end']}`",
                "",
                "| config | fills | net_usd | %timeout | dead-flat TO | maxDD |",
                "|--------|------:|--------:|---------:|-------------:|------:|",
            ]
            for k, r in block.items():
                if k == "window" or not isinstance(r, dict) or "fills" not in r:
                    continue
                a = r["attribution"]
                lines.append(
                    f"| {k} | {r['fills']} | {r['net_pnl_usd']:.2f} | "
                    f"{100*a['pct_timeout']:.0f}% | "
                    f"{100*a['dead_flat_timeout_rate']:.1f}% | "
                    f"{r['max_dd_usd']:.2f} |"
                )
            lines.append("")

    spot = out.get("spot_check") or {}
    if spot.get("rows"):
        lines += [
            "## Appendix: spot USDC-live check (trail +8/−4 × horizon @ fee2)",
            "",
            f"**Pairs (USD tape proxy):** {', '.join(spot.get('pairs', []))}  ",
            f"**Note:** {spot.get('note', '')}  ",
            "",
            "| config | fills | net_usd | avg_bps | hold_m | %trail | %timeout | "
            "dead-flat TO | maxDD |",
            "|--------|------:|--------:|--------:|-------:|-------:|---------:|"
            "-------------:|------:|",
        ]
        for k, r in spot["rows"].items():
            lines.append(
                f"| {k} | {r['fills']} | {r['net_pnl_usd']:.2f} | "
                f"{r['avg_pnl_bps']:.1f} | {r['avg_hold_m']:.1f} | "
                f"{100*r['pct_trail']:.0f}% | {100*r['pct_timeout']:.0f}% | "
                f"{100*r['dead_flat_timeout_rate']:.1f}% | {r['max_dd_usd']:.2f} |"
            )
        lines.append("")
    elif spot.get("error"):
        lines += [
            "## Appendix: spot USDC-live check",
            "",
            f"Failed: `{spot['error']}`",
            "",
        ]

    lines += [
        "## Notes",
        "",
        "- Dead-flat timeout = timeout exit with |price move| < 1 fee round-trip "
        "(~7 bps maker+taker, ~10 bps taker+taker) — ADA#2 shape.",
        "- Path noise fattens wicks + small AR(1) basis on PF_ OHLC; "
        "profile/flow still from spot proxy.",
        "- Absolute noisy PnL can exceed clean (fatter wicks → more trail touches); "
        "use MC for **relative** horizon ranking.",
        "- **No live cutover** from this research step — change services only after approval.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
