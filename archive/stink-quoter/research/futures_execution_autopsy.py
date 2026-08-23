#!/usr/bin/env python3
"""Live futures execution autopsy: before / during / after each fill.

Loads ``logs/futures_trades.jsonl`` (+ arm telemetry), reconstructs PF_ path
context around each close, aggregates loss modes, ranks actionable execution
fixes, and optionally scores top ideas under calibrated + live_like vs baseline.

Research only — **no live promote / no param change**.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

RESEARCH = Path(__file__).resolve().parent
REPO = RESEARCH.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from stink_quoter.futures.data import load_pf_dense_bars  # noqa: E402
from stink_quoter.futures.experiments import _row, slice_fut_pair  # noqa: E402
from stink_quoter.futures.fees import default_cost_model  # noqa: E402
from stink_quoter.futures.sim import run_futures_backtest  # noqa: E402

import futures_research_loop as harness  # noqa: E402
from futures_trail_autopsy import (  # noqa: E402
    resolve_exit_reason,
    signed_pnl_gross,
    _load_exit_events,
    _load_trades,
    _sim_trail,
)

DEFAULT_TRADES = REPO / "logs" / "futures_trades.jsonl"
DEFAULT_LOG = REPO / "logs" / "stink-futures-live.log"
OUT_JSON = RESEARCH / "out" / "futures_execution_autopsy.json"
OUT_MD = RESEARCH / "FUTURES_EXECUTION_AUTOPSY.md"

ACT_BPS = 8.0
TRAIL_BPS = 4.0
TIMEOUT_M = 30
HORIZONS_M = (5, 15, 30)
WAVE_GAP_S = 180.0  # same pair/side within 3m = same wave
DEEP_CAMP_TTF_S = 45.0
ADVERSE_BPS_GATE = 25.0
REARM_COOLDOWN_S = 120.0
TRAIL_CHOP_HOLD_S = 90.0


def _f(x: Any, default: float | None = None) -> float | None:
    if x is None:
        return default
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return v


def _bps(a: float, b: float) -> float:
    return (a - b) / max(abs(b), 1e-12) * 1e4


def _signed_dist_to_mid_bps(side: str, limit: float, mid: float) -> float:
    """Positive = limit is on the passive/cheap side of mid for the entry side."""
    if side == "long":
        return _bps(mid, limit)  # buy below mid → positive
    return _bps(limit, mid)  # sell above mid → positive


def _adverse_selection_bps(side: str, mid_arm: float, mid_now: float) -> float:
    """Positive = mid moved *toward* the resting limit (classic adverse fill).

    Long bid: mid falls. Short offer: mid rises.
    """
    if side == "long":
        return _bps(mid_arm, mid_now)
    return _bps(mid_now, mid_arm)


def _thesis_away_bps(side: str, mid_arm: float, mid_now: float) -> float:
    """Positive = mid moved *away* from dump/rally thesis (sim arm_cancel sense).

    Long dump: mid rises. Short rally: mid falls.
    """
    if side == "long":
        return _bps(mid_now, mid_arm)
    return _bps(mid_arm, mid_now)


def _bar_slice_stats(bars: Any, t0: float, t1: float) -> dict[str, Any]:
    ts = np.asarray(bars.ts, dtype=float)
    if len(ts) == 0:
        return {"ok": False}
    i0 = int(np.searchsorted(ts, t0, side="left"))
    i1 = int(np.searchsorted(ts, t1, side="right"))
    if i1 <= i0:
        i0 = max(0, min(i0, len(ts) - 1))
        i1 = i0 + 1
    i0 = max(0, min(i0, len(ts) - 1))
    i1 = max(i0 + 1, min(i1, len(ts)))
    cl = np.asarray(bars.close, dtype=float)[i0:i1]
    hi = np.asarray(bars.high, dtype=float)[i0:i1]
    lo = np.asarray(bars.low, dtype=float)[i0:i1]
    ret = float(cl[-1] / cl[0] - 1.0) if len(cl) >= 2 and cl[0] else 0.0
    rng = float(np.nanmax(hi) / max(np.nanmin(lo), 1e-12) - 1.0) if len(hi) else 0.0
    out: dict[str, Any] = {
        "ok": True,
        "n_bars": int(i1 - i0),
        "ret": ret,
        "range": rng,
        "vol_proxy_bps": abs(ret) * 1e4,
        "range_bps": rng * 1e4,
        "mid_start": float(cl[0]) if len(cl) else None,
        "mid_end": float(cl[-1]) if len(cl) else None,
        "lo_min": float(np.nanmin(lo)) if len(lo) else None,
        "hi_max": float(np.nanmax(hi)) if len(hi) else None,
    }
    # Optional spot-flow overlays when present on DenseBars.
    for name, attr in (
        ("buy_vol", "buy_vol"),
        ("sell_vol", "sell_vol"),
        ("flow_vol5", "flow_vol5"),
        ("buy_share5", "buy_share5"),
        ("sell_share5", "sell_share5"),
    ):
        if hasattr(bars, attr):
            arr = np.asarray(getattr(bars, attr), dtype=float)[i0:i1]
            if arr.size:
                if name.endswith("share5"):
                    out[name] = float(np.nanmean(arr))
                else:
                    out[name] = float(np.nansum(arr))
    if "buy_vol" in out and "sell_vol" in out:
        tot = out["buy_vol"] + out["sell_vol"]
        out["flow_imbalance"] = (
            (out["buy_vol"] - out["sell_vol"]) / tot if tot > 0 else None
        )
    return out


def path_after_entry(row: dict[str, Any], bars: Any) -> dict[str, Any]:
    entry = float(row["entry_px"])
    side = str(row["side"])
    size = float(row["size"])
    entry_ts = float(row["entry_ts"])
    exit_ts = float(row["exit_ts"])
    fees = float(row.get("entry_fee") or 0.0) + float(row.get("exit_fee") or 0.0)
    funding = float(row.get("funding_usd") or 0.0)
    actual_net = float(row["net_pnl"])
    exit_reason = str(row["exit_reason_resolved"])

    ts = np.asarray(bars.ts, dtype=float)
    hi = np.asarray(bars.high, dtype=float)
    lo = np.asarray(bars.low, dtype=float)
    cl = np.asarray(bars.close, dtype=float)
    if len(ts) == 0:
        return {"ok": False, "err": "empty bars"}

    i0 = int(np.searchsorted(ts, entry_ts, side="left"))
    i_exit = int(np.searchsorted(ts, exit_ts, side="right")) - 1
    if i0 >= len(ts) or i0 < 0:
        return {"ok": False, "err": "no bars after entry"}

    bars_after_m = (float(ts[-1]) - entry_ts) / 60.0
    sl = slice(i0, max(i_exit, i0) + 1)
    path_hi, path_lo = hi[sl], lo[sl]
    if side == "long":
        mfe_px = float(np.max(path_hi) - entry)
        mae_px = float(np.min(path_lo) - entry)
    else:
        mfe_px = float(entry - np.min(path_lo))
        mae_px = float(entry - np.max(path_hi))

    cf: dict[str, Any] = {}
    for hm in HORIZONS_M:
        target = entry_ts + hm * 60
        if float(ts[-1]) < target - 30:
            cf[f"pnl_at_{hm}m"] = None
            continue
        j = int(np.searchsorted(ts, target, side="right")) - 1
        if j < i0 or j >= len(ts):
            cf[f"pnl_at_{hm}m"] = None
            continue
        gross = signed_pnl_gross(side, entry, float(cl[j]), size)
        cf[f"pnl_at_{hm}m"] = gross - fees + funding

    timeout_net = cf.get("pnl_at_30m")
    delta_vs_30m = (
        actual_net - float(timeout_net) if timeout_net is not None else None
    )

    trail_verdict = "n/a"
    if exit_reason == "trail":
        if delta_vs_30m is not None:
            if delta_vs_30m > 0.01:
                trail_verdict = "trail_saved"
            elif delta_vs_30m < -0.01:
                trail_verdict = "trail_killed"
            else:
                trail_verdict = "trail_neutral"
        else:
            trail_verdict = "trail_fwd_pending"
    elif exit_reason == "timeout":
        trail_verdict = "timeout"

    common = dict(
        side=side,
        entry=entry,
        size=size,
        entry_ts=entry_ts,
        fees=fees,
        funding=funding,
        ts=ts,
        hi=hi,
        lo=lo,
        cl=cl,
        i0=i0,
    )
    sim_wider = _sim_trail(act_bps=12.0, trail_bps=6.0, **common)
    sim_delay = _sim_trail(act_bps=16.0, trail_bps=4.0, **common)

    return {
        "ok": True,
        "mfe_bps": mfe_px / entry * 1e4,
        "mae_bps": mae_px / entry * 1e4,
        "mfe_usd": mfe_px * size,
        "mae_usd": mae_px * size,
        "delta_vs_30m": delta_vs_30m,
        "trail_verdict": trail_verdict,
        "bars_after_entry_m": bars_after_m,
        "fwd_complete_30": bars_after_m >= 30.0,
        "sim_trail_12_6": sim_wider,
        "sim_trail_act16": sim_delay,
        **cf,
    }


def reconstruct_trade(row: dict[str, Any], bars: Any) -> dict[str, Any]:
    side = str(row["side"])
    entry = float(row["entry_px"])
    exit_px = float(row["exit_px"])
    size = float(row["size"])
    entry_ts = float(row["entry_ts"])
    exit_ts = float(row["exit_ts"])
    arm_ts = _f(row.get("arm_ts"))
    limit = _f(row.get("limit_px"))
    mid_arm = _f(row.get("mid_at_arm"))
    depth = _f(row.get("depth_at_arm"))
    ttf = _f(row.get("time_to_fill_s"))
    entry_fill = str(row.get("entry_fill_type") or "") or "unknown"
    exit_fill = str(row.get("exit_fill_type") or "") or "unknown"
    fees = float(row.get("entry_fee") or 0.0) + float(row.get("exit_fee") or 0.0)
    hold_s = exit_ts - entry_ts

    # --- BEFORE ---
    before: dict[str, Any] = {
        "arm_ts": arm_ts,
        "limit_px": limit,
        "mid_at_arm": mid_arm,
        "depth_at_arm": depth,
        "time_to_fill_s": ttf,
        "has_arm_telemetry": arm_ts is not None and limit is not None,
    }
    if arm_ts is not None and mid_arm is not None and limit is not None:
        before["dist_to_mid_bps"] = _signed_dist_to_mid_bps(side, limit, mid_arm)
        # Resting path: mid from arm→fill via bars (proxy when no live mid stream).
        pre = _bar_slice_stats(bars, arm_ts, entry_ts)
        before["pre_fill_bars"] = pre
        mid_fill_proxy = pre.get("mid_end") if pre.get("ok") else None
        if mid_fill_proxy is None:
            mid_fill_proxy = entry
        before["mid_at_fill_proxy"] = float(mid_fill_proxy)
        # Use bar extremes during rest — closes miss walk-into-quote excursions.
        lo_ext = pre.get("lo_min") if pre.get("ok") else None
        hi_ext = pre.get("hi_max") if pre.get("ok") else None
        if side == "long" and lo_ext is not None:
            toward_px = float(lo_ext)
            away_px = float(hi_ext) if hi_ext is not None else float(mid_fill_proxy)
        elif side == "short" and hi_ext is not None:
            toward_px = float(hi_ext)
            away_px = float(lo_ext) if lo_ext is not None else float(mid_fill_proxy)
        else:
            toward_px = float(mid_fill_proxy)
            away_px = float(mid_fill_proxy)
        before["adverse_selection_bps"] = _adverse_selection_bps(side, mid_arm, toward_px)
        before["thesis_away_bps"] = _thesis_away_bps(side, mid_arm, away_px)
        # Alias used in tables: adverse = adverse selection (toward limit).
        before["adverse_mid_bps"] = before["adverse_selection_bps"]
        before["vol_bps_pre"] = pre.get("vol_proxy_bps") if pre.get("ok") else None
        before["range_bps_pre"] = pre.get("range_bps") if pre.get("ok") else None
        before["flow_imbalance_pre"] = pre.get("flow_imbalance")
        before["buy_share5_pre"] = pre.get("buy_share5")
        before["sell_share5_pre"] = pre.get("sell_share5")
    elif arm_ts is not None:
        pre = _bar_slice_stats(bars, arm_ts, entry_ts)
        before["pre_fill_bars"] = pre
        before["vol_bps_pre"] = pre.get("vol_proxy_bps") if pre.get("ok") else None

    # Deep-camp: long rest + mid walked into the quote (adverse selection).
    adverse = before.get("adverse_selection_bps")
    before["deep_camp"] = bool(
        (ttf is not None and ttf >= DEEP_CAMP_TTF_S)
        and (adverse is not None and adverse >= ADVERSE_BPS_GATE)
    )

    # --- DURING ---
    slip_vs_limit_bps = None
    if limit is not None and limit > 0:
        if side == "long":
            slip_vs_limit_bps = _bps(entry, limit)  # >0 paid more than limit
        else:
            slip_vs_limit_bps = _bps(limit, entry)  # >0 sold cheaper than limit
    during = {
        "entry_fill_type": entry_fill,
        "exit_fill_type": exit_fill,
        "entry_px": entry,
        "slip_vs_limit_bps": slip_vs_limit_bps,
        "time_to_fill_s": ttf,
        "entry_fee": _f(row.get("entry_fee")),
        "exit_fee": _f(row.get("exit_fee")),
        "fees_usd": fees,
        "maker_entry": entry_fill == "maker",
        "taker_entry": entry_fill == "taker",
    }

    # --- AFTER ---
    after_path = path_after_entry(row, bars)
    after = {
        "exit_px": exit_px,
        "exit_reason": row["exit_reason_resolved"],
        "hold_s": hold_s,
        "gross_pnl": float(row["gross_pnl"]),
        "net_pnl": float(row["net_pnl"]),
        "exit_arm_ts": _f(row.get("exit_arm_ts")),
        "exit_mid_at_arm": _f(row.get("exit_mid_at_arm")),
        "exit_time_to_fill_s": _f(row.get("exit_time_to_fill_s")),
        **{k: after_path.get(k) for k in after_path if k != "ok"},
        "path_ok": bool(after_path.get("ok")),
    }

    loss_tags: list[str] = []
    if float(row["net_pnl"]) < -0.005:
        if before.get("deep_camp"):
            loss_tags.append("deep_camp_adverse")
        if (
            row["exit_reason_resolved"] == "trail"
            and hold_s <= TRAIL_CHOP_HOLD_S
            and float(row["net_pnl"]) < 0
        ):
            loss_tags.append("trail_chop")
        if row["exit_reason_resolved"] == "timeout" and float(row["net_pnl"]) < 0:
            loss_tags.append("timeout_bleed")
        if entry_fill == "taker" and float(row["net_pnl"]) < 0:
            loss_tags.append("taker_entry_loss")
        if after.get("trail_verdict") == "trail_killed":
            loss_tags.append("trail_clipped_winner")

    return {
        "before": before,
        "during": during,
        "after": after,
        "loss_tags": loss_tags,
    }


def assign_waves(trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group consecutive same-pair/side closes within WAVE_GAP_S of prior exit."""
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for t in trades:
        by_key[(t["pair"], t["side"])].append(t)
    wave_id = 0
    for key in sorted(by_key.keys()):
        group = sorted(by_key[key], key=lambda x: float(x["entry_ts"]))
        prev_exit: float | None = None
        for t in group:
            et = float(t["entry_ts"])
            if prev_exit is None or (et - prev_exit) > WAVE_GAP_S:
                wave_id += 1
            t["wave_id"] = wave_id
            t["gap_from_prior_exit_s"] = (
                None if prev_exit is None else et - prev_exit
            )
            prev_exit = float(t["exit_ts"])
    return trades


def classify_loss_modes(trades: list[dict[str, Any]]) -> dict[str, Any]:
    modes: dict[str, dict[str, Any]] = {}

    def _acc(name: str, idxs: list[int], note: str) -> None:
        subset = [trades[i - 1] for i in idxs if 1 <= i <= len(trades)]
        modes[name] = {
            "n": len(subset),
            "sum_net": sum(float(t["net_pnl"]) for t in subset),
            "trade_ids": idxs,
            "note": note,
        }

    # Re-arm churn: wave with ≥2 trades, gap < cooldown, net of wave < 0
    wave_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for t in trades:
        wave_map[int(t["wave_id"])].append(t)
    churn_ids: list[int] = []
    churn_notes: list[str] = []
    for wid, members in sorted(wave_map.items()):
        if len(members) < 2:
            continue
        gaps = [
            m.get("gap_from_prior_exit_s")
            for m in members
            if m.get("gap_from_prior_exit_s") is not None
        ]
        if not gaps or min(float(g) for g in gaps) > REARM_COOLDOWN_S:
            # still count if any gap < cooldown
            if not any(
                g is not None and float(g) <= REARM_COOLDOWN_S
                for g in (m.get("gap_from_prior_exit_s") for m in members)
            ):
                continue
        wnet = sum(float(m["net_pnl"]) for m in members)
        ids = [int(m["i"]) for m in members]
        churn_ids.extend(ids)
        churn_notes.append(
            f"wave{wid} {members[0]['pair']} n={len(members)} Σ={wnet:.4f}"
        )
    _acc(
        "rearm_churn",
        sorted(set(churn_ids)),
        "; ".join(churn_notes) or "none",
    )

    deep = [int(t["i"]) for t in trades if t["before"].get("deep_camp")]
    _acc(
        "deep_camp_adverse",
        deep,
        "TTF≥45s and adverse mid≥25bps before fill",
    )

    trail_chop = [
        int(t["i"])
        for t in trades
        if t["exit_reason"] == "trail"
        and float(t["hold_s"]) <= TRAIL_CHOP_HOLD_S
        and float(t["net_pnl"]) < 0
    ]
    _acc(
        "trail_chop",
        trail_chop,
        f"trail exit hold≤{TRAIL_CHOP_HOLD_S:.0f}s and net<0",
    )

    timeout_bleed = [
        int(t["i"])
        for t in trades
        if t["exit_reason"] == "timeout" and float(t["net_pnl"]) < 0
    ]
    _acc("timeout_bleed", timeout_bleed, "timeout with net loss")

    bad_timing = [
        int(t["i"])
        for t in trades
        if (t["before"].get("adverse_selection_bps") or 0) >= ADVERSE_BPS_GATE
        and float(t["net_pnl"]) < 0
    ]
    _acc(
        "bad_fill_timing",
        bad_timing,
        f"adverse mid≥{ADVERSE_BPS_GATE:.0f}bps into losing trade",
    )

    # Rank by |sum_net| among lossy modes
    ranked = sorted(
        (
            (k, v)
            for k, v in modes.items()
            if v["n"] > 0 and float(v["sum_net"]) < 0
        ),
        key=lambda kv: float(kv[1]["sum_net"]),
    )
    return {
        "modes": modes,
        "ranked_lossy": [{"mode": k, **v} for k, v in ranked],
    }


def live_counterfactuals(trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sample-level counterfactuals grounded in live fills (not full-path sim)."""
    ideas: list[dict[str, Any]] = []

    # 1) Re-arm cooldown after trail: drop trades whose prior same-pair exit
    #    was trail within REARM_COOLDOWN_S.
    skipped: list[dict[str, Any]] = []
    kept_net = 0.0
    for t in trades:
        gap = t.get("gap_from_prior_exit_s")
        # Find prior trade same pair
        prior = None
        for u in trades:
            if u["i"] >= t["i"]:
                break
            if u["pair"] == t["pair"]:
                prior = u
        drop = False
        if prior is not None and prior["exit_reason"] == "trail":
            g = float(t["entry_ts"]) - float(prior["exit_ts"])
            if g <= REARM_COOLDOWN_S:
                drop = True
                skipped.append(t)
        if not drop:
            kept_net += float(t["net_pnl"])
    base = sum(float(t["net_pnl"]) for t in trades)
    ideas.append(
        {
            "id": "rearm_cooldown_after_trail",
            "title": f"Re-arm cooldown {REARM_COOLDOWN_S:.0f}s after trail exit",
            "evidence": (
                f"Would skip {len(skipped)} fills "
                f"(ids {[t['i'] for t in skipped]}); "
                f"Σ skipped net={sum(float(t['net_pnl']) for t in skipped):.4f}"
            ),
            "live_cf": {
                "baseline_net": base,
                "cf_net": kept_net,
                "delta": kept_net - base,
                "n_skipped": len(skipped),
                "skipped_ids": [int(t["i"]) for t in skipped],
            },
            "sim_status": "sim_ok",
            "sim_knob": {"rearm_cooldown_s_after_trail": REARM_COOLDOWN_S},
            "rank_hint": 1,
        }
    )

    # 2a) Cancel if mid walks *into* quote (adverse selection / deep camp)
    skipped2a = [
        t
        for t in trades
        if (t["before"].get("adverse_selection_bps") or 0) >= ADVERSE_BPS_GATE
        and (t["before"].get("time_to_fill_s") or 0) >= 10.0
    ]
    kept2a = base - sum(float(t["net_pnl"]) for t in skipped2a)
    ideas.append(
        {
            "id": "cancel_adverse_selection",
            "title": (
                f"Cancel if mid walks into quote ≥{ADVERSE_BPS_GATE:.0f}bps "
                f"(deep-camp AS)"
            ),
            "evidence": (
                f"Would cancel {len(skipped2a)} fills "
                f"(ids {[t['i'] for t in skipped2a]}); "
                f"Σ avoided={sum(float(t['net_pnl']) for t in skipped2a):.4f}"
            ),
            "live_cf": {
                "baseline_net": base,
                "cf_net": kept2a,
                "delta": kept2a - base,
                "n_skipped": len(skipped2a),
                "skipped_ids": [int(t["i"]) for t in skipped2a],
            },
            "sim_status": "sim_ok",
            "sim_knob": {"arm_cancel_mid_walk_bps": ADVERSE_BPS_GATE},
            "rank_hint": 2,
        }
    )

    # 2b) Cancel if mid moves *away* (maps to sim arm_cancel_adverse_bps)
    skipped2b = [
        t
        for t in trades
        if (t["before"].get("thesis_away_bps") or 0) >= ADVERSE_BPS_GATE
        and (t["before"].get("time_to_fill_s") or 0) >= 10.0
        and not t.get("backfill")
    ]
    kept2b = base - sum(float(t["net_pnl"]) for t in skipped2b)
    ideas.append(
        {
            "id": "arm_cancel_thesis_away",
            "title": (
                f"Cancel resting arm if mid moves away ≥{ADVERSE_BPS_GATE:.0f}bps"
            ),
            "evidence": (
                f"Would cancel {len(skipped2b)} fills "
                f"(ids {[t['i'] for t in skipped2b]}); "
                f"Σ avoided={sum(float(t['net_pnl']) for t in skipped2b):.4f}"
            ),
            "live_cf": {
                "baseline_net": base,
                "cf_net": kept2b,
                "delta": kept2b - base,
                "n_skipped": len(skipped2b),
                "skipped_ids": [int(t["i"]) for t in skipped2b],
            },
            "sim_status": "sim_ok",
            "sim_knob": {"arm_cancel_adverse_bps": ADVERSE_BPS_GATE},
            "rank_hint": 6,
        }
    )

    # 3) Wider / delayed trail activation (+12/−6)
    delta_wider = 0.0
    n_compare = 0
    per: list[dict[str, Any]] = []
    for t in trades:
        sim = (t.get("after") or {}).get("sim_trail_12_6")
        if not sim:
            continue
        n_compare += 1
        d = float(sim["net"]) - float(t["net_pnl"])
        delta_wider += d
        per.append({"i": t["i"], "actual": t["net_pnl"], "sim": sim["net"], "delta": d})
    ideas.append(
        {
            "id": "trail_wider_12_6",
            "title": "Trail activation delay / wider (+12/−6 vs live +8/−4)",
            "evidence": (
                f"Path re-sim on {n_compare} trades: ΣΔ vs actual={delta_wider:.4f}"
            ),
            "live_cf": {
                "baseline_net": base,
                "cf_net": base + delta_wider,
                "delta": delta_wider,
                "n_compared": n_compare,
                "per_trade": per,
            },
            "sim_status": "sim_ok",
            "sim_knob": {
                "exit_trail_activate_bps": 12.0,
                "exit_trail_bps": 6.0,
            },
            "rank_hint": 3,
        }
    )

    # 4) Fill-quality gate: reject deep-camp fills
    skipped4 = [t for t in trades if t["before"].get("deep_camp")]
    kept4 = base - sum(float(t["net_pnl"]) for t in skipped4)
    ideas.append(
        {
            "id": "fill_quality_deep_camp_gate",
            "title": "Fill-quality gate: block deep-camp (TTF≥45s + adverse≥25bps)",
            "evidence": (
                f"Would block {len(skipped4)} fills "
                f"(ids {[t['i'] for t in skipped4]}); "
                f"Σ avoided={sum(float(t['net_pnl']) for t in skipped4):.4f}"
            ),
            "live_cf": {
                "baseline_net": base,
                "cf_net": kept4,
                "delta": kept4 - base,
                "n_skipped": len(skipped4),
                "skipped_ids": [int(t["i"]) for t in skipped4],
            },
            "sim_status": "needs_sim",  # no exact deep-camp gate; closest=arm_cancel
            "rank_hint": 4,
        }
    )

    # 5) Min rest / don't chase: skip if gap_from_prior < 30s (any reason)
    skipped5 = [
        t
        for t in trades
        if t.get("gap_from_prior_exit_s") is not None
        and float(t["gap_from_prior_exit_s"]) < 30.0
    ]
    kept5 = base - sum(float(t["net_pnl"]) for t in skipped5)
    ideas.append(
        {
            "id": "min_rest_dont_chase",
            "title": "Don't chase: skip re-arm within 30s of prior exit",
            "evidence": (
                f"Would skip {len(skipped5)} fills "
                f"(ids {[t['i'] for t in skipped5]}); "
                f"Σ skipped={sum(float(t['net_pnl']) for t in skipped5):.4f}"
            ),
            "live_cf": {
                "baseline_net": base,
                "cf_net": kept5,
                "delta": kept5 - base,
                "n_skipped": len(skipped5),
                "skipped_ids": [int(t["i"]) for t in skipped5],
            },
            "sim_status": "sim_ok",
            "sim_knob": {"min_rearm_gap_s": 30.0},
            "rank_hint": 5,
        }
    )

    ideas.sort(
        key=lambda x: (
            -float(x["live_cf"]["delta"]),
            int(x.get("rank_hint") or 99),
        )
    )
    for i, idea in enumerate(ideas, 1):
        idea["rank"] = i
    return ideas


def _metrics(res: Any) -> dict[str, Any]:
    row = _row(res)
    return {
        "fills": int(row["fills"]),
        "win_rate": float(row["win_rate"]),
        "net_pnl_usd": float(row["net_pnl_usd"]),
        "max_dd_usd": float(row["max_dd_usd"]),
        "fees_usd": float(row["fees_usd"]),
        "notes": str(getattr(res, "notes", "") or ""),
    }


def run_quick_sim(
    ideas: list[dict[str, Any]],
    *,
    top_n: int = 3,
) -> dict[str, Any]:
    """Score top sim-ok ideas on a live-relevant book under calibrated + live_like."""
    # Prefer scoring the highest-ranked live ideas that are simmable, plus
    # trail-wider (often negative live CF but has a clean sim knob).
    simmable = [x for x in ideas if x.get("sim_status") == "sim_ok"]
    # Cap to top_n by live rank order (ideas already sorted).
    simmable = simmable[:top_n]
    if not simmable:
        return {"ran": False, "reason": "no simmable ideas"}

    # Reuse prior sim if present and knobs unchanged (speeds re-runs).
    prior_path = OUT_JSON
    prior_sim: dict[str, Any] | None = None
    if prior_path.is_file():
        try:
            prior = json.loads(prior_path.read_text())
            prior_sim = prior.get("sim") if prior.get("sim", {}).get("ran") else None
        except Exception:
            prior_sim = None

    wanted_ids = [x["id"] for x in simmable]
    if prior_sim and set((prior_sim.get("ideas") or {}).keys()) >= set(wanted_ids):
        # Knobs check
        ok_reuse = True
        for idea in simmable:
            cell = (prior_sim.get("ideas") or {}).get(idea["id"]) or {}
            if cell.get("knob") != dict(idea.get("sim_knob") or {}):
                # trail knobs stored merged
                trail_kw = {
                    k: v
                    for k, v in (idea.get("sim_knob") or {}).items()
                    if k.startswith("exit_trail")
                }
                sim_kw = {
                    k: v
                    for k, v in (idea.get("sim_knob") or {}).items()
                    if not k.startswith("exit_trail")
                }
                if "arm_cancel_adverse_bps" in sim_kw:
                    sim_kw = {**sim_kw, "model_resting_arms": True}
                expect = {**trail_kw, **sim_kw}
                if cell.get("knob") != expect:
                    ok_reuse = False
                    break
        if ok_reuse:
            print("=== Reusing prior quick sim ===", flush=True)
            return prior_sim

    params = harness.live_baseline_params()
    # Prefer symbols that appear in live ledger + major anchors (fast + relevant).
    symbols = (
        "PF_ADAUSD",
        "PF_LINKUSD",
        "PF_TAOUSD",
        "PF_ZECUSD",
        "PF_SOLUSD",
        "PF_XBTUSD",
    )
    print(f"=== Quick sim load {symbols} ===", flush=True)
    from stink_quoter.futures.experiments import _load_states
    from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy

    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy
    states, load_notes = _load_states(
        symbols,
        start=harness.TRAIN_START,
        end=harness.HOLDOUT_END,
        params=params,
    )
    if not states:
        return {"ran": False, "reason": "no states loaded", "load_notes": load_notes}
    loaded = [st.pair for st in states]
    print(f"  loaded={loaded}", flush=True)
    hold = [slice_fut_pair(st, harness.TRAIN_END, harness.HOLDOUT_END) for st in states]
    train = [slice_fut_pair(st, harness.TRAIN_START, harness.TRAIN_END) for st in states]

    def _run(states_s, pp, *, fill_profile: str, **kw: Any):
        return run_futures_backtest(
            states_s,
            pp,
            mode="both",
            costs=default_cost_model(),
            leverage=1.0,
            max_positions_global=1,
            fill_profile=fill_profile,
            **kw,
        )

    out: dict[str, Any] = {
        "ran": True,
        "symbols": loaded,
        "load_notes": load_notes,
        "window": {
            "train": [harness.TRAIN_START, harness.TRAIN_END],
            "holdout": [harness.TRAIN_END, harness.HOLDOUT_END],
        },
        "baseline": {},
        "ideas": {},
    }
    for fp in ("calibrated", "live_like"):
        print(f"  baseline/{fp}...", flush=True)
        m_tr = _metrics(_run(train, params, fill_profile=fp))
        m_ho = _metrics(_run(hold, params, fill_profile=fp))
        out["baseline"][fp] = {"train": m_tr, "holdout": m_ho}
        print(
            f"    holdout net=${m_ho['net_pnl_usd']:.2f} maxDD={m_ho['max_dd_usd']:.2f}",
            flush=True,
        )

    for idea in simmable:
        knob = dict(idea.get("sim_knob") or {})
        # Split trail params (StinkParams) vs sim kwargs.
        trail_kw = {
            k: knob.pop(k)
            for k in list(knob.keys())
            if k.startswith("exit_trail")
        }
        pp = params.with_updates(**trail_kw) if trail_kw else params
        sim_kw = dict(knob)
        if "arm_cancel_adverse_bps" in sim_kw:
            sim_kw["model_resting_arms"] = True
        cell: dict[str, Any] = {"knob": {**trail_kw, **sim_kw}, "scores": {}}
        for fp in ("calibrated", "live_like"):
            print(f"  {idea['id']}/{fp}...", flush=True)
            m_tr = _metrics(_run(train, pp, fill_profile=fp, **sim_kw))
            m_ho = _metrics(_run(hold, pp, fill_profile=fp, **sim_kw))
            base_ho = out["baseline"][fp]["holdout"]["net_pnl_usd"]
            base_dd = out["baseline"][fp]["holdout"]["max_dd_usd"]
            cell["scores"][fp] = {
                "train": m_tr,
                "holdout": m_ho,
                "delta_holdout_net": m_ho["net_pnl_usd"] - base_ho,
                "delta_holdout_maxdd": m_ho["max_dd_usd"] - base_dd,
            }
            print(
                f"    holdout net=${m_ho['net_pnl_usd']:.2f} "
                f"Δ={m_ho['net_pnl_usd'] - base_ho:+.2f}",
                flush=True,
            )
        out["ideas"][idea["id"]] = cell
    return out


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def write_markdown(payload: dict[str, Any]) -> None:
    trades = payload["trades"]
    modes = payload["loss_modes"]
    ideas = payload["ideas"]
    sim = payload.get("sim") or {}
    lines = [
        "# Futures execution autopsy (live fills)",
        "",
        "**Scope:** before / during / after reconstruction on closed live PF_ trades "
        "+ ranked execution fixes. Research only; **no live promote**.",
        "",
        f"**Generated:** unix {payload['generated_unix']} ({payload['elapsed_s']}s)",
        f"**Ledger:** `{payload['trades_path']}` — **N={payload['n_trades']}** closed "
        f"(instrumented arm_ts: {payload['n_arm_telemetry']})",
        f"**Live trail:** +{ACT_BPS:.0f}/−{TRAIL_BPS:.0f} bps, timeout {TIMEOUT_M}m",
        "",
        "## Headline",
        "",
        payload["headline"],
        "",
        "## Top loss modes",
        "",
        "| rank | mode | n | Σ net | trades | note |",
        "|-----:|------|--:|------:|--------|------|",
    ]
    for i, m in enumerate(modes.get("ranked_lossy") or [], 1):
        lines.append(
            f"| {i} | `{m['mode']}` | {m['n']} | {_fmt(m['sum_net'])} | "
            f"{m['trade_ids']} | {m['note']} |"
        )
    if not modes.get("ranked_lossy"):
        lines.append("| — | — | 0 | — | — | no lossy clusters |")

    lines += [
        "",
        "## Top execution improvements",
        "",
        "| rank | fix | live Δ net | n affected | sim |",
        "|-----:|-----|-----------:|-----------:|-----|",
    ]
    for idea in ideas[:5]:
        cf = idea["live_cf"]
        lines.append(
            f"| {idea['rank']} | {idea['title']} | "
            f"{_fmt(cf['delta'])} | {cf.get('n_skipped', cf.get('n_compared', '—'))} | "
            f"{idea['sim_status']} |"
        )

    lines += ["", "### Detail (top 3)", ""]
    for idea in ideas[:3]:
        cf = idea["live_cf"]
        lines += [
            f"#### {idea['rank']}. {idea['title']}",
            "",
            f"- **id:** `{idea['id']}`",
            f"- **Evidence:** {idea['evidence']}",
            f"- **Live CF:** baseline {_fmt(cf['baseline_net'])} → "
            f"{_fmt(cf['cf_net'])} (Δ {_fmt(cf['delta'])})",
            f"- **Sim:** {idea['sim_status']}"
            + (
                f" knob=`{idea.get('sim_knob')}`"
                if idea.get("sim_knob")
                else ""
            ),
            "",
        ]

    if sim.get("ran"):
        lines += [
            "## Quick sim deltas (holdout)",
            "",
            "Scored existing sim knobs (`arm_cancel_adverse_bps` = thesis-away, "
            "`exit_trail` +12/−6). **These are not the top live-CF fixes** "
            "(re-arm cooldown / walk-into-quote cancel need new hooks — marked "
            "`needs_sim_hook` / `needs_sim` above).",
            "",
            f"Symbols: {', '.join(sim.get('symbols') or [])}",
            "",
            "| idea | profile | holdout net | Δ vs baseline | maxDD | Δ maxDD |",
            "|------|---------|------------:|--------------:|------:|--------:|",
        ]
        for fp in ("calibrated", "live_like"):
            b = sim["baseline"][fp]["holdout"]
            lines.append(
                f"| baseline | {fp} | {_fmt(b['net_pnl_usd'], 2)} | — | "
                f"{_fmt(b['max_dd_usd'], 2)} | — |"
            )
        for iid, cell in (sim.get("ideas") or {}).items():
            for fp, sc in (cell.get("scores") or {}).items():
                ho = sc["holdout"]
                lines.append(
                    f"| `{iid}` | {fp} | {_fmt(ho['net_pnl_usd'], 2)} | "
                    f"{_fmt(sc['delta_holdout_net'], 2)} | "
                    f"{_fmt(ho['max_dd_usd'], 2)} | "
                    f"{_fmt(sc['delta_holdout_maxdd'], 2)} |"
                )
        lines.append("")
    else:
        lines += [
            "## Quick sim",
            "",
            f"Not run / incomplete: {sim.get('reason', 'skipped')}",
            "",
        ]

    lines += [
        "## Per-trade table (before / during / after)",
        "",
        "| # | pair | side | exit | wave | gap_s | "
        "dist_mid_bps | depth | adverse_bps | ttf_s | fill | slip_bps | "
        "hold_s | net | MFE | MAE | @5m | @15m | @30m | Δ30m | tags |",
        "|--:|------|------|------|-----:|------:|"
        "-------------:|------:|------------:|------:|------|---------:|"
        "------:|----:|----:|----:|----:|-----:|-----:|-----:|------|",
    ]
    for t in trades:
        b, d, a = t["before"], t["during"], t["after"]
        lines.append(
            "| {i} | {pair} | {side} | {ex} | {wave} | {gap} | "
            "{dist} | {depth} | {adv} | {ttf} | {fill} | {slip} | "
            "{hold} | {net} | {mfe} | {mae} | {p5} | {p15} | {p30} | {d30} | {tags} |".format(
                i=t["i"],
                pair=t["pair"],
                side=t["side"],
                ex=t["exit_reason"],
                wave=t.get("wave_id"),
                gap=_fmt(t.get("gap_from_prior_exit_s"), 1),
                dist=_fmt(b.get("dist_to_mid_bps"), 1),
                depth=_fmt(b.get("depth_at_arm"), 3),
                adv=_fmt(b.get("adverse_mid_bps"), 1),
                ttf=_fmt(b.get("time_to_fill_s"), 1),
                fill=d.get("entry_fill_type") or "—",
                slip=_fmt(d.get("slip_vs_limit_bps"), 1),
                hold=_fmt(t.get("hold_s"), 0),
                net=_fmt(t.get("net_pnl")),
                mfe=_fmt(a.get("mfe_bps"), 1),
                mae=_fmt(a.get("mae_bps"), 1),
                p5=_fmt(a.get("pnl_at_5m")),
                p15=_fmt(a.get("pnl_at_15m")),
                p30=_fmt(a.get("pnl_at_30m")),
                d30=_fmt(a.get("delta_vs_30m")),
                tags=",".join(t.get("loss_tags") or []) or "—",
            )
        )

    lines += [
        "",
        "### Trade notes",
        "",
    ]
    for t in trades:
        b, d, a = t["before"], t["during"], t["after"]
        bits = [
            f"**#{t['i']} {t['pair']} {t['side']}** exit={t['exit_reason']} "
            f"net={_fmt(t['net_pnl'])} hold={_fmt(t['hold_s'], 0)}s"
        ]
        if b.get("has_arm_telemetry"):
            bits.append(
                f"arm: dist_mid={_fmt(b.get('dist_to_mid_bps'), 1)}bps "
                f"depth={_fmt(b.get('depth_at_arm'), 3)} "
                f"ttf={_fmt(b.get('time_to_fill_s'), 1)}s "
                f"adverse={_fmt(b.get('adverse_mid_bps'), 1)}bps"
            )
        else:
            bits.append("arm telemetry: missing (backfill or orphan)")
        bits.append(
            f"fill={d.get('entry_fill_type')} slip_vs_limit="
            f"{_fmt(d.get('slip_vs_limit_bps'), 1)}bps"
        )
        bits.append(
            f"path MFE/MAE={_fmt(a.get('mfe_bps'), 1)}/{_fmt(a.get('mae_bps'), 1)}bps; "
            f"trail_verdict={a.get('trail_verdict')}; "
            f"@5/15/30={_fmt(a.get('pnl_at_5m'))}/{_fmt(a.get('pnl_at_15m'))}/"
            f"{_fmt(a.get('pnl_at_30m'))}"
        )
        if t.get("gap_from_prior_exit_s") is not None:
            bits.append(f"re-arm gap={_fmt(t.get('gap_from_prior_exit_s'), 1)}s")
        if t.get("loss_tags"):
            bits.append("tags=" + ",".join(t["loss_tags"]))
        lines.append("- " + " | ".join(bits))

    lines += [
        "",
        "## Promote gate",
        "",
        "**NO LIVE PROMOTE** — diagnostic + ranked ideas only; do not change live "
        "params from this note alone. Prefer paper/tiny soak after a sim gate pass.",
        "",
        "## Artifacts",
        "",
        "- `research/out/futures_execution_autopsy.json`",
        "- `research/FUTURES_EXECUTION_AUTOPSY.md`",
        "- `research/notebooks/futures_execution_autopsy.ipynb`",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")


def run(
    *,
    trades_path: Path = DEFAULT_TRADES,
    log_path: Path = DEFAULT_LOG,
    do_sim: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    rows = _load_trades(trades_path)
    events = _load_exit_events(log_path)
    closed = [
        r
        for r in rows
        if r.get("exit_ts") is not None and r.get("entry_ts") is not None
    ]
    for r in closed:
        reason, src = resolve_exit_reason(r, events)
        r["exit_reason_resolved"] = reason
        r["exit_reason_src"] = src

    pairs = sorted({r["pair"] for r in closed})
    t_min = min(float(r["entry_ts"]) for r in closed) - 3600
    t_max = max(float(r["exit_ts"]) for r in closed) + 7200
    start_iso = datetime.fromtimestamp(t_min, tz=timezone.utc).strftime("%Y-%m-%d")
    end_iso = datetime.fromtimestamp(t_max + 86400, tz=timezone.utc).strftime(
        "%Y-%m-%d"
    )

    bars_by: dict[str, Any] = {}
    load_notes: list[str] = []
    # Live fills are recent — do not trust a stale end-dated OHLC cache.
    for p in pairs:
        try:
            bars, _ = load_pf_dense_bars(
                p, start=start_iso, end=end_iso, use_cache=False, spot_flow=True
            )
            bars_by[p] = bars
            has_flow = hasattr(bars, "buy_vol") and float(
                np.nansum(np.asarray(getattr(bars, "buy_vol", []), dtype=float))
            ) > 0
            load_notes.append(f"{p}: bars={len(bars.ts)} spot_flow={has_flow}")
        except Exception as e:
            bars, _ = load_pf_dense_bars(
                p, start=start_iso, end=end_iso, use_cache=False, spot_flow=False
            )
            bars_by[p] = bars
            load_notes.append(f"{p}: bars={len(bars.ts)} spot_flow=False ({e})")

    results: list[dict[str, Any]] = []
    for idx, r in enumerate(closed, 1):
        recon = reconstruct_trade(r, bars_by[r["pair"]])
        rec = {
            "i": idx,
            "pair": r["pair"],
            "side": r["side"],
            "entry_time": r.get("entry_time"),
            "exit_time": r.get("exit_time"),
            "entry_ts": float(r["entry_ts"]),
            "exit_ts": float(r["exit_ts"]),
            "entry_px": float(r["entry_px"]),
            "exit_px": float(r["exit_px"]),
            "size": float(r["size"]),
            "hold_s": float(r["exit_ts"]) - float(r["entry_ts"]),
            "exit_reason": r["exit_reason_resolved"],
            "exit_reason_src": r["exit_reason_src"],
            "net_pnl": float(r["net_pnl"]),
            "gross_pnl": float(r["gross_pnl"]),
            "backfill": bool(r.get("backfill")),
            **recon,
        }
        results.append(rec)

    results = assign_waves(results)
    loss_modes = classify_loss_modes(results)
    ideas = live_counterfactuals(results)

    n_arm = sum(1 for t in results if t["before"].get("has_arm_telemetry"))
    base_net = sum(float(t["net_pnl"]) for t in results)
    top_modes = loss_modes.get("ranked_lossy") or []
    top_ideas = ideas[:3]
    headline_parts = [
        f"N={len(results)} closes Σnet={base_net:.4f} (arm telemetry on {n_arm}).",
    ]
    if top_modes:
        headline_parts.append(
            "Top loss modes: "
            + ", ".join(
                f"`{m['mode']}` Σ={m['sum_net']:.4f} (n={m['n']})"
                for m in top_modes[:3]
            )
            + "."
        )
    if top_ideas:
        headline_parts.append(
            "Top fixes (live CF Δ): "
            + ", ".join(
                f"{x['title']} Δ={x['live_cf']['delta']:+.4f}" for x in top_ideas
            )
            + "."
        )
    headline = " ".join(headline_parts)

    sim_payload: dict[str, Any] = {"ran": False, "reason": "skipped"}
    if do_sim:
        try:
            sim_payload = run_quick_sim(ideas, top_n=3)
        except Exception as e:
            sim_payload = {"ran": False, "reason": f"sim_error: {e}"}

    payload = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "trades_path": str(trades_path.relative_to(REPO)),
        "n_trades": len(results),
        "n_arm_telemetry": n_arm,
        "headline": headline,
        "bar_window": {"start": start_iso, "end": end_iso},
        "load_notes": load_notes,
        "exit_reason_counts": dict(Counter(t["exit_reason"] for t in results)),
        "sum_net": base_net,
        "loss_modes": loss_modes,
        "ideas": ideas,
        "sim": sim_payload,
        "trades": results,
        "promote": False,
        "note": "NO LIVE PROMOTE — research only",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(_clean(payload), indent=2) + "\n")
    write_markdown(payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-sim", action="store_true", help="Skip quick holdout sim")
    ap.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = ap.parse_args()
    payload = run(
        trades_path=args.trades,
        log_path=args.log,
        do_sim=not args.no_sim,
    )
    print(payload["headline"], flush=True)
    print(f"wrote {OUT_MD}", flush=True)
    print(f"wrote {OUT_JSON}", flush=True)
    if payload.get("sim", {}).get("ran"):
        print("sim: ok", flush=True)
    else:
        print(f"sim: {payload.get('sim', {}).get('reason')}", flush=True)


if __name__ == "__main__":
    main()
