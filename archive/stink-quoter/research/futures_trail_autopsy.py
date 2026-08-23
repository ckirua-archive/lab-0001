#!/usr/bin/env python3
"""Live futures trail autopsy + fill-calibration snapshot (research only).

Loads ``logs/futures_trades.jsonl``, resolves exit reasons (jsonl + live log),
reconstructs 1m path MFE/MAE and hold-to-+N / timeout-only / looser-trail
counterfactuals. Does not touch live deploy.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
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
from stink_quoter.futures.sim import (  # noqa: E402
    CALIBRATED_FILL,
    CALIBRATED_MAKER_TOUCH_P_PRIOR,
    MIN_FILLS_FOR_FIT,
)
from calibrate_futures_fills import (  # noqa: E402
    estimate_from_trades,
    fit_calibrated_params,
)

DEFAULT_TRADES = REPO / "logs" / "futures_trades.jsonl"
DEFAULT_LOG = REPO / "logs" / "stink-futures-live.log"
OUT_JSON = RESEARCH / "out" / "futures_trail_autopsy.json"
OUT_MD = RESEARCH / "FUTURES_TRAIL_AUTOPSY.md"
CAL_JSON = RESEARCH / "out" / "futures_fill_calibration.json"

ACT_BPS = 8.0
TRAIL_BPS = 4.0
TIMEOUT_M = 30
HORIZONS_M = (5, 15, 30, 45, 60)
EXIT_PAT = re.compile(
    r"EXIT side=(?P<side>\w+) pair=(?P<pair>\S+) reason=(?P<reason>\S+) "
    r"fill=(?P<fill>[^\s]+) exit=(?P<exit>[^\s]+)"
)


def _load_trades(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _load_exit_events(log_path: Path) -> list[dict[str, str]]:
    if not log_path.is_file():
        return []
    out: list[dict[str, str]] = []
    for line in log_path.read_text(errors="ignore").splitlines():
        m = EXIT_PAT.search(line)
        if m:
            out.append(m.groupdict())
    return out


def resolve_exit_reason(
    row: dict[str, Any], events: list[dict[str, str]]
) -> tuple[str, str]:
    reason = str(row.get("reason") or "").strip()
    if reason and reason not in ("exchange_backfill",):
        return reason, "jsonl"
    entry = float(row["entry_px"])
    exit_px = float(row["exit_px"])
    pair = row["pair"]
    for e in events:
        if e["pair"] != pair:
            continue
        try:
            fill = float(e["fill"])
            ex = float(e["exit"])
        except ValueError:
            continue
        if abs(fill - entry) / max(abs(entry), 1e-12) > 1e-6:
            continue
        if abs(ex - exit_px) / max(abs(exit_px), 1e-12) < 5e-4:
            return e["reason"], "live_log"
    for e in events:
        if e["pair"] != pair:
            continue
        try:
            fill = float(e["fill"])
        except ValueError:
            continue
        if abs(fill - entry) / max(abs(entry), 1e-12) < 1e-6:
            return e["reason"], "live_log_fill"
    return reason or "unknown", "fallback"


def signed_pnl_gross(side: str, entry: float, exit_px: float, size: float) -> float:
    if side == "long":
        return (exit_px - entry) * size
    return (entry - exit_px) * size


def _sim_trail(
    *,
    side: str,
    entry: float,
    size: float,
    entry_ts: float,
    fees: float,
    funding: float,
    ts: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    i0: int,
    act_bps: float,
    trail_bps: float,
    horizon_m: int = TIMEOUT_M,
) -> dict[str, Any] | None:
    if act_bps >= 1e8:
        act_px = float("inf") if side == "long" else float("-inf")
    else:
        act_px = (
            entry * (1.0 + act_bps * 1e-4)
            if side == "long"
            else entry * (1.0 - act_bps * 1e-4)
        )
    armed = False
    pk = entry
    end_i = min(i0 + horizon_m + 2, len(ts))
    for i in range(i0, end_i):
        elapsed_m = (float(ts[i]) - entry_ts) / 60.0
        if side == "long":
            pk = max(pk, float(hi[i]))
            if not armed and act_bps < 1e8 and float(hi[i]) >= act_px:
                armed = True
            if armed:
                stop = pk * (1.0 - trail_bps * 1e-4)
                if float(lo[i]) <= stop:
                    g = signed_pnl_gross(side, entry, stop, size)
                    return {
                        "reason": "trail",
                        "px": stop,
                        "net": g - fees + funding,
                        "t_m": elapsed_m,
                        "armed": True,
                    }
        else:
            pk = min(pk, float(lo[i]))
            if not armed and act_bps < 1e8 and float(lo[i]) <= act_px:
                armed = True
            if armed:
                stop = pk * (1.0 + trail_bps * 1e-4)
                if float(hi[i]) >= stop:
                    g = signed_pnl_gross(side, entry, stop, size)
                    return {
                        "reason": "trail",
                        "px": stop,
                        "net": g - fees + funding,
                        "t_m": elapsed_m,
                        "armed": True,
                    }
        if elapsed_m >= horizon_m:
            g = signed_pnl_gross(side, entry, float(cl[i]), size)
            return {
                "reason": "timeout",
                "px": float(cl[i]),
                "net": g - fees + funding,
                "t_m": elapsed_m,
                "armed": armed,
            }
    return None


def path_stats(row: dict[str, Any], bars: Any) -> dict[str, Any]:
    entry = float(row["entry_px"])
    side = str(row["side"])
    size = float(row["size"])
    entry_ts = float(row["entry_ts"])
    exit_ts = float(row["exit_ts"])
    fees = float(row["entry_fee"] or 0.0) + float(row.get("exit_fee") or 0.0)
    funding = float(row.get("funding_usd") or 0.0)
    actual_net = float(row["net_pnl"])
    actual_gross = float(row["gross_pnl"])
    exit_reason = str(row["exit_reason_resolved"])

    ts = np.asarray(bars.ts, dtype=float)
    hi = np.asarray(bars.high, dtype=float)
    lo = np.asarray(bars.low, dtype=float)
    cl = np.asarray(bars.close, dtype=float)

    i0 = int(np.searchsorted(ts, entry_ts, side="left"))
    i_exit = int(np.searchsorted(ts, exit_ts, side="right")) - 1
    if i0 >= len(ts) or i0 < 0:
        return {"ok": False, "err": "no bars after entry"}

    bars_after_entry_m = (float(ts[-1]) - entry_ts) / 60.0
    fwd_complete_30 = bars_after_entry_m >= 30.0
    fwd_complete_60 = bars_after_entry_m >= 60.0

    sl = slice(i0, max(i_exit, i0) + 1)
    path_hi = hi[sl]
    path_lo = lo[sl]
    if side == "long":
        mfe_px = float(np.max(path_hi) - entry)
        mae_px = float(np.min(path_lo) - entry)
    else:
        mfe_px = float(entry - np.min(path_lo))
        mae_px = float(entry - np.max(path_hi))
    mfe_bps = mfe_px / entry * 1e4
    mae_bps = mae_px / entry * 1e4
    mfe_usd = mfe_px * size
    mae_usd = mae_px * size

    cf: dict[str, Any] = {}
    for hm in HORIZONS_M:
        target = entry_ts + hm * 60
        if float(ts[-1]) < target - 30:
            cf[f"pnl_at_{hm}m"] = None
            cf[f"px_at_{hm}m"] = None
            cf[f"gross_at_{hm}m"] = None
            continue
        j = int(np.searchsorted(ts, target, side="right")) - 1
        if j < i0 or j >= len(ts):
            cf[f"pnl_at_{hm}m"] = None
            cf[f"px_at_{hm}m"] = None
            cf[f"gross_at_{hm}m"] = None
            continue
        px = float(cl[j])
        gross = signed_pnl_gross(side, entry, px, size)
        cf[f"pnl_at_{hm}m"] = gross - fees + funding
        cf[f"px_at_{hm}m"] = px
        cf[f"gross_at_{hm}m"] = gross

    timeout_net = cf.get("pnl_at_30m")
    delta_vs_30m = (
        actual_net - float(timeout_net) if timeout_net is not None else None
    )

    verdict = "n/a"
    if exit_reason == "trail":
        if delta_vs_30m is not None:
            if delta_vs_30m > 0.01:
                verdict = "trail_saved"
            elif delta_vs_30m < -0.01:
                verdict = "trail_killed"
            else:
                verdict = "trail_neutral"
        else:
            # Incomplete forward: use best available horizon after exit.
            later = [
                cf.get(f"pnl_at_{hm}m")
                for hm in (5, 15)
                if cf.get(f"pnl_at_{hm}m") is not None
            ]
            if later:
                best_later = max(later) if actual_net < 0 else min(later)
                # compare actual to nearest available post path
                ref = later[-1]
                d = actual_net - float(ref)
                if d > 0.01:
                    verdict = "trail_saved_partial_fwd"
                elif d < -0.01:
                    verdict = "trail_killed_partial_fwd"
                else:
                    verdict = "trail_neutral_partial_fwd"
            else:
                verdict = "trail_fwd_pending"
    elif exit_reason == "timeout":
        later_vals = [
            v
            for v in (cf.get("pnl_at_45m"), cf.get("pnl_at_60m"))
            if v is not None
        ]
        if later_vals:
            best_later = max(later_vals)
            if best_later > actual_net + 0.01:
                verdict = "timeout_left_money"
            elif best_later < actual_net - 0.01:
                verdict = "timeout_saved"
            else:
                verdict = "timeout_neutral"
        else:
            verdict = "timeout_fwd_pending"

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
    sim_8_4 = _sim_trail(act_bps=8.0, trail_bps=4.0, **common)
    sim_12_6 = _sim_trail(act_bps=12.0, trail_bps=6.0, **common)
    sim_16_8 = _sim_trail(act_bps=16.0, trail_bps=8.0, **common)
    no_trail = _sim_trail(act_bps=1e9, trail_bps=4.0, **common)

    return {
        "ok": True,
        "mfe_bps": mfe_bps,
        "mae_bps": mae_bps,
        "mfe_usd": mfe_usd,
        "mae_usd": mae_usd,
        "actual_net": actual_net,
        "actual_gross": actual_gross,
        "delta_vs_30m": delta_vs_30m,
        "verdict": verdict,
        "fwd_complete_30": fwd_complete_30,
        "fwd_complete_60": fwd_complete_60,
        "bars_after_entry_m": bars_after_entry_m,
        "sim_8_4": sim_8_4,
        "sim_12_6": sim_12_6,
        "sim_16_8": sim_16_8,
        "no_trail_30m": no_trail,
        "n_bars_path": int(max(i_exit, i0) - i0 + 1),
        **cf,
    }


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    return o


def _fmt(x: float | None, nd: int = 4) -> str:
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def write_markdown(payload: dict[str, Any]) -> None:
    trades = payload["trades"]
    agg = payload["aggregate"]
    fill = payload["fill_calibration"]
    lines = [
        "# Futures trail autopsy (live trades)",
        "",
        "**Scope:** path reconstruction on closed live PF_ trades — trail vs "
        "timeout-only / looser trail / +N minutes. Research only; **no live promote**.",
        "",
        f"**Generated:** unix {payload['generated_unix']} ({payload['elapsed_s']}s)",
        f"**Ledger:** `{payload['trades_path']}` — **N={payload['n_trades']}** closed",
        f"**Live trail:** +{ACT_BPS:.0f}/−{TRAIL_BPS:.0f} bps, timeout {TIMEOUT_M}m",
        "",
        "## Exit mix",
        "",
        "| reason | n | sum net |",
        "|--------|--:|--------:|",
    ]
    for reason, n in sorted(payload["exit_reason_counts"].items()):
        s = sum(t["net_pnl"] for t in trades if t["exit_reason"] == reason)
        lines.append(f"| {reason} | {n} | {_fmt(s)} |")
    lines += [
        f"| **all** | **{payload['n_trades']}** | **{_fmt(agg['sum_actual_net'])}** |",
        "",
        f"- Maker entry: {payload['fill_stats']['n_maker_entry']} / "
        f"{payload['n_trades']} "
        f"({100.0 * (payload['fill_stats']['empiric_maker_share'] or 0):.0f}%)",
        f"- Arm telemetry (`arm_ts`): "
        f"{sum(1 for t in trades if t.get('arm_ts'))} trades",
        f"- `time_to_fill_s` samples: {payload['fill_stats']['n_time_to_fill']}"
        + (
            f" (median {payload['fill_stats']['median_time_to_fill_s']:.1f}s)"
            if payload["fill_stats"].get("median_time_to_fill_s") is not None
            else ""
        ),
        "",
        "## Trail verdict",
        "",
        f"- Trail exits with full +30m forward: "
        f"**saved={agg['trail_saved']}**, **killed={agg['trail_killed']}**, "
        f"neutral={agg['trail_neutral']}, partial/pending={agg['trail_partial']}",
        f"- Trail-only Σ actual {_fmt(agg['trail_sum_actual'])} vs Σ@30m "
        f"{_fmt(agg['trail_sum_30m'])} → Δ "
        f"**{_fmt(agg['trail_delta_vs_30m'])}** "
        f"({'trail helps vs timeout-only' if (agg['trail_delta_vs_30m'] or 0) > 0 else 'trail hurts vs timeout-only' if agg.get('trail_delta_vs_30m') is not None else 'n/a'})",
        f"- All-trade counterfactual sums: live {_fmt(agg['sum_actual_net'])} | "
        f"sim+8/−4 {_fmt(agg['cf_sums'].get('sim_8_4'))} | "
        f"+12/−6 {_fmt(agg['cf_sums'].get('sim_12_6'))} | "
        f"+16/−8 {_fmt(agg['cf_sums'].get('sim_16_8'))} | "
        f"no-trail@30m {_fmt(agg['cf_sums'].get('no_trail_30m'))}",
        "",
        f"**Headline:** {payload['headline']}",
        "",
        "## Per-trade table",
        "",
        "| # | pair | side | exit | hold_s | net | MFE_bps | MAE_bps | "
        "@5m | @15m | @30m | Δ vs30m | verdict |",
        "|--:|------|------|------|-------:|----:|--------:|--------:|"
        "-----:|------:|------:|--------:|---------|",
    ]
    for t in trades:
        lines.append(
            f"| {t['i']} | {t['pair']} | {t['side']} | {t['exit_reason']} | "
            f"{t['hold_s']:.0f} | {_fmt(t['net_pnl'])} | "
            f"{_fmt(t.get('mfe_bps'), 1)} | {_fmt(t.get('mae_bps'), 1)} | "
            f"{_fmt(t.get('pnl_at_5m'))} | {_fmt(t.get('pnl_at_15m'))} | "
            f"{_fmt(t.get('pnl_at_30m'))} | {_fmt(t.get('delta_vs_30m'))} | "
            f"{t.get('verdict')} |"
        )
    lines += [
        "",
        "Notes: PnL@+N uses bar close (fees≈actual round-trip). Recent LINK "
        "rows may lack full +30m/+60m forward until bars accumulate "
        "(`fwd_complete_30=false`).",
        "",
        "### Short notes",
        "",
    ]
    for t in trades:
        note = t.get("note") or ""
        lines.append(
            f"- **#{t['i']} {t['pair']} {t['exit_reason']}** "
            f"net={_fmt(t['net_pnl'])}: {note}"
        )
    old_p = fill["before"]["maker_touch_p"]
    new_p = fill["after"]["maker_touch_p"]
    lines += [
        "",
        "## Fill calibration (N vs prior)",
        "",
        f"- N={payload['n_trades']} vs `MIN_FILLS_FOR_FIT={MIN_FILLS_FOR_FIT}` → "
        f"**{'still prior' if fill['used_prior'] else 'empiric fit'}**",
        f"- Empiric maker share: "
        f"{100.0 * (payload['fill_stats']['empiric_maker_share'] or 0):.1f}% "
        f"(maker={payload['fill_stats']['n_maker_entry']}, "
        f"taker={payload['fill_stats']['n_taker_entry']})",
        "",
        "| knob | before | after |",
        "|------|-------:|------:|",
        f"| maker_touch_p | {old_p} | {new_p} |",
        f"| taker_cross_p | {fill['before']['taker_cross_p']} | "
        f"{fill['after']['taker_cross_p']} |",
        f"| arm_delay_bars | {fill['before']['arm_delay_bars']} | "
        f"{fill['after']['arm_delay_bars']} |",
        "",
        fill["note"],
        "",
        "## Holdout rescore (old vs new calibrated)",
        "",
    ]
    ho = fill.get("holdout") or {}
    if ho.get("status") == "unchanged_params":
        lines += [
            "Calibrated knobs **unchanged** vs prior (N≪30). Holdout delta = **0** "
            "by construction; cite last scorecard:",
            "",
            "| profile | holdout net / maxDD |",
            "|---------|--------------------:|",
            f"| calibrated (old=new) | {ho.get('calibrated_cell', '—')} |",
            f"| live_like | {ho.get('live_like_cell', '—')} |",
            "",
            f"Source: `{ho.get('source', 'out/futures_fill_calibration.json')}`.",
        ]
    else:
        lines += [
            "| profile | old | new | Δnet |",
            "|---------|----:|----:|-----:|",
            f"| calibrated | {_fmt(ho.get('old_cal_net'), 2)} | "
            f"{_fmt(ho.get('new_cal_net'), 2)} | "
            f"{_fmt(ho.get('delta_cal_net'), 2)} |",
            f"| live_like | {_fmt(ho.get('live_like_net'), 2)} | "
            f"{_fmt(ho.get('live_like_net'), 2)} | 0 |",
        ]
    lines += [
        "",
        "## Promote gate",
        "",
        "**NO LIVE PROMOTE** — trail autopsy is diagnostic; fill priors unchanged "
        f"(N={payload['n_trades']} < {MIN_FILLS_FOR_FIT}); no dual-better deploy signal.",
        "",
        "## Artifacts",
        "",
        f"- `{OUT_JSON.relative_to(REPO)}`",
        f"- `{OUT_MD.relative_to(REPO)}`",
        "- `research/notebooks/futures_trail_autopsy.ipynb`",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")


def _trade_note(t: dict[str, Any]) -> str:
    er = t["exit_reason"]
    if er == "trail":
        d = t.get("delta_vs_30m")
        if d is None:
            return (
                f"trail exit; forward path incomplete "
                f"(bars_after={_fmt(t.get('bars_after_entry_m'), 1)}m). "
                f"MFE {_fmt(t.get('mfe_bps'), 1)}bps / MAE {_fmt(t.get('mae_bps'), 1)}bps."
            )
        if d > 0.01:
            return (
                f"trail **saved** vs holding to 30m (Δ={_fmt(d)}); "
                f"MAE {_fmt(t.get('mae_bps'), 1)}bps."
            )
        if d < -0.01:
            return (
                f"trail **killed** vs 30m hold (Δ={_fmt(d)}); "
                f"MFE {_fmt(t.get('mfe_bps'), 1)}bps left on table vs captured gross "
                f"{_fmt(t.get('actual_gross'))}."
            )
        return f"trail ≈ timeout@30m (Δ={_fmt(d)})."
    if er == "timeout":
        return (
            f"timeout; @45/60m "
            f"{_fmt(t.get('pnl_at_45m'))}/{_fmt(t.get('pnl_at_60m'))} "
            f"vs actual {_fmt(t.get('net_pnl'))} → {t.get('verdict')}."
        )
    return er


def run(
    *,
    trades_path: Path = DEFAULT_TRADES,
    log_path: Path = DEFAULT_LOG,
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
        r["hold_s"] = float(r["exit_ts"]) - float(r["entry_ts"])

    pairs = sorted({r["pair"] for r in closed})
    t_min = min(float(r["entry_ts"]) for r in closed) - 3600
    t_max = max(float(r["exit_ts"]) for r in closed) + 7200
    start_iso = datetime.fromtimestamp(t_min, tz=timezone.utc).strftime("%Y-%m-%d")
    end_iso = datetime.fromtimestamp(t_max + 86400, tz=timezone.utc).strftime(
        "%Y-%m-%d"
    )

    bars_by: dict[str, Any] = {}
    for p in pairs:
        # Fresh cache for recent days so LINK forward bars are as current as possible.
        bars, _ = load_pf_dense_bars(
            p, start=start_iso, end=end_iso, use_cache=True, spot_flow=False
        )
        bars_by[p] = bars

    results: list[dict[str, Any]] = []
    for idx, r in enumerate(closed, 1):
        st = path_stats(r, bars_by[r["pair"]])
        rec: dict[str, Any] = {
            "i": idx,
            "pair": r["pair"],
            "side": r["side"],
            "entry_time": r.get("entry_time"),
            "exit_time": r.get("exit_time"),
            "entry_px": r.get("entry_px"),
            "exit_px": r.get("exit_px"),
            "size": r.get("size"),
            "hold_s": round(float(r["hold_s"]), 1),
            "exit_reason": r["exit_reason_resolved"],
            "exit_reason_src": r["exit_reason_src"],
            "entry_fill_type": r.get("entry_fill_type"),
            "exit_fill_type": r.get("exit_fill_type"),
            "net_pnl": float(r["net_pnl"]),
            "gross_pnl": float(r["gross_pnl"]),
            "arm_ts": r.get("arm_ts"),
            "time_to_fill_s": r.get("time_to_fill_s"),
            "depth_at_arm": r.get("depth_at_arm"),
            "limit_px": r.get("limit_px"),
            "mid_at_arm": r.get("mid_at_arm"),
            "backfill": bool(r.get("backfill")),
            **st,
        }
        rec["note"] = _trade_note(rec)
        results.append(rec)

    trail_rows = [x for x in results if x["exit_reason"] == "trail" and x.get("ok")]
    trail_full = [x for x in trail_rows if x.get("fwd_complete_30")]
    saved = sum(1 for x in trail_full if x["verdict"] == "trail_saved")
    killed = sum(1 for x in trail_full if x["verdict"] == "trail_killed")
    neutral = sum(1 for x in trail_full if x["verdict"] == "trail_neutral")
    partial = len(trail_rows) - len(trail_full)

    trail_sum_actual = sum(x["net_pnl"] for x in trail_full)
    trail_30_vals = [x["pnl_at_30m"] for x in trail_full if x.get("pnl_at_30m") is not None]
    trail_sum_30 = sum(trail_30_vals) if trail_30_vals else None
    trail_delta = (
        trail_sum_actual - trail_sum_30 if trail_sum_30 is not None else None
    )

    cf_sums: dict[str, float] = {}
    for k in ("sim_8_4", "sim_12_6", "sim_16_8", "no_trail_30m"):
        vals = [x[k]["net"] for x in results if x.get(k)]
        if vals:
            cf_sums[k] = float(sum(vals))

    # Headline
    if trail_delta is None:
        headline = (
            "Mixed / incomplete — too few trail exits with full +30m forward path "
            "for a hard kill-vs-save call."
        )
    elif saved > killed and (trail_delta or 0) > 0:
        headline = (
            f"Trail **net saving losses** on full-forward sample "
            f"(saved {saved} vs killed {killed}; ΣΔ vs@30m {_fmt(trail_delta)})."
        )
    elif killed > saved and (trail_delta or 0) < 0:
        headline = (
            f"Trail **net killing winners** on full-forward sample "
            f"(killed {killed} vs saved {saved}; ΣΔ vs@30m {_fmt(trail_delta)})."
        )
    else:
        headline = (
            f"**Mixed** — trail saved {saved} / killed {killed} "
            f"(neutral {neutral}); ΣΔ vs@30m {_fmt(trail_delta)}."
        )

    fill_stats = estimate_from_trades(closed)
    fit = fit_calibrated_params(fill_stats)
    before = {
        "maker_touch_p": CALIBRATED_FILL.maker_touch_p,
        "taker_cross_p": CALIBRATED_FILL.taker_cross_p,
        "arm_delay_bars": CALIBRATED_FILL.arm_delay_bars,
    }
    after = fit["params"]
    holdout_block: dict[str, Any] = {"status": "unchanged_params"}
    if CAL_JSON.is_file():
        prev = json.loads(CAL_JSON.read_text())
        scores = prev.get("scores") or {}
        ho = scores.get("holdout") or {}
        cal = ho.get("calibrated") or {}
        ll = ho.get("live_like") or {}

        def cell(b: dict[str, Any]) -> str:
            if not b or b.get("status") != "ok":
                return "pending"
            return f"{b['net_pnl_usd']:.2f} / {b['max_dd_usd']:.2f}"

        holdout_block = {
            "status": "unchanged_params",
            "source": str(CAL_JSON.relative_to(REPO)),
            "calibrated_cell": cell(cal),
            "live_like_cell": cell(ll),
            "old_cal_net": cal.get("net_pnl_usd"),
            "new_cal_net": cal.get("net_pnl_usd"),
            "delta_cal_net": 0.0,
            "live_like_net": ll.get("net_pnl_usd"),
            "note": (
                f"N={len(closed)} < {MIN_FILLS_FOR_FIT}: fitted maker_touch_p stays "
                f"{CALIBRATED_MAKER_TOUCH_P_PRIOR} prior; holdout Δ=0 vs prior scorecard."
            ),
        }

    agg = {
        "sum_actual_net": float(sum(x["net_pnl"] for x in results)),
        "trail_saved": saved,
        "trail_killed": killed,
        "trail_neutral": neutral,
        "trail_partial": partial,
        "trail_sum_actual": float(trail_sum_actual),
        "trail_sum_30m": trail_sum_30,
        "trail_delta_vs_30m": trail_delta,
        "cf_sums": cf_sums,
        "trail_verdicts": dict(Counter(x["verdict"] for x in trail_rows)),
        "timeout_verdicts": dict(
            Counter(
                x["verdict"]
                for x in results
                if x["exit_reason"] == "timeout" and x.get("ok")
            )
        ),
    }

    payload: dict[str, Any] = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "trades_path": str(trades_path.relative_to(REPO))
        if trades_path.is_relative_to(REPO)
        else str(trades_path),
        "n_trades": len(results),
        "user_reported_n": 11,
        "exit_reason_counts": dict(Counter(x["exit_reason"] for x in results)),
        "headline": headline,
        "aggregate": agg,
        "fill_stats": fill_stats,
        "fill_calibration": {
            "used_prior": fit["used_prior"],
            "before": before,
            "after": {
                "maker_touch_p": after["maker_touch_p"],
                "taker_cross_p": after["taker_cross_p"],
                "arm_delay_bars": after["arm_delay_bars"],
            },
            "note": fit["note"],
            "holdout": holdout_block,
        },
        "promote": False,
        "trades": results,
        "bar_window": {"start": start_iso, "end": end_iso, "pairs": pairs},
    }
    # flatten holdout key expected by markdown
    payload["fill_calibration"]["holdout"] = holdout_block

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(_clean(payload), indent=2, default=str))
    write_markdown(_clean(payload))
    print(f"N={len(results)} headline={headline}", flush=True)
    print(f"Wrote {OUT_JSON}", flush=True)
    print(f"Wrote {OUT_MD}", flush=True)
    return payload


def main() -> None:
    run()


if __name__ == "__main__":
    main()
