"""Phase C walk-forward tuning on mm_sim (strategy mode).

Protocol:
  - Tune / select only on ``[T0, T_hold)`` (RESULTS v2 holdout cut).
  - Prefer flat neighborhoods over sharp peaks.
  - Regime splits (high/low vol; trend vs range) reported on tune folds.
  - One final held-out eval after freeze; scorecard vs SCORECARD.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mm_prof.research.load import ResearchData, load_research_data
from mm_prof.research.mm_sim import (
    MMSimParams,
    MMSimResult,
    US_DAY,
    run_mm_sim,
    slice_trades,
)
from mm_prof.research.scorecard import evaluate_scorecard, render_scorecard_panel
from mm_prof.strategy import SPEC_VERSION, StrategyParams

# Coarse quote interval for tractable 120d strategy sweeps (document in report).
TUNE_QUOTE_INTERVAL_US = 5_000_000


@dataclass(frozen=True, slots=True)
class TuneKnob:
    """One point in the interpretable strategy grid."""

    kappa_h11: float
    kappa_inv: float
    s0: float
    conf_widen: float
    skew_cap: float
    soft_inv: float

    def config_id(self) -> str:
        raw = (
            f"h11={self.kappa_h11}|inv={self.kappa_inv}|s0={self.s0}|"
            f"cw={self.conf_widen}|cap={self.skew_cap}|soft={self.soft_inv}"
        )
        return hashlib.sha1(raw.encode()).hexdigest()[:10]

    def to_strategy(self) -> StrategyParams:
        return StrategyParams(
            kappa_h11=self.kappa_h11,
            kappa_inv=self.kappa_inv,
            s0=self.s0,
            conf_widen=self.conf_widen,
            skew_cap=self.skew_cap,
            soft_inv=self.soft_inv,
            # Dead κ stay 0 (spec 1.1.0 defaults)
            kappa_h4=0.0,
            kappa_h5=0.0,
            kappa_h8=0.0,
            kappa_depth=0.0,
            signal_ids=("H1B.1", "H11"),
        )


def default_knob_grid() -> list[TuneKnob]:
    """Compact grid centered on spec defaults — enough for flatness, not a sparse mega-search."""
    # Axis sweeps around center (neighbors share all-but-one knobs).
    center = TuneKnob(0.0012, -0.35, 8e-4, 0.50, 0.002, 0.50)
    grid: list[TuneKnob] = [center]
    for k11 in (0.0004, 0.0012):
        grid.append(TuneKnob(k11, center.kappa_inv, center.s0, center.conf_widen, center.skew_cap, center.soft_inv))
    for kinv in (-0.25, -0.50):
        grid.append(TuneKnob(center.kappa_h11, kinv, center.s0, center.conf_widen, center.skew_cap, center.soft_inv))
    for s0 in (6e-4, 1.0e-3):
        grid.append(TuneKnob(center.kappa_h11, center.kappa_inv, s0, center.conf_widen, center.skew_cap, center.soft_inv))
    for cw in (0.35, 0.65):
        grid.append(TuneKnob(center.kappa_h11, center.kappa_inv, center.s0, cw, center.skew_cap, center.soft_inv))
    # Corner / interaction probes + near-center flatness pair
    grid.append(TuneKnob(0.0012, -0.25, 6e-4, 0.35, 0.002, 0.50))
    grid.append(TuneKnob(0.0004, -0.50, 1.0e-3, 0.65, 0.002, 0.45))
    grid.append(TuneKnob(0.0007, -0.35, 8e-4, 0.50, 0.002, 0.50))
    grid.append(TuneKnob(0.0009, -0.35, 8e-4, 0.50, 0.002, 0.50))
    seen: set[str] = set()
    out: list[TuneKnob] = []
    for g in grid:
        cid = g.config_id()
        if cid not in seen:
            seen.add(cid)
            out.append(g)
    return out


def walk_forward_folds(
    t0: int,
    t_hold: int,
    *,
    n_folds: int = 3,
    val_days: int = 20,
) -> list[tuple[int, int, int, int]]:
    """Expanding-window folds on tune span → list of (train_start, train_end, val_start, val_end)."""
    day0 = t0 // US_DAY
    day_h = t_hold // US_DAY
    n_tune = int(day_h - day0)
    if n_tune < val_days + 10:
        # Single fold: first 70% train, last 30% validate
        cut = day0 + max(10, int(0.7 * n_tune))
        return [
            (
                int(day0 * US_DAY),
                int(cut * US_DAY),
                int(cut * US_DAY),
                int(day_h * US_DAY),
            )
        ]
    folds: list[tuple[int, int, int, int]] = []
    # Place validation windows marching toward T_hold
    for i in range(n_folds):
        val_end = day_h - i * (val_days // 2)
        val_start = val_end - val_days
        train_end = val_start
        train_start = day0
        if train_end - train_start < 15:
            continue
        if val_start <= day0:
            continue
        folds.append(
            (
                int(train_start * US_DAY),
                int(train_end * US_DAY),
                int(val_start * US_DAY),
                int(val_end * US_DAY),
            )
        )
    folds.reverse()
    return folds or [
        (int(day0 * US_DAY), int((day_h - val_days) * US_DAY), int((day_h - val_days) * US_DAY), int(day_h * US_DAY))
    ]


def base_mm_params(
    *,
    start_ts: int | None,
    end_ts: int | None,
    quote_interval_us: int = TUNE_QUOTE_INTERVAL_US,
    inventory_feedback_passes: int = 1,
) -> MMSimParams:
    return MMSimParams(
        mode="strategy",
        start_ts=start_ts,
        end_ts=end_ts,
        quote_interval_us=quote_interval_us,
        queue_ahead_qty=0.5,
        inventory_feedback_passes=inventory_feedback_passes,
    )


def run_window(
    data: ResearchData,
    knob: TuneKnob,
    *,
    start_ts: int,
    end_ts: int,
    quote_interval_us: int = TUNE_QUOTE_INTERVAL_US,
    inventory_feedback_passes: int = 1,
) -> MMSimResult:
    params = base_mm_params(
        start_ts=start_ts,
        end_ts=end_ts,
        quote_interval_us=quote_interval_us,
        inventory_feedback_passes=inventory_feedback_passes,
    )
    return run_mm_sim(data, params=params, strategy_params=knob.to_strategy())


def _objective(stats: dict[str, Any]) -> float:
    """Scalar for ranking: Sharpe with soft penalties for adverse / DD."""
    sharpe = float(stats.get("sharpe_ann_daily", float("nan")))
    if not np.isfinite(sharpe):
        return -1e9
    adv = float(stats.get("mean_adverse_5s_bps", 0.0))
    dd = abs(float(stats.get("max_drawdown", 0.0)))
    fill = float(stats.get("fill_ratio", 0.0))
    pen = 0.0
    if np.isfinite(adv) and adv > 0.35:
        pen += (adv - 0.35) * 0.5
    if np.isfinite(dd) and dd > 0.08:
        pen += (dd - 0.08) * 5.0
    if fill < 0.01:
        pen += 0.25
    return sharpe - pen


def _neighbor_ids(knob: TuneKnob, grid: Sequence[TuneKnob]) -> list[str]:
    """Configs that differ in exactly one knob coordinate (coarse)."""
    out: list[str] = []
    for g in grid:
        diffs = 0
        if abs(g.kappa_h11 - knob.kappa_h11) > 1e-15:
            diffs += 1
        if abs(g.kappa_inv - knob.kappa_inv) > 1e-15:
            diffs += 1
        if abs(g.s0 - knob.s0) > 1e-15:
            diffs += 1
        if abs(g.conf_widen - knob.conf_widen) > 1e-15:
            diffs += 1
        if diffs == 1:
            out.append(g.config_id())
    return out


def regime_masks(
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    sessions: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Per-day regime labels → boolean masks over trade_ts."""
    if trade_ts.size == 0:
        z = np.zeros(0, dtype=bool)
        return {"high_vol": z, "low_vol": z, "trend": z, "range": z}
    days = trade_ts // US_DAY
    uniq = np.unique(days)
    # Realized vol: std of 1m returns proxy via trade subsample
    day_vol = np.full(uniq.shape[0], np.nan, dtype=np.float64)
    day_trend = np.full(uniq.shape[0], np.nan, dtype=np.float64)
    for i, d in enumerate(uniq):
        m = days == d
        px = trade_px[m]
        if px.size < 100:
            continue
        # subsample
        step = max(px.size // 2000, 1)
        p = px[::step]
        r = np.diff(np.log(np.maximum(p, 1e-12)))
        day_vol[i] = float(np.std(r)) if r.size else float("nan")
        day_trend[i] = abs(float(p[-1] / p[0] - 1.0)) if p[0] > 0 else float("nan")

    # Session |delta|/VA width for trend vs range when available
    if sessions and sessions.get("session_start") is not None:
        starts = sessions["session_start"].astype(np.int64)
        ends = sessions["session_end"].astype(np.int64)
        delta = sessions["session_delta"].astype(np.float64)
        vah = sessions["vah"].astype(np.float64)
        val = sessions["val"].astype(np.float64)
        for i, d in enumerate(uniq):
            t_mid = int(d * US_DAY + US_DAY // 2)
            # find covering session
            for j in range(starts.shape[0]):
                if starts[j] <= t_mid < ends[j]:
                    width = float(vah[j] - val[j])
                    if width > 1e-9 and np.isfinite(delta[j]):
                        day_trend[i] = abs(float(delta[j])) / width
                    break

    med_vol = float(np.nanmedian(day_vol)) if np.any(np.isfinite(day_vol)) else 0.0
    med_tr = float(np.nanmedian(day_trend)) if np.any(np.isfinite(day_trend)) else 0.0
    high_days = set(int(uniq[i]) for i in range(uniq.size) if np.isfinite(day_vol[i]) and day_vol[i] >= med_vol)
    low_days = set(int(uniq[i]) for i in range(uniq.size) if np.isfinite(day_vol[i]) and day_vol[i] < med_vol)
    trend_days = set(
        int(uniq[i]) for i in range(uniq.size) if np.isfinite(day_trend[i]) and day_trend[i] >= med_tr
    )
    range_days = set(
        int(uniq[i]) for i in range(uniq.size) if np.isfinite(day_trend[i]) and day_trend[i] < med_tr
    )
    return {
        "high_vol": np.isin(days, list(high_days)),
        "low_vol": np.isin(days, list(low_days)),
        "trend": np.isin(days, list(trend_days)),
        "range": np.isin(days, list(range_days)),
        "_day_vol_median": np.asarray([med_vol]),
        "_day_trend_median": np.asarray([med_tr]),
    }


def _slice_result_stats_by_mask(
    result: MMSimResult,
    trade_ts: np.ndarray,
    mask_days: np.ndarray,
) -> dict[str, float]:
    """Approximate regime Sharpe from daily equity increments on masked days."""
    if result.equity_ts.size < 2 or trade_ts.size == 0:
        return {"sharpe_ann_daily": float("nan"), "n_days": 0.0}
    uniq = np.unique(trade_ts[mask_days] // US_DAY) if mask_days.any() else np.empty(0, dtype=np.int64)
    if uniq.size < 2:
        return {"sharpe_ann_daily": float("nan"), "n_days": float(uniq.size)}
    daily = np.zeros(uniq.shape[0], dtype=np.float64)
    eq_ts, eq = result.equity_ts, result.equity
    prev = 0.0
    for i, d in enumerate(uniq):
        t1 = int((d + 1) * US_DAY)
        j = int(np.searchsorted(eq_ts, t1, side="right") - 1)
        e = float(eq[j]) if j >= 0 else prev
        daily[i] = e - prev
        prev = e
    mu = float(np.mean(daily))
    sd = float(np.std(daily))
    sharpe = float(mu / sd * math.sqrt(365.25)) if sd > 1e-15 else float("nan")
    return {"sharpe_ann_daily": sharpe, "n_days": float(uniq.size), "mean_daily_pnl": mu}


def select_flat_winner(
    scores: dict[str, float],
    grid: Sequence[TuneKnob],
    *,
    flatness_weight: float = 0.35,
) -> TuneKnob:
    """Pick config maximizing score − flatness_weight * gap_to_neighbor_mean."""
    by_id = {g.config_id(): g for g in grid}
    best_k: TuneKnob | None = None
    best_adj = -1e18
    for g in grid:
        cid = g.config_id()
        base = scores.get(cid, -1e9)
        neigh = _neighbor_ids(g, grid)
        if neigh:
            ns = [scores[n] for n in neigh if n in scores]
            nmean = float(np.mean(ns)) if ns else base
            # Penalize sharp peaks (base >> neighbors)
            peakiness = max(0.0, base - nmean)
        else:
            peakiness = 0.0
        adj = base - flatness_weight * peakiness
        if adj > best_adj:
            best_adj = adj
            best_k = g
    assert best_k is not None
    return best_k


def run_phase_c(
    data: ResearchData,
    *,
    grid: Sequence[TuneKnob] | None = None,
    n_folds: int = 3,
    quote_interval_us: int = TUNE_QUOTE_INTERVAL_US,
    progress: bool = True,
) -> dict[str, Any]:
    """Full Phase C: WF tune → freeze → held-out scorecard (+ regime report)."""
    if data.holdout_cut_us is None:
        raise RuntimeError("ResearchData.holdout_cut_us required for Phase C")
    t0 = int(data.trade_ts[0])
    t_hold = int(data.holdout_cut_us)
    t1 = int(data.trade_ts[-1])
    grid = list(grid or default_knob_grid())
    folds = walk_forward_folds(t0, t_hold, n_folds=n_folds)

    if progress:
        print(
            f"Phase C: tune_days≈{(t_hold - t0) // US_DAY} holdout_days≈{(t1 - t_hold) // US_DAY + 1} "
            f"grid={len(grid)} folds={len(folds)} quote_interval_us={quote_interval_us}",
            file=sys.stderr,
        )

    # --- Walk-forward on validation windows only (never held-out) ---
    fold_scores: dict[str, list[float]] = {g.config_id(): [] for g in grid}
    fold_details: list[dict[str, Any]] = []
    t_start = time.time()
    for fi, (tr0, tr1, va0, va1) in enumerate(folds):
        if progress:
            print(f"  fold {fi+1}/{len(folds)} val=[{va0},{va1})", file=sys.stderr)
        for gi, knob in enumerate(grid):
            res = run_window(
                data,
                knob,
                start_ts=va0,
                end_ts=va1 - 1,
                quote_interval_us=quote_interval_us,
            )
            obj = _objective(res.stats)
            fold_scores[knob.config_id()].append(obj)
            if progress and (gi + 1) % 10 == 0:
                print(f"    grid {gi+1}/{len(grid)} last_obj={obj:.3f}", file=sys.stderr)
        fold_details.append(
            {
                "fold": fi,
                "train": [tr0, tr1],
                "val": [va0, va1],
                "scores": {cid: fold_scores[cid][fi] for cid in fold_scores},
            }
        )

    mean_scores = {
        cid: float(np.mean(v)) if v else -1e9 for cid, v in fold_scores.items()
    }
    winner = select_flat_winner(mean_scores, grid)
    frozen = winner.to_strategy()

    # Flatness diagnostics around winner
    neigh = _neighbor_ids(winner, grid)
    flatness = {
        "winner": winner.config_id(),
        "winner_mean_obj": mean_scores[winner.config_id()],
        "neighbor_ids": neigh,
        "neighbor_mean_obj": float(np.mean([mean_scores[n] for n in neigh])) if neigh else None,
        "raw_best_id": max(mean_scores, key=lambda k: mean_scores[k]),
        "raw_best_obj": max(mean_scores.values()),
    }

    # --- Regime splits on full tune window with frozen params ---
    if progress:
        print("  regime splits on tune window...", file=sys.stderr)
    tune_res = run_window(
        data,
        winner,
        start_ts=t0,
        end_ts=t_hold - 1,
        quote_interval_us=quote_interval_us,
        inventory_feedback_passes=2,
    )
    ts_tune, px_tune, _, _ = slice_trades(
        data, base_mm_params(start_ts=t0, end_ts=t_hold - 1, quote_interval_us=quote_interval_us)
    )
    masks = regime_masks(ts_tune, px_tune, data.sessions)
    regimes = {
        name: _slice_result_stats_by_mask(tune_res, ts_tune, masks[name])
        for name in ("high_vol", "low_vol", "trend", "range")
    }

    # --- Static-spread baseline on held-out (G11) ---
    if progress:
        print("  held-out static + strategy (frozen)...", file=sys.stderr)
    static_params = MMSimParams(
        mode="static_spread",
        start_ts=t_hold,
        end_ts=t1,
        quote_interval_us=quote_interval_us,
        queue_ahead_qty=0.5,
        static_half_spread=frozen.s0 / 2.0,
    )
    static_ho = run_mm_sim(data, params=static_params, strategy_params=frozen)
    strat_ho = run_window(
        data,
        winner,
        start_ts=t_hold,
        end_ts=t1,
        quote_interval_us=quote_interval_us,
        inventory_feedback_passes=2,
    )
    ts_ho, px_ho, _, _ = slice_trades(
        data, base_mm_params(start_ts=t_hold, end_ts=t1, quote_interval_us=quote_interval_us)
    )
    scorecard = evaluate_scorecard(
        strat_ho,
        trade_ts=ts_ho,
        trade_px=px_ho,
        held_out=True,
        config_id=winner.config_id(),
        static_sharpe=float(static_ho.stats.get("sharpe_ann_daily", float("nan"))),
    )

    # Tune-window scorecard (informational; not graduation)
    ts_t, px_t, _, _ = slice_trades(
        data, base_mm_params(start_ts=t0, end_ts=t_hold - 1, quote_interval_us=quote_interval_us)
    )
    static_tune = run_mm_sim(
        data,
        params=replace(static_params, start_ts=t0, end_ts=t_hold - 1),
        strategy_params=frozen,
    )
    scorecard_tune = evaluate_scorecard(
        tune_res,
        trade_ts=ts_t,
        trade_px=px_t,
        held_out=False,
        config_id=winner.config_id(),
        static_sharpe=float(static_tune.stats.get("sharpe_ann_daily", float("nan"))),
    )

    elapsed = time.time() - t_start
    payload: dict[str, Any] = {
        "spec_version": SPEC_VERSION,
        "scorecard_version": scorecard.scorecard_version,
        "protocol": {
            "t0_us": t0,
            "t_hold_us": t_hold,
            "t1_us": t1,
            "holdout_meta": data.holdout_meta,
            "quote_interval_us": quote_interval_us,
            "n_folds": len(folds),
            "grid_size": len(grid),
            "elapsed_s": elapsed,
        },
        "frozen_knob": asdict(winner),
        "frozen_strategy": asdict(frozen),
        "flatness": flatness,
        "mean_fold_scores": mean_scores,
        "fold_details": fold_details,
        "regimes_tune": regimes,
        "tune_window": {
            "stats": tune_res.stats,
            "pnl_components": tune_res.pnl_components,
            "adverse": tune_res.adverse,
            "scorecard": scorecard_tune.to_dict(),
        },
        "held_out": {
            "stats": strat_ho.stats,
            "pnl_components": strat_ho.pnl_components,
            "adverse": strat_ho.adverse,
            "static_stats": static_ho.stats,
            "static_pnl_components": static_ho.pnl_components,
            "scorecard": scorecard.to_dict(),
            "scorecard_panel": render_scorecard_panel(scorecard),
        },
        "graduate": scorecard.graduate,
        "kill_flags": scorecard.kill_flags,
        "review_flags": scorecard.review_flags,
    }
    return payload


def render_tuning_report(payload: dict[str, Any]) -> str:
    fr = payload["frozen_knob"]
    ho = payload["held_out"]
    sc = ho["scorecard"]
    lines = [
        "# TUNING_REPORT (Phase C)",
        "",
        f"**spec_version:** `{payload['spec_version']}`  ",
        f"**scorecard_version:** `{payload['scorecard_version']}`  ",
        f"**Frozen config_id:** `{payload['flatness']['winner']}`  ",
        f"**Graduate (held-out):** **{'yes' if payload['graduate'] else 'no'}**  ",
        f"**Kill flags:** {', '.join(payload['kill_flags']) or 'none'}  ",
        f"**Review flags:** {', '.join(payload['review_flags']) or 'none'}  ",
        "",
        "## Protocol",
        "",
        f"- Tune window `[T0, T_hold)` only; held-out last "
        f"{payload['protocol']['holdout_meta'].get('n_holdout_days')} UTC days.",
        f"- Walk-forward folds: {payload['protocol']['n_folds']}; "
        f"grid size {payload['protocol']['grid_size']}.",
        f"- Quote interval for tune/eval: `{payload['protocol']['quote_interval_us']}` µs "
        "(5s default — tractability on 120d tape; not a live cadence claim).",
        "- Selection prefers **flat neighborhoods** (penalize peakiness vs 1-knob neighbors).",
        "- SCORECARD thresholds frozen at 1.0.0 — not rewritten after peeking.",
        "",
        "## Frozen parameters",
        "",
        "| Knob | Value |",
        "|------|------:|",
        f"| kappa_h11 | {fr['kappa_h11']} |",
        f"| kappa_inv | {fr['kappa_inv']} |",
        f"| s0 | {fr['s0']} |",
        f"| conf_widen | {fr['conf_widen']} |",
        f"| skew_cap | {fr['skew_cap']} |",
        f"| soft_inv | {fr['soft_inv']} |",
        "",
        "Active signals: `H1B.1` (confidence), `H11` (skew / inventory fade). "
        "Dead κ (`H3/H4/H5/H8/H10/DEPTH`) = 0.",
        "",
        "## Flatness",
        "",
        f"- Winner mean fold objective: {payload['flatness']['winner_mean_obj']:.4f}",
        f"- Raw best (no flatness): `{payload['flatness']['raw_best_id']}` "
        f"obj={payload['flatness']['raw_best_obj']:.4f}",
        f"- Neighbor mean obj: {payload['flatness']['neighbor_mean_obj']}",
        "",
        "## Regime splits (tune window, frozen)",
        "",
        "| Regime | Ann. Sharpe | n_days |",
        "|--------|------------:|-------:|",
    ]
    for name, st in payload["regimes_tune"].items():
        lines.append(
            f"| {name} | {st.get('sharpe_ann_daily', float('nan')):.3f} | "
            f"{int(st.get('n_days', 0))} |"
        )
    lines.extend(
        [
            "",
            "## Held-out scorecard panel",
            "",
            "```text",
            ho["scorecard_panel"],
            "```",
            "",
            "## Held-out key metrics",
            "",
            "| Metric | Strategy | Static-spread |",
            "|--------|---------:|--------------:|",
            f"| Ann. Sharpe | {ho['stats'].get('sharpe_ann_daily', float('nan')):.3f} | "
            f"{ho['static_stats'].get('sharpe_ann_daily', float('nan')):.3f} |",
            f"| Ann. Sortino | {ho['stats'].get('sortino_ann_daily', float('nan')):.3f} | "
            f"{ho['static_stats'].get('sortino_ann_daily', float('nan')):.3f} |",
            f"| Max DD | {abs(ho['stats'].get('max_drawdown', float('nan'))):.4f} | "
            f"{abs(ho['static_stats'].get('max_drawdown', float('nan'))):.4f} |",
            f"| Fill ratio | {ho['stats'].get('fill_ratio', float('nan')):.4f} | "
            f"{ho['static_stats'].get('fill_ratio', float('nan')):.4f} |",
            f"| Adverse 5s bps | {ho['stats'].get('mean_adverse_5s_bps', float('nan')):.4f} | "
            f"{ho['static_stats'].get('mean_adverse_5s_bps', float('nan')):.4f} |",
            f"| Net PnL | {ho['pnl_components'].get('net_pnl', float('nan')):.4f} | "
            f"{ho.get('static_pnl_components', {}).get('net_pnl', float('nan')):.4f} |",
            "",
            "## Verdict",
            "",
        ]
    )
    if payload["graduate"]:
        lines.append(
            "Held-out clears all Graduate rows — eligible for Phase E shadow comparison "
            "(no live capital)."
        )
    else:
        lines.append(
            "Held-out **does not** clear SCORECARD Graduate criteria. "
            "Do not claim shadow/live readiness. Kill/review flags listed above. "
            "No endless retune on the same knobs without a scorecard/spec bump."
        )
    lines.extend(
        [
            "",
            "## How to reproduce",
            "",
            "```bash",
            "cd /path/to/mm_prof",
            "python3 -m mm_prof.research.tune --data-root data --symbol BTCUSDT \\",
            "  --write-report TUNING_REPORT.md --write-json data/research/phase_c_tune.json",
            "```",
            "",
            f"Elapsed: {payload['protocol']['elapsed_s']:.1f}s",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase C walk-forward tune + held-out scorecard")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--n-folds", type=int, default=3)
    p.add_argument("--quote-interval-s", type=float, default=5.0)
    p.add_argument("--write-report", type=Path, default=Path("TUNING_REPORT.md"))
    p.add_argument("--write-json", type=Path, default=Path("data/research/phase_c_tune.json"))
    p.add_argument("--quick", action="store_true", help="Tiny grid / 1 fold for smoke")
    args = p.parse_args(list(argv) if argv is not None else None)

    data = load_research_data(args.data_root, symbol=args.symbol)
    if args.quick:
        grid = [
            TuneKnob(0.0008, -0.35, 8e-4, 0.50, 0.002, 0.50),
            TuneKnob(0.0004, -0.35, 8e-4, 0.50, 0.002, 0.50),
            TuneKnob(0.0012, -0.25, 1.0e-3, 0.35, 0.002, 0.50),
        ]
        n_folds = 1
    else:
        grid = default_knob_grid()
        n_folds = args.n_folds

    payload = run_phase_c(
        data,
        grid=grid,
        n_folds=n_folds,
        quote_interval_us=int(args.quote_interval_s * 1_000_000),
    )
    report = render_tuning_report(payload)
    args.write_report.write_text(report)
    args.write_json.parent.mkdir(parents=True, exist_ok=True)
    args.write_json.write_text(json.dumps(payload, indent=2, default=str))
    print(payload["held_out"]["scorecard_panel"])
    print(f"wrote {args.write_report}", file=sys.stderr)
    print(f"wrote {args.write_json}", file=sys.stderr)
    print(f"graduate={payload['graduate']} kills={payload['kill_flags']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "TuneKnob",
    "TUNE_QUOTE_INTERVAL_US",
    "default_knob_grid",
    "main",
    "regime_masks",
    "render_tuning_report",
    "run_phase_c",
    "select_flat_winner",
    "slice_regime_stats",
    "walk_forward_folds",
]


# Public alias for notebook / reports
slice_regime_stats = _slice_result_stats_by_mask
