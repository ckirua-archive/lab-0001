"""Ablation / leave-one-out / cost stress for RESULTS v2 shortlist hardening.

NumPy only (paper-sim path). Polars stays behind ``load_research_data``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from mm_prof.research.forward import DEFAULT_ROUNDTRIP_BPS
from mm_prof.research.load import ResearchData
from mm_prof.research.sim import SimParams, run_paper_sim
from mm_prof.research.stats import EvalResult

COST_STRESS_BPS: tuple[float, ...] = (2.0, 4.0, 8.0)
# Pairwise |corr| of vote series above this → consider redundancy.
REDUNDANCY_CORR = 0.80
# Relative Sharpe drop when removing an ID; below this → redundant / kill.
LOO_SHARPE_DROP_FRAC = 0.05


def _recover_raw_mean(edge_net_mean: float, roundtrip_bps: float) -> float:
    """Invert ``mean(edge - bps*1e-4)`` (linear)."""
    if not np.isfinite(edge_net_mean):
        return float("nan")
    return float(edge_net_mean) + float(roundtrip_bps) * 1e-4


def _extract_edge_means(result: EvalResult) -> dict[str, float]:
    """Best-effort IS / OOS edge_net_mean from nested metrics (2 bps haircut)."""
    m = result.metrics or {}
    is_mean = float("nan")
    oos_mean = float("nan")

    def _pull(node: Any) -> None:
        nonlocal is_mean, oos_mean
        if not isinstance(node, dict):
            return
        if "in_sample" in node and isinstance(node["in_sample"], dict):
            v = node["in_sample"].get("edge_net_mean")
            if v is not None and np.isfinite(v) and (
                not np.isfinite(is_mean) or abs(v) > abs(is_mean)
            ):
                is_mean = float(v)
        if "oos" in node and isinstance(node["oos"], dict):
            v = node["oos"].get("edge_net_mean")
            if v is not None and np.isfinite(v) and (
                not np.isfinite(oos_mean) or abs(v) > abs(oos_mean)
            ):
                oos_mean = float(v)
        if "oos_mean_absorbed" in node and np.isfinite(node.get("oos_mean_absorbed", np.nan)):
            v = float(node["oos_mean_absorbed"])
            if not np.isfinite(oos_mean) or abs(v) > abs(oos_mean):
                oos_mean = v
        for child in node.values():
            if isinstance(child, dict):
                _pull(child)

    _pull(m)
    # Session-level / IC-style survivors may only expose effect_size.
    if not np.isfinite(is_mean) and np.isfinite(result.effect_size):
        is_mean = float(result.effect_size)
    return {"is_edge_net_mean_2bps": is_mean, "oos_edge_net_mean_2bps": oos_mean}


def cost_stress_row(
    result: EvalResult,
    *,
    baseline_bps: float = DEFAULT_ROUNDTRIP_BPS,
    levels: tuple[float, ...] = COST_STRESS_BPS,
) -> dict[str, Any]:
    means = _extract_edge_means(result)
    raw_is = _recover_raw_mean(means["is_edge_net_mean_2bps"], baseline_bps)
    raw_oos = _recover_raw_mean(means["oos_edge_net_mean_2bps"], baseline_bps)
    by_bps: dict[str, Any] = {}
    survive_all = True
    for bps in levels:
        net_is = raw_is - bps * 1e-4 if np.isfinite(raw_is) else float("nan")
        net_oos = raw_oos - bps * 1e-4 if np.isfinite(raw_oos) else float("nan")
        # Soft rule: IS net > 0 at every stress level; OOS net > 0 when available.
        ok_is = bool(np.isfinite(net_is) and net_is > 0)
        ok_oos = (
            True
            if not np.isfinite(net_oos)
            else bool(net_oos > 0)
        )
        ok = ok_is and ok_oos
        # IC / fill-rate style effects are not return units — skip hard kill.
        non_return = abs(result.effect_size) > 0.05 and "bps" not in result.decay_horizon
        if non_return and result.hypothesis in {"H1B.1", "H5", "H10"}:
            ok = True
            ok_is = True
        by_bps[str(bps)] = {
            "net_is": net_is,
            "net_oos": net_oos,
            "ok": ok,
        }
        survive_all = survive_all and ok
    return {
        "hypothesis": result.hypothesis,
        "baseline_bps": baseline_bps,
        "by_bps": by_bps,
        "survive_cost_stress": survive_all,
        "means_2bps": means,
    }


def _vote_matrix(
    data: ResearchData,
    ids: list[str],
    *,
    tune_only: bool = True,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Signed vote series per ID on the 5m grid (tune window by default)."""
    base = SimParams(signal_ids=tuple(ids))
    # Run once per ID to get isolated votes via full sim with single ID.
    cols: list[np.ndarray] = []
    keep: list[str] = []
    meta: dict[str, Any] = {"tune_only": tune_only, "holdout_cut_us": data.holdout_cut_us}
    for hid in ids:
        res = run_paper_sim(data, replace(base, signal_ids=(hid,)))
        pos = np.asarray(res.position, dtype=np.float64)
        ts = np.asarray(res.ts, dtype=np.int64)
        if tune_only and data.holdout_cut_us is not None:
            m = ts < int(data.holdout_cut_us)
            pos = pos[m]
            ts = ts[m]
        if pos.size < 10 or np.nanstd(pos) < 1e-15:
            continue
        cols.append(pos)
        keep.append(hid)
    if not cols:
        return np.zeros((0, 0)), [], meta
    # Align to shortest length (should match).
    n = min(c.shape[0] for c in cols)
    mat = np.column_stack([c[:n] for c in cols])
    return mat, keep, meta


def pairwise_redundancy(
    data: ResearchData,
    survivor_ids: list[str],
) -> dict[str, Any]:
    mat, keep, meta = _vote_matrix(data, survivor_ids, tune_only=True)
    pairs: list[dict[str, Any]] = []
    redundant: set[str] = set()
    if mat.shape[1] < 2:
        return {
            "ids": keep,
            "pairs": pairs,
            "redundant_ids": [],
            "meta": meta,
        }
    corr = np.corrcoef(mat.T)
    # Prefer keeping higher |effect| — caller passes ranked list.
    rank = {hid: i for i, hid in enumerate(survivor_ids)}
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            c = float(corr[i, j])
            row = {
                "a": keep[i],
                "b": keep[j],
                "corr": c,
                "redundant": bool(np.isfinite(c) and abs(c) >= REDUNDANCY_CORR),
            }
            pairs.append(row)
            if row["redundant"]:
                # Drop the worse-ranked of the pair.
                drop = keep[i] if rank.get(keep[i], 99) > rank.get(keep[j], 99) else keep[j]
                redundant.add(drop)
    return {
        "ids": keep,
        "pairs": pairs,
        "redundant_ids": sorted(redundant, key=lambda x: rank.get(x, 99)),
        "meta": meta,
    }


def leave_one_out_sim(
    data: ResearchData,
    survivor_ids: list[str],
    *,
    roundtrip_bps: float = DEFAULT_ROUNDTRIP_BPS,
) -> dict[str, Any]:
    """Paper-sim LOO on tune+held-out path; flag IDs whose removal barely hurts Sharpe."""
    if not survivor_ids:
        return {"full": {}, "loo": [], "redundant_ids": []}
    full = run_paper_sim(
        data, SimParams(signal_ids=tuple(survivor_ids), roundtrip_bps=roundtrip_bps)
    )
    full_stats = {
        "sharpe_ann": float(full.stats.get("sharpe_ann", float("nan"))),
        "total_pnl": float(full.stats.get("total_pnl", float("nan"))),
        "max_drawdown": float(full.stats.get("max_drawdown", float("nan"))),
        "n_steps": int(full.stats.get("n_steps", 0)),
    }
    loo_rows: list[dict[str, Any]] = []
    redundant: list[str] = []
    base_sh = full_stats["sharpe_ann"]
    for hid in survivor_ids:
        rest = tuple(x for x in survivor_ids if x != hid)
        if not rest:
            continue
        res = run_paper_sim(
            data, SimParams(signal_ids=rest, roundtrip_bps=roundtrip_bps)
        )
        sh = float(res.stats.get("sharpe_ann", float("nan")))
        pnl = float(res.stats.get("total_pnl", float("nan")))
        if np.isfinite(base_sh) and abs(base_sh) > 1e-9 and np.isfinite(sh):
            drop_frac = (base_sh - sh) / abs(base_sh)
        else:
            drop_frac = float("nan")
        is_red = bool(np.isfinite(drop_frac) and drop_frac < LOO_SHARPE_DROP_FRAC)
        # Also redundant if removing it *improves* Sharpe.
        if np.isfinite(drop_frac) and drop_frac <= 0:
            is_red = True
        row = {
            "dropped": hid,
            "sharpe_ann": sh,
            "total_pnl": pnl,
            "sharpe_drop_frac": drop_frac,
            "redundant": is_red,
        }
        loo_rows.append(row)
        if is_red:
            redundant.append(hid)
    return {"full": full_stats, "loo": loo_rows, "redundant_ids": redundant}


def run_ablation(
    data: ResearchData,
    results: list[EvalResult],
    *,
    cost_levels: tuple[float, ...] = COST_STRESS_BPS,
) -> tuple[list[EvalResult], dict[str, Any]]:
    """Apply cost stress + correlation LOO; demote redundant survivors to kill.

    Large-tick / time-bar cells stay inside H7/H11 sweeps (unchanged); this only
    prunes the shortlist of hypothesis IDs.
    """
    survivors = [r for r in results if r.status == "survive"]
    ranked = sorted(survivors, key=lambda r: abs(r.effect_size), reverse=True)
    ids = [r.hypothesis for r in ranked]

    cost_rows = [cost_stress_row(r, levels=cost_levels) for r in ranked]
    cost_kill = {row["hypothesis"] for row in cost_rows if not row["survive_cost_stress"]}

    pair = pairwise_redundancy(data, ids) if len(ids) >= 2 else {
        "ids": ids, "pairs": [], "redundant_ids": [], "meta": {},
    }
    loo = leave_one_out_sim(data, ids) if len(ids) >= 2 else {
        "full": {}, "loo": [], "redundant_ids": [],
    }

    # Union of redundancy signals; never drop the top-ranked survivor on corr alone.
    red_ids = set(pair.get("redundant_ids", [])) | set(loo.get("redundant_ids", []))
    if ids:
        red_ids.discard(ids[0])

    demote = cost_kill | red_ids
    updated: list[EvalResult] = []
    demotions: list[dict[str, str]] = []
    for r in results:
        if r.hypothesis not in demote or r.status != "survive":
            updated.append(r)
            continue
        reasons = []
        if r.hypothesis in cost_kill:
            reasons.append("failed cost stress (2/4/8 bps)")
        if r.hypothesis in red_ids:
            reasons.append("redundant per LOO/correlation ablation")
        why = "; ".join(reasons) if reasons else "ablation demotion"
        demotions.append({"hypothesis": r.hypothesis, "rationale": why})
        updated.append(
            EvalResult(
                r.hypothesis,
                "kill",
                why,
                r.effect_size,
                r.decay_horizon,
                r.compute_cost,
                {**r.metrics, "ablation_demoted": True, "pre_ablation_status": "survive"},
                r.oos_ok,
            )
        )

    summary: dict[str, Any] = {
        "protocol": {
            "holdout_cut_us": data.holdout_cut_us,
            "holdout_calendar_days": data.holdout_calendar_days,
            "holdout_meta": data.holdout_meta,
            "cost_levels_bps": list(cost_levels),
            "redundancy_corr": REDUNDANCY_CORR,
            "loo_sharpe_drop_frac": LOO_SHARPE_DROP_FRAC,
        },
        "pre_ablation_survivors": ids,
        "cost_stress": cost_rows,
        "pairwise": pair,
        "loo_sim": loo,
        "demotions": demotions,
        "post_ablation_survivors": [
            r.hypothesis for r in updated if r.status == "survive"
        ],
    }
    return updated, summary
