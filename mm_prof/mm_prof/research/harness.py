"""Phase 2 research harness: evaluate hypotheses → RESULTS.md (v2)."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from mm_prof.research.ablation import run_ablation
from mm_prof.research.forward import DEFAULT_ROUNDTRIP_BPS
from mm_prof.research.hypotheses import EVALUATORS
from mm_prof.research.load import load_research_data
from mm_prof.research.stats import EvalResult


def _fmt_effect(x: float) -> str:
    if not np.isfinite(x):
        return "n/a"
    if abs(x) >= 0.01:
        return f"{x:.4f}"
    return f"{x:.2e}"


def _day_iso(day_int: int | None) -> str:
    if day_int is None:
        return "n/a"
    return datetime.fromtimestamp(int(day_int) * 86_400, tz=timezone.utc).date().isoformat()


def render_results_md(
    results: list[EvalResult],
    *,
    data_root: Path,
    symbol: str,
    elapsed_s: float,
    window_note: str,
    n_days: int,
    ablation: dict[str, Any] | None = None,
    results_version: str = "v2",
) -> str:
    survivors = [r for r in results if r.status == "survive"]
    near = [r for r in results if r.status == "near_miss"]
    kills = [r for r in results if r.status == "kill"]
    insuf = [r for r in results if r.status == "insufficient_data"]

    lines: list[str] = []
    lines.append(f"# RESULTS (Phase 2) — {results_version}")
    lines.append("")
    lines.append(f"**Symbol:** `{symbol}`  ")
    lines.append(f"**Data root:** `{data_root}`  ")
    lines.append(
        f"**Cost model:** {DEFAULT_ROUNDTRIP_BPS:.1f} bps round-trip haircut on signed edge "
        f"(stress also at 4 / 8 bps)  "
    )
    lines.append(f"**Harness runtime:** {elapsed_s:.1f}s  ")
    lines.append(f"**Calendar days in trades:** {n_days}  ")
    lines.append(f"**Results version:** `{results_version}`  ")
    lines.append("")
    lines.append("## Window / OOS")
    lines.append("")
    lines.append(window_note)
    lines.append("")
    lines.append(
        "Graduation: a hypothesis may be promoted to `survive` only when in-sample "
        "(tune window `[T0, T_hold)`) edge clears cost/baseline **and** the last-30d "
        "held-out fold agrees. Param grids select cells on the tune window only. "
        "After graduation, ablation (cost stress 2/4/8 bps + LOO/correlation) may "
        "demote redundant survivors. Empty shortlist is an honest outcome."
    )
    lines.append("")
    lines.append(f"**Shortlist nonempty (survive)?** **{'yes' if survivors else 'no'}**")
    lines.append("")

    lines.append("## Ranked shortlist")
    lines.append("")
    if survivors:
        lines.append("| rank | ID | effect | decay horizon | compute | note |")
        lines.append("|-----:|----|--------|---------------|---------|------|")
        ranked = sorted(survivors, key=lambda r: abs(r.effect_size), reverse=True)
        for i, r in enumerate(ranked, 1):
            lines.append(
                f"| {i} | {r.hypothesis} | {_fmt_effect(r.effect_size)} | "
                f"{r.decay_horizon} | {r.compute_cost} | {r.rationale} |"
            )
    else:
        lines.append(
            "_Empty._ No hypothesis cleared graduation criteria on this window."
        )
        if near:
            lines.append("")
            lines.append("### Near-misses (not graduated)")
            lines.append("")
            lines.append("| rank | ID | effect | decay horizon | compute | why not graduated |")
            lines.append("|-----:|----|--------|---------------|---------|-------------------|")
            ranked = sorted(near, key=lambda r: abs(r.effect_size), reverse=True)
            for i, r in enumerate(ranked, 1):
                lines.append(
                    f"| {i} | {r.hypothesis} | {_fmt_effect(r.effect_size)} | "
                    f"{r.decay_horizon} | {r.compute_cost} | {r.rationale} |"
                )
    lines.append("")

    lines.append("## Killed")
    lines.append("")
    if not kills:
        lines.append("_None explicitly killed beyond insufficient-data cases._")
    else:
        lines.append("| ID | effect | rationale |")
        lines.append("|----|--------|-----------|")
        for r in kills:
            lines.append(f"| {r.hypothesis} | {_fmt_effect(r.effect_size)} | {r.rationale} |")
    lines.append("")

    if ablation:
        lines.append("## Ablation / LOO / cost stress")
        lines.append("")
        lines.append(
            f"Summary artifact: `data/research/ablation_summary.json`. "
            f"Pre-ablation survivors: "
            f"`{', '.join(ablation.get('pre_ablation_survivors', [])) or '(none)'}`; "
            f"post: "
            f"`{', '.join(ablation.get('post_ablation_survivors', [])) or '(none)'}`."
        )
        lines.append("")
        dem = ablation.get("demotions") or []
        if dem:
            lines.append("| demoted ID | rationale |")
            lines.append("|------------|-----------|")
            for d in dem:
                lines.append(f"| {d.get('hypothesis')} | {d.get('rationale')} |")
            lines.append("")
        lines.append("### Cost stress (net edge)")
        lines.append("")
        lines.append("| ID | 2 bps ok | 4 bps ok | 8 bps ok | survive stress |")
        lines.append("|----|----------|----------|----------|----------------|")
        for row in ablation.get("cost_stress") or []:
            by = row.get("by_bps") or {}
            lines.append(
                f"| {row.get('hypothesis')} | "
                f"{by.get('2.0', {}).get('ok')} | "
                f"{by.get('4.0', {}).get('ok')} | "
                f"{by.get('8.0', {}).get('ok')} | "
                f"{row.get('survive_cost_stress')} |"
            )
        lines.append("")
        loo = ablation.get("loo_sim") or {}
        if loo.get("loo"):
            lines.append("### Leave-one-out paper sim (ann. Sharpe)")
            lines.append("")
            full = loo.get("full") or {}
            lines.append(
                f"Full stack Sharpe≈{full.get('sharpe_ann', float('nan')):.3f}, "
                f"PnL≈{full.get('total_pnl', float('nan')):.6f}."
            )
            lines.append("")
            lines.append("| dropped | sharpe_ann | sharpe_drop_frac | redundant |")
            lines.append("|--------:|-----------:|-----------------:|:---------:|")
            for row in loo["loo"]:
                lines.append(
                    f"| {row.get('dropped')} | {row.get('sharpe_ann', float('nan')):.3f} | "
                    f"{row.get('sharpe_drop_frac', float('nan')):.3f} | "
                    f"{row.get('redundant')} |"
                )
            lines.append("")

    if insuf:
        lines.append("## Insufficient data")
        lines.append("")
        lines.append("| ID | rationale |")
        lines.append("|----|-----------|")
        for r in insuf:
            lines.append(f"| {r.hypothesis} | {r.rationale} |")
        lines.append("")

    lines.append("## Per-hypothesis summary")
    lines.append("")
    for r in results:
        lines.append(f"### {r.hypothesis} — `{r.status}`")
        lines.append("")
        lines.append(f"- **Effect size:** {_fmt_effect(r.effect_size)}")
        lines.append(f"- **Decay horizon:** {r.decay_horizon}")
        lines.append(f"- **Compute cost:** {r.compute_cost}")
        lines.append(f"- **OOS fold ok:** {r.oos_ok}")
        lines.append(f"- **Rationale:** {r.rationale}")
        m = r.metrics
        highlights = []
        if "horizons" in m and isinstance(m["horizons"], dict):
            highlights.append(f"horizons evaluated: {list(m['horizons'].keys())}")
        if "bar_specs" in m and isinstance(m["bar_specs"], dict):
            highlights.append(f"bar specs: {list(m['bar_specs'].keys())}")
        if "winner_counts" in m:
            highlights.append(f"fit winners: {m['winner_counts']}")
        if "mean_abs_err" in m:
            highlights.append(f"FV abs err: {m['mean_abs_err']}")
        if "by_type" in m:
            highlights.append(f"zone types: {list(m['by_type'].keys())}")
        if "type_spread" in m:
            highlights.append(f"fill-rate type spread: {m['type_spread']}")
        if "ic_width_fwd" in m:
            highlights.append(f"IC(width→fwd vol)={m['ic_width_fwd']}")
        if "depth" in m:
            highlights.append(f"depth conditioning: {m['depth']}")
        if highlights:
            lines.append(f"- **Highlights:** {'; '.join(highlights)}")
        lines.append("")

    lines.append("## How to run")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /home/dev/dev/lab/mm_prof")
    lines.append("# 1) Vision backfill (UM→CM), ≥120 available UTC days")
    lines.append(
        "python3 -m mm_prof.vision.ingest --symbol BTCUSDT "
        "--start YYYY-MM-DD --end YYYY-MM-DD --output data --min-available-days 120"
    )
    lines.append("# 2) Rematerialize full footprint grid (incl. tick 5k/15k/25k + time bars)")
    lines.append("python3 -m mm_prof.materialize --symbol BTCUSDT --data-root data")
    lines.append("# 3) Harness → RESULTS.md v2 + metrics + ablation")
    lines.append("python3 -m mm_prof.research --data-root data --symbol BTCUSDT")
    lines.append("```")
    lines.append("")
    lines.append(
        "Outputs: `RESULTS.md` (this file), `data/research/phase2_metrics.json`, "
        "`data/research/ablation_summary.json`."
    )
    lines.append("")
    return "\n".join(lines)


def run_harness(
    data_root: Path,
    symbol: str = "BTCUSDT",
    out_md: Path | None = None,
    out_json: Path | None = None,
    only: list[str] | None = None,
    *,
    skip_ablation: bool = False,
) -> list[EvalResult]:
    data_root = Path(data_root)
    t0 = time.perf_counter()
    data = load_research_data(data_root, symbol=symbol)
    day0 = int(data.trade_ts[0] // 86_400_000_000)
    day1 = int(data.trade_ts[-1] // 86_400_000_000)
    n_days = day1 - day0 + 1
    uniq_days = int(np.unique(data.trade_ts // 86_400_000_000).size)
    n_days = max(n_days, uniq_days)
    data.n_calendar_days = n_days

    hm = data.holdout_meta or {}
    window_note = (
        f"Trades span {n_days} UTC calendar days "
        f"({_day_iso(day0)} → {_day_iso(day1)}; "
        f"session_metrics n={data.sessions['session_id'].shape[0]}; "
        f"depth_features n={data.depth['ts'].shape[0] if data.depth else 0}; "
        f"window_metrics n={data.window_metrics['profile_id'].shape[0] if data.window_metrics else 0}). "
        f"Protocol: tune/param grids only on `[T0, T_hold)` "
        f"(≈{hm.get('n_tune_days', '?')}d); "
        f"last {hm.get('holdout_calendar_days_effective', data.holdout_calendar_days)} "
        f"UTC calendar days held-out "
        f"(T_hold day={_day_iso(hm.get('holdout_start_day'))}). "
        "Large-tick (5k/15k/25k) and time-bar cells remain in H7/H11 sweeps."
    )

    results: list[EvalResult] = []
    for name, fn in EVALUATORS:
        if only and name not in only:
            continue
        print(f"[phase2] evaluating {name} ...", flush=True)
        t_h = time.perf_counter()
        try:
            res = fn(data)
            if res.status == "near_miss" and "smoke" in res.rationale.lower():
                res = EvalResult(
                    res.hypothesis,
                    res.status,
                    res.rationale.replace(
                        "5-day smoke is insufficient to graduate",
                        f"{n_days}-day window; see metrics",
                    ),
                    res.effect_size,
                    res.decay_horizon,
                    res.compute_cost,
                    res.metrics,
                    res.oos_ok,
                )
            results.append(res)
            print(
                f"[phase2] {name} -> {res.status} effect={res.effect_size:.4g} "
                f"({time.perf_counter() - t_h:.1f}s)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 — harness must finish all IDs
            print(f"[phase2] {name} ERROR: {exc}", flush=True)
            results.append(
                EvalResult(
                    name,
                    "insufficient_data",
                    f"evaluator error: {exc}",
                    0.0,
                    "n/a",
                    "n/a",
                    {"error": str(exc)},
                    None,
                )
            )

    ablation: dict[str, Any] | None = None
    if not skip_ablation and not only:
        print("[phase2] ablation / LOO / cost stress ...", flush=True)
        t_a = time.perf_counter()
        try:
            results, ablation = run_ablation(data, results)
            print(
                f"[phase2] ablation done ({time.perf_counter() - t_a:.1f}s); "
                f"demoted={len(ablation.get('demotions') or [])}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[phase2] ablation ERROR: {exc}", flush=True)
            ablation = {"error": str(exc)}

    elapsed = time.perf_counter() - t0
    if out_md is None:
        cand = data_root.parent / "RESULTS.md"
        out_md = cand if data_root.name == "data" else Path("RESULTS.md")
    if out_json is None:
        out_json = data_root / "research" / "phase2_metrics.json"

    md = render_results_md(
        results,
        data_root=data_root,
        symbol=symbol,
        elapsed_s=elapsed,
        window_note=window_note,
        n_days=n_days,
        ablation=ablation,
        results_version="v2",
    )
    out_md = Path(out_md)
    out_md.write_text(md)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "symbol": symbol,
        "data_root": str(data_root),
        "elapsed_s": elapsed,
        "n_days": n_days,
        "results_version": "v2",
        "cost_roundtrip_bps": DEFAULT_ROUNDTRIP_BPS,
        "holdout": data.holdout_meta,
        "holdout_cut_us": data.holdout_cut_us,
        "date_range": {
            "start_day": _day_iso(day0),
            "end_day": _day_iso(day1),
        },
        "results": [r.to_dict() for r in results],
        "ablation": ablation,
    }
    out_json.write_text(json.dumps(payload, indent=2, default=str))
    if ablation is not None:
        abl_path = data_root / "research" / "ablation_summary.json"
        abl_path.write_text(json.dumps(ablation, indent=2, default=str))
        print(f"[phase2] wrote {abl_path}", flush=True)
    print(f"[phase2] wrote {out_md}", flush=True)
    print(f"[phase2] wrote {out_json}", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="mm_prof Phase 2 research harness (RESULTS v2)")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--out-md", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of hypothesis IDs (e.g. H1 H4 H1B.1)",
    )
    p.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Skip LOO/cost-stress demotion pass",
    )
    args = p.parse_args(argv)
    run_harness(
        args.data_root,
        symbol=args.symbol,
        out_md=args.out_md,
        out_json=args.out_json,
        only=args.only,
        skip_ablation=args.skip_ablation,
    )


if __name__ == "__main__":
    main()
