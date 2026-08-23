#!/usr/bin/env python3
"""Causal ridge signal forecast bakeoff (Phase 2) — research only.

Fits train-only preprocessing + closed-form ridge / OLS / equal-weight
ablations on the causal panel. Validation selects horizon/alpha/cap;
holdout is scored only after freeze.

Writes:
  research/out/ridge_signal_bakeoff/model.json
  research/out/ridge_signal_bakeoff/forecast_metrics.json
  research/RIDGE_SIGNAL_BAKEOFF.md

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies:/home/dev/dev/lab/quant/python/strategies/deribit_mm/research \\
    /home/dev/.venvs/dev/bin/python research/run_ridge_signal_bakeoff.py

No LIVE / paper changes. Does not run strategy simulation (Wave 3).
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QUANT = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT) not in sys.path:
    sys.path.insert(0, str(QUANT))
if str(REPO / "research") not in sys.path:
    sys.path.insert(0, str(REPO / "research"))

from causal_ridge_panel import FEATURE_COLUMNS, load_panel  # noqa: E402
from ridge_signal import (  # noqa: E402
    FAMILY_FEATURES,
    SCHEMA_VERSION,
    SIGN_ACC_FLOOR,
    run_bakeoff,
    write_json,
)

OUT_DIR = REPO / "research" / "out" / "ridge_signal_bakeoff"
MODEL_JSON = OUT_DIR / "model.json"
METRICS_JSON = OUT_DIR / "forecast_metrics.json"
MD_OUT = REPO / "research" / "RIDGE_SIGNAL_BAKEOFF.md"
DEFAULT_PANEL = REPO / "research" / "out" / "causal_ridge_panel" / "panel.parquet"


def _fmt_float(x, digits: int = 6) -> str:
    if x is None:
        return "n/a"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if v != v:  # NaN
        return "n/a"
    return f"{v:.{digits}g}"


def render_markdown(metrics: dict, *, panel_path: Path, elapsed_s: float) -> str:
    sel = metrics["selected"]
    rule = metrics["selection_rule"]
    fam = metrics.get("family_winners") or {}
    ctrl = metrics.get("controls") or {}
    best_single = metrics.get("best_single_family")

    lines: list[str] = []
    lines.append("# Causal ridge signal bakeoff (forecast)")
    lines.append("")
    lines.append(
        f"**Run:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC "
        f"(script `research/run_ridge_signal_bakeoff.py`, {elapsed_s:.1f}s)."
    )
    lines.append("")
    lines.append(
        "**LIVE unchanged** — research-only ridge fair-value offset. "
        "Strategy arms / fee-on equity PASS deferred to Wave 3."
    )
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append("- Panel: causal BTC-PERPETUAL feature/label rows (Wave 1).")
    lines.append(
        "- Preprocessing (train only): median impute (panel missing_* flags kept as features), "
        "0.5%/99.5% clip, mean/std scale."
    )
    lines.append(
        "- Models: closed-form ridge "
        f"`alpha ∈ {rule['alphas']}`, caps `{rule['caps_bps']}` bps, "
        f"horizons `{rule['horizons_s']}` s; plus OLS and equal-weight controls."
    )
    lines.append(
        f"- Selection: validation QLIKE-style squared loss (MSE) subject to "
        f"nonzero sign accuracy ≥ {SIGN_ACC_FLOOR}; freeze before holdout."
    )
    lines.append("")
    lines.append("## Data")
    lines.append("")
    lines.append(f"- Panel: `{panel_path}`")
    lines.append(f"- Feature columns ({len(FEATURE_COLUMNS)}): `{list(FEATURE_COLUMNS)}`")
    rows = metrics["panel_rows"]
    lines.append(
        f"- Splits: train={rows['train']:,}, validation={rows['validation']:,}, "
        f"holdout={rows['holdout']:,}"
    )
    lines.append(f"- Candidates scored on validation: {metrics['n_candidates']}")
    lines.append("")
    lines.append("## Selected model (frozen)")
    lines.append("")
    lines.append("| field | value |")
    lines.append("|-------|-------|")
    lines.append(f"| schema | `{SCHEMA_VERSION}` |")
    lines.append(f"| tag | `{sel['tag']}` |")
    lines.append(f"| family | `{sel['family']}` |")
    lines.append(f"| kind | `{sel['model_type']}` |")
    lines.append(f"| horizon_s | **{sel['horizon_s']}** |")
    lines.append(f"| alpha | **{sel['alpha']}** |")
    lines.append(f"| cap_bps | **{sel['cap_bps']}** |")
    lines.append(f"| target | `{sel['target']}` |")
    lines.append(f"| intercept | {_fmt_float(sel['intercept'])} |")
    lines.append(f"| n_features | {sel['n_features']} |")
    lines.append("")
    lines.append("### Forecast metrics")
    lines.append("")
    lines.append("| split | n | MSE | RMSE | corr | R² | sign_acc_nz |")
    lines.append("|-------|---|-----|------|------|----|-------------|")
    for split in ("train", "validation", "holdout"):
        m = sel[split]
        lines.append(
            f"| {split} | {int(m['n']):,} | {_fmt_float(m['mse'])} | {_fmt_float(m['rmse'])} | "
            f"{_fmt_float(m['corr'])} | {_fmt_float(m['r2'])} | "
            f"{_fmt_float(m['sign_acc_nonzero'])} |"
        )
    lines.append("")
    lines.append("### Top coefficients (standardized space)")
    lines.append("")
    lines.append("| feature | coefficient |")
    lines.append("|---------|-------------|")
    for row in sel.get("top_coefficients") or []:
        lines.append(f"| `{row['feature']}` | {_fmt_float(row['coefficient'])} |")
    lines.append("")
    lines.append("## Feature-family ablations (ridge winners)")
    lines.append("")
    lines.append(
        "| family | h | alpha | cap | val MSE | val sign_nz | val corr | "
        "holdout MSE | holdout sign_nz |"
    )
    lines.append(
        "|--------|---|-------|-----|---------|-------------|----------|"
        "-------------|---------------|"
    )
    for name in (
        "local",
        "cartea_flow",
        "binance_basis",
        "local_flow",
        "local_binance",
        "all",
    ):
        w = fam.get(name)
        if not w:
            continue
        v, h = w["validation"], w["holdout"]
        lines.append(
            f"| `{name}` | {v['horizon_s']} | {v['alpha']} | {v['cap_bps']} | "
            f"{_fmt_float(v['mse'])} | {_fmt_float(v['sign_acc_nonzero'])} | "
            f"{_fmt_float(v['corr'])} | {_fmt_float(h['mse'])} | "
            f"{_fmt_float(h['sign_acc_nonzero'])} |"
        )
    lines.append("")
    if best_single:
        bv = best_single["validation"]
        lines.append(
            f"**Best single-family ridge:** `{best_single['tag']}` "
            f"(family=`{bv['family']}`, h={bv['horizon_s']}, alpha={bv['alpha']}, "
            f"cap={bv['cap_bps']}; val MSE={_fmt_float(bv['mse'])})."
        )
        lines.append("")
    lines.append("## Controls")
    lines.append("")
    lines.append("| control | tag | val MSE | val sign_nz | holdout MSE |")
    lines.append("|---------|-----|---------|-------------|-------------|")
    for kind in ("ols", "equal_weight"):
        c = ctrl.get(kind)
        if not c:
            continue
        v, h = c["validation"], c["holdout"]
        lines.append(
            f"| `{kind}` | `{c['tag']}` | {_fmt_float(v['mse'])} | "
            f"{_fmt_float(v['sign_acc_nonzero'])} | {_fmt_float(h['mse'])} |"
        )
    lines.append("")
    lines.append("## Strategy bakeoff")
    lines.append("")
    lines.append(
        "**Deferred to Wave 3** — fee-on equity arms (`mid_raw`, `ridge_all`, "
        "`ridge_fair_tox`, `ridge_carry_on_fair_tox`, …) and the frozen promotion "
        "rule are not evaluated here. A forecast win alone is not a strategy PASS."
    )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append(f"- Model: `{MODEL_JSON.relative_to(REPO)}`")
    lines.append(f"- Forecast metrics: `{METRICS_JSON.relative_to(REPO)}`")
    lines.append(f"- This memo: `{MD_OUT.relative_to(REPO)}`")
    lines.append("")
    lines.append("## Fair-mid consumer contract")
    lines.append("")
    lines.append("```text")
    lines.append("fair_mid = mid * exp(clipped_prediction_bps * 1e-4)")
    lines.append("```")
    lines.append("")
    lines.append(
        f"Families for sim arms: `{list(FAMILY_FEATURES)}`. "
        "Load via `ridge_signal_model.load_ridge_model` (variants: `ridge_all`, `best_single_family_ridge`, `equal_weight_all`)."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    t0 = time.time()
    panel_path = args.panel.resolve()
    print(f"loading panel {panel_path}", flush=True)
    df = load_panel(panel_path)
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"panel missing FEATURE_COLUMNS: {missing}")
    for col in ("split", "y_ret_1s_bps", "y_ret_5s_bps", "feature_ts_ms"):
        if col not in df.columns:
            raise SystemExit(f"panel missing {col}")

    print(
        f"rows={len(df):,} splits={df['split'].value_counts().to_dict()}",
        flush=True,
    )
    result = run_bakeoff(df)
    elapsed = time.time() - t0

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.json"
    metrics_path = out_dir / "forecast_metrics.json"

    write_json(model_path, result["model_artifact"])
    write_json(metrics_path, result["forecast_metrics"])
    md = render_markdown(
        result["forecast_metrics"],
        panel_path=panel_path,
        elapsed_s=elapsed,
    )
    MD_OUT.write_text(md)

    sel = result["forecast_metrics"]["selected"]
    print(
        f"selected family={sel['family']} horizon_s={sel['horizon_s']} "
        f"alpha={sel['alpha']} cap_bps={sel['cap_bps']}",
        flush=True,
    )
    print(
        f"val mse={sel['validation']['mse']:.6g} "
        f"sign_nz={sel['validation']['sign_acc_nonzero']:.4f} "
        f"corr={sel['validation']['corr']:.4f}",
        flush=True,
    )
    print(f"wrote {model_path}", flush=True)
    print(f"wrote {metrics_path}", flush=True)
    print(f"wrote {MD_OUT}", flush=True)
    print(f"elapsed_s={elapsed:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
