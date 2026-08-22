"""Isolate beta estimator vs OU-skew execution on same creative-round tape."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from kraken_mm.research.run_pair_inventory_creative import (
    OUT_DIR,
    _causal_cascade_mask,
    _fetch_basis_series,
    _kalman_beta,
    _rolling_corr,
    simulate_mm_pair_arm,
)
from kraken_mm.research.run_pair_inventory_diagnostics import (
    align_bars,
    ewma_beta,
    fetch_binance_klines,
    rolling_ols_beta,
    _ffill_beta,
)

ARMS = (
    "fixed_beta_ou",
    "ewma_sleeve_ou",
    "ols_sleeve_ou",
    "kalman_sleeve_ou",
    "skew_only",
)

OUT_JSON = OUT_DIR / "beta_estimator_skew_bakeoff_summary.json"
OUT_MD = OUT_DIR / "BETA_ESTIMATOR_SKEW_BAKEOFF.md"


def run(*, days: float = 3.0, seed: int = 42) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    minutes = max(120, int(days * 24 * 60))
    btc = fetch_binance_klines("BTCUSDT", limit=min(minutes, 10000))
    eth = fetch_binance_klines("ETHUSDT", limit=min(minutes, 10000))
    ts, pb, pe = align_bars(btc, eth)
    if len(ts) < 200:
        raise RuntimeError("insufficient bars")

    rx = np.diff(np.log(pb), prepend=np.nan)
    ry = np.diff(np.log(pe), prepend=np.nan)
    beta_ols, _, _ = rolling_ols_beta(pb, pe, 60)
    beta_ew = ewma_beta(pb, pe, 30)
    beta_k = _kalman_beta(rx, ry)
    cascade = _causal_cascade_mask(pb)
    corr60 = _rolling_corr(rx, ry, 60)

    bb, be, basis_note = _fetch_basis_series(min(len(ts), 1440))
    basis_btc = basis_eth = None
    if len(bb) >= 100:
        basis_btc = np.full(len(ts), np.nan)
        basis_eth = np.full(len(ts), np.nan)
        k = min(len(bb), len(ts))
        basis_btc[-k:] = bb[-k:]
        basis_eth[-k:] = be[-k:]
        basis_btc = _ffill_beta(basis_btc, 0.0)
        basis_eth = _ffill_beta(basis_eth, 0.0)

    def _beta_stats(b: np.ndarray) -> dict[str, float]:
        v = b[np.isfinite(b)]
        return {
            "median": float(np.median(v)) if len(v) else float("nan"),
            "std": float(np.std(v)) if len(v) > 1 else float("nan"),
        }

    beta_meta = {
        "ols_60m": _beta_stats(beta_ols),
        "ewma_hl30": _beta_stats(beta_ew),
        "kalman": _beta_stats(beta_k),
        "fixed": {"median": 1.068, "std": 0.0},
    }

    rows = []
    for arm in ARMS:
        rows.append(
            simulate_mm_pair_arm(
                arm,
                pb,
                pe,
                beta_ols=beta_ols,
                beta_ew=beta_ew,
                beta_kalman=beta_k,
                cascade=cascade,
                corr60=corr60,
                basis_btc=basis_btc,
                basis_eth=basis_eth,
                ts=ts,
                seed=seed,
            )
        )

    kal = next(r for r in rows if r.name == "kalman_sleeve_ou")
    ols_sleeve = next(r for r in rows if r.name == "ols_sleeve_ou")
    skew = next(r for r in rows if r.name == "skew_only")
    table = []
    for r in rows:
        table.append(
            {
                **asdict(r),
                "resid_vol_vs_kalman": r.resid_path_vol / kal.resid_path_vol,
                "clips": r.n_clip_bars,
                "skew_share": r.resid_reduction_from_skew_frac,
            }
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "question": "Does Kalman beta matter if OU skew execution is held fixed?",
        "source": "binance_um_1m",
        "span_h": float((ts[-1] - ts[0]) / 3600.0),
        "n_bars": len(ts),
        "arms": list(ARMS),
        "beta_path_stats": beta_meta,
        "table": table,
        "verdict": {
            "best_resid_vol": min(rows, key=lambda r: r.resid_path_vol).name,
            "kalman_vs_ols_sleeve_resid_vol_ratio": kal.resid_path_vol / ols_sleeve.resid_path_vol,
            "kalman_vs_skew_only_resid_vol_ratio": kal.resid_path_vol / skew.resid_path_vol,
            "ou_kappa_lift_skew_only_over_kalman": skew.resid_path_vol / kal.resid_path_vol,
        },
        "artifacts": {"json": str(OUT_JSON), "md": str(OUT_MD)},
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    lines = [
        "# Beta estimator skew bakeoff",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
        "| arm | resid_vol | vs kalman | clips | skew_share |",
        "|-----|----------:|----------:|------:|-----------:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r.name}` | {r.resid_path_vol:.4f} | {r.resid_path_vol / kal.resid_path_vol:.3f} | "
            f"{r.n_clip_bars} | {r.resid_reduction_from_skew_frac:.2f} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(json.dumps(summary["verdict"], indent=2))
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run(days=args.days, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
