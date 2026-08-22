"""Export fee-adjusted equity / residual paths for pair-via-MM arms.

Writes:
  research/out/btc_eth_pair_inventory/equity_curves.png
  research/out/btc_eth_pair_inventory/equity_curves_summary.json
  research/out/btc_eth_pair_inventory/equity_curves.npz

Arms: ols_60m_clip (control), kalman_sleeve_ou (promote), skew_only,
beta_regime_corr, plus bakeoff dn_static.

No LIVE OE. Kraken pair research only.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from kraken_mm.research.run_pair_inventory_diagnostics import (
    OUT_DIR,
    align_bars,
    ewma_beta,
    fetch_binance_klines,
    rolling_ols_beta,
    _ffill_beta,
)
from kraken_mm.research.run_pair_inventory_bakeoff import (
    _causal_cascade_mask,
    _simulate_mm_inventory,
    simulate_arm,
)
from kraken_mm.research.run_pair_inventory_creative import (
    _fetch_basis_series,
    _kalman_beta,
    _rolling_corr,
    simulate_mm_pair_arm,
)

EQUITY_ARMS_CREATIVE = (
    "ols_60m_clip",
    "kalman_sleeve_ou",
    "skew_only",
    "beta_regime_corr",
)


def _plot_equity(
    path: Path,
    *,
    t_h: np.ndarray,
    series: dict[str, dict[str, np.ndarray]],
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for name, paths in series.items():
        lw = 2.2 if name == "kalman_sleeve_ou" else 1.3
        alpha = 1.0 if name in ("kalman_sleeve_ou", "ols_60m_clip", "dn_static") else 0.75
        axes[0].plot(t_h, paths["equity_fee_adj"], label=name, lw=lw, alpha=alpha)
        axes[1].plot(t_h, paths["residual"], label=name, lw=lw, alpha=alpha)
        axes[2].plot(t_h, paths["fee_cum"], label=name, lw=lw, alpha=alpha)
    axes[0].axhline(0.0, color="gray", lw=0.6, ls="--")
    axes[1].axhline(0.0, color="gray", lw=0.6, ls="--")
    axes[1].axhline(70.0, color="gray", lw=0.5, ls=":")
    axes[1].axhline(-70.0, color="gray", lw=0.5, ls=":")
    axes[0].set_ylabel("equity USD (MTM - fees)")
    axes[1].set_ylabel("residual USD")
    axes[2].set_ylabel("cum fees USD")
    axes[2].set_xlabel("hours")
    axes[0].set_title(title)
    for ax in axes:
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(*, days: float = 3.0, seed: int = 42) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    minutes = max(120, int(days * 24 * 60))
    btc = fetch_binance_klines("BTCUSDT", limit=min(minutes, 10000))
    eth = fetch_binance_klines("ETHUSDT", limit=min(minutes, 10000))
    ts, pb, pe = align_bars(btc, eth)
    if len(ts) < 200:
        raise RuntimeError("insufficient bars for equity curves")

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

    series: dict[str, dict[str, np.ndarray]] = {}
    ends: dict[str, dict[str, float]] = {}

    for arm in EQUITY_ARMS_CREATIVE:
        out = simulate_mm_pair_arm(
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
            return_paths=True,
        )
        res, paths = out  # type: ignore[misc]
        series[arm] = paths
        ends[arm] = {
            "equity_end": float(paths["equity_fee_adj"][-1]),
            "mtm_end": float(paths["mtm"][-1]),
            "fee_cum_end": float(paths["fee_cum"][-1]),
            "resid_path_vol": float(res.resid_path_vol),
            "n_clip_bars": float(res.n_clip_bars),
            "n_skew_fill_bars": float(res.n_skew_fill_bars),
            "skew_frac": float(res.resid_reduction_from_skew_frac),
            "family": res.family,
        }

    inv_b, inv_e = _simulate_mm_inventory(pb, pe, seed=seed)
    res_dn, _resid_dn, paths_dn = simulate_arm(
        "dn_static",
        pb,
        pe,
        inv_b,
        inv_e,
        beta_ols,
        beta_ew,
        cascade,
        return_paths=True,
    )
    paths_dn["ts"] = np.asarray(ts, dtype=float)
    series["dn_static"] = paths_dn
    ends["dn_static"] = {
        "equity_end": float(paths_dn["equity_fee_adj"][-1]),
        "mtm_end": float(paths_dn["mtm"][-1]),
        "fee_cum_end": float(paths_dn["fee_cum"][-1]),
        "resid_path_vol": float(res_dn.resid_path_vol),
        "n_clip_bars": float(res_dn.n_hedge_bars),
        "n_skew_fill_bars": 0.0,
        "skew_frac": 0.0,
        "family": "bakeoff_clip_control",
    }

    t0 = float(ts[0])
    t_h = (np.asarray(ts, dtype=float) - t0) / 3600.0
    png = OUT_DIR / "equity_curves.png"
    _plot_equity(
        png,
        t_h=t_h,
        series=series,
        title="Kraken BTC-ETH pair-via-MM — fee-adjusted equity (research shadow)",
    )

    step = 5
    arms_json: dict[str, Any] = {}
    for name, paths in series.items():
        idx = np.arange(0, len(ts), step)
        if idx[-1] != len(ts) - 1:
            idx = np.append(idx, len(ts) - 1)
        arms_json[name] = {
            **ends[name],
            "t_h": [float(t_h[i]) for i in idx],
            "equity_fee_adj": [float(paths["equity_fee_adj"][i]) for i in idx],
            "residual": [float(paths["residual"][i]) for i in idx],
            "fee_cum": [float(paths["fee_cum"][i]) for i in idx],
        }

    npz_path = OUT_DIR / "equity_curves.npz"
    payload: dict[str, np.ndarray] = {"ts": np.asarray(ts, dtype=float), "t_h": t_h}
    for k, v in series.items():
        payload[f"{k}__equity"] = v["equity_fee_adj"]
        payload[f"{k}__residual"] = v["residual"]
        payload[f"{k}__fee_cum"] = v["fee_cum"]
    np.savez_compressed(npz_path, **payload)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "framing": "pair inventory via MM; equity = inventory MTM - fees",
        "live_oe": False,
        "source": "binance_um_1m",
        "span_h": float((ts[-1] - ts[0]) / 3600.0),
        "n_bars": int(len(ts)),
        "basis_note": basis_note,
        "arms": list(series.keys()),
        "ends": ends,
        "downsample_step_bars": step,
        "series_downsampled": arms_json,
        "promote": "kalman_sleeve_ou",
        "control_clip": "ols_60m_clip",
        "artifacts": {
            "png": str(png),
            "json": str(OUT_DIR / "equity_curves_summary.json"),
            "npz": str(npz_path),
        },
    }
    (OUT_DIR / "equity_curves_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    summary = run(days=float(args.days), seed=int(args.seed))
    slim = {k: summary[k] for k in ("generated_at", "span_h", "ends", "artifacts", "promote")}
    print(json.dumps(slim, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
