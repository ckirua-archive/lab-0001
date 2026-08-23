"""Smoke-run Q1 2026 XBTUSD stink backtest + coarse tune.

Usage:
  MPLBACKEND=Agg /home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.smoke
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure repo root on path when run as a file.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")


def main() -> None:
    import matplotlib.pyplot as plt

    from stink_quoter.data import load_trades
    from stink_quoter.strategy import (
        build_dense_bars,
        default_params,
        metrics_table,
        run_backtest,
        tune_params,
    )

    pair, start, end = "XBTUSD", "2026-01-01", "2026-04-01"
    print(f"loading trades {pair} {start}→{end} …")
    tr = load_trades(pair, start=start, end=end, source="local", limit=None)
    bars = build_dense_bars(tr)
    print(f"trades={len(tr):,}  dense_1m={len(bars):,}")

    baseline = default_params()
    print("baseline params:", baseline.to_dict())
    print("tuning …")
    tune = tune_params(bars, baseline=baseline, max_trials=48, seed=7, verbose=True)

    print("\n" + metrics_table(
        [tune.baseline, tune.best],
        labels=["baseline", "tuned"],
    ))
    print("\nBEST PARAMS")
    for k, v in tune.best.params.to_dict().items():
        bv = getattr(tune.baseline.params, k)
        mark = " *" if v != bv else ""
        print(f"  {k}: {v}{mark}")

    # Equity curve
    fig, ax = plt.subplots(figsize=(9, 3.2))
    t0 = float(bars.ts[0])
    days_b = (tune.baseline.equity_ts - t0) / 86400.0
    days_t = (tune.best.equity_ts - t0) / 86400.0
    ax.plot(days_b, tune.baseline.equity_usd, color="#8fa6c4", lw=1.0, label="baseline")
    ax.plot(days_t, tune.best.equity_usd, color="#1f3a5f", lw=1.2, label="tuned")
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_xlabel("days from Q1 start (UTC)")
    ax.set_ylabel("equity (USD / research units)")
    ax.set_title("Stink quote sim — XBTUSD 2026Q1 (bar-low touch fills)")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = _ROOT / "research" / "out" / "stink_backtest_equity.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"\nwrote {out}")
    print(
        "FILL MODEL CAVEAT: fills when bar low ≤ limit (no L2/queue); "
        "optimistic vs live resting orders."
    )


if __name__ == "__main__":
    main()
