"""Flat vs risk-scaled sizing on Q1 2026 XBTUSD.

Usage:
  /home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.sizing_experiments
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _row(label: str, res) -> dict:
    return {
        "label": label,
        "fills": res.fills,
        "win_rate": res.win_rate,
        "net_pnl_usd": res.net_pnl_usd,
        "avg_pnl_bps": res.avg_pnl_bps,
        "sharpe_like": res.sharpe_like,
        "max_dd_usd": res.max_dd_usd,
        "avg_risk_usd": res.avg_risk_usd,
        "avg_size": res.avg_size,
        "avg_notional": res.avg_notional,
        "score": res.score,
    }


def _fmt(r: dict) -> tuple[str, ...]:
    return (
        r["label"][:18],
        str(int(r["fills"])),
        f"{float(r['win_rate']) * 100:.1f}",
        f"{float(r['net_pnl_usd']):.2f}",
        f"{float(r['max_dd_usd']):.2f}",
        f"{float(r['avg_risk_usd']):.2f}",
        f"{float(r['avg_size']):.6f}",
        f"{float(r['avg_notional']):.2f}",
        f"{float(r['avg_pnl_bps']):.1f}",
    )


def main() -> int:
    from stink_quoter.data import load_trades
    from stink_quoter.strategy import build_dense_bars, risk_scaled_params, run_backtest, tuned_params

    pair, start, end = "XBTUSD", "2026-01-01", "2026-04-01"
    print(f"loading {pair} {start}→{end} …")
    tr = load_trades(pair, start=start, end=end, source="local", limit=None)
    bars = build_dense_bars(tr, interval=1)
    print(f"trades={len(tr):,} bars={len(bars):,}")

    flat = tuned_params()  # sizing_mode=flat, base_size=1.0 (research units)
    risk = risk_scaled_params(flat)  # equity=$100 USDC defaults

    print("\n=== Flat vs risk-scaled sizing (tuned gates, 1m, equity=$100) ===")
    res_flat = run_backtest(bars, flat)
    res_risk = run_backtest(bars, risk)
    rows = [_row("flat_1btc", res_flat), _row("risk_$100", res_risk)]

    headers = (
        "label",
        "fills",
        "win%",
        "net_usd",
        "maxDD",
        "avg_risk",
        "avg_sz",
        "avg_not",
        "avg_bps",
    )
    all_rows = [headers, *[_fmt(r) for r in rows]]
    widths = [max(len(all_rows[i][j]) for i in range(len(all_rows))) for j in range(len(headers))]
    for i, row in enumerate(all_rows):
        print("  ".join(str(cell).rjust(widths[j]) for j, cell in enumerate(row)))
        if i == 0:
            print("  ".join("-" * w for w in widths))

    out = {
        "pair": pair,
        "start": start,
        "end": end,
        "flat_params": flat.to_dict(),
        "risk_params": risk.to_dict(),
        "rows": rows,
    }
    path = _ROOT / "research" / "out" / "sizing_experiments_out.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
