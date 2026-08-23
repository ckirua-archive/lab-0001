"""Run timeframe + online walk-forward experiments; print / return tables.

Usage:
  /home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.experiments
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _fmt_row(label: str, m: dict) -> tuple[str, ...]:
    return (
        label[:22],
        str(int(m.get("fills", 0))),
        f"{float(m.get('win_rate', 0)) * 100:.1f}",
        f"{float(m.get('net_pnl_usd', 0)):.2f}",
        f"{float(m.get('avg_pnl_bps', 0)):.1f}",
        f"{float(m.get('sharpe_like', 0)):.2f}",
        f"{float(m.get('max_dd_usd', 0)):.2f}",
    )


def _table(rows: list[tuple[str, ...]], headers: tuple[str, ...]) -> str:
    all_rows = [headers, *rows]
    widths = [max(len(all_rows[i][j]) for i in range(len(all_rows))) for j in range(len(headers))]
    lines = []
    for i, row in enumerate(all_rows):
        lines.append("  ".join(str(cell).rjust(widths[j]) for j, cell in enumerate(row)))
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def run_timeframe_experiment(trades, params) -> list[dict]:
    from stink_quoter.strategy import build_dense_bars, run_backtest

    out = []
    for iv in (1, 5, 15):
        bars = build_dense_bars(trades, interval=iv)
        res = run_backtest(bars, params)
        row = res.summary()
        row["bar_minutes"] = iv
        row["n_bars"] = res.n_bars
        row["avg_hold_m"] = res.avg_hold_m
        row["time_in_market"] = res.time_in_market
        row["score"] = res.score
        out.append(row)
        print(
            f"  interval={iv}m bars={res.n_bars:,} fills={res.fills} "
            f"net_usd={res.net_pnl_usd:.2f} avg_bps={res.avg_pnl_bps:.1f} "
            f"sharpe={res.sharpe_like:.2f} maxDD={res.max_dd_usd:.2f}"
        )
    return out


def run_online_experiment(trades, params) -> dict:
    from stink_quoter.strategy import build_dense_bars, walk_forward_online

    bars = build_dense_bars(trades, interval=1)
    _out, oos = walk_forward_online(bars, train_end="2026-02-01", base=params, seed=7)
    print("  train_end=2026-02-01 (Jan warm-up → Feb/Mar OOS)")
    for k in ("fixed_oos", "online_oos", "fixed_full", "online_full"):
        m = oos[k]
        print(
            f"  {k:12s} fills={m['fills']} win%={float(m['win_rate'])*100:.1f} "
            f"net_usd={float(m['net_pnl_usd']):.2f} avg_bps={float(m['avg_pnl_bps']):.1f} "
            f"sharpe={float(m['sharpe_like']):.2f} maxDD={float(m['max_dd_usd']):.2f}"
        )
    return oos


def main() -> int:
    from stink_quoter.data import load_trades
    from stink_quoter.strategy import tuned_params

    pair, start, end = "XBTUSD", "2026-01-01", "2026-04-01"
    print(f"loading {pair} {start}→{end} …")
    tr = load_trades(pair, start=start, end=end, source="local", limit=None)
    print(f"trades={len(tr):,}")
    params = tuned_params()

    print("\n=== Timeframe / frequency (fixed tuned params) ===")
    tf = run_timeframe_experiment(tr, params)
    headers = ("label", "fills", "win%", "net_usd", "avg_bps", "sharpe", "maxDD")
    tf_rows = [
        _fmt_row(
            f"{r['bar_minutes']}m",
            {
                "fills": r["fills"],
                "win_rate": r["win_rate"],
                "net_pnl_usd": r["net_pnl_usd"],
                "avg_pnl_bps": r["avg_pnl_bps"],
                "sharpe_like": r["sharpe_like"],
                "max_dd_usd": r["max_dd_usd"],
            },
        )
        for r in tf
    ]
    print("\n" + _table(tf_rows, headers))

    print("\n=== Online vs fixed (walk-forward) ===")
    oos = run_online_experiment(tr, params)
    ol_rows = [_fmt_row(k, oos[k]) for k in ("fixed_oos", "online_oos", "fixed_full", "online_full")]
    print("\n" + _table(ol_rows, headers))

    out_path = _ROOT / "research" / "out" / "experiments_out.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timeframe": tf, "online": oos, "params": params.to_dict()}
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
