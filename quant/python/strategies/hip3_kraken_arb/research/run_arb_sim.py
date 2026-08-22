#!/usr/bin/env python3
"""Research runner: live pair audit + synthetic replay + optional Tardis day.

Writes research/out/hip3_kraken_arb_summary.json and equity PNG.
LIVE untouched. Tardis fetch is best-effort; failure is recorded, not faked.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRAT = ROOT.parent
if str(STRAT) not in sys.path:
    sys.path.insert(0, str(STRAT))

from hip3_kraken_arb.clickhouse import probe as ch_probe
from hip3_kraken_arb.data.live import snapshot
from hip3_kraken_arb.data.wal import status as wal_status
from hip3_kraken_arb.sim.replay import replay, replay_synthetic
from hip3_kraken_arb.strategy.instruments import pair_from_underlying


OUT = Path(__file__).resolve().parent / "out"


def _try_tardis(underlying: str, day: date) -> dict:
    try:
        from hip3_kraken_arb.data.tardis import load_pair_day

        data = load_pair_day(underlying, day)
        result = replay(
            data["pair"],
            data["kraken_quotes"],
            data["hip3_quotes"],
            hip3_trades=data["hip3_trades"],
            kraken_trades=data["kraken_trades"],
            kind="tardis",
        )
        return {
            "ok": True,
            "day": day.isoformat(),
            "n_kraken_quotes": len(data["kraken_quotes"]),
            "n_hip3_quotes": len(data["hip3_quotes"]),
            "n_hip3_trades": len(data["hip3_trades"]),
            "n_signals": result.n_signals,
            "n_fills": result.n_fills,
            "final_equity_usd": result.final_equity_usd,
            "fees_usd": result.fees_usd,
            "missing": result.missing,
            "note": result.note,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "day": day.isoformat(), "reason": str(exc)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    live = snapshot()
    syn = replay_synthetic(underlying="AAPL", steps=2000, seed=42)
    wal = wal_status()
    ch = ch_probe()
    tardis = _try_tardis("AAPL", date(2026, 7, 1))

    # Equity PNG from synthetic (honestly labeled).
    png = OUT / "hip3_kraken_arb_equity.png"
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = list(range(len(syn.equity)))
        ys = [p.equity_usd for p in syn.equity]
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(xs, ys, color="#1f4e79")
        axes[0].set_title("SYNTHETIC equity (not market PnL) — HIP-3 x Kraken AAPL")
        axes[0].set_ylabel("USD")
        axes[1].plot(xs, [p.residual for p in syn.equity], color="#b85c38")
        axes[1].set_title("Residual (HIP-3 + Kraken qty)")
        axes[1].set_xlabel("mark")
        fig.tight_layout()
        fig.savefig(png, dpi=120)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        png = None
        plot_err = str(exc)
    else:
        plot_err = None

    summary = {
        "scope": "HIP-3 xyz:* vs Kraken Futures TradFi PF_* — research/sim only",
        "live": False,
        "live_audit": {
            "generated_at": live.generated_at,
            "n_pairs": len(live.pairs),
            "pairs": [asdict(p) for p in live.pairs],
            "quotes": live.quotes,
            "conclusion": live.conclusion,
            "data_gaps": live.data_gaps,
        },
        "synthetic": {
            "kind": syn.kind,
            "n_signals": syn.n_signals,
            "n_fills": syn.n_fills,
            "final_equity_usd": syn.final_equity_usd,
            "fees_usd": syn.fees_usd,
            "max_abs_residual": syn.max_abs_residual,
            "time_in_band": syn.time_in_band,
            "missing": syn.missing,
            "note": syn.note,
        },
        "tardis": tardis,
        "wal": {
            "raw_exists": wal.raw_exists,
            "derived_exists": wal.derived_exists,
            "n_derived_files": wal.n_derived_files,
            "reason": wal.reason,
        },
        "clickhouse": ch,
        "png": None if png is None else str(png),
        "plot_error": plot_err,
        "formula": (
            "basis_bps = 10000 * (hip3_mid/kraken_mid - 1); "
            "fair = lagged rolling median; score = z * (w + (1-w)*persist); "
            "target_hip3 = -tilt * equity/mid * tanh(k * score)"
        ),
        "execution": (
            "hard residual flatten; soft residual hedge-only; "
            "taker/taker if BBO cross >= 14+1 bps; else maker HIP-3 / taker Kraken "
            "if projected edge >= 8+1 bps"
        ),
    }
    dest = OUT / "hip3_kraken_arb_summary.json"
    dest.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({
        "wrote": str(dest),
        "n_live_pairs": len(live.pairs),
        "synthetic_fills": syn.n_fills,
        "tardis_ok": tardis.get("ok"),
        "wal": wal.reason,
        "clickhouse": ch.get("reason"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
