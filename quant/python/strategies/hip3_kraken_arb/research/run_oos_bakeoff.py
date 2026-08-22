#!/usr/bin/env python3
"""OOS bakeoff: Cross (taker/taker) vs CarryMM on Tardis first-of-month samples.

Universe: AAPL / NVDA / TSLA × 2026-04-01 .. 2026-07-01
Capital: $10k. Conservative tier-0 fees (no growth discounts). LIVE off.
Synthetic tapes are never included in OOS tables.

Writes:
  research/out/oos_bakeoff_<ts>.json
  research/out/oos_bakeoff_<ts>_<mode>_<und>_<day>_equity.csv

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  python3 hip3_kraken_arb/research/run_oos_bakeoff.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STRAT = ROOT.parent
if str(STRAT) not in sys.path:
    sys.path.insert(0, str(STRAT))

from hip3_kraken_arb.config import live_orders_enabled
from hip3_kraken_arb.data.tardis import SAMPLE_DATES, load_pair_day
from hip3_kraken_arb.research.attribution import attribute_round_trips, summarize_attribution
from hip3_kraken_arb.sim.replay import replay
from hip3_kraken_arb.strategy.carry import CarryConfig
from hip3_kraken_arb.strategy.engine import EngineConfig
from hip3_kraken_arb.strategy.fees import FeeSchedule, round_trip_cost_bps

OUT = Path(__file__).resolve().parent / "out"
DEFAULT_UNDERLYINGS = ("AAPL", "NVDA", "TSLA")
DEFAULT_DAYS = SAMPLE_DATES  # 2026-04-01 .. 2026-07-01
EQUITY_USD = 10_000.0


def _mode_engine(mode: str, clip: float = 1.0) -> EngineConfig:
    if mode == "cross":
        # Taker/taker only when displayed gross clears RT cost; no maker quoting.
        return EngineConfig(
            clip=clip,
            allow_taker_taker=True,
            allow_maker_quote=False,
            hard_residual=2.0,
            hard_err=4.0,
        )
    if mode == "carry_mm":
        return EngineConfig(
            clip=clip,
            allow_taker_taker=True,
            allow_maker_quote=True,
            maker_model="maker_hip3",
            hard_residual=2.0,
            hard_err=4.0,
        )
    raise ValueError(f"unknown mode {mode!r}")


def _run_one(
    underlying: str,
    day: date,
    mode: str,
    *,
    equity_usd: float,
    fees: FeeSchedule,
    clip: float,
    cache_dir: Path | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "underlying": underlying,
        "day": day.isoformat(),
        "mode": mode,
        "kind": "tardis",
        "ok": False,
    }
    try:
        data = load_pair_day(underlying, day, cache_dir=cache_dir)
    except Exception as exc:  # noqa: BLE001
        row["reason"] = f"load failed: {exc}"
        return row

    kq = data["kraken_quotes"]
    hq = data["hip3_quotes"]
    row.update(
        {
            "n_kraken_quotes": len(kq),
            "n_hip3_quotes": len(hq),
            "n_hip3_trades": len(data["hip3_trades"]),
            "n_kraken_trades": len(data["kraken_trades"]),
        }
    )
    if not kq or not hq:
        row["reason"] = "empty quotes"
        return row

    engine_cfg = _mode_engine(mode, clip=clip)
    result = replay(
        data["pair"],
        kq,
        hq,
        hip3_trades=data["hip3_trades"],
        kraken_trades=data["kraken_trades"],
        kind="tardis",
        equity_usd=equity_usd,
        carry_cfg=CarryConfig(lookback=64, persist_lookback=16),
        engine_cfg=engine_cfg,
        fees=fees,
        mode=mode,
    )
    rows = attribute_round_trips(
        result.fills,
        kraken_quotes=kq,
        hip3_quotes=hq,
        equity=result.equity,
    )
    summary = summarize_attribution(
        rows, result=result, start_equity=equity_usd
    )
    row.update(
        {
            "ok": True,
            "n_signals": result.n_signals,
            "n_fills": result.n_fills,
            "n_round_trips": summary.n_round_trips,
            "final_equity_usd": result.final_equity_usd,
            "fees_usd": result.fees_usd,
            "pnl_usd": result.final_equity_usd - equity_usd,
            "max_abs_residual": result.max_abs_residual,
            "time_in_band": result.time_in_band,
            "mean_net_edge_bps": summary.mean_net_edge_bps,
            "pct_positive_markout_30s": summary.pct_positive_markout_30s,
            "gross_edge_usd": summary.gross_edge_usd,
            "close_mark_usd": summary.close_mark_usd,
            "identity_err_usd": summary.identity_err_usd,
            "required_bps_taker_taker": round_trip_cost_bps(fees, model="taker_taker"),
            "required_bps_maker_hip3": round_trip_cost_bps(fees, model="maker_hip3"),
            "missing": result.missing,
            "note": result.note,
            "attribution_note": summary.note,
            "equity": [
                {
                    "ts_us": p.ts_us,
                    "equity_usd": p.equity_usd,
                    "mtm_usd": p.mtm_usd,
                    "fees_usd": p.fees_usd,
                    "residual": p.residual,
                    "basis_bps": p.basis_bps,
                    "score": p.score,
                }
                for p in result.equity
            ],
        }
    )
    return row


def _write_equity_csv(path: Path, equity: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "ts_us",
        "equity_usd",
        "mtm_usd",
        "fees_usd",
        "residual",
        "basis_bps",
        "score",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in equity:
            w.writerow({k: row.get(k) for k in fields})


def _compact_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        if r.get("kind") == "synthetic":
            continue
        out.append(
            {
                "underlying": r.get("underlying"),
                "day": r.get("day"),
                "mode": r.get("mode"),
                "ok": r.get("ok"),
                "n_fills": r.get("n_fills"),
                "fees_usd": r.get("fees_usd"),
                "final_equity_usd": r.get("final_equity_usd"),
                "pnl_usd": r.get("pnl_usd"),
                "mean_net_edge_bps": r.get("mean_net_edge_bps"),
                "pct_positive_markout_30s": r.get("pct_positive_markout_30s"),
                "reason": r.get("reason"),
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HIP-3 x Kraken OOS Cross vs CarryMM bakeoff")
    p.add_argument("--underlyings", nargs="+", default=list(DEFAULT_UNDERLYINGS))
    p.add_argument(
        "--days",
        nargs="+",
        default=[d.isoformat() for d in DEFAULT_DAYS],
        help="ISO dates (default first-of-month Apr–Jul 2026)",
    )
    p.add_argument("--equity", type=float, default=EQUITY_USD)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=OUT)
    args = p.parse_args(argv)

    if live_orders_enabled():
        print("Refusing: HIP3_KRAKEN_ARB_LIVE_ORDERS=1", file=sys.stderr)
        return 2

    fees = FeeSchedule()  # conservative defaults; no growth discounts
    days = [date.fromisoformat(d) for d in args.days]
    modes = ("cross", "carry_mm")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for und in args.underlyings:
        for day in days:
            for mode in modes:
                print(f"run {und} {day.isoformat()} {mode} ...", flush=True)
                row = _run_one(
                    und,
                    day,
                    mode,
                    equity_usd=float(args.equity),
                    fees=fees,
                    clip=float(args.clip),
                    cache_dir=args.cache_dir,
                )
                equity = row.pop("equity", [])
                if row.get("ok") and equity:
                    csv_name = (
                        f"oos_bakeoff_{ts}_{mode}_{und}_{day.isoformat()}_equity.csv"
                    )
                    csv_path = out_dir / csv_name
                    _write_equity_csv(csv_path, equity)
                    row["equity_csv"] = str(csv_path)
                results.append(row)
                status = "ok" if row.get("ok") else row.get("reason", "fail")
                print(
                    f"  -> {status} fills={row.get('n_fills')} "
                    f"equity={row.get('final_equity_usd')} fees={row.get('fees_usd')}",
                    flush=True,
                )

    table = _compact_table(results)
    # Aggregate by mode (OOS only; no synthetic).
    by_mode: dict[str, dict[str, Any]] = {}
    for mode in modes:
        subset = [r for r in results if r.get("mode") == mode and r.get("ok")]
        n = len(subset)
        by_mode[mode] = {
            "n_days_ok": n,
            "n_fills": sum(int(r.get("n_fills") or 0) for r in subset),
            "fees_usd": sum(float(r.get("fees_usd") or 0.0) for r in subset),
            "mean_final_equity_usd": (
                sum(float(r["final_equity_usd"]) for r in subset) / n if n else None
            ),
            "mean_pnl_usd": (
                sum(float(r["pnl_usd"]) for r in subset) / n if n else None
            ),
            "mean_net_edge_bps": _mean_opt(
                [r.get("mean_net_edge_bps") for r in subset]
            ),
            "pct_positive_markout_30s": _mean_opt(
                [r.get("pct_positive_markout_30s") for r in subset]
            ),
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "live": False,
        "fee_discounts": False,
        "synthetic_excluded": True,
        "equity_usd": float(args.equity),
        "clip": float(args.clip),
        "fees": asdict(fees),
        "required_bps": {
            "taker_taker": round_trip_cost_bps(fees, model="taker_taker"),
            "maker_hip3": round_trip_cost_bps(fees, model="maker_hip3"),
        },
        "underlyings": list(args.underlyings),
        "days": [d.isoformat() for d in days],
        "modes": list(modes),
        "mode_defs": {
            "cross": "taker/taker only when displayed gross >= round_trip_cost_bps(taker_taker)",
            "carry_mm": "lagged-fair score -> maker HIP-3 / taker Kraken (existing engine)",
        },
        "table": table,
        "by_mode": by_mode,
        "runs": [
            {k: v for k, v in r.items() if k != "equity"}
            for r in results
        ],
        "note": (
            "Public Tardis first-of-month samples only. Not deployment evidence. "
            "Negative PnL is consistent with fees + thin/no locked edge."
        ),
    }
    dest = out_dir / f"oos_bakeoff_{ts}.json"
    dest.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    # Also write a stable latest pointer for notebooks.
    latest = out_dir / "oos_bakeoff_latest.json"
    latest.write_text(dest.read_text(encoding="utf-8"), encoding="utf-8")

    print()
    print("=== OOS bakeoff (synthetic excluded) ===")
    print(
        f"{'und':6s} {'day':12s} {'mode':8s} {'fills':>5s} {'fees':>8s} "
        f"{'equity':>10s} {'net_bps':>8s} {'mo30+':>6s}"
    )
    for r in table:
        print(
            f"{str(r.get('underlying')):6s} {str(r.get('day')):12s} "
            f"{str(r.get('mode')):8s} "
            f"{str(r.get('n_fills') if r.get('ok') else '-'):>5s} "
            f"{_fmt(r.get('fees_usd')):>8s} "
            f"{_fmt(r.get('final_equity_usd')):>10s} "
            f"{_fmt(r.get('mean_net_edge_bps')):>8s} "
            f"{_fmt_pct(r.get('pct_positive_markout_30s')):>6s}"
        )
    print(json.dumps({"wrote": str(dest), "latest": str(latest), "by_mode": by_mode}, indent=2))
    return 0


def _mean_opt(vals: list[Any]) -> float | None:
    xs = [float(v) for v in vals if v is not None]
    return sum(xs) / len(xs) if xs else None


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)


def _fmt_pct(v: Any) -> str:
    if v is None:
        return "-"
    try:
        return f"{100.0 * float(v):.0f}%"
    except (TypeError, ValueError):
        return str(v)


if __name__ == "__main__":
    raise SystemExit(main())
