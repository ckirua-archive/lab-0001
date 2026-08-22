#!/usr/bin/env python3
"""OOS / continuous-tape bakeoff consumer for RWA WAL-derived BBO.

Prefers ``/var/rwa/derived`` (receive-timestamp BBO). Falls back to package
smoke cache status reporting only — **does not invent fills**.

If derived BBO for a pair is missing, the run is recorded as blocked with the
exact next command (analyze_wal → build_features), not as a green PnL day.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  python3 hip3_kraken_arb/research/run_wal_bakeoff.py
  RWA_DERIVED_DIR=/path/to/derived python3 hip3_kraken_arb/research/run_wal_bakeoff.py --underlying AAPL
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STRAT = ROOT.parent
if str(STRAT) not in sys.path:
    sys.path.insert(0, str(STRAT))

from hip3_kraken_arb.config import live_orders_enabled
from hip3_kraken_arb.data.wal import (
    DEFAULT_DERIVED,
    DEFAULT_RAW,
    load_pair_from_derived,
    resolve_raw_root,
    status as wal_status,
)
from hip3_kraken_arb.research.attribution import attribute_round_trips, summarize_attribution
from hip3_kraken_arb.sim.replay import replay
from hip3_kraken_arb.strategy.carry import CarryConfig
from hip3_kraken_arb.strategy.engine import EngineConfig
from hip3_kraken_arb.strategy.fees import FeeSchedule, round_trip_cost_bps

OUT = Path(__file__).resolve().parent / "out"


def _mode_engine(mode: str, clip: float = 1.0) -> EngineConfig:
    if mode == "cross":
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
    raise ValueError(mode)


def _run_modes(
    underlying: str,
    *,
    equity_usd: float,
    fees: FeeSchedule,
    clip: float,
    derived: Path,
) -> list[dict[str, Any]]:
    data = load_pair_from_derived(underlying, derived=derived, prefer_receive=True)
    base = {
        "underlying": underlying,
        "kind": "rwa_derived",
        "prefer_receive": True,
        "n_derived_files": data.get("n_derived_files"),
        "n_kraken_quotes": len(data.get("kraken_quotes") or []),
        "n_hip3_quotes": len(data.get("hip3_quotes") or []),
        "ok": False,
    }
    if not data.get("ok"):
        return [
            {
                **base,
                "mode": mode,
                "reason": data.get("reason") or "no derived pair quotes",
                "next_command": (
                    "Build derived BBO from WAL:\n"
                    "  python3 /home/dev/dev/lab/rwa/analyze_wal.py "
                    f"$RWA_RAW/**/book/*.wal.zst --ndjson /tmp/rwa_ndjson/{underlying}.ndjson\n"
                    "  python3 /home/dev/dev/lab/rwa/build_features.py "
                    f"/tmp/rwa_ndjson/{underlying}.ndjson "
                    f"--output ${{RWA_DERIVED_DIR:-/var/rwa/derived}}/{underlying}_bbo.ndjson"
                ),
            }
            for mode in ("cross", "carry_mm")
        ]

    rows: list[dict[str, Any]] = []
    for mode in ("cross", "carry_mm"):
        result = replay(
            data["pair"],
            data["kraken_quotes"],
            data["hip3_quotes"],
            hip3_trades=data.get("hip3_trades") or [],
            kraken_trades=data.get("kraken_trades") or [],
            kind="rwa_derived",
            equity_usd=equity_usd,
            carry_cfg=CarryConfig(lookback=64, persist_lookback=16),
            engine_cfg=_mode_engine(mode, clip=clip),
            fees=fees,
            mode=mode,
        )
        attr_rows = attribute_round_trips(
            result.fills,
            kraken_quotes=data["kraken_quotes"],
            hip3_quotes=data["hip3_quotes"],
            equity=result.equity,
        )
        summary = summarize_attribution(
            attr_rows, result=result, start_equity=equity_usd
        )
        rows.append(
            {
                **base,
                "ok": True,
                "mode": mode,
                "n_fills": result.n_fills,
                "n_signals": result.n_signals,
                "final_equity_usd": result.final_equity_usd,
                "fees_usd": result.fees_usd,
                "pnl_usd": result.final_equity_usd - equity_usd,
                "mean_net_edge_bps": summary.mean_net_edge_bps,
                "pct_positive_markout_30s": summary.pct_positive_markout_30s,
                "identity_err_usd": summary.identity_err_usd,
                "required_bps_taker_taker": round_trip_cost_bps(fees, model="taker_taker"),
                "required_bps_maker_hip3": round_trip_cost_bps(fees, model="maker_hip3"),
                "note": result.note,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="WAL/derived BBO bakeoff (no fake fills)")
    p.add_argument("--underlying", action="append", dest="underlyings", default=None)
    p.add_argument("--equity", type=float, default=10_000.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    p.add_argument("--derived-dir", type=Path, default=DEFAULT_DERIVED)
    p.add_argument("--out-dir", type=Path, default=OUT)
    args = p.parse_args(argv)

    if live_orders_enabled():
        print("Refusing: HIP3_KRAKEN_ARB_LIVE_ORDERS=1", file=sys.stderr)
        return 2

    underlyings = [u.upper() for u in (args.underlyings or ["AAPL"])]
    st = wal_status(args.raw_dir, args.derived_dir)
    raw_resolved = resolve_raw_root(prefer_production=True)
    fees = FeeSchedule()  # conservative; do not assume growth discounts

    runs: list[dict[str, Any]] = []
    if st.n_derived_files == 0:
        for u in underlyings:
            for mode in ("cross", "carry_mm"):
                runs.append(
                    {
                        "underlying": u,
                        "mode": mode,
                        "kind": "rwa_derived",
                        "ok": False,
                        "reason": st.reason,
                        "n_fills": None,
                        "next_command": (
                            "# 1) Collect continuous paired tape (public MD only):\n"
                            "  /home/dev/dev/lab/rwa/collector-rs/target/release/rwa-collector "
                            f"--data-dir {args.raw_dir} --underlying {u}\n"
                            "# 2) Decode + derive BBO (receive timestamps preserved):\n"
                            "  python3 /home/dev/dev/lab/rwa/analyze_wal.py "
                            f"{args.raw_dir}/**/book/*.wal.zst --ndjson /tmp/rwa_ndjson.ndjson\n"
                            "  python3 /home/dev/dev/lab/rwa/build_features.py "
                            f"/tmp/rwa_ndjson.ndjson --output {args.derived_dir}/{u}_bbo.ndjson\n"
                            "# 3) Re-run:\n"
                            "  python3 hip3_kraken_arb/research/run_wal_bakeoff.py "
                            f"--underlying {u}"
                        ),
                    }
                )
    else:
        for u in underlyings:
            runs.extend(
                _run_modes(
                    u,
                    equity_usd=float(args.equity),
                    fees=fees,
                    clip=float(args.clip),
                    derived=Path(args.derived_dir),
                )
            )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "live": False,
        "fee_discounts": False,
        "fees": {
            "kraken_maker_bps": fees.kraken_maker_bps,
            "kraken_taker_bps": fees.kraken_taker_bps,
            "hip3_maker_bps": fees.hip3_maker_bps,
            "hip3_taker_bps": fees.hip3_taker_bps,
            "label": "conservative_default",
        },
        "wal_status": {
            "raw_root": str(st.raw_root),
            "derived_root": str(st.derived_root),
            "raw_exists": st.raw_exists,
            "derived_exists": st.derived_exists,
            "n_derived_files": st.n_derived_files,
            "n_wal_segments": st.n_wal_segments,
            "reason": st.reason,
            "smoke_cache": str(st.smoke_cache) if st.smoke_cache else None,
            "smoke_has_segments": st.smoke_has_segments,
            "resolved_raw": str(raw_resolved) if raw_resolved else None,
        },
        "underlyings": underlyings,
        "runs": runs,
        "gates_progress": {
            "tape": (
                "partial"
                if st.smoke_has_segments or st.n_wal_segments
                else "blocked"
            ),
            "oos_fills_from_wal": (
                "pipeline_ok_but_not_oos_evidence"
                if any(r.get("ok") for r in runs)
                else "blocked_no_derived_bbo"
            ),
            "note": (
                "Tardis first-of-month bakeoff remains separate "
                "(research/out/oos_bakeoff_latest.json). WAL path is the "
                "continuous-tape upgrade; do not treat smoke segments as OOS."
            ),
        },
        "note": (
            "No fake fills. Empty derived tree ⇒ blocked runs with next_command."
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = args.out_dir / f"wal_bakeoff_{ts}.json"
    latest = args.out_dir / "wal_bakeoff_latest.json"
    text = json.dumps(payload, indent=2, default=str)
    dest.write_text(text, encoding="utf-8")
    latest.write_text(text, encoding="utf-8")
    print(json.dumps({"wrote": str(dest), "wal_status": payload["wal_status"], "runs": runs}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
