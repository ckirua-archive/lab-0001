"""CLI: python -m hip3_kraken_arb --sim  (paper only)."""

from __future__ import annotations

import argparse
import json
import sys

from hip3_kraken_arb.config import ArbConfig, assert_paper_only, live_orders_enabled
from hip3_kraken_arb.sim.replay import replay_synthetic


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HIP-3 x Kraken TradFi arb (research/sim only)")
    p.add_argument("--sim", action="store_true", help="Synthetic paper replay (labeled SYNTHETIC)")
    p.add_argument("--underlying", default="AAPL")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    if not args.sim:
        p.print_help()
        print("\nPass --sim. This package has no --live path.", file=sys.stderr)
        return 1
    if live_orders_enabled():
        print("Refusing: HIP3_KRAKEN_ARB_LIVE_ORDERS=1", file=sys.stderr)
        return 2
    cfg = ArbConfig.from_env()
    assert_paper_only(cfg)
    result = replay_synthetic(
        underlying=args.underlying,
        steps=args.steps or cfg.sim_steps,
        seed=args.seed or cfg.seed,
        equity_usd=cfg.equity_usd,
        carry_cfg=cfg.carry,
        engine_cfg=cfg.engine,
        fees=cfg.fees,
        max_age_ms=cfg.max_quote_age_ms,
    )
    payload = {
        "kind": result.kind,
        "pair": {
            "underlying": result.pair.underlying,
            "kraken": result.pair.kraken_symbol,
            "hip3": result.pair.hip3_symbol,
        },
        "n_quotes": result.n_quotes,
        "n_signals": result.n_signals,
        "n_fills": result.n_fills,
        "final_equity_usd": result.final_equity_usd,
        "fees_usd": result.fees_usd,
        "max_abs_residual": result.max_abs_residual,
        "max_abs_error": result.max_abs_error,
        "time_in_band": result.time_in_band,
        "missing": result.missing,
        "note": result.note,
        "live": False,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print("hip3_kraken_arb sim OK (LIVE=0, SYNTHETIC tape)")
        print(f"  pair: {result.pair.hip3_symbol} vs {result.pair.kraken_symbol}")
        print(f"  signals={result.n_signals} fills={result.n_fills}")
        print(f"  final_equity={result.final_equity_usd:.4f} fees={result.fees_usd:.4f}")
        print(f"  max|residual|={result.max_abs_residual:.4f} tib={result.time_in_band:.3f}")
        if result.missing:
            print("  missing:")
            for m in result.missing:
                print(f"    - {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
