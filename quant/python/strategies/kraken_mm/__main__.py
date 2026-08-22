"""CLI: ``python -m kraken_mm --sim`` / ``--live`` (gateway dry default)."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from dataclasses import replace

from kraken_mm.config import MmConfig, assert_paper_only, live_orders_enabled
from kraken_mm.sim.runner import run_sim


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Kraken multi-future MM (sim / gateway dry / live OE)"
    )
    p.add_argument("--sim", action="store_true", help="Run paper sim (synthetic books by default)")
    p.add_argument("--dry", action="store_true", help="Alias for --sim (paper path)")
    p.add_argument(
        "--live",
        action="store_true",
        help="Run against kraken-gateway-cpp socket (OE only if KRAKEN_MM_LIVE_ORDERS=1)",
    )
    p.add_argument(
        "--public",
        action="store_true",
        help="Use Kraken Futures public REST tickers (still paper; no OE)",
    )
    p.add_argument(
        "--loop",
        action="store_true",
        help="Sim: run until SIGTERM/SIGINT. Live: ignored (always loops).",
    )
    p.add_argument("--steps", type=int, default=None, help="Sim steps (default env/80; ignored with --loop)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--run-seconds",
        type=float,
        default=None,
        help="Live/dry gateway: stop after N seconds (also KRAKEN_MM_RUN_SECONDS)",
    )
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--json", action="store_true", help="Print summary JSON (finite sim runs)")
    args = p.parse_args(argv)

    if args.public and not (args.sim or args.dry or args.live):
        args.sim = True  # --public implies paper sim

    use_sim = bool(args.sim or args.dry)
    use_live = bool(args.live)

    if use_sim and use_live:
        print("Pass either --sim or --live, not both.", file=sys.stderr)
        return 2

    if not use_sim and not use_live:
        p.print_help()
        print(
            "\nPass --sim (offline/public paper) or --live (gateway; LIVE_ORDERS default 0).",
            file=sys.stderr,
        )
        return 1

    log_level = logging.INFO if (args.verbose or args.loop or use_live) else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    cfg = MmConfig.from_env()

    if use_sim:
        if live_orders_enabled():
            print(
                "Refusing sim start: KRAKEN_MM_LIVE_ORDERS=1. "
                "Unset for --sim, or use --live for gateway OE.",
                file=sys.stderr,
            )
            return 2
        updates: dict = {"live": False}
        if args.steps is not None:
            updates["sim_steps"] = args.steps
        if args.seed is not None:
            updates["seed"] = args.seed
        if args.public:
            updates["use_public_md"] = True
            updates["mode"] = "public"
            if args.steps is None and cfg.sim_steps == 80 and not args.loop:
                updates["sim_steps"] = 12
        if args.loop:
            updates["continuous"] = True
        cfg = replace(cfg, **updates)
        assert_paper_only(cfg)

        summary = run_sim(cfg, verbose=args.verbose or args.loop)
        payload = summary.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2))
        elif not cfg.continuous:
            label = "public" if cfg.use_public_md else "offline"
            print(f"kraken_mm sim OK (LIVE=0, md={label})")
            print(f"  symbols: {', '.join(summary.symbols)}")
            print(f"  steps={summary.steps} fills={summary.total_fills} flattens={summary.flatten_events}")
            print(f"  md_sources={summary.md_sources}")
            print(f"  final_nets={summary.final_nets}")
            print(f"  final_positions={summary.final_positions}")
        else:
            print(
                f"kraken_mm loop stopped (LIVE=0) steps={summary.steps} "
                f"fills={summary.total_fills} mode={summary.mode}"
            )
        return 0

    # Gateway live / dry path
    from kraken_mm.runner import run_live

    cfg = replace(cfg, mode="live", live=False)
    if live_orders_enabled():
        logging.getLogger("kraken_mm").warning(
            "KRAKEN_MM_LIVE_ORDERS=1 — real order submit enabled"
        )
    else:
        logging.getLogger("kraken_mm").info(
            "gateway dry mode (KRAKEN_MM_LIVE_ORDERS=0) — intents logged, no OE"
        )
    run_live(cfg, run_seconds=args.run_seconds, dry_run=not live_orders_enabled())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
