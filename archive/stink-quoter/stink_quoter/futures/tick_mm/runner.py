"""Tick MM live runner — paper default (STINK_TICK_MM_LIVE_ORDERS=0).

Separate systemd unit from inventory-mm. Routes through SmartOrderRouter with
mm_prof STRATEGY_SPEC ``build_quote_decision`` (spec_version 1.1.0).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_MM_PROF = _ROOT.parent / "mm_prof"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if _MM_PROF.is_dir() and str(_MM_PROF) not in sys.path:
    sys.path.insert(0, str(_MM_PROF))

log = logging.getLogger("stink_quoter.futures.tick_mm.runner")

DEFAULT_TICK_MM_PAIRS: tuple[str, ...] = ("PF_XBTUSD",)


def _load_dotenv() -> None:
    env_path = Path.home() / ".env"
    if not env_path.is_file():
        return
    try:
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))
    except OSError:
        pass


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tick MM runner (mm_prof spec 1.1.0, paper default)")
    p.add_argument("--pairs", default=None)
    p.add_argument("--max-idle", type=float, default=None)
    p.add_argument("--pair-cap", type=float, default=10.0)
    p.add_argument("--log-file", default=None)
    p.add_argument("--cycles", type=int, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _gateway_client():
    from stink_quoter.gateway.factory import make_futures_rest

    return make_futures_rest()


def run_loop(args: argparse.Namespace) -> int:
    from mm_prof.strategy.params import SPEC_VERSION, StrategyParams

    from stink_quoter.futures.portfolio.config import stink_state_from_file
    from stink_quoter.futures.portfolio.risk import PortfolioRiskEngine
    from stink_quoter.futures.portfolio.router import PairLock, SmartOrderRouter
    from stink_quoter.futures.shadow.binance_um_feed import BinanceUmFeed
    from stink_quoter.futures.tick_mm.broker import TickMmBroker
    from stink_quoter.futures.tick_mm.engine import TickMmEngine
    from stink_quoter.futures.tick_mm.event_loop import TickMmEventLoop, TickMmEventLoopConfig
    from stink_quoter.futures.tick_mm.profile_bridge import TickMmProfileBridge
    from stink_quoter.futures.ws_market import FuturesWsMarketFeed

    live = _env_bool("STINK_TICK_MM_LIVE", False)
    live_orders = _env_bool("STINK_TICK_MM_LIVE_ORDERS", False)
    dry_run = not (live and live_orders)

    if dry_run:
        log.warning("PAPER MODE — STINK_TICK_MM_LIVE_ORDERS=0 or STINK_TICK_MM_LIVE unset")

    pairs = (
        [x.strip() for x in args.pairs.split(",") if x.strip()]
        if args.pairs
        else [
            p.strip()
            for p in os.environ.get("STINK_TICK_MM_PAIRS", ",".join(DEFAULT_TICK_MM_PAIRS)).split(",")
            if p.strip()
        ]
    )

    params = StrategyParams()
    if params.spec_version != SPEC_VERSION:
        log.error("mm_prof SPEC_VERSION mismatch: %s != %s", params.spec_version, SPEC_VERSION)
        return 2

    client = _gateway_client()
    meta = client.instrument_meta(pairs)
    pairs = [p for p in pairs if p in meta]
    if not pairs:
        log.error("No tradeable pairs")
        return 2

    tick_mm_pairs = frozenset(pairs)
    risk = PortfolioRiskEngine(client, mm_pairs=tick_mm_pairs)
    router = SmartOrderRouter(
        client,
        risk,
        PairLock(mm_pairs=tick_mm_pairs),
        stink_state=stink_state_from_file(),
        dry_run=dry_run,
    )
    bridge = TickMmProfileBridge(pairs=pairs, params=params)
    engine = TickMmEngine(
        pairs,
        meta,
        bridge=bridge,
        pair_cap_usd=float(args.pair_cap),
        params=params,
    )
    broker = TickMmBroker(client=client, engine=engine, router=router, dry_run=dry_run)
    loop_cfg = TickMmEventLoopConfig.from_env(max_idle_s=args.max_idle)

    tick_loop = TickMmEventLoop(
        pairs=pairs,
        kraken=None,  # type: ignore[arg-type]
        binance=None,  # type: ignore[arg-type]
        engine=engine,
        broker=broker,
        bridge=bridge,
        dry_run=dry_run,
        config=loop_cfg,
    )

    def _on_feed() -> None:
        tick_loop.schedule_update()

    kraken = FuturesWsMarketFeed(pairs, on_update=_on_feed)
    binance = BinanceUmFeed(pairs, on_update=_on_feed)
    tick_loop.kraken = kraken
    tick_loop.binance = binance
    kraken.start()
    binance.start()

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not (
        kraken.connected() and binance.is_healthy(max_age_s=30.0)
    ):
        time.sleep(0.1)
    log.info(
        "tick_mm feeds up pairs=%s spec=%s binance_ok=%s dry=%s",
        pairs,
        SPEC_VERSION,
        binance.is_healthy(max_age_s=30.0),
        dry_run,
    )

    cycles = 0
    try:
        while True:
            if _env_bool("STINK_TICK_MM_KILL", False):
                log.warning("kill switch STINK_TICK_MM_KILL=1")
                break
            reason = tick_loop.run_cycle()
            log.debug("tick_mm cycle reason=%s", reason)
            cycles += 1
            if args.cycles and cycles >= args.cycles:
                break
    finally:
        if not dry_run:
            broker.cancel_all()
        kraken.stop()
        binance.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    if args.log_file:
        fh = logging.FileHandler(args.log_file)
        logging.getLogger().addHandler(fh)
    return run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
