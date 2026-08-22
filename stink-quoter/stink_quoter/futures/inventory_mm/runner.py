"""Inventory MM live runner — paper default (STINK_MM_LIVE_ORDERS=0).

Routes orders through SmartOrderRouter. Separate systemd unit from stink live.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger("stink_quoter.futures.inventory_mm.runner")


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


def _load_signal_inventory_config(
    pairs: list[str],
) -> tuple[dict[str, float | int | str | bool], dict[str, float]]:
    """Env-driven inventory params (``basis15_tight`` etc.)."""
    from stink_quoter.futures.inventory_mm.signals import TIGHT_MAX_INVENTORY

    params: dict[str, float | int | str | bool] = {}
    pair_max: dict[str, float] = {}
    raw_basis = os.environ.get("STINK_MM_BASIS_SKIP_BPS", "").strip()
    if raw_basis:
        params["basis_skip_bps"] = float(raw_basis)
    if _env_bool("STINK_MM_TIGHT_INVENTORY", False):
        for pair in pairs:
            if pair in TIGHT_MAX_INVENTORY:
                pair_max[pair] = float(TIGHT_MAX_INVENTORY[pair])
    for pair in pairs:
        suffix = pair.replace("PF_", "")
        for key in (f"STINK_MM_MAX_INVENTORY_{suffix}", f"STINK_MM_MAX_INVENTORY_{pair}"):
            raw = os.environ.get(key, "").strip()
            if raw:
                pair_max[pair] = float(raw)
                break
    return params, pair_max


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inventory MM runner (paper default)")
    p.add_argument("--pairs", default=None)
    p.add_argument(
        "--max-idle",
        "--poll",
        dest="max_idle",
        type=float,
        default=None,
        help="Max idle seconds between event-loop heartbeats (legacy --poll alias)",
    )
    p.add_argument("--pair-cap", type=float, default=10.0)
    p.add_argument("--warmup-ohlc", type=int, default=120)
    p.add_argument("--log-file", default=None)
    p.add_argument("--cycles", type=int, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _gateway_client():
    from stink_quoter.gateway.factory import make_futures_rest

    return make_futures_rest()


def _seed_kraken_bars_from_rest(
    kraken,
    market_client,
    pairs: list[str],
    *,
    warmup_ohlc: int = 120,
    seed_rest: bool = True,
) -> dict[str, int]:
    """One-shot REST OHLC seed into WS bar store (startup only)."""
    counts: dict[str, int] = {}
    if not seed_rest:
        log.info("bar seed skipped (STINK_MM_OHLC_SEED_REST=0)")
        return counts
    for pair in pairs:
        try:
            ohlc = market_client.ohlc(pair, lookback_m=warmup_ohlc)
            if ohlc:
                n_seed = kraken.seed_bars(pair, ohlc)
                counts[pair] = len(kraken.bars(pair))
                log.info("ws bar seed %s n=%d bars=%d", pair, n_seed, counts[pair])
        except Exception:
            log.exception("bar seed failed %s", pair)
    return counts


def _run_legacy_loop(
    *,
    pairs: list[str],
    kraken,
    binance,
    sig,
    engine,
    broker,
    dry_run: bool,
    max_idle: float,
    cycles_limit: int,
) -> int:
    """Bar-gated poll loop (STINK_MM_EVENT_DRIVEN=0)."""
    import numpy as np

    from stink_quoter.futures.binance_toxicity import composite_toxicity_score
    from stink_quoter.futures.inventory_mm.signals import (
        build_features_from_ohlcv,
        merge_binance_tape_volumes,
        pf_to_binance_um,
    )

    last_bar: dict[str, int] = {}
    cycles = 0
    while True:
        if _env_bool("STINK_MM_KILL", False):
            log.warning("kill switch STINK_MM_KILL=1")
            break
        broker.sync_positions()
        for pair in pairs:
            kbars = kraken.bars(pair)
            if len(kbars) < 30:
                continue
            bar_ts = int(float(getattr(kbars[-1], "ts", time.time())))
            if last_bar.get(pair) == bar_ts:
                continue
            last_bar[pair] = bar_ts

            kt = kraken.tickers([pair]).get(pair)
            if kt is None or kt.mid <= 0:
                continue
            window = kbars[-120:]
            o = np.asarray([float(b.open) for b in window])
            h = np.asarray([float(b.high) for b in window])
            l = np.asarray([float(b.low) for b in window])
            c = np.asarray([float(b.close) for b in window])
            v = np.asarray([float(getattr(b, "volume", 0.0) or 0.0) for b in window])
            bar_ts_arr = np.asarray(
                [int(float(getattr(b, "ts", 0))) for b in window], dtype=np.int64
            )

            um = pf_to_binance_um(pair)
            now_ms = int(time.time() * 1000)
            tox_snap = binance.toxicity_snapshot(um, now_ms)
            tox_val = 0.0
            signed_notional: float | None = None
            if tox_snap and tox_snap.get("valid"):
                tox_val = composite_toxicity_score(tox_snap)
                sn = tox_snap.get("signed_notional_60")
                if sn is not None and np.isfinite(sn):
                    signed_notional = float(sn)
            tox_arr = np.full(len(c), tox_val)

            bn_mid = float(binance.mid(um))
            basis_arr = None
            if bn_mid > 0 and kt.mid > 0:
                basis_usd = sig.update_basis(pair, float(kt.mid), bn_mid)
                basis_bps_val = basis_usd / float(kt.mid) * 1e4
                basis_arr = np.full(len(c), basis_bps_val)

            bn_buy, bn_sell = binance.bar_aggressor_volumes(um, bar_ts_arr)
            buy_vol, sell_vol = merge_binance_tape_volumes(
                v,
                binance_buy=bn_buy,
                binance_sell=bn_sell,
                signed_notional_60=signed_notional,
            )
            feats = build_features_from_ohlcv(
                open_=o,
                high=h,
                low=l,
                close=c,
                volume=v,
                buy_vol=buy_vol,
                sell_vol=sell_vol,
                toxicity=tox_arr,
                basis_bps=basis_arr,
            )
            targets = sig.targets_from_arrays(pair, feats)
            raw_target = float(targets[-1])
            target = sig.apply_target_hysteresis(pair, raw_target)
            flow = float(feats.flow_ema[-1]) if feats.flow_ema.size else 0.0
            engine.set_target(pair, target, kt.mid)
            intents = engine.desired_quotes(pair, target_frac=target, mid=kt.mid)
            broker.reconcile(intents, bar_ts=bar_ts)
            log.info(
                "mm cycle %s target=%.4f flow=%.4f tox=%.4f quotes=%d dry=%s",
                pair,
                target,
                flow,
                tox_val,
                len(intents),
                dry_run,
            )

        cycles += 1
        if cycles_limit and cycles >= cycles_limit:
            break
        kraken.wait(max_idle)
    return 0


def run_loop(args: argparse.Namespace) -> int:
    from stink_quoter.futures.inventory_mm.broker import InventoryMmBroker
    from stink_quoter.futures.inventory_mm.engine import InventoryMmEngine
    from stink_quoter.futures.inventory_mm.event_loop import MmEventLoop, MmEventLoopConfig
    from stink_quoter.futures.inventory_mm.signals import MVP_MM_PAIRS, InventorySignalEngine
    from stink_quoter.futures.portfolio.config import stink_state_from_file
    from stink_quoter.futures.portfolio.risk import PortfolioRiskEngine
    from stink_quoter.futures.portfolio.router import PairLock, SmartOrderRouter
    from stink_quoter.futures.shadow.binance_um_feed import BinanceUmFeed
    from stink_quoter.futures.ws_market import FuturesWsMarketFeed
    from stink_quoter.gateway.factory import make_futures_public

    live = _env_bool("STINK_MM_LIVE", False)
    live_orders = _env_bool("STINK_MM_LIVE_ORDERS", False)
    dry_run = not (live and live_orders)
    event_driven = _env_bool("STINK_MM_EVENT_DRIVEN", True)
    max_idle = float(args.max_idle) if args.max_idle is not None else None

    if dry_run:
        log.warning("PAPER MODE — STINK_MM_LIVE_ORDERS=0 or STINK_MM_LIVE unset")

    pairs = (
        [x.strip() for x in args.pairs.split(",") if x.strip()]
        if args.pairs
        else [p.strip() for p in os.environ.get("STINK_MM_PAIRS", ",".join(MVP_MM_PAIRS)).split(",") if p.strip()]
    )

    client = _gateway_client()
    meta = client.instrument_meta(pairs)
    pairs = [p for p in pairs if p in meta]
    if not pairs:
        log.error("No tradeable pairs")
        return 2

    risk = PortfolioRiskEngine(client)
    router = SmartOrderRouter(
        client,
        risk,
        PairLock(),
        stink_state=stink_state_from_file(),
        dry_run=dry_run,
    )
    hysteresis_bars = int(os.environ.get("STINK_MM_TARGET_HYSTERESIS_BARS", "2"))
    exit_mode = os.environ.get("STINK_MM_EXIT_MODE", "maker_only").strip().lower()
    hard_band_frac = float(os.environ.get("STINK_MM_HARD_BAND_FRAC", "1.0"))
    quote_bps = float(os.environ.get("STINK_MM_QUOTE_BPS", "8"))
    inv_params, pair_max_inv = _load_signal_inventory_config(pairs)
    sig = InventorySignalEngine(
        pairs=pairs,
        inventory_params=inv_params or None,
        pair_max_inventory=pair_max_inv or None,
        target_hysteresis_bars=hysteresis_bars,
    )
    if inv_params or pair_max_inv:
        log.info(
            "mm signal config basis_skip_bps=%s tight_inv=%s pair_max=%s",
            inv_params.get("basis_skip_bps", 0),
            sorted(pair_max_inv.keys()),
            pair_max_inv,
        )
    engine = InventoryMmEngine(
        pairs,
        meta,
        signal_engine=sig,
        pair_cap_usd=float(args.pair_cap),
        quote_bps=quote_bps,
        hard_band_frac=hard_band_frac,
    )
    broker = InventoryMmBroker(
        client=client,
        engine=engine,
        router=router,
        dry_run=dry_run,
        hard_band_frac=hard_band_frac,
        exit_mode=exit_mode,
    )
    broker.sync_positions(force=True)

    loop_cfg = MmEventLoopConfig.from_env(max_idle_s=max_idle)
    mm_loop = MmEventLoop(
        pairs=pairs,
        kraken=None,  # type: ignore[arg-type]  # set after feed start
        binance=None,  # type: ignore[arg-type]
        sig=sig,
        engine=engine,
        broker=broker,
        dry_run=dry_run,
        config=loop_cfg,
        hard_band_frac=hard_band_frac,
    )

    kraken = FuturesWsMarketFeed(
        pairs,
        on_update=mm_loop.schedule_ticker if event_driven else None,
    )
    binance = BinanceUmFeed(pairs)
    mm_loop.kraken = kraken
    mm_loop.binance = binance
    kraken.start()
    binance.start()

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not (
        kraken.connected() and binance.is_healthy(max_age_s=30.0)
    ):
        time.sleep(0.1)
    log.info("mm feeds up pairs=%s binance_ok=%s", pairs, binance.is_healthy(max_age_s=30.0))

    seed_rest = _env_bool("STINK_MM_OHLC_SEED_REST", True)
    warmup_ohlc = int(args.warmup_ohlc)
    market_client = make_futures_public()
    seeded = _seed_kraken_bars_from_rest(
        kraken,
        market_client,
        pairs,
        warmup_ohlc=warmup_ohlc,
        seed_rest=seed_rest,
    )
    log.info(
        "mm bar seed done ohlc_seed_rest=%s warmup=%d seeded=%s event_driven=%s max_idle=%.1fs",
        "on" if seed_rest else "off",
        warmup_ohlc,
        seeded,
        event_driven,
        loop_cfg.max_idle_s,
    )

    cycles = 0
    try:
        if event_driven:
            while True:
                if _env_bool("STINK_MM_KILL", False):
                    log.warning("kill switch STINK_MM_KILL=1")
                    break
                reason = mm_loop.run_cycle()
                log.debug("mm event cycle reason=%s", reason)
                cycles += 1
                if args.cycles and cycles >= args.cycles:
                    break
        else:
            legacy_idle = loop_cfg.max_idle_s if max_idle is None else float(max_idle)
            _run_legacy_loop(
                pairs=pairs,
                kraken=kraken,
                binance=binance,
                sig=sig,
                engine=engine,
                broker=broker,
                dry_run=dry_run,
                max_idle=legacy_idle,
                cycles_limit=int(args.cycles),
            )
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
