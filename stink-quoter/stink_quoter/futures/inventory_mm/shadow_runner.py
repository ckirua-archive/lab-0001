"""Inventory MM shadow runner — dual feed, log targets, no orders.

Kill-switch: ``STINK_MM_SHADOW_KILL=1``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger("stink_quoter.futures.inventory_mm.shadow_runner")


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


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _kill_set() -> bool:
    return os.environ.get("STINK_MM_SHADOW_KILL", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inventory MM shadow (observe only)")
    p.add_argument("--pairs", default=None, help="PF_ symbols (default MVP trio)")
    p.add_argument("--poll", type=float, default=3.0)
    p.add_argument("--log-dir", default=None)
    p.add_argument("--log-file", default=None)
    p.add_argument("--cycles", type=int, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def _bar_ts_from_kraken(bars: list[Any]) -> int:
    if not bars:
        return int(time.time()) // 60 * 60
    last = bars[-1]
    ts = getattr(last, "ts", None) or getattr(last, "time", None)
    if ts is None:
        return int(time.time()) // 60 * 60
    return int(float(ts))


def run_loop(args: argparse.Namespace) -> int:
    from stink_quoter.futures.inventory_mm.signals import (
        MVP_MM_PAIRS,
        InventorySignalEngine,
        build_features_from_ohlcv,
        pf_to_binance_um,
    )
    from stink_quoter.futures.shadow.binance_um_feed import BinanceUmFeed, pf_to_um
    from stink_quoter.futures.ws_market import FuturesWsMarketFeed

    pairs = (
        [x.strip() for x in args.pairs.split(",") if x.strip()]
        if args.pairs
        else list(os.environ.get("STINK_MM_PAIRS", ",".join(MVP_MM_PAIRS)).split(","))
    )
    pairs = [p.strip() for p in pairs if p.strip().startswith("PF_")]
    if not pairs:
        log.error("No PF_ pairs configured")
        return 2

    log_dir = Path(
        args.log_dir
        or os.environ.get("STINK_MM_SHADOW_LOG_DIR")
        or (_ROOT / "logs" / "inventory_mm_shadow")
    )
    targets_log = log_dir / "targets.jsonl"

    engine_sig = InventorySignalEngine(pairs=list(pairs))
    kraken = FuturesWsMarketFeed(pairs)
    binance = BinanceUmFeed(pairs)
    kraken.start()
    binance.start()

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not (
        kraken.connected() and binance.is_healthy(max_age_s=30.0)
    ):
        time.sleep(0.1)
    log.info("shadow feeds up pairs=%s log=%s", pairs, targets_log)

    cycles = 0
    last_bar: dict[str, int] = {}
    try:
        while not _kill_set():
            for pair in pairs:
                kbars = kraken.bars(pair)
                bar_ts = _bar_ts_from_kraken(kbars)
                if last_bar.get(pair) == bar_ts:
                    continue
                if len(kbars) < 30:
                    continue
                last_bar[pair] = bar_ts

                um = pf_to_um(pair)
                bt = binance.book_tickers().get(um)
                kt = kraken.tickers([pair]).get(pair)
                if bt is None or kt is None:
                    continue
                bn_mid = bt.mid
                k_mid = kt.mid
                if not (bn_mid > 0 and k_mid > 0):
                    continue

                o = [float(b.open) for b in kbars[-120:]]
                h = [float(b.high) for b in kbars[-120:]]
                l = [float(b.low) for b in kbars[-120:]]
                c = [float(b.close) for b in kbars[-120:]]
                v = [float(getattr(b, "volume", 0.0) or 0.0) for b in kbars[-120:]]
                import numpy as np

                open_ = np.asarray(o)
                high = np.asarray(h)
                low = np.asarray(l)
                close = np.asarray(c)
                vol = np.asarray(v)
                now_ms = int(time.time() * 1000)
                from stink_quoter.futures.binance_toxicity import composite_toxicity_score

                tox_snap = binance.toxicity_snapshot(um, now_ms)
                tox_val = 0.0
                if tox_snap and tox_snap.get("valid"):
                    tox_val = composite_toxicity_score(tox_snap)
                tox_arr = np.full(len(close), tox_val)
                feats = build_features_from_ohlcv(
                    open_=open_, high=high, low=low, close=close, volume=vol, toxicity=tox_arr
                )
                targets = engine_sig.targets_from_arrays(pair, feats)
                target = float(targets[-1]) if targets.size else 0.0
                engine_sig.set_last_target(pair, target)
                flow = float(feats.flow_ema[-1]) if feats.flow_ema.size else 0.0
                magnet_bps = 0.0
                if np.isfinite(feats.ofif_nearest_bottom_top[-1]):
                    magnet_bps = abs(close[-1] - feats.ofif_nearest_bottom_top[-1]) / close[-1] * 1e4
                fill_p = 0.55 * (1.0 - min(tox_val, 0.9))
                row = engine_sig.snapshot_row(
                    pair,
                    target=target,
                    kraken_mid=k_mid,
                    binance_mid=bn_mid,
                    flow=flow,
                    magnet_dist_bps=magnet_bps,
                    fill_p=fill_p,
                    bar_ts=bar_ts,
                )
                row["mode"] = "shadow"
                _append_jsonl(targets_log, row)
                log.info(
                    "shadow %s target=%.4f k_mid=%.2f bn_mid=%.2f basis_bps=%.1f",
                    pair,
                    target,
                    k_mid,
                    bn_mid,
                    row["basis_bps"],
                )

            cycles += 1
            if args.cycles and cycles >= args.cycles:
                break
            kraken.wait(args.poll)
    finally:
        kraken.stop()
        binance.stop()
    log.info("shadow exit cycles=%d kill=%s", cycles, _kill_set())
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
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(fh)
    return run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
