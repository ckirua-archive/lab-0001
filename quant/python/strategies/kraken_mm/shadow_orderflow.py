#!/usr/bin/env python3
"""Public ETH/BTC L2 + trade collector and toxicity scorer (no order entry).

The process refuses to start unless ``KRAKEN_MM_ORDERFLOW_SHADOW=1`` and
always writes observations only. It can therefore build the PF history that
the public API and current ClickHouse archive do not provide.

Durability notes: the persisted book is truncated to the top ``depth_levels``
per side *after* normalization, because the Kraken REST payload returns bids
worst-first and includes junk levels far from the touch. Segments rotate on
size, are gzipped, and the oldest are pruned to hold a fixed byte budget.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import shutil
import signal
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kraken_mm.config import live_enabled
from kraken_mm.sim.public_md import PublicFuturesMd
from kraken_mm.strategy.orderflow_toxicity import (
    OrderflowConfig,
    OrderflowTracker,
    normalize_levels,
)

log = logging.getLogger("kraken_mm.shadow_orderflow")

DEFAULT_SYMBOLS = "PF_ETHUSD,FF_ETHUSD_260925"
# Toxicity features read at most the top 5 levels; 25 leaves research headroom.
DEFAULT_DEPTH_LEVELS = 25
DEFAULT_MAX_FILE_MB = 32.0
DEFAULT_MAX_TOTAL_MB = 4096.0
DEDUP_TRADES_PER_SYMBOL = 4096


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, float(default)))


def _top_levels(
    levels: Iterable[Sequence[float] | Mapping[str, object]], *, bid: bool, cap: int
) -> list[list[float]]:
    """Best-first, junk-free levels. REST bids arrive worst-first, so sort."""
    ordered = normalize_levels(levels, reverse=bid)
    return [[px, qty] for px, qty in ordered[: max(1, cap)]]


class RotatingJsonl:
    """Append-only JSONL sink with size rotation, gzip, and a byte budget."""

    def __init__(
        self,
        path: Path,
        *,
        max_file_bytes: int,
        max_total_bytes: int,
    ) -> None:
        self.path = path.expanduser()
        self.max_file_bytes = max(1 << 20, int(max_file_bytes))
        self.max_total_bytes = max(self.max_file_bytes * 2, int(max_total_bytes))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8", buffering=1)
        self._bytes = self.path.stat().st_size
        self.rotations = 0
        self.pruned = 0

    def write(self, row: Mapping[str, Any]) -> int:
        line = json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
        self._fh.write(line)
        self._bytes += len(line.encode("utf-8"))
        if self._bytes >= self.max_file_bytes:
            self.rotate()
        return len(line)

    def rotate(self) -> None:
        self._fh.close()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        rotated = self.path.with_name(f"{self.path.stem}.{stamp}{self.path.suffix}")
        try:
            self.path.rename(rotated)
            with rotated.open("rb") as src, gzip.open(
                rotated.with_suffix(rotated.suffix + ".gz"), "wb", compresslevel=6
            ) as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            rotated.unlink()
            self.rotations += 1
        except OSError as exc:
            log.warning("rotation failed path=%s error=%s", self.path, exc)
        self._fh = self.path.open("a", encoding="utf-8", buffering=1)
        self._bytes = self.path.stat().st_size
        self._prune()

    def archives(self) -> list[Path]:
        pattern = f"{self.path.stem}.*{self.path.suffix}*"
        return sorted(p for p in self.path.parent.glob(pattern) if p != self.path)

    def total_bytes(self) -> int:
        total = self._bytes
        for archive in self.archives():
            try:
                total += archive.stat().st_size
            except OSError:
                continue
        return total

    def _prune(self) -> None:
        archives = self.archives()
        total = self.total_bytes()
        for archive in archives:
            if total <= self.max_total_bytes:
                break
            try:
                size = archive.stat().st_size
                archive.unlink()
            except OSError:
                continue
            total -= size
            self.pruned += 1
            log.warning("pruned archive=%s to hold byte budget", archive.name)

    def close(self) -> None:
        try:
            self._fh.close()
        except OSError:
            pass


class Collector:
    """Read-only poller. Holds no order state and imports no gateway."""

    def __init__(
        self,
        *,
        symbols: tuple[str, ...],
        sink: RotatingJsonl,
        poll_s: float,
        trade_poll_s: float,
        heartbeat_s: float,
        depth_levels: int,
        md: PublicFuturesMd | None = None,
    ) -> None:
        self.cfg = OrderflowConfig.from_env()
        if not self.cfg.enabled:
            raise RuntimeError("set KRAKEN_MM_ORDERFLOW_SHADOW=1 to run collector")
        if self.cfg.apply_paper:
            log.warning("apply-paper flag is ignored by collector; observations only")
        self.symbols = symbols
        self.sink = sink
        self.poll_s = max(0.1, poll_s)
        self.trade_poll_s = max(self.poll_s, trade_poll_s)
        self.heartbeat_s = max(10.0, heartbeat_s)
        self.depth_levels = max(1, depth_levels)
        self.md = md or PublicFuturesMd()
        self.trackers = {symbol: OrderflowTracker(self.cfg) for symbol in symbols}
        self._seen: dict[str, deque[tuple[float, float, float, str]]] = {
            symbol: deque(maxlen=DEDUP_TRADES_PER_SYMBOL) for symbol in symbols
        }
        self._seen_set: dict[str, set[tuple[float, float, float, str]]] = {
            symbol: set() for symbol in symbols
        }
        self._last_trade_poll = dict.fromkeys(symbols, 0.0)
        self.rows = 0
        self.errors = 0
        self.trades_seen = 0
        self.running = True

    def stop(self, *_: Any) -> None:
        self.running = False

    def _record_trade(self, symbol: str, key: tuple[float, float, float, str]) -> bool:
        """Bounded dedup: the ring evicts the oldest key as it drops out."""
        seen = self._seen_set[symbol]
        if key in seen:
            return False
        ring = self._seen[symbol]
        if len(ring) == ring.maxlen and ring:
            seen.discard(ring[0])
        ring.append(key)
        seen.add(key)
        return True

    def _poll_trades(self, symbol: str, now: float) -> list[list[Any]]:
        """Return newly seen prints so the tape is replayable for fill sims."""
        if now - self._last_trade_poll[symbol] < self.trade_poll_s:
            return []
        self._last_trade_poll[symbol] = now
        tracker = self.trackers[symbol]
        fresh: list[list[Any]] = []
        for trade in self.md.recent_trades(symbol):
            key = (trade.ts, trade.price, trade.size, trade.side)
            if not self._record_trade(symbol, key):
                continue
            tracker.push_trade(trade.ts, side=trade.side, size=trade.size)
            fresh.append([round(trade.ts, 6), trade.price, trade.size, trade.side])
        fresh.sort(key=lambda x: x[0])
        self.trades_seen += len(fresh)
        return fresh

    def _poll_symbol(self, symbol: str, cycle: float) -> None:
        payload = self.md._get("orderbook", {"symbol": symbol})
        book = payload.get("orderBook") or {}
        raw_bids, raw_asks = book.get("bids") or [], book.get("asks") or []
        tracker = self.trackers[symbol]
        features = tracker.push_book(cycle, raw_bids, raw_asks)
        fresh_trades = self._poll_trades(symbol, cycle)
        decision = tracker.evaluate(cycle)
        row = decision.as_dict()
        # ``features`` is already stored at top level; drop the nested copy.
        row.pop("features", None)
        self.sink.write(
            {
                "ts": round(cycle, 6),
                "iso": datetime.fromtimestamp(cycle, timezone.utc).isoformat(),
                "symbol": symbol,
                "server_time": payload.get("serverTime"),
                "bids": _top_levels(raw_bids, bid=True, cap=self.depth_levels),
                "asks": _top_levels(raw_asks, bid=False, cap=self.depth_levels),
                "n_bid_levels_raw": len(raw_bids),
                "n_ask_levels_raw": len(raw_asks),
                "new_trades": len(fresh_trades),
                # [ts, price, size, aggressor_side] — replayable tape.
                "trades": fresh_trades,
                "features": {
                    k: (round(v, 8) if isinstance(v, float) else v)
                    for k, v in dict(features).items()
                },
                "decision": row,
                "source": "kraken_futures_public_rest",
                "live_orders": False,
                "shadow": 1,
            }
        )
        self.rows += 1

    def run(self, duration_s: float = 0.0) -> int:
        started = time.time()
        last_heartbeat = started
        log.info(
            "collector start symbols=%s poll_s=%.2f trade_poll_s=%.2f depth=%d "
            "output=%s max_file_mb=%.0f max_total_mb=%.0f live_orders=0 apply_paper=%s",
            ",".join(self.symbols),
            self.poll_s,
            self.trade_poll_s,
            self.depth_levels,
            self.sink.path,
            self.sink.max_file_bytes / 1e6,
            self.sink.max_total_bytes / 1e6,
            self.cfg.apply_paper,
        )
        while self.running and (duration_s <= 0 or time.time() - started < duration_s):
            cycle = time.time()
            for symbol in self.symbols:
                if not self.running:
                    break
                try:
                    self._poll_symbol(symbol, time.time())
                except Exception as exc:  # noqa: BLE001
                    self.errors += 1
                    log.warning("collector poll failed symbol=%s error=%s", symbol, exc)
            now = time.time()
            if now - last_heartbeat >= self.heartbeat_s:
                last_heartbeat = now
                log.info(
                    "heartbeat rows=%d trades=%d errors=%d elapsed_s=%.0f "
                    "rows_per_s=%.2f current_mb=%.1f total_mb=%.1f rotations=%d pruned=%d",
                    self.rows,
                    self.trades_seen,
                    self.errors,
                    now - started,
                    self.rows / max(1e-9, now - started),
                    self.sink._bytes / 1e6,
                    self.sink.total_bytes() / 1e6,
                    self.sink.rotations,
                    self.sink.pruned,
                )
            sleep_for = self.poll_s - (time.time() - cycle)
            if sleep_for > 0:
                time.sleep(sleep_for)
        log.info(
            "collector stop rows=%d trades=%d errors=%d total_mb=%.1f",
            self.rows,
            self.trades_seen,
            self.errors,
            self.sink.total_bytes() / 1e6,
        )
        self.sink.close()
        return self.rows


def collect(
    *,
    symbols: tuple[str, ...],
    output: Path,
    poll_s: float,
    duration_s: float,
    trade_poll_s: float = 2.0,
    heartbeat_s: float = 300.0,
    depth_levels: int = DEFAULT_DEPTH_LEVELS,
    max_file_mb: float = DEFAULT_MAX_FILE_MB,
    max_total_mb: float = DEFAULT_MAX_TOTAL_MB,
    md: PublicFuturesMd | None = None,
) -> int:
    if not OrderflowConfig.from_env().enabled:
        raise RuntimeError("set KRAKEN_MM_ORDERFLOW_SHADOW=1 to run collector")
    sink = RotatingJsonl(
        output,
        max_file_bytes=int(max_file_mb * 1e6),
        max_total_bytes=int(max_total_mb * 1e6),
    )
    collector = Collector(
        symbols=symbols,
        sink=sink,
        poll_s=poll_s,
        trade_poll_s=trade_poll_s,
        heartbeat_s=heartbeat_s,
        depth_levels=depth_levels,
        md=md,
    )
    signal.signal(signal.SIGTERM, collector.stop)
    signal.signal(signal.SIGINT, collector.stop)
    return collector.run(duration_s=duration_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kraken order-flow shadow collector")
    parser.add_argument(
        "--symbols", default=_env_str("KRAKEN_MM_ORDERFLOW_SYMBOLS", DEFAULT_SYMBOLS)
    )
    parser.add_argument(
        "--output",
        default=_env_str(
            "KRAKEN_MM_ORDERFLOW_OUTPUT", "research/out/eth_orderflow_shadow.jsonl"
        ),
    )
    parser.add_argument(
        "--poll-s", type=float, default=_env_float("KRAKEN_MM_ORDERFLOW_POLL_S", 0.5)
    )
    parser.add_argument(
        "--trade-poll-s",
        type=float,
        default=_env_float("KRAKEN_MM_ORDERFLOW_TRADE_POLL_S", 2.0),
        help="trade-tape polling interval; decoupled to protect the book rate",
    )
    parser.add_argument(
        "--heartbeat-s",
        type=float,
        default=_env_float("KRAKEN_MM_ORDERFLOW_HEARTBEAT_S", 300.0),
    )
    parser.add_argument(
        "--depth-levels",
        type=int,
        default=_env_int("KRAKEN_MM_ORDERFLOW_DEPTH_LEVELS", DEFAULT_DEPTH_LEVELS),
    )
    parser.add_argument(
        "--max-file-mb",
        type=float,
        default=_env_float("KRAKEN_MM_ORDERFLOW_MAX_FILE_MB", DEFAULT_MAX_FILE_MB),
    )
    parser.add_argument(
        "--max-total-mb",
        type=float,
        default=_env_float("KRAKEN_MM_ORDERFLOW_MAX_TOTAL_MB", DEFAULT_MAX_TOTAL_MB),
    )
    parser.add_argument("--duration-s", type=float, default=0.0, help="0 runs continuously")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    # This executable has no gateway import or OE path. Refuse mixed live flags
    # anyway so operational intent is unambiguous.
    if live_enabled():
        raise RuntimeError("orderflow collector refuses KRAKEN_MM_LIVE* flags")
    symbols = tuple(x.strip() for x in args.symbols.split(",") if x.strip())
    if not symbols:
        raise RuntimeError("no symbols configured")
    n = collect(
        symbols=symbols,
        output=Path(args.output),
        poll_s=max(0.1, args.poll_s),
        duration_s=max(0.0, args.duration_s),
        trade_poll_s=args.trade_poll_s,
        heartbeat_s=args.heartbeat_s,
        depth_levels=args.depth_levels,
        max_file_mb=args.max_file_mb,
        max_total_mb=args.max_total_mb,
    )
    log.info("wrote %s snapshots to %s", n, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
