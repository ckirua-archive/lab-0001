"""Read-only PF_XBTUSD liquidity-anchor shadow telemetry.

This process has no gateway or order client. It consumes only Kraken public
REST market data and records hypothetical outcomes; it cannot place, edit, or
cancel orders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import signal
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from kraken_mm.sim.public_md import PublicFuturesMd, PublicTrade
from kraken_mm.strategy.liquidity_anchors import (
    AnchorConfig,
    AnchorLevel,
    TradePoint,
    compute_liquidity_anchors,
)

log = logging.getLogger("kraken_mm.shadow_liquidity_anchors")

MODEL_VERSION = "composite-side-v1"
VENUE = "kraken_futures"
DEFAULT_SYMBOL = "PF_XBTUSD"
TOUCH_HORIZONS_S = (60, 300, 1800)
MARKOUT_HORIZONS_S = (1, 5, 30)
MUTATING_RPC_METHODS: tuple[str, ...] = ()


def shadow_anchor_config() -> AnchorConfig:
    """The production shadow contract: composite-only and no fallback."""
    cfg = AnchorConfig(
        enabled=True,
        mode="composite",
        lookback_s=6 * 3600.0,
        max_data_age_s=120.0,
        min_trades=120,
        bin_bps=5.0,
        min_depth_bps=20.0,
        max_depth_bps=300.0,
        max_levels_per_side=2,
        fallback_bps=(),
    )
    assert not cfg.fallback_bps
    return cfg


@dataclass
class Candidate:
    candidate_id: str
    created_ts: float
    side: str
    price: float
    source: str
    score: float
    touched_ts: float | None = None
    filled_ts: float | None = None
    fill_price: float | None = None
    markouts: dict[int, float] = field(default_factory=dict)
    finalized: bool = False


class JsonlTelemetry:
    def __init__(self, path: Path) -> None:
        self.path = path.expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8", buffering=1)

    def emit(self, event: str, ts: float, **fields: Any) -> None:
        row = {
            "ts": datetime.fromtimestamp(ts, timezone.utc).isoformat(),
            "ts_epoch": round(ts, 6),
            "event": event,
            "shadow": 1,
            "venue": VENUE,
            "instrument": DEFAULT_SYMBOL,
            "model_version": MODEL_VERSION,
            **fields,
        }
        line = json.dumps(row, separators=(",", ":"), sort_keys=True, allow_nan=False)
        self._file.write(line + "\n")
        log.info("%s", line)

    def close(self) -> None:
        self._file.close()


class OutcomeTracker:
    def __init__(self, telemetry: JsonlTelemetry, *, tick_size: float = 1.0) -> None:
        self.telemetry = telemetry
        self.tick_size = tick_size
        self.active: dict[str, Candidate] = {}
        self.counts: Counter[str] = Counter()
        self.markout_sums: Counter[str] = Counter()
        self._last_fill_event_ts: float | None = None

    def add(self, candidate: Candidate, *, mid: float) -> None:
        self.active[candidate.candidate_id] = candidate
        self.counts["candidates"] += 1
        self.counts[f"candidates_{candidate.side}"] += 1
        self.telemetry.emit(
            "candidate",
            candidate.created_ts,
            candidate_id=candidate.candidate_id,
            mid=mid,
            side=candidate.side,
            anchor_price=candidate.price,
            source=candidate.source,
            composite_score=round(candidate.score, 6),
        )

    def observe_trades(self, trades: Iterable[PublicTrade]) -> None:
        for trade in trades:
            for candidate in tuple(self.active.values()):
                if trade.ts <= candidate.created_ts or trade.ts > candidate.created_ts + 1800:
                    continue
                touched = (
                    trade.price <= candidate.price
                    if candidate.side == "buy"
                    else trade.price >= candidate.price
                )
                if touched and candidate.touched_ts is None:
                    candidate.touched_ts = trade.ts
                    latency = trade.ts - candidate.created_ts
                    self.counts["touched"] += 1
                    for horizon in TOUCH_HORIZONS_S:
                        if latency <= horizon:
                            self.counts[f"touched_{horizon}s"] += 1
                    self.telemetry.emit(
                        "touch",
                        trade.ts,
                        candidate_id=candidate.candidate_id,
                        side=candidate.side,
                        anchor_price=candidate.price,
                        touch_price=trade.price,
                        touch_latency_s=round(latency, 6),
                    )
                fills = (
                    candidate.side == "buy"
                    and trade.side == "sell"
                    and trade.price <= candidate.price - self.tick_size
                ) or (
                    candidate.side == "sell"
                    and trade.side == "buy"
                    and trade.price >= candidate.price + self.tick_size
                )
                if fills and candidate.filled_ts is None:
                    candidate.filled_ts = trade.ts
                    candidate.fill_price = candidate.price
                    self.counts["hypothetical_fills"] += 1
                    if (
                        self._last_fill_event_ts is None
                        or trade.ts - self._last_fill_event_ts > 60.0
                    ):
                        self.counts["independent_fill_events"] += 1
                    self._last_fill_event_ts = trade.ts
                    self.telemetry.emit(
                        "hypothetical_fill",
                        trade.ts,
                        candidate_id=candidate.candidate_id,
                        side=candidate.side,
                        anchor_price=candidate.price,
                        trade_price=trade.price,
                        rule="aggressor_side_plus_one_tick_through",
                    )

    def observe_mid(self, now: float, mid: float) -> None:
        for candidate in tuple(self.active.values()):
            if candidate.filled_ts is not None and candidate.fill_price is not None:
                for horizon in MARKOUT_HORIZONS_S:
                    if horizon in candidate.markouts or now < candidate.filled_ts + horizon:
                        continue
                    sign = 1.0 if candidate.side == "buy" else -1.0
                    bps = sign * (mid - candidate.fill_price) / candidate.fill_price * 1e4
                    candidate.markouts[horizon] = bps
                    self.counts[f"markout_{horizon}s_n"] += 1
                    self.markout_sums[f"markout_{horizon}s_sum_bps"] += bps
                    self.telemetry.emit(
                        "markout",
                        now,
                        candidate_id=candidate.candidate_id,
                        side=candidate.side,
                        horizon_s=horizon,
                        anchor_price=candidate.fill_price,
                        mark_mid=mid,
                        markout_bps=round(bps, 6),
                        post_fee_markout_bps=round(bps - 2.0, 6),
                    )
            if now >= candidate.created_ts + 1800 and not candidate.finalized:
                candidate.finalized = True
                self.counts["finalized"] += 1
                self.telemetry.emit(
                    "candidate_final",
                    now,
                    candidate_id=candidate.candidate_id,
                    side=candidate.side,
                    touched=bool(candidate.touched_ts),
                    hypothetical_fill=bool(candidate.filled_ts),
                    touch_latency_s=(
                        round(candidate.touched_ts - candidate.created_ts, 6)
                        if candidate.touched_ts is not None
                        else None
                    ),
                    markouts_bps={str(k): round(v, 6) for k, v in candidate.markouts.items()},
                )
                del self.active[candidate.candidate_id]

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.counts)
        out["active_candidates"] = len(self.active)
        for horizon in MARKOUT_HORIZONS_S:
            n = self.counts[f"markout_{horizon}s_n"]
            total = self.markout_sums[f"markout_{horizon}s_sum_bps"]
            out[f"mean_markout_{horizon}s_bps"] = round(total / n, 6) if n else None
            out[f"mean_post_fee_markout_{horizon}s_bps"] = (
                round(total / n - 2.0, 6) if n else None
            )
        return out


def _source(level: AnchorLevel) -> str:
    if level.kind.startswith("hvn"):
        return "hvn_edge"
    return "gap_edge"


def _candidate_id(now: float, side: str, level: AnchorLevel) -> str:
    raw = f"{MODEL_VERSION}|{now:.6f}|{side}|{level.price:.8f}|{level.kind}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


def backfill_trades(
    md: PublicFuturesMd, symbol: str, *, max_pages: int, lookback_s: float
) -> list[PublicTrade]:
    """Page public history backward for a bounded causal warmup."""
    seen: dict[tuple[float, float, float, str], PublicTrade] = {}
    cursor: str | None = None
    cutoff = time.time() - lookback_s
    for _ in range(max(1, max_pages)):
        page = md.recent_trades(symbol, last_time=cursor)
        if not page:
            break
        before = len(seen)
        for trade in page:
            if trade.price > 0 and trade.size > 0:
                seen[(trade.ts, trade.price, trade.size, trade.side)] = trade
        oldest = min(t.ts for t in page)
        if oldest <= cutoff or len(seen) == before:
            break
        cursor = _iso(oldest)
        time.sleep(0.04)
    return sorted((t for t in seen.values() if t.ts >= cutoff), key=lambda t: t.ts)


class ShadowWorker:
    def __init__(
        self,
        *,
        symbol: str,
        output: Path,
        poll_s: float = 2.0,
        quote_s: float = 30.0,
        summary_s: float = 60.0,
        backfill_pages: int = 120,
        md: PublicFuturesMd | None = None,
    ) -> None:
        if symbol != DEFAULT_SYMBOL:
            raise ValueError("shadow worker is safety-locked to PF_XBTUSD")
        if os.environ.get("KRAKEN_MM_LIVE_ORDERS", "0").lower() not in ("", "0", "false", "no", "off"):
            raise RuntimeError("refusing to start: KRAKEN_MM_LIVE_ORDERS must be 0")
        self.symbol = symbol
        self.poll_s = max(0.25, poll_s)
        self.quote_s = max(1.0, quote_s)
        self.summary_s = max(5.0, summary_s)
        self.backfill_pages = backfill_pages
        self.md = md or PublicFuturesMd()
        self.telemetry = JsonlTelemetry(output)
        self.tracker = OutcomeTracker(self.telemetry)
        self.trades: deque[PublicTrade] = deque()
        self._trade_keys: set[tuple[float, float, float, str]] = set()
        self.running = True

    def stop(self, *_: Any) -> None:
        self.running = False

    def _ingest(self, trades: Iterable[PublicTrade]) -> list[PublicTrade]:
        new: list[PublicTrade] = []
        for trade in sorted(trades, key=lambda t: t.ts):
            key = (trade.ts, trade.price, trade.size, trade.side)
            if key in self._trade_keys:
                continue
            self._trade_keys.add(key)
            self.trades.append(trade)
            new.append(trade)
        cutoff = time.time() - 6 * 3600.0
        while self.trades and self.trades[0].ts < cutoff:
            old = self.trades.popleft()
            self._trade_keys.discard((old.ts, old.price, old.size, old.side))
        return new

    def run(self) -> None:
        warmup = backfill_trades(
            self.md,
            self.symbol,
            max_pages=self.backfill_pages,
            lookback_s=6 * 3600.0,
        )
        self._ingest(warmup)
        self.telemetry.emit(
            "startup",
            time.time(),
            live_orders=0,
            order_capability=False,
            public_market_data_only=True,
            warmup_trades=len(self.trades),
            fallback_bps=[],
        )
        last_quote = 0.0
        last_summary = 0.0
        last_ohlc = 0.0
        while self.running:
            started = time.time()
            try:
                new_trades = self._ingest(self.md.recent_trades(self.symbol))
                ticker = self.md.tickers([self.symbol]).get(self.symbol)
                book = self.md.bbo_from_orderbook(self.symbol)
                if ticker is None:
                    raise RuntimeError("PF_XBTUSD ticker missing")
                now = time.time()
                mid = book.mid if book is not None else ticker.mid
                self.tracker.observe_trades(new_trades)
                self.tracker.observe_mid(now, mid)
                if now - last_quote >= self.quote_s:
                    self._emit_anchors(now, mid, book, ticker)
                    last_quote = now
                if now - last_ohlc >= 60.0:
                    candles = self.md.recent_ohlc(self.symbol)
                    latest = candles[-1]["ts"] if candles else None
                    self.telemetry.emit(
                        "market_data",
                        now,
                        mid=mid,
                        bid=(book.bid if book else ticker.bid),
                        ask=(book.ask if book else ticker.ask),
                        new_trades=len(new_trades),
                        cached_trades=len(self.trades),
                        ohlc_count=len(candles),
                        ohlc_latest_age_s=(round(now - latest, 3) if latest else None),
                    )
                    last_ohlc = now
                if now - last_summary >= self.summary_s:
                    self.telemetry.emit("summary", now, **self.tracker.summary())
                    last_summary = now
            except Exception as exc:  # pylint: disable=broad-exception-caught
                self.telemetry.emit("error", time.time(), error=type(exc).__name__, detail=str(exc))
            time.sleep(max(0.0, self.poll_s - (time.time() - started)))
        self.telemetry.emit("shutdown", time.time(), **self.tracker.summary())
        self.telemetry.close()

    def _emit_anchors(self, now: float, mid: float, book: Any, ticker: Any) -> None:
        points = [TradePoint(t.ts, t.price, t.size, t.side) for t in self.trades]
        result = compute_liquidity_anchors(
            points,
            mid=mid,
            asof_ts=now,
            tick_size=self.tracker.tick_size,
            config=shadow_anchor_config(),
        )
        data_age = now - result.last_trade_ts if result.last_trade_ts is not None else None
        levels_by_side = {"buy": result.bids, "sell": result.asks}
        for side, levels in levels_by_side.items():
            if not levels:
                reason = result.reason if not result.trusted else f"no_{side}_anchor"
                self.telemetry.emit(
                    "no_anchor",
                    now,
                    mid=mid,
                    side=side,
                    reason=reason,
                    data_age_s=round(data_age, 3) if data_age is not None else None,
                    n_trades=result.n_trades,
                    fallback_used=False,
                )
                continue
            for level in levels:
                candidate = Candidate(
                    candidate_id=_candidate_id(now, side, level),
                    created_ts=now,
                    side=side,
                    price=level.price,
                    source=_source(level),
                    score=level.score,
                )
                self.tracker.add(candidate, mid=mid)
                self.telemetry.emit(
                    "anchor",
                    now,
                    candidate_id=candidate.candidate_id,
                    mid=mid,
                    side=side,
                    anchor_price=level.price,
                    anchor_distance_bps=round(level.distance_bps, 6),
                    source=candidate.source,
                    source_detail=level.kind,
                    composite_score=round(level.score, 6),
                    confidence=round(level.volume_percentile, 6),
                    meaningful=level.meaningful,
                    data_age_s=round(data_age, 3) if data_age is not None else None,
                    book_bid=(book.bid if book else ticker.bid),
                    book_ask=(book.ask if book else ticker.ask),
                    fallback_used=False,
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "research"
        / "kraken_liquidity_anchors_shadow.jsonl",
    )
    parser.add_argument("--poll-s", type=float, default=2.0)
    parser.add_argument("--quote-s", type=float, default=30.0)
    parser.add_argument("--summary-s", type=float, default=60.0)
    parser.add_argument("--backfill-pages", type=int, default=120)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    worker = ShadowWorker(
        symbol=args.symbol,
        output=args.output,
        poll_s=args.poll_s,
        quote_s=args.quote_s,
        summary_s=args.summary_s,
        backfill_pages=args.backfill_pages,
    )
    signal.signal(signal.SIGTERM, worker.stop)
    signal.signal(signal.SIGINT, worker.stop)
    worker.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
