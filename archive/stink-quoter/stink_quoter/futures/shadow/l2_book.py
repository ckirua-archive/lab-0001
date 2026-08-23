"""Local Binance UM L2 book from REST snapshot + depth diff stream.

Reconciles ``lastUpdateId`` / ``U``/``u``/``pu`` per Binance USD-M docs.
Not Vision sampled bands — true incremental depth.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import numpy as np

log = logging.getLogger("stink_quoter.futures.shadow.l2_book")

FAPI = "https://fapi.binance.com"
UA = "stink-quoter-shadow/0.1"


class SnapshotRateLimited(Exception):
    """Binance REST depth returned HTTP 429."""

    def __init__(self, symbol: str, retry_after_s: float = 5.0) -> None:
        self.symbol = symbol
        self.retry_after_s = float(retry_after_s)
        super().__init__(f"{symbol}: HTTP 429 retry_after={self.retry_after_s:.1f}s")


@dataclass
class LocalL2Book:
    symbol: str
    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)
    last_update_id: int = 0
    synced: bool = False
    snapshot_ts_ms: int = 0
    last_event_ts_ms: int = 0
    recv_ts_ms: int = 0
    gap_count: int = 0
    apply_count: int = 0
    resync_requested: bool = True
    _buf: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock)
    _last_gap_log_ts: float = 0.0

    def reset(self) -> None:
        with self._lock:
            self.bids.clear()
            self.asks.clear()
            self.last_update_id = 0
            self.synced = False
            self.resync_requested = True
            self._buf.clear()

    def buffer_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._buf.append(event)
            if len(self._buf) > 5_000:
                self._buf = self._buf[-2_000:]

    def load_snapshot(self, *, limit: int = 1000, timeout: float = 10.0) -> bool:
        """Fetch REST depth snapshot and catch up from the event buffer.

        Returns True when the book is synced after applying buffered diffs.
        Raises SnapshotRateLimited on HTTP 429 (caller must back off globally).
        """
        url = f"{FAPI}/fapi/v1/depth?symbol={self.symbol}&limit={int(limit)}"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if int(e.code) == 429:
                retry = 5.0
                try:
                    ra = e.headers.get("Retry-After") if e.headers else None
                    if ra is not None:
                        retry = max(1.0, float(ra))
                except (TypeError, ValueError):
                    pass
                raise SnapshotRateLimited(self.symbol, retry_after_s=retry) from e
            raise
        with self._lock:
            self.bids = {
                float(p): float(q) for p, q in (payload.get("bids") or []) if float(q) > 0
            }
            self.asks = {
                float(p): float(q) for p, q in (payload.get("asks") or []) if float(q) > 0
            }
            self.last_update_id = int(payload.get("lastUpdateId") or 0)
            self.snapshot_ts_ms = int(time.time() * 1000)
            self.synced = False
            # Drop events at or before the snapshot id.
            self._buf = [ev for ev in self._buf if int(ev.get("u") or 0) > self.last_update_id]
            ok = self._try_sync_locked()
            if ok:
                self.resync_requested = False
            elif not self._buf:
                # Snapshot is current; wait for the next depth event to straddle.
                self.resync_requested = False
            else:
                # Buffered stream already ahead of this snapshot — need a newer one.
                self.resync_requested = True
                self._log_gap_locked(
                    f"post-snapshot catch-up pending snap={self.last_update_id} "
                    f"buf={len(self._buf)}"
                )
            return ok

    def _apply_side(self, book: dict[float, float], levels: list[Any]) -> None:
        for row in levels or []:
            px = float(row[0])
            qty = float(row[1])
            if qty <= 0.0:
                book.pop(px, None)
            else:
                book[px] = qty

    def _log_gap_locked(self, msg: str) -> None:
        now = time.time()
        if now - self._last_gap_log_ts < 5.0:
            return
        self._last_gap_log_ts = now
        log.warning("L2 %s %s", self.symbol, msg)

    def _try_sync_locked(self) -> bool:
        if self.last_update_id <= 0:
            return False
        while self._buf:
            ev = self._buf[0]
            u = int(ev.get("u") or 0)
            U = int(ev.get("U") or 0)
            if u <= self.last_update_id:
                self._buf.pop(0)
                continue
            # First processed event must cover snapshot+1.
            if U <= self.last_update_id + 1 <= u:
                self._apply_event_locked(ev)
                self._buf.pop(0)
                self.synced = True
                self._drain_contiguous_locked()
                return True
            if U > self.last_update_id + 1:
                self.gap_count += 1
                self.synced = False
                self.resync_requested = True
                self._log_gap_locked(
                    f"gap before sync snap={self.last_update_id} U={U} u={u} buf={len(self._buf)}"
                )
                # Keep buffer; a fresher snapshot must be fetched.
                return False
            self._buf.pop(0)
        return False

    def _drain_contiguous_locked(self) -> None:
        while self._buf:
            nxt = self._buf[0]
            nu = int(nxt.get("u") or 0)
            nU = int(nxt.get("U") or 0)
            pu = nxt.get("pu")
            if nu <= self.last_update_id:
                self._buf.pop(0)
                continue
            if pu is not None and int(pu) != self.last_update_id:
                self.gap_count += 1
                self.synced = False
                self.resync_requested = True
                self._log_gap_locked(
                    f"pu gap last={self.last_update_id} pu={pu} — resync"
                )
                return
            if nU > self.last_update_id + 1 and pu is None:
                self.gap_count += 1
                self.synced = False
                self.resync_requested = True
                return
            self._apply_event_locked(nxt)
            self._buf.pop(0)

    def _apply_event_locked(self, ev: dict[str, Any]) -> None:
        self._apply_side(self.bids, ev.get("b") or [])
        self._apply_side(self.asks, ev.get("a") or [])
        self.last_update_id = int(ev.get("u") or self.last_update_id)
        self.last_event_ts_ms = int(ev.get("E") or 0)
        self.recv_ts_ms = int(ev.get("_recv_ms") or int(time.time() * 1000))
        self.apply_count += 1

    def on_depth_event(self, ev: dict[str, Any]) -> bool:
        """Apply or buffer a depth update. Returns True if book advanced while synced."""
        with self._lock:
            if not self.synced:
                self._buf.append(ev)
                if len(self._buf) > 5_000:
                    self._buf = self._buf[-2_000:]
                if self.last_update_id > 0:
                    if self._try_sync_locked():
                        self.resync_requested = False
                return self.synced
            u = int(ev.get("u") or 0)
            U = int(ev.get("U") or 0)
            pu = ev.get("pu")
            if pu is not None and int(pu) != self.last_update_id:
                self.gap_count += 1
                self.synced = False
                self.resync_requested = True
                self._buf = [ev]
                self._log_gap_locked(
                    f"sequence gap last={self.last_update_id} pu={pu}"
                )
                return False
            if u <= self.last_update_id:
                return False
            if U > self.last_update_id + 1 and pu is None:
                self.gap_count += 1
                self.synced = False
                self.resync_requested = True
                self._buf = [ev]
                return False
            self._apply_event_locked(ev)
            return True

    def top(self, n: int = 20) -> dict[str, Any]:
        with self._lock:
            bids = sorted(self.bids.items(), key=lambda x: -x[0])[:n]
            asks = sorted(self.asks.items(), key=lambda x: x[0])[:n]
            best_bid = bids[0][0] if bids else float("nan")
            best_ask = asks[0][0] if asks else float("nan")
            mid = (
                0.5 * (best_bid + best_ask)
                if np.isfinite(best_bid) and np.isfinite(best_ask)
                else float("nan")
            )
            return {
                "symbol": self.symbol,
                "synced": self.synced,
                "last_update_id": self.last_update_id,
                "best_bid": best_bid,
                "best_ask": best_ask,
                "mid": mid,
                "bids": [[p, q] for p, q in bids],
                "asks": [[p, q] for p, q in asks],
                "gap_count": self.gap_count,
                "apply_count": self.apply_count,
                "resync_requested": self.resync_requested,
                "buf_len": len(self._buf),
                "last_event_ts_ms": self.last_event_ts_ms,
                "recv_ts_ms": self.recv_ts_ms,
                "latency_ms": (
                    self.recv_ts_ms - self.last_event_ts_ms
                    if self.recv_ts_ms and self.last_event_ts_ms
                    else None
                ),
            }

    def band_depths_pct(
        self, bands_pct: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0)
    ) -> dict[str, Any]:
        """Cumulative notional inside ±pct of mid (live L2 analogue of Vision bands)."""
        top = self.top(n=200)
        mid = float(top["mid"])
        if not (np.isfinite(mid) and mid > 0 and top["synced"]):
            return {"valid": False, "mid": mid}
        bid_depth: list[float] = []
        ask_depth: list[float] = []
        bid_notional: list[float] = []
        ask_notional: list[float] = []
        with self._lock:
            for pct in bands_pct:
                lo = mid * (1.0 - pct / 100.0)
                hi = mid * (1.0 + pct / 100.0)
                b_qty = sum(q for p, q in self.bids.items() if lo <= p <= mid)
                a_qty = sum(q for p, q in self.asks.items() if mid <= p <= hi)
                b_not = sum(p * q for p, q in self.bids.items() if lo <= p <= mid)
                a_not = sum(p * q for p, q in self.asks.items() if mid <= p <= hi)
                bid_depth.append(float(b_qty))
                ask_depth.append(float(a_qty))
                bid_notional.append(float(b_not))
                ask_notional.append(float(a_not))
        return {
            "valid": True,
            "mid": mid,
            "bands_pct": list(bands_pct),
            "bid_depth": bid_depth,
            "ask_depth": ask_depth,
            "bid_notional": bid_notional,
            "ask_notional": ask_notional,
            "timestamp_ms": int(top["last_event_ts_ms"] or top["recv_ts_ms"] or 0),
        }
