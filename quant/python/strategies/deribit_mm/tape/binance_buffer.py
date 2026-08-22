"""Latest Binance USDM mid cache (one slot per symbol)."""

from __future__ import annotations

import threading
import time
from typing import Any

from deribit_mm.tape.models import BinanceMid

DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_STALE_S = 5.0


class BinanceMidBuffer:
    """Thread-safe latest-mid store for the tape bus."""

    def __init__(self, *, stale_s: float = DEFAULT_STALE_S) -> None:
        self.stale_s = float(stale_s)
        self._lock = threading.RLock()
        self._latest: dict[str, BinanceMid] = {}
        self._seq = 0
        self._n_push = 0
        self._ws_connected = False
        self._last_push_mono = 0.0

    @property
    def push_count(self) -> int:
        with self._lock:
            return self._n_push

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def set_ws_connected(self, ok: bool) -> None:
        with self._lock:
            self._ws_connected = bool(ok)

    def push(self, mid: BinanceMid) -> BinanceMid | None:
        if mid.mid <= 0.0 or not mid.symbol:
            return None
        with self._lock:
            self._seq += 1
            stored = BinanceMid(
                symbol=str(mid.symbol).upper(),
                ts=float(mid.ts) if mid.ts > 0 else time.time(),
                mid=float(mid.mid),
                bid=mid.bid,
                ask=mid.ask,
                bid_sz=mid.bid_sz,
                ask_sz=mid.ask_sz,
                ts_exch_ms=mid.ts_exch_ms,
                seq=self._seq,
            )
            self._latest[stored.symbol] = stored
            self._n_push += 1
            self._last_push_mono = time.monotonic()
            return stored

    def latest(
        self,
        symbol: str = DEFAULT_SYMBOL,
        *,
        max_age_s: float | None = None,
        now: float | None = None,
    ) -> BinanceMid | None:
        sym = str(symbol or DEFAULT_SYMBOL).upper()
        age_lim = self.stale_s if max_age_s is None else float(max_age_s)
        t_now = time.time() if now is None else float(now)
        with self._lock:
            row = self._latest.get(sym)
            if row is None:
                return None
            if age_lim > 0 and row.ts > 0 and (t_now - row.ts) > age_lim:
                return None
            return row

    def symbols(self) -> list[str]:
        with self._lock:
            return sorted(self._latest.keys())

    def meta(self) -> dict[str, Any]:
        with self._lock:
            age = None
            if self._last_push_mono > 0:
                age = time.monotonic() - self._last_push_mono
            latest_mids = {
                k: {"mid": v.mid, "ts": v.ts, "seq": v.seq}
                for k, v in self._latest.items()
            }
            return {
                "binance_ws_connected": self._ws_connected,
                "binance_push_count": self._n_push,
                "binance_seq": self._seq,
                "binance_symbols": sorted(self._latest.keys()),
                "binance_last_age_s": age,
                "binance_latest": latest_mids,
            }
