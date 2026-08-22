"""Binance USDM bookTicker feeder → BinanceMidBuffer."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any

from deribit_mm.tape.binance_buffer import DEFAULT_SYMBOL, BinanceMidBuffer
from deribit_mm.tape.models import BinanceMid

log = logging.getLogger("deribit_mm.tape.binance_ws")

DEFAULT_WS = "wss://fstream.binance.com/ws/{symbol}@bookTicker"


def _env_symbols() -> list[str]:
    raw = os.environ.get("DERIBIT_MM_BINANCE_SYMBOLS", "").strip()
    if not raw:
        return [DEFAULT_SYMBOL]
    out: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        s = part.strip().upper()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out or [DEFAULT_SYMBOL]


def parse_book_ticker(msg: dict[str, Any], *, recv_ts: float | None = None) -> BinanceMid | None:
    """Map a Binance bookTicker payload to ``BinanceMid``."""
    try:
        # Combined stream wraps as {"stream": "...", "data": {...}}
        data = msg.get("data") if isinstance(msg.get("data"), dict) else msg
        if not isinstance(data, dict):
            return None
        symbol = str(data.get("s") or data.get("symbol") or "").upper()
        bid = data.get("b", data.get("bidPrice"))
        ask = data.get("a", data.get("askPrice"))
        if not symbol or bid is None or ask is None:
            return None
        b, a = float(bid), float(ask)
        if not (b > 0.0 and a > 0.0):
            return None
        bid_sz = data.get("B", data.get("bidQty"))
        ask_sz = data.get("A", data.get("askQty"))
        exch = data.get("E", data.get("T"))
        ts_exch_ms = int(exch) if exch is not None else None
        ts = float(recv_ts) if recv_ts is not None else time.time()
        if ts_exch_ms is not None and recv_ts is None:
            ts = ts_exch_ms / 1000.0
        return BinanceMid(
            symbol=symbol,
            ts=ts,
            mid=0.5 * (b + a),
            bid=b,
            ask=a,
            bid_sz=float(bid_sz) if bid_sz is not None else None,
            ask_sz=float(ask_sz) if ask_sz is not None else None,
            ts_exch_ms=ts_exch_ms,
        )
    except (TypeError, ValueError):
        return None


class BinanceBookTickerFeeder:
    """Async Binance USDM bookTicker → mid buffer (dedicated thread/loop)."""

    def __init__(
        self,
        buffer: BinanceMidBuffer,
        *,
        symbols: list[str] | None = None,
    ) -> None:
        self.buffer = buffer
        self.symbols = [s.upper() for s in (symbols or _env_symbols())]
        self._stop = asyncio.Event()
        self._connected = False
        self._n_msg = 0
        self._last_push_mono = 0.0

    @property
    def connected(self) -> bool:
        return self._connected

    def meta(self) -> dict[str, Any]:
        age = None
        if self._last_push_mono > 0:
            age = time.monotonic() - self._last_push_mono
        return {
            "binance_ws_connected": self._connected,
            "binance_ws_url": self._url(),
            "binance_symbols": list(self.symbols),
            "binance_ws_msgs": self._n_msg,
            "binance_last_age_s": age,
            **self.buffer.meta(),
        }

    def request_stop(self) -> None:
        self._stop.set()

    def _url(self) -> str:
        override = os.environ.get("DERIBIT_MM_BINANCE_WS_URL", "").strip()
        if override:
            return override
        if len(self.symbols) == 1:
            return DEFAULT_WS.format(symbol=self.symbols[0].lower())
        streams = "/".join(f"{s.lower()}@bookTicker" for s in self.symbols)
        return f"wss://fstream.binance.com/stream?streams={streams}"

    async def run_forever(self) -> None:
        try:
            import websockets
        except ImportError as exc:
            raise RuntimeError(
                "websockets package required: pip install websockets"
            ) from exc

        backoff = 1.0
        while not self._stop.is_set():
            url = self._url()
            try:
                async with websockets.connect(
                    url,
                    ping_interval=20,
                    ping_timeout=20,
                    max_queue=1024,
                ) as ws:
                    self._connected = True
                    self.buffer.set_ws_connected(True)
                    backoff = 1.0
                    log.info("binance bookTicker connected url=%s", url)
                    while not self._stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
                        except asyncio.TimeoutError:
                            continue
                        self._on_raw(raw)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._connected = False
                self.buffer.set_ws_connected(False)
                if self._stop.is_set():
                    break
                log.warning("binance bookTicker reconnect in %.1fs: %s", backoff, exc)
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(30.0, backoff * 1.5)
        self._connected = False
        self.buffer.set_ws_connected(False)

    def _on_raw(self, raw: str | bytes) -> None:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict):
            return
        self._n_msg += 1
        mid = parse_book_ticker(msg, recv_ts=time.time())
        if mid is None:
            return
        if mid.symbol not in self.symbols and self.symbols:
            # Allow if symbol list empty / wildcard — otherwise filter.
            if self.symbols and mid.symbol not in set(self.symbols):
                return
        stored = self.buffer.push(mid)
        if stored is not None:
            self._last_push_mono = time.monotonic()
