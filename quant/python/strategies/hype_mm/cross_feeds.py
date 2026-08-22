"""Signal-only cross-venue mids for HYPE paper fair (Kraken + Binance).

- Kraken: gateway RPC ``futures.tickers`` for ``PF_HYPEUSD`` (REST fallback).
  Does **not** attach to ``kraken_gateway_md`` SHM (owned by kraken-mm; no HYPE).
- Binance: lightweight USDM ``HYPEUSDT`` bookTicker WSS (own thread).
  Does **not** touch ``binance-md-cpp`` forceOrder SHM.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from hype_mm.fair_cross import FairCrossConfig

log = logging.getLogger("hype_mm.cross_feeds")

_KRAKEN_REST = "https://futures.kraken.com/derivatives/api/v3/tickers"
_BN_WS_TMPL = "wss://fstream.binance.com/ws/{symbol}@bookTicker"


def _default_kraken_gateway_url() -> str:
    env = os.environ.get("HYPE_MM_FAIR_KRAKEN_GATEWAY_URL", "").strip()
    if env:
        return env
    env = os.environ.get("KRAKEN_GATEWAY_URL", "").strip()
    if env:
        return env
    runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if runtime:
        return f"unix://{runtime}/kraken-gateway.sock"
    return f"unix:///run/user/{os.getuid()}/kraken-gateway.sock"


def _unix_path(url: str) -> str:
    u = url.strip()
    if u.startswith("unix://"):
        return u[len("unix://") :]
    if u.startswith("unix:"):
        return u[len("unix:") :]
    return u


@dataclass
class VenueMid:
    venue: str
    symbol: str
    mid: float
    bid: float | None = None
    ask: float | None = None
    ts_mono: float = 0.0
    source: str = ""


class _KrakenMidPoller:
    """Background poll of PF_HYPEUSD mid via gateway RPC / REST."""

    def __init__(self, cfg: FairCrossConfig) -> None:
        self.cfg = cfg
        self.symbol = cfg.kraken_symbol
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest: VenueMid | None = None
        self._n_ok = 0
        self._n_err = 0
        self._sock: socket.socket | None = None
        self._gw_url = _default_kraken_gateway_url()
        self._next_id = 1

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="hype-fair-kraken", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._close_sock()

    def latest(self, *, stale_ms: float) -> VenueMid | None:
        with self._lock:
            row = self._latest
        if row is None:
            return None
        if stale_ms > 0 and (time.monotonic() - row.ts_mono) * 1000.0 > stale_ms:
            return None
        return row

    def meta(self) -> dict[str, Any]:
        with self._lock:
            row = self._latest
            age = None if row is None else (time.monotonic() - row.ts_mono)
        return {
            "kraken_symbol": self.symbol,
            "kraken_ok": self._n_ok,
            "kraken_err": self._n_err,
            "kraken_age_s": age,
            "kraken_mid": None if row is None else row.mid,
            "kraken_source": None if row is None else row.source,
            "kraken_gateway": self._gw_url,
        }

    def _run(self) -> None:
        poll_s = max(0.05, float(self.cfg.kraken_poll_ms) / 1000.0)
        log.info(
            "kraken fair poller start symbol=%s poll_ms=%.0f gateway=%s",
            self.symbol,
            self.cfg.kraken_poll_ms,
            self._gw_url,
        )
        while not self._stop.is_set():
            try:
                mid = self._poll_once()
                if mid is not None:
                    with self._lock:
                        self._latest = mid
                    self._n_ok += 1
            except Exception as exc:  # noqa: BLE001
                self._n_err += 1
                if self._n_err <= 3 or self._n_err % 50 == 0:
                    log.warning("kraken fair poll failed: %s", exc)
                self._close_sock()
            self._stop.wait(poll_s)

    def _poll_once(self) -> VenueMid | None:
        row = self._poll_gateway()
        if row is not None:
            return row
        return self._poll_rest()

    def _poll_gateway(self) -> VenueMid | None:
        try:
            raw = self._rpc("futures.tickers", {"symbols": [self.symbol]})
        except OSError:
            return None
        if not isinstance(raw, dict):
            return None
        # symbol-keyed or nested
        entry = raw.get(self.symbol)
        if entry is None and isinstance(raw.get("result"), dict):
            entry = raw["result"].get(self.symbol)
        if not isinstance(entry, dict):
            # maybe list under tickers
            ticks = raw.get("tickers")
            if isinstance(ticks, list):
                for t in ticks:
                    if isinstance(t, dict) and str(t.get("symbol") or "") == self.symbol:
                        entry = t
                        break
        if not isinstance(entry, dict):
            return None
        bid = float(entry.get("bid") or 0.0)
        ask = float(entry.get("ask") or 0.0)
        mid = float(entry.get("mid") or 0.0)
        if mid <= 0 and bid > 0 and ask > 0:
            mid = 0.5 * (bid + ask)
        if mid <= 0:
            return None
        return VenueMid(
            venue="kraken",
            symbol=self.symbol,
            mid=mid,
            bid=bid if bid > 0 else None,
            ask=ask if ask > 0 else None,
            ts_mono=time.monotonic(),
            source="gateway_rpc",
        )

    def _poll_rest(self) -> VenueMid | None:
        url = f"{_KRAKEN_REST}?symbol={self.symbol}"
        req = urllib.request.Request(url, headers={"User-Agent": "hype_mm-fair/0.1"})
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            payload = json.loads(resp.read().decode())
        ticks = payload.get("tickers") or []
        for t in ticks:
            if not isinstance(t, dict):
                continue
            if str(t.get("symbol") or "") != self.symbol:
                continue
            bid = float(t.get("bid") or 0.0)
            ask = float(t.get("ask") or 0.0)
            mid = 0.5 * (bid + ask) if bid > 0 and ask > 0 else float(t.get("markPrice") or 0.0)
            if mid <= 0:
                return None
            return VenueMid(
                venue="kraken",
                symbol=self.symbol,
                mid=mid,
                bid=bid if bid > 0 else None,
                ask=ask if ask > 0 else None,
                ts_mono=time.monotonic(),
                source="rest",
            )
        return None

    def _rpc(self, method: str, params: dict[str, Any]) -> Any:
        path = _unix_path(self._gw_url)
        if self._sock is None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(2.0)
            s.connect(path)
            self._sock = s
        assert self._sock is not None
        req_id = self._next_id
        self._next_id += 1
        line = json.dumps(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        ) + "\n"
        self._sock.sendall(line.encode())
        buf = b""
        while b"\n" not in buf and len(buf) < 1_000_000:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise OSError("gateway closed")
            buf += chunk
        obj = json.loads(buf.split(b"\n", 1)[0].decode())
        if obj.get("error"):
            raise OSError(str(obj["error"]))
        return obj.get("result")

    def _close_sock(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class _BinanceBookTickerFeeder:
    """Background Binance USDM bookTicker → latest mid."""

    def __init__(self, cfg: FairCrossConfig) -> None:
        self.cfg = cfg
        self.symbol = cfg.bn_symbol.upper()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest: VenueMid | None = None
        self._n_msg = 0
        self._connected = False

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="hype-fair-bn", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def latest(self, *, stale_ms: float) -> VenueMid | None:
        with self._lock:
            row = self._latest
        if row is None:
            return None
        if stale_ms > 0 and (time.monotonic() - row.ts_mono) * 1000.0 > stale_ms:
            return None
        return row

    def meta(self) -> dict[str, Any]:
        with self._lock:
            row = self._latest
            age = None if row is None else (time.monotonic() - row.ts_mono)
        return {
            "bn_symbol": self.symbol,
            "bn_connected": self._connected,
            "bn_msgs": self._n_msg,
            "bn_age_s": age,
            "bn_mid": None if row is None else row.mid,
        }

    def _url(self) -> str:
        override = os.environ.get("HYPE_MM_FAIR_BN_WS_URL", "").strip()
        if override:
            return override
        return _BN_WS_TMPL.format(symbol=self.symbol.lower())

    def _run(self) -> None:
        try:
            import asyncio
            import websockets
        except ImportError as exc:
            log.error("binance fair feeder needs websockets: %s", exc)
            return

        async def _loop() -> None:
            backoff = 1.0
            while not self._stop.is_set():
                url = self._url()
                try:
                    async with websockets.connect(
                        url, ping_interval=20, ping_timeout=20, max_queue=256
                    ) as ws:
                        self._connected = True
                        backoff = 1.0
                        log.info("binance fair bookTicker connected url=%s", url)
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
                    if self._stop.is_set():
                        break
                    log.warning("binance fair reconnect in %.1fs: %s", backoff, exc)
                    await asyncio.sleep(backoff)
                    backoff = min(30.0, backoff * 1.5)
            self._connected = False

        asyncio.run(_loop())

    def _on_raw(self, raw: str | bytes) -> None:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        data = msg.get("data") if isinstance(msg.get("data"), dict) else msg
        if not isinstance(data, dict):
            return
        sym = str(data.get("s") or "").upper()
        if sym and sym != self.symbol:
            return
        try:
            bid = float(data.get("b") or 0.0)
            ask = float(data.get("a") or 0.0)
        except (TypeError, ValueError):
            return
        if bid <= 0 or ask <= 0:
            return
        mid = 0.5 * (bid + ask)
        self._n_msg += 1
        with self._lock:
            self._latest = VenueMid(
                venue="binance",
                symbol=self.symbol,
                mid=mid,
                bid=bid,
                ask=ask,
                ts_mono=time.monotonic(),
                source="bookTicker",
            )


class CrossVenueFeeds:
    """Owns Kraken + Binance signal threads for fair blend."""

    def __init__(self, cfg: FairCrossConfig | None = None) -> None:
        self.cfg = cfg or FairCrossConfig.from_env()
        self._kraken: _KrakenMidPoller | None = None
        self._bn: _BinanceBookTickerFeeder | None = None

    def start(self) -> None:
        if not self.cfg.enabled:
            return
        if self.cfg.use_kraken and self.cfg.w_kraken > 0.0:
            self._kraken = _KrakenMidPoller(self.cfg)
            self._kraken.start()
        if self.cfg.use_binance and self.cfg.w_bn > 0.0:
            self._bn = _BinanceBookTickerFeeder(self.cfg)
            self._bn.start()
        log.info(
            "cross fair feeds start kraken=%s bn=%s stale_ms=%.0f max_basis_bps=%.1f "
            "w_hl=%.2f w_kr=%.2f w_bn=%.2f",
            None if self._kraken is None else self.cfg.kraken_symbol,
            None if self._bn is None else self.cfg.bn_symbol,
            self.cfg.stale_ms,
            self.cfg.max_basis_skew_bps,
            self.cfg.w_hl,
            self.cfg.w_kraken,
            self.cfg.w_bn,
        )

    def stop(self) -> None:
        if self._kraken is not None:
            self._kraken.stop()
            self._kraken = None
        if self._bn is not None:
            self._bn.stop()
            self._bn = None

    def mids(self) -> tuple[float | None, float | None]:
        stale = float(self.cfg.stale_ms)
        kr = None if self._kraken is None else self._kraken.latest(stale_ms=stale)
        bn = None if self._bn is None else self._bn.latest(stale_ms=stale)
        return (
            None if kr is None else kr.mid,
            None if bn is None else bn.mid,
        )

    def meta(self) -> dict[str, Any]:
        out: dict[str, Any] = {"fair_cross": bool(self.cfg.enabled)}
        if self._kraken is not None:
            out.update(self._kraken.meta())
        if self._bn is not None:
            out.update(self._bn.meta())
        return out


__all__ = ["CrossVenueFeeds", "VenueMid"]
