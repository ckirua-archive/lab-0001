"""Tape service process: public trades WS + Binance mid + Unix JSON-RPC bus."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import threading
import time

from deribit_mm.tape.binance_buffer import BinanceMidBuffer
from deribit_mm.tape.binance_ws import BinanceBookTickerFeeder
from deribit_mm.tape.buffer import PrintBuffer
from deribit_mm.tape.bus import TapeBusServer, default_tape_url
from deribit_mm.tape.ws import PublicTradesFeeder

log = logging.getLogger("deribit_mm.tape.service")


def _setup_logging() -> None:
    level = os.environ.get("DERIBIT_MM_TAPE_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _binance_enabled() -> bool:
    raw = os.environ.get("DERIBIT_MM_BINANCE_MID", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def run_service() -> None:
    """Blocking entry: Deribit trades WS + optional Binance bookTicker + bus."""
    _setup_logging()
    url = default_tape_url()
    buf = PrintBuffer()
    feeder = PublicTradesFeeder(buf)
    bn_buf: BinanceMidBuffer | None = None
    bn_feeder: BinanceBookTickerFeeder | None = None
    if _binance_enabled():
        stale = float(os.environ.get("DERIBIT_MM_BINANCE_STALE_S", "5") or 5)
        bn_buf = BinanceMidBuffer(stale_s=stale)
        bn_feeder = BinanceBookTickerFeeder(bn_buf)
    else:
        log.info("Binance mid feed disabled (DERIBIT_MM_BINANCE_MID=0)")

    def _meta():
        out = feeder.meta()
        if bn_feeder is not None:
            out.update(bn_feeder.meta())
        elif bn_buf is not None:
            out.update(bn_buf.meta())
        return out

    bus = TapeBusServer(buf, url=url, meta=_meta, binance_buffer=bn_buf)

    stop = threading.Event()

    def _on_signal(signum: int, _frame: object) -> None:
        log.info("signal %s — stopping tape", signum)
        stop.set()
        feeder.request_stop()
        if bn_feeder is not None:
            bn_feeder.request_stop()
        bus.stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    def _ws_thread() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(feeder.run_forever())
        finally:
            loop.close()

    def _bn_thread() -> None:
        assert bn_feeder is not None
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(bn_feeder.run_forever())
        finally:
            loop.close()

    t_ws = threading.Thread(target=_ws_thread, name="tape-ws", daemon=True)
    t_ws.start()
    t_bn = None
    if bn_feeder is not None:
        t_bn = threading.Thread(target=_bn_thread, name="tape-binance", daemon=True)
        t_bn.start()

    # Wait briefly for first WS connect before advertising bus (best-effort).
    deadline = time.monotonic() + 15.0
    while not feeder.connected and time.monotonic() < deadline and not stop.is_set():
        time.sleep(0.1)

    bus.bind()
    log.info(
        "deribit-mm-tape starting url=%s use_prod=%s window_s=%.1f binance=%s",
        url,
        os.environ.get("DERIBIT_USE_PROD", "0"),
        buf.window_s,
        "on" if bn_feeder is not None else "off",
    )

    t_bus = threading.Thread(target=bus.serve_forever, name="tape-bus", daemon=True)
    t_bus.start()

    last_log = 0.0
    while not stop.is_set():
        time.sleep(0.5)
        now = time.monotonic()
        if now - last_log >= 30.0:
            last_log = now
            meta = _meta()
            bn_mid = None
            if bn_buf is not None:
                row = bn_buf.latest("BTCUSDT", max_age_s=1e9)
                bn_mid = row.mid if row is not None else None
            log.info(
                "tape heartbeat ws_connected=%s push_count=%d seq=%d "
                "instruments=%d last_print_age_s=%s binance_ws=%s binance_mid=%s",
                meta.get("ws_connected"),
                buf.push_count,
                buf.seq,
                len(buf.instruments()),
                meta.get("last_print_age_s"),
                meta.get("binance_ws_connected"),
                bn_mid,
            )

    feeder.request_stop()
    if bn_feeder is not None:
        bn_feeder.request_stop()
    bus.stop()
    t_ws.join(timeout=5.0)
    if t_bn is not None:
        t_bn.join(timeout=5.0)
    log.info("deribit-mm-tape stopped")


def main() -> None:
    run_service()


if __name__ == "__main__":
    main()
