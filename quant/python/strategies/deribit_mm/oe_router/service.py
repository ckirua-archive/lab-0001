"""deribit-oe-router process entry."""

from __future__ import annotations

import logging
import os
import signal
import threading

from deribit_mm.oe_router.config import OeRouterConfig
from deribit_mm.oe_router.server import OeRouterServer

log = logging.getLogger("deribit_mm.oe_router.service")


def _setup_logging() -> None:
    level = os.environ.get("DERIBIT_OE_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def run_service() -> None:
    _setup_logging()
    cfg = OeRouterConfig.from_env()
    server = OeRouterServer(cfg)
    stop = threading.Event()

    def _on_signal(signum: int, _frame: object) -> None:
        log.info("signal %s — stopping oe-router", signum)
        stop.set()
        server.stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    log.info(
        "deribit-oe-router starting listen=%s upstream=%s kill=%s "
        "rate=%d/%.3fs max_net=%.6g force_dry=%s shm=%s",
        cfg.listen_url,
        cfg.upstream_url,
        cfg.kill,
        cfg.rate_limit_n,
        cfg.rate_limit_window_s,
        cfg.max_net_delta_btc,
        cfg.force_dry_run,
        cfg.shm_intent,
    )
    server.bind()
    t = threading.Thread(target=server.serve_forever, name="oe-router", daemon=True)
    t.start()
    while not stop.is_set():
        stop.wait(0.5)
    server.stop()
    t.join(timeout=5.0)
    log.info("deribit-oe-router stopped")


def main() -> None:
    run_service()


if __name__ == "__main__":
    main()
