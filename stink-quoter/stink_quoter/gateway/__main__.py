"""Run the shared exchange gateway.

    python -m stink_quoter.gateway
    STINK_GATEWAY_URL=unix:///tmp/stink-gw.sock python -m stink_quoter.gateway
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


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


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(description="Stink-quoter shared exchange gateway")
    p.add_argument(
        "--url",
        default=None,
        help="unix:///path.sock or tcp://127.0.0.1:18765 (default STINK_GATEWAY_URL)",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--log-file", default=None)
    args = p.parse_args(argv)

    level = logging.DEBUG if args.verbose else logging.INFO
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if args.log_file:
        path = Path(args.log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )

    from stink_quoter.gateway.rpc import default_gateway_url
    from stink_quoter.gateway.server import GatewayServer, install_signal_handlers

    url = args.url or default_gateway_url()
    # Ensure child strategies can discover the same URL if only --url was passed
    os.environ.setdefault("STINK_GATEWAY_URL", url)

    server = GatewayServer(url)
    install_signal_handlers(server)
    logging.getLogger("stink_quoter.gateway").info("starting gateway url=%s", url)
    try:
        server.bind()
        server.serve_forever()
    except KeyboardInterrupt:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
