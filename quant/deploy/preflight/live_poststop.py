#!/usr/bin/env python3
"""Post-stop cancel-all verification: the symmetric counterpart to the gate.

The Aug 21 stop path talked to a gateway that was already gone, did not retry,
and never verified that nothing was left resting. Only the venue's
cancel-on-disconnect saved the book. This hook runs as ``ExecStopPost``, i.e.
strictly after the runner's own SIGTERM shutdown, so it never races the runner's
own CancelAll the way an ``ExecStop`` would.

It retries with backoff while the socket comes and goes, then reads the open
orders back and says out loud whether the book is actually clean.

Under systemd it always exits 0: a noisy stop must not trip ``Restart=`` or
block the next start. Use ``--strict`` for hand runs and tests when you want a
non-zero exit on residual orders.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

LOG_PREFIX = "live_poststop"


@dataclass(frozen=True)
class VenueAdapter:
    venue: str
    module: str
    url_envs: tuple[str, ...]
    default_url: str
    cancel_method: str
    open_orders_method: str
    disarm_method: str = ""


ADAPTERS: dict[str, VenueAdapter] = {
    "kraken": VenueAdapter(
        venue="kraken",
        module="kraken_mm.gateway.client",
        url_envs=("KRAKEN_GATEWAY_URL",),
        default_url="unix:///run/user/{uid}/kraken-gateway.sock",
        cancel_method="cancel_all_orders",
        open_orders_method="open_orders",
        disarm_method="disarm_deadman",
    ),
    "deribit": VenueAdapter(
        venue="deribit",
        module="deribit_mm.gateway.client",
        # Prefer the router socket so cancels are attributed to the strategy.
        url_envs=("DERIBIT_OE_ROUTER_URL", "DERIBIT_GATEWAY_URL"),
        default_url="unix:///tmp/deribit-gateway.sock",
        cancel_method="cancel_all",
        open_orders_method="open_orders",
    ),
}


def log(level: str, message: str) -> None:
    stream = sys.stderr if level in ("ERROR", "WARN") else sys.stdout
    print(f"{LOG_PREFIX}: {level} {message}", file=stream, flush=True)


def load_dotenv() -> None:
    path = Path.home() / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def resolve_url(adapter: VenueAdapter, override: str) -> str:
    if override:
        return override
    for key in adapter.url_envs:
        value = os.environ.get(key, "").strip()
        if value:
            return value
    return adapter.default_url.format(uid=os.getuid())


def _socket_path(url: str) -> str:
    return url[len("unix://") :] if url.startswith("unix://") else url


def _client(adapter: VenueAdapter, url: str):
    import importlib

    mod = importlib.import_module(adapter.module)
    return mod.GatewayClient(url, timeout=20.0)


def _count_open(orders: object) -> int:
    if isinstance(orders, list):
        return len(orders)
    if isinstance(orders, dict):
        for key in ("orders", "open_orders", "result"):
            inner = orders.get(key)
            if isinstance(inner, list):
                return len(inner)
    return -1


def run(
    adapter: VenueAdapter,
    *,
    url: str,
    attempts: int,
    backoff_s: float,
    strict: bool,
    disarm: bool = False,
) -> int:
    """Retry cancel-all, then verify the book. Returns a process exit code."""
    cancelled = False
    last_error = "not attempted"
    for attempt in range(1, attempts + 1):
        path = _socket_path(url)
        if url.startswith("unix://") and not Path(path).exists():
            last_error = f"socket {path} absent"
            log(
                "WARN",
                f"venue={adapter.venue} attempt={attempt}/{attempts} "
                f"{last_error} (gateway gone; waiting {backoff_s:.1f}s)",
            )
            time.sleep(backoff_s)
            continue
        client = None
        try:
            client = _client(adapter, url)
            if disarm and adapter.disarm_method:
                try:
                    getattr(client, adapter.disarm_method)()
                except Exception as e:  # deadman disarm is best effort
                    log("WARN", f"venue={adapter.venue} disarm failed: {e}")
            result = getattr(client, adapter.cancel_method)()
            cancelled = True
            log(
                "INFO",
                f"venue={adapter.venue} attempt={attempt}/{attempts} cancel_all ok "
                f"url={url} result={str(result)[:200]}",
            )
            break
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            log(
                "WARN",
                f"venue={adapter.venue} attempt={attempt}/{attempts} cancel_all "
                f"failed url={url}: {last_error}",
            )
            time.sleep(backoff_s)
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    if not cancelled:
        log(
            "ERROR",
            f"venue={adapter.venue} cancel_all NEVER SUCCEEDED after {attempts} "
            f"attempt(s): {last_error}. Resting orders are protected only by the "
            "venue cancel-on-disconnect / deadman. VERIFY THE BOOK BY HAND.",
        )
        return 1 if strict else 0

    # Verification pass: read the book back rather than trusting the cancel.
    residual = -1
    verify_error = ""
    for attempt in range(1, attempts + 1):
        client = None
        try:
            client = _client(adapter, url)
            residual = _count_open(getattr(client, adapter.open_orders_method)())
            break
        except Exception as e:
            verify_error = f"{type(e).__name__}: {e}"
            time.sleep(backoff_s)
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    if residual < 0:
        log(
            "ERROR",
            f"venue={adapter.venue} cancel_all succeeded but the book could NOT be "
            f"verified ({verify_error or 'unparseable open_orders response'}). "
            "Confirm zero resting orders by hand before the next start.",
        )
        return 1 if strict else 0
    if residual > 0:
        log(
            "ERROR",
            f"venue={adapter.venue} POST-STOP BOOK NOT CLEAN: {residual} order(s) "
            f"still resting after cancel_all on {url}. Cancel them by hand now.",
        )
        return 1 if strict else 0
    log("INFO", f"venue={adapter.venue} post-stop verified: 0 resting orders url={url}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="live_poststop",
        description="Retry cancel-all after a LIVE unit stops and verify the book.",
    )
    ap.add_argument("--venue", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--url", default="", help="override the gateway/router URL")
    ap.add_argument("--attempts", type=int, default=5)
    ap.add_argument("--backoff-s", type=float, default=1.5)
    ap.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero on failure (hand runs; NOT for ExecStopPost)",
    )
    ap.add_argument(
        "--disarm",
        action="store_true",
        help="also disarm the venue deadman. Off by default: cancel-on-disconnect "
        "is the net that saved the book on Aug 21 and must survive a crash-stop.",
    )
    args = ap.parse_args(argv)

    load_dotenv()
    root = os.environ.get("PREFLIGHT_PYTHON_ROOT", "/home/dev/dev/lab/quant/python/strategies")
    if root not in sys.path:
        sys.path.insert(0, root)

    adapter = ADAPTERS[args.venue]
    url = resolve_url(adapter, args.url.strip())
    return run(
        adapter,
        url=url,
        attempts=max(1, args.attempts),
        backoff_s=max(0.0, args.backoff_s),
        strict=args.strict,
        disarm=args.disarm,
    )


if __name__ == "__main__":
    raise SystemExit(main())
