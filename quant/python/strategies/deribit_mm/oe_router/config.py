"""Environment knobs for ``deribit-oe-router``."""

from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_ROUTER_URL = "unix:///tmp/deribit-oe-router.sock"
DEFAULT_UPSTREAM_URL = "unix:///tmp/deribit-gateway.sock"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def default_router_url() -> str:
    return os.environ.get("DERIBIT_OE_ROUTER_URL", DEFAULT_ROUTER_URL)


def default_upstream_url() -> str:
    # Prefer explicit OE upstream; fall back to gateway sock (not the router).
    return os.environ.get(
        "DERIBIT_OE_UPSTREAM_URL",
        os.environ.get("DERIBIT_GATEWAY_UPSTREAM_URL", DEFAULT_UPSTREAM_URL),
    )


@dataclass(frozen=True, slots=True)
class OeRouterConfig:
    """Conservative OE choke-point settings (paper-first defaults)."""

    listen_url: str = DEFAULT_ROUTER_URL
    upstream_url: str = DEFAULT_UPSTREAM_URL
    # Global kill — reject new quotes; still allow cancel / cancel_all.
    kill: bool = False
    # Max OE mutates (buy/sell/edit) per strategy per window.
    rate_limit_n: int = 40
    rate_limit_window_s: float = 1.0
    # Synthetic max |net| from tagged buy(+)/sell(-) in BTC; 0 = disabled.
    # Uses amount_btc or amount(USD)/price — never raw USD as BTC.
    max_net_delta_btc: float = 0.0
    # When True, never forward mutates upstream (still apply fuses + tag).
    force_dry_run: bool = False
    # Real cancel-on-stop only for live sessions that opted in.
    cancel_on_stop: bool = True
    upstream_timeout_s: float = 30.0
    # Create OE intent SHM ring (strategy publish / router consume).
    shm_intent: bool = False

    @classmethod
    def from_env(cls) -> OeRouterConfig:
        return cls(
            listen_url=default_router_url(),
            upstream_url=default_upstream_url(),
            kill=_env_bool("DERIBIT_OE_KILL", False),
            rate_limit_n=max(1, _env_int("DERIBIT_OE_RATE_LIMIT_N", 40)),
            rate_limit_window_s=max(0.05, _env_float("DERIBIT_OE_RATE_WINDOW_S", 1.0)),
            max_net_delta_btc=max(0.0, _env_float("DERIBIT_OE_MAX_NET_DELTA_BTC", 0.0)),
            force_dry_run=_env_bool("DERIBIT_OE_FORCE_DRY_RUN", False),
            cancel_on_stop=_env_bool("DERIBIT_OE_CANCEL_ON_STOP", True),
            upstream_timeout_s=max(1.0, _env_float("DERIBIT_OE_UPSTREAM_TIMEOUT_S", 30.0)),
            shm_intent=_env_bool("DERIBIT_OE_SHM", True),
        )
