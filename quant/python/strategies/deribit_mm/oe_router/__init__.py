"""Deribit OE risk router — Unix proxy between strategies and gateway-cpp.

Quote alpha stays in the strategy process; this package owns OE choke points
(strategy_id tagging, per-strategy cancel-on-stop, kill/rate/max-net fuses)
plus an optional POSIX SHM intent ring for strategy-to-router wake/observability.
"""

from __future__ import annotations

from deribit_mm.oe_router.config import OeRouterConfig, default_router_url, default_upstream_url

__all__ = [
    "OeRouterConfig",
    "default_router_url",
    "default_upstream_url",
]
