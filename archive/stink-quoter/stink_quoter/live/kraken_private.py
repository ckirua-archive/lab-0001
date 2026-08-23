"""Kraken spot private REST (signed) — thin facade over :mod:`kraken_rest`.

Prefers ``KRAKEN_SPOT_KEY`` / ``KRAKEN_SPOT_SECRET``, falls back to
``KRAKEN_KEY`` / ``KRAKEN_SECRET``. Never logs secrets.

Broker / runner should prefer the resilient helpers on
:class:`~stink_quoter.live.kraken_rest.KrakenRestClient`:

* ``add_order_safe`` / ``cancel_order_safe`` — reconcile on uncertain timeout
* ``rate_limit.poll_delay(base)`` — slow the runner when rate-limited
* ``make_cl_ord_id`` — idempotent client order ids (exclusive with ``userref``)
"""

from __future__ import annotations

from .kraken_rest import (
    KrakenAPIError,
    KrakenRateLimitError,
    KrakenRestClient,
    OrderOutcome,
    PairMeta,
    RateLimitState,
    SafeOrderResult,
    UncertainOrderOutcome,
    fetch_asset_pairs,
    load_api_credentials,
    make_cl_ord_id,
)

# Backward-compatible alias: existing imports keep working.
KrakenPrivateClient = KrakenRestClient

__all__ = [
    "KrakenAPIError",
    "KrakenPrivateClient",
    "KrakenRateLimitError",
    "KrakenRestClient",
    "OrderOutcome",
    "PairMeta",
    "RateLimitState",
    "SafeOrderResult",
    "UncertainOrderOutcome",
    "fetch_asset_pairs",
    "load_api_credentials",
    "make_cl_ord_id",
]
