"""Build spot/futures clients — gateway when ``STINK_GATEWAY_URL`` is set."""

from __future__ import annotations

import logging
import os
from typing import Any

from stink_quoter.gateway.client import (
    GatewayClient,
    GatewayFuturesPublic,
    GatewayFuturesRest,
    GatewaySpotPrivate,
    GatewaySpotPublic,
    fetch_asset_pairs_via_gateway,
    gateway_enabled,
)
from stink_quoter.live.kraken_rest import PairMeta

log = logging.getLogger("stink_quoter.gateway.factory")

_shared: GatewayClient | None = None


def shared_gateway() -> GatewayClient:
    global _shared
    if _shared is None:
        _shared = GatewayClient()
        log.info("using exchange gateway url=%s", _shared.url)
    return _shared


def make_spot_private() -> Any:
    if gateway_enabled():
        return GatewaySpotPrivate(shared_gateway())
    from stink_quoter.live.kraken_rest import KrakenRestClient

    log.info("spot private: direct Kraken REST (no STINK_GATEWAY_URL)")
    return KrakenRestClient()


def make_spot_public() -> Any:
    if gateway_enabled():
        return GatewaySpotPublic(shared_gateway())
    from stink_quoter.live.market import KrakenPublicClient

    return KrakenPublicClient()


def make_futures_rest() -> Any:
    if gateway_enabled():
        own = os.environ.get("STINK_GATEWAY_OWN_DEADMAN", "1").strip() not in (
            "0",
            "false",
            "False",
        )
        return GatewayFuturesRest(shared_gateway(), gateway_owns_deadman=own)
    from stink_quoter.futures.rest import KrakenFuturesRest

    log.info("futures private: direct Kraken REST (no STINK_GATEWAY_URL)")
    return KrakenFuturesRest()


def make_futures_public() -> Any:
    if gateway_enabled():
        return GatewayFuturesPublic(shared_gateway())
    from stink_quoter.futures.live_market import FuturesPublicMarket

    return FuturesPublicMarket()


def fetch_asset_pairs(pairs: list[str] | None = None) -> dict[str, PairMeta]:
    if gateway_enabled():
        return fetch_asset_pairs_via_gateway(shared_gateway(), pairs)
    from stink_quoter.live.kraken_rest import fetch_asset_pairs as _fetch

    return _fetch(pairs)


__all__ = [
    "fetch_asset_pairs",
    "gateway_enabled",
    "make_futures_public",
    "make_futures_rest",
    "make_spot_private",
    "make_spot_public",
    "shared_gateway",
]
