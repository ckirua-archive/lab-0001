"""Shared exchange gateway — single process owns Kraken spot + futures I/O."""

from stink_quoter.gateway.client import GatewayClient, gateway_enabled
from stink_quoter.gateway.factory import (
    fetch_asset_pairs,
    make_futures_public,
    make_futures_rest,
    make_spot_private,
    make_spot_public,
)
from stink_quoter.gateway.rpc import default_gateway_url

__all__ = [
    "GatewayClient",
    "default_gateway_url",
    "fetch_asset_pairs",
    "gateway_enabled",
    "make_futures_public",
    "make_futures_rest",
    "make_spot_private",
    "make_spot_public",
]
