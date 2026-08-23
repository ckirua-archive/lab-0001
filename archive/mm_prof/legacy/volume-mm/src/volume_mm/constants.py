"""Shared categorical values for venue-normalized market data."""

from enum import StrEnum


class MarketType(StrEnum):
    """Binance futures product family."""

    UM = "um"
    CM = "cm"


class AggressorSide(StrEnum):
    """Side that initiated a trade."""

    BUY = "buy"
    SELL = "sell"


class DepthKind(StrEnum):
    """Meaning of a depth record; sampled aggregates are not reconstructable L2."""

    SAMPLED_AGGREGATE = "sampled_aggregate"
    L2 = "l2"


class ZoneType(StrEnum):
    """Supported untested-zone mechanisms."""

    NAKED_POC = "naked_poc"
    GAP = "gap"
    TAIL = "tail"
