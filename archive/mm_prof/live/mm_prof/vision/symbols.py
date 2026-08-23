"""UM ↔ CM symbol mapping for Vision fallback."""

from __future__ import annotations

import re

_SYMBOL_RE = re.compile(r"[A-Z0-9_]+\Z")

# Common UM linear perpetuals → CM inverse perpetuals.
_UM_TO_CM: dict[str, str] = {
    "BTCUSDT": "BTCUSD_PERP",
    "ETHUSDT": "ETHUSD_PERP",
    "BNBUSDT": "BNBUSD_PERP",
    "XRPUSDT": "XRPUSD_PERP",
    "SOLUSDT": "SOLUSD_PERP",
    "ADAUSDT": "ADAUSD_PERP",
    "DOGEUSDT": "DOGEUSD_PERP",
    "LINKUSDT": "LINKUSD_PERP",
    "LTCUSDT": "LTCUSD_PERP",
    "BCHUSDT": "BCHUSD_PERP",
}


def validate_symbol(symbol: str) -> str:
    if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol):
        raise ValueError("symbol must contain only uppercase ASCII letters, digits, and underscore")
    return symbol


def cm_symbol_for_um(symbol: str) -> str | None:
    """Return the CM counterpart for a UM symbol, if known."""
    return _UM_TO_CM.get(validate_symbol(symbol))
