"""Kraken PF_ futures research + optional live runner.

EU / Spain: prefer linear multi-collateral ``PF_*`` perps, not inverse ``PI_*``.

Live (separate from spot)::

    python -m stink_quoter.futures.live_runner --live
    # requires STINK_FUTURES_LIVE=1 STINK_FUTURES_LIVE_ORDERS=1
    # credentials: KRAKEN_KEY/SECRET (not KRAKEN_SPOT_*)
"""

from .fees import FuturesCostModel, default_cost_model
from .markets import RESEARCH_PF_SYMBOLS, list_pf_instruments

__all__ = [
    "FuturesCostModel",
    "RESEARCH_PF_SYMBOLS",
    "default_cost_model",
    "list_pf_instruments",
]
