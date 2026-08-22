"""Kraken EEA multi-future MM (sim / gateway dry / live OE).

Default: ``KRAKEN_MM_LIVE_ORDERS=0``. Use ``python -m kraken_mm --sim`` for paper,
or ``--live`` against ``kraken-gateway-cpp`` (dry OE unless LIVE_ORDERS=1).
"""

__version__ = "0.2.0"

# Hard default — never enable live from this package.
LIVE_DEFAULT = False
