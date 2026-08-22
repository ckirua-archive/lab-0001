"""HIP-3 × Kraken TradFi cross-venue basis / carry arb (research + paper sim).

LIVE default **off**. No gateway OE, no systemd unit. Pair inventory is
``xyz:<TICKER>`` vs Kraken Futures ``PF_<TICKER>XUSD`` (tokenized-stock /
TradFi perps), not Kraken spot xstocks or CFDs.

See ``README.md`` and ``research/HIP3_KRAKEN_ARB.md``.
"""

__version__ = "0.1.0"

# Hard default — never enable live from this package.
LIVE_DEFAULT = False
