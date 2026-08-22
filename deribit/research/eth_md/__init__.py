"""Research Deribit ETH market-data pipeline → ClickHouse ``deribit_eth``.

Public WS collector + coverage CLI. Not wired into live gateway/MM.
"""

from __future__ import annotations

ETH_INSTRUMENTS: tuple[str, ...] = (
    "ETH-PERPETUAL",
    "ETH-11SEP26",
    "ETH-25SEP26",
    "ETH-30OCT26",
    "ETH-25DEC26",
    "ETH-26MAR27",
    "ETH-25JUN27",
)

ETH_INSTRUMENT_KEYS: tuple[str, ...] = tuple(f"future:{n}" for n in ETH_INSTRUMENTS)

INDEX_NAME = "eth_usd"
DATABASE = "deribit_eth"
WS_URL = "wss://www.deribit.com/ws/api/v2"
DEFAULT_BOOK_INTERVAL = "100ms"
