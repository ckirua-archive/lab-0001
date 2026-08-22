"""HIP-3 × Kraken TradFi pair map.

Kraken TradFi here means **Kraken Futures** tokenized-stock / FX perps
(``PF_<TICKER>XUSD`` / ``PF_EURUSD``), not spot xstocks or CFDs.

HIP-3 (Hyperliquid dex ``xyz``) lists the same tickers as ``xyz:<TICKER>``.
A shared ticker is a **hedge candidate**, not a proven legal/economic identity
(funding, index, corporate actions, hours, and halts must still match).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

HIP3_DEX = "xyz"

# Static fallback from lab/rwa RESEARCH_HANDOFF.md. Live audit can extend this.
DEFAULT_STATIC_UNDERLYINGS: tuple[str, ...] = (
    "AAPL",
    "AMZN",
    "COIN",
    "CRCL",
    "EUR",
    "GBP",
    "GOOGL",
    "HOOD",
    "META",
    "MSTR",
    "NVDA",
    "SPCX",
    "TSLA",
)

# FX pairs on Kraken Futures are PF_EURUSD / PF_GBPUSD (no trailing X).
_FX_UNDERLYINGS = frozenset({"EUR", "GBP"})


@dataclass(frozen=True)
class InstrumentPair:
    """One same-ticker HIP-3 / Kraken Futures TradFi pair."""

    underlying: str
    kraken_symbol: str
    hip3_symbol: str
    kraken_tick_size: float = 0.01
    hip3_tick_size: float = 0.01
    kraken_contract_size: float = 1.0
    kraken_isin: str | None = None
    source: str = "static"

    @property
    def is_fx(self) -> bool:
        return self.underlying in _FX_UNDERLYINGS


def hip3_symbol(underlying: str, *, dex: str = HIP3_DEX) -> str:
    return f"{dex}:{str(underlying).strip().upper()}"


def kraken_symbol(underlying: str) -> str:
    """Kraken Futures product id for a HIP-3 overlapping TradFi ticker."""
    u = str(underlying).strip().upper()
    if u in _FX_UNDERLYINGS:
        return f"PF_{u}USD"
    return f"PF_{u}XUSD"


def parse_kraken_underlying(symbol: str) -> str | None:
    """Invert ``PF_AAPLXUSD`` / ``PF_EURUSD`` → ticker, or None if not TradFi-shaped."""
    s = str(symbol).strip().upper()
    if not s.startswith("PF_"):
        return None
    body = s[3:]
    if body.endswith("XUSD") and len(body) > 4:
        return body[:-4]
    if body.endswith("USD") and len(body) > 3:
        und = body[:-3]
        if und in _FX_UNDERLYINGS:
            return und
    return None


def parse_hip3_underlying(symbol: str, *, dex: str = HIP3_DEX) -> str | None:
    s = str(symbol).strip()
    prefix = f"{dex}:"
    if s.lower().startswith(prefix.lower()):
        und = s[len(prefix) :].strip().upper()
        return und or None
    # Bare ticker is accepted only as a research convenience.
    if s.isalpha() and s.upper() == s:
        return s.upper()
    return None


def pair_from_underlying(
    underlying: str,
    *,
    kraken_tick_size: float = 0.01,
    hip3_tick_size: float = 0.01,
    kraken_contract_size: float = 1.0,
    kraken_isin: str | None = None,
    source: str = "static",
) -> InstrumentPair:
    u = str(underlying).strip().upper()
    return InstrumentPair(
        underlying=u,
        kraken_symbol=kraken_symbol(u),
        hip3_symbol=hip3_symbol(u),
        kraken_tick_size=float(kraken_tick_size),
        hip3_tick_size=float(hip3_tick_size),
        kraken_contract_size=float(kraken_contract_size),
        kraken_isin=kraken_isin,
        source=source,
    )


DEFAULT_STATIC_PAIRS: tuple[InstrumentPair, ...] = tuple(
    pair_from_underlying(u) for u in DEFAULT_STATIC_UNDERLYINGS
)


def catalog_from_underlyings(
    underlyings: Sequence[str] | None = None,
    *,
    fallback: Sequence[InstrumentPair] = DEFAULT_STATIC_PAIRS,
) -> list[InstrumentPair]:
    if not underlyings:
        return list(fallback)
    by = {p.underlying: p for p in fallback}
    out: list[InstrumentPair] = []
    for raw in underlyings:
        u = str(raw).strip().upper()
        if not u:
            continue
        out.append(by.get(u) or pair_from_underlying(u))
    return out


def merge_live_candidates(
    live: Iterable[InstrumentPair],
    *,
    fallback: Sequence[InstrumentPair] = DEFAULT_STATIC_PAIRS,
) -> list[InstrumentPair]:
    """Prefer live registry metadata; keep static names the live feed missed."""
    by = {p.underlying: p for p in fallback}
    for p in live:
        by[p.underlying] = p
    return [by[k] for k in sorted(by)]
