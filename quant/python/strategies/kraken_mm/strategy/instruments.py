"""Kraken EEA Spain product set helpers (PF_ perps + FF_ dated).

Symbols only — no live gateway. Dated names use ``FF_<ASSET>USD_YYMMDD``.
Sim catalog includes synthetic dated contracts so portfolio select works offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal, Sequence

Underlying = Literal["XBT", "ETH"]
Kind = Literal["perp", "dated"]


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    underlying: Underlying
    kind: Kind
    tick_size: float
    size_decimals: int = 4
    contract_size: float = 1.0  # linear: 1 contract = 1 coin
    expiration: datetime | None = None  # None = perpetual
    tradeable: bool = True

    @property
    def is_perp(self) -> bool:
        return self.kind == "perp" or self.expiration is None


def _size_decimals(underlying: Underlying) -> int:
    """Venue lot decimals: XBT 4 dp, ETH 3 dp (Kraken linear Spain)."""
    return 4 if underlying == "XBT" else 3


def _dated(symbol: str, underlying: Underlying, *, days: int, tick: float) -> InstrumentSpec:
    exp = datetime.now(timezone.utc).replace(hour=16, minute=0, second=0, microsecond=0)
    exp = exp + timedelta(days=days)
    return InstrumentSpec(
        symbol=symbol,
        underlying=underlying,
        kind="dated",
        tick_size=tick,
        size_decimals=_size_decimals(underlying),
        expiration=exp,
    )


# Spain-facing linear multi-collateral set used for Phase A sim.
DEFAULT_SPAIN_CATALOG: tuple[InstrumentSpec, ...] = (
    InstrumentSpec("PF_XBTUSD", "XBT", "perp", tick_size=1.0, size_decimals=4),
    InstrumentSpec("PF_ETHUSD", "ETH", "perp", tick_size=0.1, size_decimals=3),
    _dated("FF_XBTUSD_260925", "XBT", days=36, tick=1.0),
    _dated("FF_XBTUSD_261225", "XBT", days=127, tick=1.0),
    _dated("FF_ETHUSD_260925", "ETH", days=36, tick=0.1),
    _dated("FF_ETHUSD_261225", "ETH", days=127, tick=0.1),
)


def default_spain_symbols() -> tuple[str, ...]:
    return tuple(i.symbol for i in DEFAULT_SPAIN_CATALOG)


def parse_underlying(symbol: str) -> Underlying | None:
    s = symbol.upper()
    if "XBT" in s or "BTC" in s:
        return "XBT"
    if "ETH" in s:
        return "ETH"
    return None


def is_perp_symbol(symbol: str) -> bool:
    return symbol.upper().startswith("PF_")


def catalog_from_symbols(
    symbols: Sequence[str],
    *,
    fallback: Sequence[InstrumentSpec] = DEFAULT_SPAIN_CATALOG,
) -> list[InstrumentSpec]:
    """Resolve symbols against the default catalog; synthesize missing dated names."""
    by = {i.symbol: i for i in fallback}
    out: list[InstrumentSpec] = []
    for raw in symbols:
        sym = raw.strip()
        if not sym:
            continue
        if sym in by:
            out.append(by[sym])
            continue
        und = parse_underlying(sym)
        if und is None:
            continue
        kind: Kind = "perp" if is_perp_symbol(sym) else "dated"
        tick = 1.0 if und == "XBT" else 0.1
        exp = None
        if kind == "dated":
            # Prefer YYMMDD suffix when present.
            parts = sym.split("_")
            exp = datetime.now(timezone.utc) + timedelta(days=90)
            if len(parts) >= 3 and parts[-1].isdigit() and len(parts[-1]) == 6:
                try:
                    exp = datetime.strptime(parts[-1], "%y%m%d").replace(tzinfo=timezone.utc)
                except ValueError:
                    pass
        out.append(
            InstrumentSpec(
                symbol=sym,
                underlying=und,
                kind=kind,
                tick_size=tick,
                size_decimals=_size_decimals(und),
                expiration=exp,
            )
        )
    return out


def group_by_underlying(instruments: Sequence[InstrumentSpec]) -> dict[Underlying, list[InstrumentSpec]]:
    out: dict[Underlying, list[InstrumentSpec]] = {"XBT": [], "ETH": []}
    for inst in instruments:
        out.setdefault(inst.underlying, []).append(inst)
    return {k: v for k, v in out.items() if v}
