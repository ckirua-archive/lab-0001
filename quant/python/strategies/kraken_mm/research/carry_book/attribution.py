"""Per-fill and waterfall attribution for carry-book replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FillAttribution:
    ts_ms: int
    symbol: str
    side: str
    price: float
    size: float
    fee_usd: float
    kind: str
    basis_sleeve_id: str | None = None
    cross_section: bool = False
    markout_5s_usd: float | None = None
    markout_60s_usd: float | None = None
    ff_spread_bps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts_ms": self.ts_ms,
            "symbol": self.symbol,
            "side": self.side,
            "price": self.price,
            "size": self.size,
            "fee_usd": self.fee_usd,
            "kind": self.kind,
            "basis_sleeve_id": self.basis_sleeve_id,
            "cross_section": self.cross_section,
            "markout_5s_usd": self.markout_5s_usd,
            "markout_60s_usd": self.markout_60s_usd,
            "ff_spread_bps": self.ff_spread_bps,
        }


@dataclass
class AttributionSummary:
    by_sleeve: dict[str, float] = field(default_factory=dict)
    cross_section_pnl: float = 0.0
    fee_pnl: float = 0.0
    funding_pnl: float = 0.0
    basis_mtm_pnl: float = 0.0
    execution_pnl: float = 0.0
    maker_fills: int = 0
    taker_fills: int = 0

    def add(self, fill: FillAttribution) -> None:
        pnl = -(fill.fee_usd)
        if fill.markout_60s_usd is not None:
            pnl += fill.markout_60s_usd
        if fill.basis_sleeve_id:
            self.by_sleeve[fill.basis_sleeve_id] = self.by_sleeve.get(fill.basis_sleeve_id, 0.0) + pnl
        if fill.cross_section:
            self.cross_section_pnl += pnl
        self.fee_pnl -= fill.fee_usd
        self.execution_pnl -= fill.fee_usd
        if fill.kind == "maker":
            self.maker_fills += 1
        else:
            self.taker_fills += 1

    def add_funding(self, usd: float) -> None:
        self.funding_pnl += usd

    def add_basis_mtm(self, usd: float) -> None:
        self.basis_mtm_pnl += usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "by_sleeve": dict(self.by_sleeve),
            "cross_section_pnl": self.cross_section_pnl,
            "fee_pnl": self.fee_pnl,
            "funding_pnl": self.funding_pnl,
            "basis_mtm_pnl": self.basis_mtm_pnl,
            "execution_pnl": self.execution_pnl,
            "maker_fills": self.maker_fills,
            "taker_fills": self.taker_fills,
        }


SYMBOL_TO_SLEEVE = {
    "PF_XBTUSD": ("xbt_sep", "xbt_dec"),
    "FF_XBTUSD_260925": ("xbt_sep",),
    "FF_XBTUSD_261225": ("xbt_dec",),
    "PF_ETHUSD": ("eth_sep",),
    "FF_ETHUSD_260925": ("eth_sep",),
}


def infer_sleeve(symbol: str, targets: dict[str, float], positions: dict[str, float]) -> str | None:
    sleeves = SYMBOL_TO_SLEEVE.get(symbol, ())
    if not sleeves:
        return None
    if len(sleeves) == 1:
        return sleeves[0]
    best = sleeves[0]
    best_mag = 0.0
    for sid in sleeves:
        ff_sym = "FF_XBTUSD_260925" if sid == "xbt_sep" else "FF_XBTUSD_261225"
        mag = abs(targets.get(ff_sym, 0.0)) + abs(positions.get(ff_sym, 0.0))
        if mag >= best_mag:
            best_mag = mag
            best = sid
    return best
