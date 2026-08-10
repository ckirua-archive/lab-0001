"""Live pair selection, quote mapping (USD→USDC), and exchange min sizing."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from stink_quoter.strategy.multipair import DEFAULT_PAIRS

from .kraken_private import PairMeta, fetch_asset_pairs

log = logging.getLogger("stink_quoter.live.exchange")

# Research logical names → preferred USDC execution altname when available.
_USDC_MAP: dict[str, str] = {
    "XBTUSD": "XBTUSDC",
    "ETHUSD": "ETHUSDC",
    "SOLUSD": "SOLUSDC",
    "XRPUSD": "XRPUSDC",
    "ADAUSD": "ADAUSDC",
    "LINKUSD": "LINKUSDC",
    "XDGUSD": "XDGUSDC",
    "BCHUSD": "BCHUSDC",
    "AVAXUSD": "AVAXUSDC",
    # No HYPEUSDC on Kraken — stay on HYPEUSD (needs ZUSD). Never trade HYPE on spot live.
    "HYPEUSD": "HYPEUSD",
    # No online USDC book on Kraken (USD/ZUSD only) — leave unmapped so callers
    # do not invent TAOUSDC/ZECUSDC/… when those altnames are absent.
}

# Spot live graduation add-ons (research rank; only names with online USDC books).
# Skipped (no USDC): TAO, ZEC, SUI, UNI, NEAR. HYPE forever off spot.
_LIVE_USDC_ADDONS: tuple[str, ...] = (
    "XDGUSD",
    "BCHUSD",
    "AVAXUSD",
)


@dataclass(frozen=True, slots=True)
class SizeClamp:
    size: float
    notional: float
    bumped: bool
    skip_reason: str = ""


def research_to_execution_pair(logical: str, *, quote: str = "USDC") -> str:
    """Map research USD pair name to live execution altname."""
    u = logical.upper().strip()
    q = quote.upper().strip()
    if q == "USD":
        return u
    if q == "USDC":
        return _USDC_MAP.get(u, u.replace("USD", "USDC") if u.endswith("USD") else u)
    return u


def default_live_pairs(*, quote: str = "USDC") -> list[str]:
    """Prior-6 remapped for live quote + USDC add-ons. HYPE forever excluded."""
    out: list[str] = []
    seen: set[str] = set()
    for p in (*DEFAULT_PAIRS, *_LIVE_USDC_ADDONS):
        if p.upper().startswith("HYPE"):
            continue
        mapped = research_to_execution_pair(p, quote=quote)
        if mapped in seen:
            continue
        seen.add(mapped)
        out.append(mapped)
    return out


def resolve_tradeable_pairs(
    requested: list[str],
    balances: dict[str, float],
    metas: dict[str, PairMeta] | None = None,
    *,
    min_quote_balance: float = 1.0,
) -> tuple[list[str], list[str]]:
    """Filter pairs that exist online and whose quote asset is funded.

    Returns (ok_pairs, skip_notes).
    """
    metas = metas or fetch_asset_pairs(requested)
    ok: list[str] = []
    notes: list[str] = []
    for p in requested:
        meta = metas.get(p) or metas.get(p.upper())
        if meta is None:
            notes.append(f"{p}: not in AssetPairs")
            continue
        if meta.status and meta.status != "online":
            notes.append(f"{p}: status={meta.status}")
            continue
        quote = meta.quote
        # Kraken balance keys: USDC, ZUSD, XXBT, ...
        bal = float(balances.get(quote, 0.0))
        if bal < min_quote_balance and quote == "ZUSD":
            # Also check USD alias
            bal = max(bal, float(balances.get("USD", 0.0)), float(balances.get("ZUSD", 0.0)))
        if bal < min_quote_balance:
            notes.append(
                f"{p}: quote {quote} balance {bal:.4f} < {min_quote_balance} — skip "
                f"(fund {quote} or use USDC pairs)"
            )
            continue
        ok.append(meta.altname)
    return ok, notes


def round_price(px: float, meta: PairMeta) -> float:
    dec = max(0, int(meta.pair_decimals))
    return float(f"{px:.{dec}f}")


def round_volume(qty: float, meta: PairMeta) -> float:
    dec = max(0, int(meta.lot_decimals))
    # floor to lot decimals to avoid exceeding balances / overshooting caps
    factor = 10**dec
    return float(int(qty * factor) / factor)


def clamp_to_exchange_mins(
    size: float,
    limit_px: float,
    meta: PairMeta,
    *,
    max_notional: float | None,
    equity_usd: float | None = None,
) -> SizeClamp:
    """Bump size up to ordermin/costmin when needed; skip if exceeds caps."""
    if size <= 0 or limit_px <= 0:
        return SizeClamp(0.0, 0.0, False, skip_reason="nonpositive")
    need = float(size)
    bumped = False
    if meta.ordermin > 0 and need < meta.ordermin:
        need = float(meta.ordermin)
        bumped = True
    notional = need * limit_px
    if meta.costmin > 0 and notional < meta.costmin:
        need = float(meta.costmin) / limit_px
        if meta.ordermin > 0:
            need = max(need, float(meta.ordermin))
        bumped = True
        notional = need * limit_px
    need = round_volume(need, meta)
    if need <= 0:
        return SizeClamp(0.0, 0.0, bumped, skip_reason="lot_round_zero")
    notional = need * limit_px
    cap = max_notional
    if equity_usd is not None and equity_usd > 0:
        cap = min(cap, equity_usd) if cap is not None else equity_usd
    if cap is not None and notional > float(cap) + 1e-9:
        return SizeClamp(
            0.0,
            0.0,
            bumped,
            skip_reason=(
                f"min_notional={notional:.2f} exceeds cap={cap:.2f} "
                f"(ordermin={meta.ordermin} costmin={meta.costmin})"
            ),
        )
    return SizeClamp(size=need, notional=notional, bumped=bumped)
