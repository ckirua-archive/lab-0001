"""Inventory-aware multi-level quote policy for the 300-print profile replay.

This is a policy layer, not an execution backtest. It creates up to three
post-only quotes on each side from observed L2 levels, enforces *worst-case*
inventory including all live same-side quotes, and cancels/reprices every
second. The fair reference combines only already-completed Deribit profile
state, rolling trade VWAP, and the observable L1 microprice. Coefficients are
fixed research parameters, not fitted performance claims.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

PRICE_TICK_USD = 0.5
ORDER_SIZE_BTC = 0.001
INVENTORY_CAP_BTC = 0.003
MAX_LEVELS = 3
INVENTORY_SKEW_TICKS = 2.0
MIN_REFERENCE_DISTANCE_BPS = 2.0


@dataclass(frozen=True)
class QuoteIntent:
    side: str
    price: float
    size_btc: float
    level: int
    fair_price: float
    inventory_before_btc: float


def rolling_vwap(prints: pd.DataFrame, decision_ms: int, *, window_prints: int = 60) -> float | None:
    """Size-weighted price of the last already-observed trade prints."""
    observed = prints.loc[prints.ts_ms <= decision_ms].tail(window_prints)
    if observed.empty:
        return None
    sizes = observed["size"].to_numpy(dtype=float)
    return float(np.average(observed.price.to_numpy(dtype=float), weights=sizes))


def microprice(book: pd.Series | dict[str, Any]) -> float:
    """L1 queue-weighted microprice; equal displayed sizes reduce to mid."""
    bid, ask = float(book['bid_price_0']), float(book['ask_price_0'])
    bid_size, ask_size = float(book['bid_size_0']), float(book['ask_size_0'])
    if bid_size <= 0 or ask_size <= 0:
        raise ValueError('top-of-book sizes must be positive')
    return (ask * bid_size + bid * ask_size) / (bid_size + ask_size)


def reservation_price(book: pd.Series | dict[str, Any], state: dict[str, Any], prints: pd.DataFrame,
                      decision_ms: int, inventory_btc: float, *, inventory_cap_btc: float = INVENTORY_CAP_BTC,
                      tick_usd: float = PRICE_TICK_USD) -> float | None:
    """Profile/VWAP/microprice fair value shifted against held inventory."""
    if inventory_cap_btc <= 0 or abs(inventory_btc) > inventory_cap_btc + 1e-15:
        raise ValueError('inventory must be within a positive inventory cap')
    naked = tuple(float(x) for x in state['naked_pocs'])
    if not naked:
        return None
    mid = (float(book['bid_price_0']) + float(book['ask_price_0'])) / 2
    poc = min(naked, key=lambda price: abs(price - mid))
    vwap = rolling_vwap(prints, decision_ms)
    if vwap is None:
        return None
    fair = 0.50 * poc + 0.25 * vwap + 0.25 * microprice(book)
    return fair - (inventory_btc / inventory_cap_btc) * INVENTORY_SKEW_TICKS * tick_usd


def quote_ladder(book: pd.Series | dict[str, Any], state: dict[str, Any], prints: pd.DataFrame,
                 decision_ms: int, inventory_btc: float, *, inventory_cap_btc: float = INVENTORY_CAP_BTC,
                 order_size_btc: float = ORDER_SIZE_BTC, max_levels: int = MAX_LEVELS,
                 min_reference_distance_bps: float = MIN_REFERENCE_DISTANCE_BPS) -> list[QuoteIntent]:
    """Select L2 quotes around reservation price under worst-case inventory limits.

    Positive inventory removes bids first and retains asks to mean-revert toward
    neutral; negative inventory does the converse. Each same-side ladder is
    admitted only while all its quotes filling would remain inside the cap.
    """
    if order_size_btc <= 0 or max_levels <= 0:
        raise ValueError('order size and max levels must be positive')
    reservation = reservation_price(book, state, prints, decision_ms, inventory_btc, inventory_cap_btc=inventory_cap_btc)
    if reservation is None:
        return []
    mid = (float(book['bid_price_0']) + float(book['ask_price_0'])) / 2
    nearest_poc = min((float(price) for price in state['naked_pocs']), key=lambda price: abs(price - mid))
    primary = 'bid' if nearest_poc > mid else 'ask' if nearest_poc < mid else None
    allowed = {primary} if primary is not None else set()
    if inventory_btc > 0:
        allowed.add('ask')
    elif inventory_btc < 0:
        allowed.add('bid')
    intents: list[QuoteIntent] = []
    for side, direction in (('bid', 1.0), ('ask', -1.0)):
        if side not in allowed or (side == 'bid' and inventory_btc >= inventory_cap_btc - 1e-15) or (side == 'ask' and inventory_btc <= -inventory_cap_btc + 1e-15):
            continue
        for level in range(max_levels):
            price = float(book[f'{side}_price_{level}'])
            if price <= 0 or float(book[f'{side}_size_{level}']) <= 0:
                continue
            distance_bps = direction * (reservation - price) / price * 10_000
            if distance_bps < min_reference_distance_bps:
                continue
            projected = inventory_btc + direction * order_size_btc * (1 + sum(item.side == side for item in intents))
            if abs(projected) > inventory_cap_btc + 1e-15:
                break
            intents.append(QuoteIntent(side, price, order_size_btc, level, reservation, inventory_btc))
    return intents


def apply_fills(inventory_btc: float, fills: Iterable[QuoteIntent], *, inventory_cap_btc: float = INVENTORY_CAP_BTC) -> float:
    """Apply actual or modeled fills; reject a path that breaches the hard cap."""
    inventory = float(inventory_btc)
    for fill in fills:
        inventory += fill.size_btc if fill.side == 'bid' else -fill.size_btc
        if abs(inventory) > inventory_cap_btc + 1e-15:
            raise ValueError('fill path breaches inventory cap')
    return inventory
