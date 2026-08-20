"""Portfolio-level risk for shared Kraken flex collateral.

Stink and inventory MM share one account. This module reads ``flex_margin`` and
open positions, tracks per-strategy notional budgets, and gates order intents
before they reach the gateway.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

log = logging.getLogger("stink_quoter.futures.portfolio.risk")

MVP_MM_PAIRS: frozenset[str] = frozenset({"PF_XBTUSD", "PF_ETHUSD", "PF_HYPEUSD"})


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


@dataclass(frozen=True, slots=True)
class StrategySlot:
    """Per-strategy notional budget within shared flex."""

    name: str
    max_notional_usd: float
    pairs: frozenset[str] | None = None


@dataclass(frozen=True, slots=True)
class PortfolioRiskConfig:
    max_portfolio_notional_usd: float = 80.0
    max_mm_notional_usd: float = 30.0
    max_stink_notional_usd: float = 40.0

    @classmethod
    def from_env(cls) -> PortfolioRiskConfig:
        return cls(
            max_portfolio_notional_usd=_env_float("STINK_PORTFOLIO_MAX_NOTIONAL_USD", 80.0),
            max_mm_notional_usd=_env_float("STINK_MM_MAX_NOTIONAL_USD", 30.0),
            max_stink_notional_usd=_env_float("STINK_STINK_MAX_NOTIONAL_USD", 40.0),
        )


@dataclass(slots=True)
class PortfolioSnapshot:
    available_margin: float = 0.0
    balance: float = 0.0
    portfolio_notional_usd: float = 0.0
    stink_notional_usd: float = 0.0
    mm_notional_usd: float = 0.0
    by_pair: dict[str, float] = field(default_factory=dict)
    ts: float = 0.0


class FlexClient(Protocol):
    def flex_margin(self) -> dict[str, float]: ...
    def open_positions(self) -> list[dict[str, Any]]: ...


def _position_notional(row: dict[str, Any], mark: float | None = None) -> float:
    try:
        size = abs(float(row.get("size") or row.get("balance") or 0.0))
    except (TypeError, ValueError):
        return 0.0
    if size <= 0:
        return 0.0
    px = mark
    if px is None or px <= 0:
        for k in ("markPrice", "mark_price", "price", "entryPrice"):
            try:
                px = float(row.get(k) or 0.0)
            except (TypeError, ValueError):
                px = 0.0
            if px > 0:
                break
    if px is None or px <= 0:
        return 0.0
    return float(size * px)


def classify_strategy(pair: str, *, mm_pairs: frozenset[str] = MVP_MM_PAIRS) -> str:
    """Heuristic: MM owns MVP trio when flat elsewhere; stink owns the rest."""
    return "mm" if pair in mm_pairs else "stink"


class PortfolioRiskEngine:
    """Read flex margin + positions; enforce global and per-sleeve caps."""

    def __init__(
        self,
        client: FlexClient,
        *,
        config: PortfolioRiskConfig | None = None,
        mm_pairs: frozenset[str] | None = None,
        strategy_tags: dict[str, str] | None = None,
    ) -> None:
        self._client = client
        self.config = config or PortfolioRiskConfig.from_env()
        self.mm_pairs = mm_pairs or MVP_MM_PAIRS
        self._strategy_tags = dict(strategy_tags or {})
        self._flex_cache: dict[str, float] | None = None
        self._flex_cache_mono: float = 0.0
        self._flex_cache_ttl_s = _env_float("STINK_PORTFOLIO_FLEX_CACHE_MS", 1500.0) / 1000.0
        self._slots = {
            "stink": StrategySlot(
                "stink",
                self.config.max_stink_notional_usd,
                pairs=None,
            ),
            "mm": StrategySlot(
                "mm",
                self.config.max_mm_notional_usd,
                pairs=self.mm_pairs,
            ),
        }
        self._last: PortfolioSnapshot | None = None

    def slot(self, strategy: str) -> StrategySlot:
        if strategy == "tick_mm":
            strategy = "mm"
        if strategy not in self._slots:
            raise KeyError(f"unknown strategy slot: {strategy}")
        return self._slots[strategy]

    def tag_position(self, pair: str, strategy: str) -> None:
        self._strategy_tags[pair] = strategy

    def _cached_flex_margin(self) -> dict[str, float]:
        import time

        now = time.monotonic()
        if self._flex_cache is not None and (now - self._flex_cache_mono) < self._flex_cache_ttl_s:
            return self._flex_cache
        margin = self._client.flex_margin()
        self._flex_cache = dict(margin)
        self._flex_cache_mono = now
        return margin

    def refresh(self, *, marks: dict[str, float] | None = None) -> PortfolioSnapshot:
        import time

        margin = self._cached_flex_margin()
        positions = self._client.open_positions()
        marks = marks or {}
        by_pair: dict[str, float] = {}
        stink_ntl = 0.0
        mm_ntl = 0.0
        for row in positions:
            sym = str(row.get("symbol") or "")
            if not sym.startswith("PF_"):
                continue
            ntl = _position_notional(row, marks.get(sym))
            if ntl <= 0:
                continue
            by_pair[sym] = by_pair.get(sym, 0.0) + ntl
            tag = self._strategy_tags.get(sym) or classify_strategy(sym, mm_pairs=self.mm_pairs)
            if tag == "mm":
                mm_ntl += ntl
            else:
                stink_ntl += ntl
        total = sum(by_pair.values())
        snap = PortfolioSnapshot(
            available_margin=float(margin.get("available_margin") or margin.get("margin") or 0.0),
            balance=float(margin.get("balance") or margin.get("collateral") or 0.0),
            portfolio_notional_usd=total,
            stink_notional_usd=stink_ntl,
            mm_notional_usd=mm_ntl,
            by_pair=by_pair,
            ts=time.time(),
        )
        self._last = snap
        return snap

    @property
    def last_snapshot(self) -> PortfolioSnapshot | None:
        return self._last

    def check_intent(
        self,
        strategy: str,
        pair: str,
        *,
        delta_notional_usd: float,
        snap: PortfolioSnapshot | None = None,
    ) -> tuple[bool, str]:
        """Return (allowed, reason). ``delta_notional_usd`` is abs notional change."""
        snap = snap or self.refresh()
        slot = self.slot(strategy)
        if slot.pairs is not None and pair not in slot.pairs:
            return False, f"{strategy} not allowed on {pair}"
        dn = abs(float(delta_notional_usd))
        if dn <= 0:
            return True, "noop"
        if snap.portfolio_notional_usd + dn > self.config.max_portfolio_notional_usd + 1e-6:
            return False, "global cap"
        cur = snap.mm_notional_usd if strategy in ("mm", "tick_mm") else snap.stink_notional_usd
        if cur + dn > slot.max_notional_usd + 1e-6:
            return False, f"{strategy} sleeve cap"
        return True, "ok"
