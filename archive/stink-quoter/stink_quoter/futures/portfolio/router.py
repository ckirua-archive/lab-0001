"""Pair ownership lock + single gateway choke point for multi-strategy PF_ trading."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .risk import MVP_MM_PAIRS, PortfolioRiskEngine

log = logging.getLogger("stink_quoter.futures.portfolio.router")


class OrderGateway(Protocol):
    def send_order(self, **params: Any) -> dict[str, Any]: ...
    def cancel_order(
        self, *, order_id: str | None = None, cli_ord_id: str | None = None
    ) -> dict[str, Any]: ...
    def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class OrderIntent:
    strategy: str
    pair: str
    side: str  # buy | sell
    size: float
    price: float | None = None
    order_type: str = "lmt"
    post_only: bool = True
    reduce_only: bool = False
    cli_ord_id: str = ""
    label: str = ""

    @property
    def notional_usd(self) -> float:
        if self.price is None or self.price <= 0:
            return 0.0
        return abs(float(self.size) * float(self.price))


StinkStateFn = Callable[[str], tuple[bool, bool]]  # pair -> (has_position, has_resting)


class PairLock:
    """One owner per PF_ pair per bar: stink OR MM, never both quoting."""

    def __init__(
        self,
        *,
        mm_pairs: frozenset[str] | None = None,
        stink_priority: bool = True,
    ) -> None:
        self.mm_pairs = mm_pairs or MVP_MM_PAIRS
        self.stink_priority = stink_priority
        self._bar_owner: dict[str, tuple[int, str]] = {}  # pair -> (bar_ts, strategy)

    def owner_for_bar(
        self,
        pair: str,
        bar_ts: int,
        *,
        stink_has_position: bool = False,
        stink_has_resting: bool = False,
    ) -> str | None:
        """Return ``stink``, ``mm``, or ``None`` (no quoting rights)."""
        if pair not in self.mm_pairs:
            return "stink"
        if self.stink_priority and (stink_has_position or stink_has_resting):
            return "stink"
        prev = self._bar_owner.get(pair)
        if prev is not None and prev[0] == bar_ts:
            return prev[1]
        chosen = "mm"
        if self.stink_priority and (stink_has_position or stink_has_resting):
            chosen = "stink"
        self._bar_owner[pair] = (bar_ts, chosen)
        return chosen

    def claim(self, strategy: str, pair: str, bar_ts: int, *, stink_state: StinkStateFn) -> bool:
        has_pos, has_rest = stink_state(pair)
        if pair not in self.mm_pairs:
            return strategy == "stink"
        if self.stink_priority and (has_pos or has_rest):
            return strategy == "stink"
        prev = self._bar_owner.get(pair)
        if prev is not None and prev[0] == bar_ts:
            return prev[1] == strategy
        if strategy in ("mm", "tick_mm", "stink"):
            self._bar_owner[pair] = (bar_ts, strategy)
            return True
        return False

    def clear_bar(self, pair: str) -> None:
        self._bar_owner.pop(pair, None)


class SmartOrderRouter:
    """Route ``send_order`` / ``cancel_*`` through risk checks and pair lock."""

    def __init__(
        self,
        gateway: OrderGateway,
        risk: PortfolioRiskEngine,
        pair_lock: PairLock | None = None,
        *,
        stink_state: StinkStateFn | None = None,
        dry_run: bool = False,
    ) -> None:
        self._gw = gateway
        self._risk = risk
        self._lock = pair_lock or PairLock()
        self._stink_state = stink_state or (lambda _p: (False, False))
        self.dry_run = dry_run
        self.stats: dict[str, int] = {"submitted": 0, "rejected": 0, "canceled": 0}

    def submit(
        self,
        intent: OrderIntent,
        *,
        bar_ts: int | None = None,
        marks: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        if bar_ts is not None:
            if not self._lock.claim(intent.strategy, intent.pair, bar_ts, stink_state=self._stink_state):
                self.stats["rejected"] += 1
                return {"result": "error", "error": "pair_lock", "pair": intent.pair}
        snap = self._risk.refresh(marks=marks)
        # Reduce-only exits shrink sleeve occupancy; must not block flatten behind entry cap.
        if intent.reduce_only:
            ok, reason = True, "reduce_only"
        else:
            ok, reason = self._risk.check_intent(
                intent.strategy,
                intent.pair,
                delta_notional_usd=intent.notional_usd,
                snap=snap,
            )
        if not ok:
            self.stats["rejected"] += 1
            log.warning(
                "router reject strategy=%s pair=%s reason=%s ntl=%.2f",
                intent.strategy,
                intent.pair,
                reason,
                intent.notional_usd,
            )
            return {"result": "error", "error": reason}
        if self.dry_run:
            self.stats["submitted"] += 1
            return {"result": "dry_run", "intent": intent}
        params: dict[str, Any] = {
            "symbol": intent.pair,
            "side": intent.side,
            "size": intent.size,
            "orderType": intent.order_type,
            "postOnly": intent.post_only,
            "reduceOnly": intent.reduce_only,
        }
        if intent.price is not None:
            params["limitPrice"] = intent.price
        if intent.cli_ord_id:
            params["cliOrdId"] = intent.cli_ord_id
        out = self._gw.send_order(**params)
        self.stats["submitted"] += 1
        self._risk.tag_position(intent.pair, intent.strategy)
        return out

    def cancel_order(
        self,
        *,
        order_id: str | None = None,
        cli_ord_id: str | None = None,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        if dry_run if dry_run is not None else self.dry_run:
            self.stats["canceled"] += 1
            return {"result": "dry_run", "cancel": True}
        self.stats["canceled"] += 1
        return self._gw.cancel_order(order_id=order_id, cli_ord_id=cli_ord_id)

    def cancel_all(self, symbol: str | None = None, *, dry_run: bool | None = None) -> dict[str, Any]:
        if dry_run if dry_run is not None else self.dry_run:
            return {"result": "dry_run", "cancel_all": True}
        return self._gw.cancel_all_orders(symbol=symbol)
