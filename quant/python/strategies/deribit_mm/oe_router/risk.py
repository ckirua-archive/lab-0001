"""OE choke-point fuses: kill / rate / max-net (conservative)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from deribit_mm.oe_router.config import OeRouterConfig


_MUTATE_NEW = frozenset({"buy", "sell", "edit"})
_MUTATE_CANCEL = frozenset({"cancel", "cancel_all"})
_ORDER_MUTATE = _MUTATE_NEW | _MUTATE_CANCEL


@dataclass
class StrategyRiskState:
    strategy_id: str
    net_delta_btc: float = 0.0
    submitted: int = 0
    rejected: int = 0
    dry_runs: int = 0
    _timestamps: deque[float] = field(default_factory=deque)
    order_ids: set[str] = field(default_factory=set)
    labels: set[str] = field(default_factory=set)


class OeRiskEngine:
    """Per-strategy rate + net tracking with a global kill switch."""

    def __init__(self, cfg: OeRouterConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._by_strategy: dict[str, StrategyRiskState] = {}
        self.stats: dict[str, int] = {
            "submitted": 0,
            "rejected": 0,
            "dry_run": 0,
            "cancel_on_stop": 0,
        }

    def state(self, strategy_id: str) -> StrategyRiskState:
        with self._lock:
            st = self._by_strategy.get(strategy_id)
            if st is None:
                st = StrategyRiskState(strategy_id=strategy_id)
                self._by_strategy[strategy_id] = st
            return st

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            strategies = {
                sid: {
                    "net_delta_btc": round(st.net_delta_btc, 8),
                    "submitted": st.submitted,
                    "rejected": st.rejected,
                    "dry_runs": st.dry_runs,
                    "open_order_ids": len(st.order_ids),
                }
                for sid, st in self._by_strategy.items()
            }
            return {
                "kill": self.cfg.kill,
                "rate_limit_n": self.cfg.rate_limit_n,
                "rate_limit_window_s": self.cfg.rate_limit_window_s,
                "max_net_delta_btc": self.cfg.max_net_delta_btc,
                "force_dry_run": self.cfg.force_dry_run,
                "stats": dict(self.stats),
                "strategies": strategies,
            }

    def check_mutate(
        self,
        strategy_id: str,
        method: str,
        params: dict[str, Any],
    ) -> tuple[bool, str]:
        """Return ``(ok, reason)``. Cancels always pass kill (flatten path)."""
        if method not in _ORDER_MUTATE:
            return True, "ok"
        if self.cfg.kill and method in _MUTATE_NEW:
            return False, "oe_kill"
        if method in _MUTATE_CANCEL:
            return True, "ok"

        with self._lock:
            st = self._by_strategy.get(strategy_id)
            if st is None:
                st = StrategyRiskState(strategy_id=strategy_id)
                self._by_strategy[strategy_id] = st

            now = time.monotonic()
            window = self.cfg.rate_limit_window_s
            while st._timestamps and now - st._timestamps[0] > window:
                st._timestamps.popleft()
            if len(st._timestamps) >= self.cfg.rate_limit_n:
                st.rejected += 1
                self.stats["rejected"] += 1
                return False, "oe_rate_limit"

            cap = self.cfg.max_net_delta_btc
            if cap > 0 and method in ("buy", "sell"):
                delta, unit_ok = _signed_delta_btc(method, params)
                if not unit_ok:
                    st.rejected += 1
                    self.stats["rejected"] += 1
                    return False, "oe_max_net_no_btc"
                projected = st.net_delta_btc + delta
                if abs(projected) > cap + 1e-12:
                    st.rejected += 1
                    self.stats["rejected"] += 1
                    return False, "oe_max_net"

            st._timestamps.append(now)
            return True, "ok"

    def record_submit(
        self,
        strategy_id: str,
        method: str,
        params: dict[str, Any],
        *,
        dry_run: bool,
        result: Any = None,
    ) -> None:
        with self._lock:
            st = self._by_strategy.get(strategy_id)
            if st is None:
                st = StrategyRiskState(strategy_id=strategy_id)
                self._by_strategy[strategy_id] = st
            if dry_run:
                st.dry_runs += 1
                self.stats["dry_run"] += 1
            else:
                st.submitted += 1
                self.stats["submitted"] += 1
            if method in ("buy", "sell"):
                delta, unit_ok = _signed_delta_btc(method, params)
                if unit_ok:
                    st.net_delta_btc += delta
            label = params.get("label")
            if isinstance(label, str) and label:
                st.labels.add(label)
            oid = _extract_order_id(result)
            if oid:
                st.order_ids.add(oid)
            if method == "cancel":
                oid2 = params.get("order_id") or params.get("id")
                if isinstance(oid2, str) and oid2 in st.order_ids:
                    st.order_ids.discard(oid2)
            if method == "cancel_all":
                st.order_ids.clear()
                st.net_delta_btc = 0.0

    def pop_session_orders(self, strategy_id: str) -> list[str]:
        with self._lock:
            st = self._by_strategy.get(strategy_id)
            if st is None:
                return []
            ids = sorted(st.order_ids)
            st.order_ids.clear()
            self.stats["cancel_on_stop"] += 1
            return ids


def _signed_delta_btc(
    method: str, params: dict[str, Any]
) -> tuple[float, bool]:
    """Return ``(signed_btc, ok)``.

    Deribit BTC futures ``amount`` is USD. Prefer explicit ``amount_btc``;
    else convert ``amount / price`` when ``price`` is present. Without a BTC
    size we refuse to track (``ok=False``) so max-net never treats USD as BTC.
    """
    amt = 0.0
    ok = False
    raw_btc = params.get("amount_btc")
    if raw_btc is not None and str(raw_btc).strip() != "":
        try:
            amt = abs(float(raw_btc))
            ok = True
        except (TypeError, ValueError):
            amt = 0.0
            ok = False
    if not ok:
        try:
            usd = abs(float(params.get("amount", params.get("size", 0.0)) or 0.0))
        except (TypeError, ValueError):
            usd = 0.0
        try:
            px = float(params.get("price") or 0.0)
        except (TypeError, ValueError):
            px = 0.0
        if usd <= 0:
            amt = 0.0
            ok = True  # zero-size mutate — nothing to add
        elif px > 0:
            amt = usd / px
            ok = True
        else:
            amt = 0.0
            ok = False
    if method == "buy":
        return amt, ok
    if method == "sell":
        return -amt, ok
    return 0.0, True


def _extract_order_id(result: Any) -> str | None:
    if not isinstance(result, dict):
        return None
    for key in ("order_id", "orderId", "id"):
        val = result.get(key)
        if isinstance(val, str) and val:
            return val
    order = result.get("order")
    if isinstance(order, dict):
        for key in ("order_id", "orderId", "id"):
            val = order.get(key)
            if isinstance(val, str) and val:
                return val
    return None


def is_order_mutate(method: str) -> bool:
    return method in _ORDER_MUTATE


def is_new_order_mutate(method: str) -> bool:
    return method in _MUTATE_NEW
