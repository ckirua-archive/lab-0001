"""Tick MM broker — post-only two-sided quotes via SmartOrderRouter."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from stink_quoter.futures.portfolio.router import OrderIntent, SmartOrderRouter
from stink_quoter.futures.tick_mm.engine import TickMmEngine, TickQuoteIntent

log = logging.getLogger("stink_quoter.futures.tick_mm.broker")

CLI_PREFIX = "sktmm"
STRATEGY = "tick_mm"


def _order_reduces_position(side: str, inv_size: float) -> bool:
    return (side == "sell" and inv_size > 0) or (side == "buy" and inv_size < 0)


@dataclass
class RestingTickOrder:
    order_id: str
    cli_ord_id: str
    pair: str
    side: str
    price: float
    size: float
    arm_ts: float = 0.0


@dataclass
class TickMmBroker:
    client: Any
    engine: TickMmEngine
    router: SmartOrderRouter
    dry_run: bool = True
    price_replace_bps: float = 8.0
    _resting: dict[str, RestingTickOrder] = field(default_factory=dict)

    def _cli_id(self, pair: str, side: str) -> str:
        ts = int(time.time() * 1000) % 1_000_000_000
        return f"{CLI_PREFIX}_{pair.replace('PF_', '')}_{side[0]}_{ts}"

    def sync_positions(self) -> None:
        for row in self.client.open_positions():
            sym = str(row.get("symbol") or "")
            if sym not in self.engine.pairs:
                continue
            try:
                size = float(row.get("size") or row.get("balance") or 0.0)
            except (TypeError, ValueError):
                continue
            mid = float(row.get("markPrice") or row.get("entryPrice") or 0.0)
            self.engine.update_inventory(sym, size, mid)

    def reconcile(
        self,
        intents: list[TickQuoteIntent],
        *,
        bar_ts: int | None = None,
        reason: str = "ticker",
    ) -> list[dict[str, Any]]:
        marks = {i.pair: i.mid for i in intents if i.mid > 0}
        results: list[dict[str, Any]] = []
        want_keys = {(i.pair, i.side) for i in intents}

        for _key, od in list(self._resting.items()):
            tag = (od.pair, od.side)
            if tag not in want_keys:
                self.router.cancel_order(order_id=od.order_id or None, cli_ord_id=od.cli_ord_id)
                self._resting.pop(_key, None)
                continue
            match = next((x for x in intents if x.pair == od.pair and x.side == od.side), None)
            if match is None:
                continue
            px_drift = abs(match.price - od.price) / max(od.price, 1e-12) * 1e4
            if px_drift >= self.price_replace_bps:
                self.router.cancel_order(order_id=od.order_id or None, cli_ord_id=od.cli_ord_id)
                self._resting.pop(_key, None)

        for intent in intents:
            existing = next(
                (od for od in self._resting.values() if od.pair == intent.pair and od.side == intent.side),
                None,
            )
            if existing is not None:
                continue

            st = self.engine._state.get(intent.pair)
            inv_size = float(st.inv_size) if st is not None else 0.0
            cross = abs(float(intent.decision.cross_unwind)) > 1e-12
            reduce_only = _order_reduces_position(intent.side, inv_size) or cross
            oi = OrderIntent(
                strategy=STRATEGY,
                pair=intent.pair,
                side=intent.side,
                size=intent.size,
                price=intent.price,
                order_type="mkt" if cross else "lmt",
                post_only=not cross,
                reduce_only=reduce_only,
                cli_ord_id=self._cli_id(intent.pair, intent.side),
            )
            t0 = time.monotonic()
            out = self.router.submit(oi, bar_ts=bar_ts, marks=marks)
            submit_us = (time.monotonic() - t0) * 1e6
            results.append(out)
            dec = intent.decision
            log.info(
                "tick_mm requote %s reason=%s bid=%.2f ask=%.2f fv=%.2f skew=%.6f "
                "spread_mult=%.3f signals=%s quotes=%d dry=%s submit_us=%.0f",
                intent.pair,
                reason,
                dec.bid,
                dec.ask,
                dec.fv,
                dec.skew,
                dec.spread_mult,
                ",".join(dec.signal_ids),
                len(intents),
                self.dry_run,
                submit_us,
            )
            if out.get("result") not in ("error", "dry_run"):
                send = out.get("sendStatus") or out
                oid = str(send.get("order_id") or send.get("orderId") or "")
                self._resting[oi.cli_ord_id] = RestingTickOrder(
                    order_id=oid,
                    cli_ord_id=oi.cli_ord_id,
                    pair=intent.pair,
                    side=intent.side,
                    price=intent.price,
                    size=intent.size,
                    arm_ts=time.time(),
                )
        return results

    def cancel_all(self) -> dict[str, Any]:
        self._resting.clear()
        return self.router.cancel_all()


__all__ = ["TickMmBroker", "RestingTickOrder", "STRATEGY"]
