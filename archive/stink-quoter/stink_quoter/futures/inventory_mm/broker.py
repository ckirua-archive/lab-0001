"""Inventory MM broker — post-only quotes, band flatten, router integration."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

from stink_quoter.futures.inventory_mm.engine import InventoryMmEngine, MmQuoteIntent
from stink_quoter.futures.inventory_mm.sim import EXIT_MODES
from stink_quoter.futures.portfolio.router import OrderIntent, SmartOrderRouter

log = logging.getLogger("stink_quoter.futures.inventory_mm.broker")

CLI_PREFIX = "skmm"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class PositionLedger:
    """Local position sizes from SHM fills_since + periodic REST reconcile."""

    sizes: dict[str, float] = field(default_factory=dict)
    marks: dict[str, float] = field(default_factory=dict)
    fills_cursor: int = 0
    last_reconcile_mono: float = 0.0


def _order_reduces_position(side: str, inv_size: float) -> bool:
    return (side == "sell" and inv_size > 0) or (side == "buy" and inv_size < 0)


def _target_agrees_with_inventory(target_frac: float, inv_frac: float) -> bool:
    if abs(inv_frac) < 1e-9:
        return False
    return target_frac * inv_frac > 0


@dataclass
class RestingMmOrder:
    order_id: str
    cli_ord_id: str
    pair: str
    side: str
    price: float
    size: float
    arm_ts: float = 0.0


@dataclass
class InventoryMmBroker:
    client: Any
    engine: InventoryMmEngine
    router: SmartOrderRouter
    dry_run: bool = False
    size_drift_bps: float = 15.0
    price_replace_bps: float = 10.0
    hard_band_frac: float = 1.0
    exit_mode: str = "maker_only"
    position_reconcile_min_s: float = 300.0
    _resting: dict[str, RestingMmOrder] = field(default_factory=dict)  # cli_ord_id
    _ledger: PositionLedger = field(default_factory=PositionLedger)

    def __post_init__(self) -> None:
        mode = self.exit_mode.lower().strip()
        if mode not in EXIT_MODES:
            raise ValueError(f"unknown exit_mode: {self.exit_mode!r}")
        object.__setattr__(self, "exit_mode", mode)
        object.__setattr__(
            self,
            "position_reconcile_min_s",
            _env_float("STINK_MM_POSITION_RECONCILE_MIN", self.position_reconcile_min_s),
        )

    def _cli_id(self, pair: str, side: str) -> str:
        ts = int(time.time() * 1000) % 1_000_000_000
        return f"{CLI_PREFIX}_{pair.replace('PF_', '')}_{side[0]}_{ts}"

    def _apply_fill_row(self, fill: dict[str, Any]) -> bool:
        sym = str(fill.get("symbol") or fill.get("pair") or "")
        if sym not in self.engine.pairs:
            return False
        try:
            qty = float(fill.get("qty") or fill.get("size") or 0.0)
        except (TypeError, ValueError):
            return False
        if qty <= 0:
            return False
        side = str(fill.get("side") or "").lower()
        delta = qty if side.startswith("b") else -qty
        prev = self._ledger.sizes.get(sym, 0.0)
        new_size = prev + delta
        self._ledger.sizes[sym] = new_size
        try:
            px = float(fill.get("price") or 0.0)
        except (TypeError, ValueError):
            px = 0.0
        mark = px if px > 0 else self._ledger.marks.get(sym, 0.0)
        if mark > 0:
            self._ledger.marks[sym] = mark
        self.engine.update_inventory(sym, new_size, mark)
        cli = str(fill.get("cliOrdId") or fill.get("cli_ord_id") or "")
        if cli and cli.startswith(CLI_PREFIX):
            self._resting.pop(cli, None)
        return True

    def apply_fill_wake(self, *, marks: dict[str, float] | None = None) -> int:
        """Drain fills_since (SHM when enabled) and update local ledger."""
        fills_fn = getattr(self.client, "fills_since", None)
        if not callable(fills_fn):
            return 0
        if marks:
            for sym, px in marks.items():
                if px > 0:
                    self._ledger.marks[sym] = float(px)
        try:
            payload = fills_fn(self._ledger.fills_cursor) or {}
        except Exception:
            log.exception("fills_since drain failed")
            return 0
        fills = list(payload.get("fills") or [])
        new_cur = int(payload.get("cursor") or self._ledger.fills_cursor)
        applied = 0
        for fill in fills:
            if self._apply_fill_row(fill):
                applied += 1
        self._ledger.fills_cursor = max(self._ledger.fills_cursor, new_cur)
        return applied

    def sync_positions_on_wake(self, reason: str, *, marks: dict[str, float] | None = None) -> None:
        """Fill/order wake: SHM fills ledger first; REST reconcile only if interval elapsed."""
        if reason in ("fill", "order"):
            self.apply_fill_wake(marks=marks)
        self.sync_positions()

    def sync_positions(self, *, force: bool = False) -> None:
        """REST reconcile; skipped between fill wakes unless *force* or interval elapsed."""
        now = time.monotonic()
        interval = float(self.position_reconcile_min_s)
        if (
            not force
            and interval > 0
            and self._ledger.last_reconcile_mono > 0
            and (now - self._ledger.last_reconcile_mono) < interval
        ):
            return
        for row in self.client.open_positions():
            sym = str(row.get("symbol") or "")
            if sym not in self.engine.pairs:
                continue
            try:
                size = float(row.get("size") or row.get("balance") or 0.0)
            except (TypeError, ValueError):
                continue
            mid = float(row.get("markPrice") or row.get("entryPrice") or 0.0)
            self._ledger.sizes[sym] = size
            if mid > 0:
                self._ledger.marks[sym] = mid
            self.engine.update_inventory(sym, size, mid)
        self._ledger.last_reconcile_mono = now

    def reconcile(self, intents: list[MmQuoteIntent], *, bar_ts: int | None = None) -> list[dict[str, Any]]:
        """Cancel/replace on drift; submit new quotes through router."""
        marks = {i.pair: i.mid for i in intents if i.mid > 0}
        results: list[dict[str, Any]] = []
        want_keys = {(i.pair, i.side) for i in intents}

        # Orphan / drift cancel
        for key, od in list(self._resting.items()):
            tag = (od.pair, od.side)
            if tag not in want_keys:
                self.router.cancel_order(order_id=od.order_id or None, cli_ord_id=od.cli_ord_id)
                self._resting.pop(key, None)
                continue
            match = next((x for x in intents if x.pair == od.pair and x.side == od.side), None)
            if match is None:
                continue
            px_drift = abs(match.price - od.price) / max(od.price, 1e-12) * 1e4
            if px_drift >= self.price_replace_bps:
                self.router.cancel_order(order_id=od.order_id or None, cli_ord_id=od.cli_ord_id)
                self._resting.pop(key, None)

        for intent in intents:
            existing = next(
                (
                    od
                    for od in self._resting.values()
                    if od.pair == intent.pair and od.side == intent.side
                ),
                None,
            )
            if existing is not None:
                continue

            st = self.engine._state.get(intent.pair)
            inv_size = float(st.inv_size) if st is not None else 0.0
            at_hard = abs(intent.inv_frac) >= self.hard_band_frac - 1e-9
            target_agrees = _target_agrees_with_inventory(intent.target_frac, intent.inv_frac)

            # Market flatten only when explicitly configured, at hard band, and target
            # opposes inventory — never flatten just to re-enter the same side next bar.
            if (
                self.exit_mode == "hard_band_market"
                and at_hard
                and abs(inv_size) > 1e-12
                and not target_agrees
            ):
                flat = self.engine.flatten_intent(intent.pair, mid=intent.mid, taker=True)
                if flat is not None:
                    oi = OrderIntent(
                        strategy="mm",
                        pair=flat.pair,
                        side=flat.side,
                        size=flat.size,
                        price=None,
                        order_type="mkt",
                        post_only=False,
                        reduce_only=True,
                        cli_ord_id=self._cli_id(flat.pair, "f"),
                    )
                    t_submit = time.monotonic()
                    flat_out = self.router.submit(oi, bar_ts=bar_ts, marks=marks)
                    flat_out["submit_us"] = int((time.monotonic() - t_submit) * 1_000_000)
                    results.append(flat_out)
                continue

            reduce_only = _order_reduces_position(intent.side, inv_size)
            oi = OrderIntent(
                strategy="mm",
                pair=intent.pair,
                side=intent.side,
                size=intent.size,
                price=intent.price,
                post_only=True,
                reduce_only=reduce_only,
                cli_ord_id=self._cli_id(intent.pair, intent.side),
            )
            t_submit = time.monotonic()
            out = self.router.submit(oi, bar_ts=bar_ts, marks=marks)
            out["submit_us"] = int((time.monotonic() - t_submit) * 1_000_000)
            results.append(out)
            if out.get("result") not in ("error", "dry_run"):
                send = out.get("sendStatus") or out
                oid = str(send.get("order_id") or send.get("orderId") or "")
                self._resting[oi.cli_ord_id] = RestingMmOrder(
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
