"""Live order broker: reconcile desired stinks ↔ Kraken open orders + exits.

Partial fills are accounted via :class:`Portfolio` — exits use actual filled
base qty, and by default the unfilled remainder is cancelled after the first
fill starts (see ``portfolio.cancel_remainder_on_partial``).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stink_quoter.strategy.exit_logic import ExitBook

from .engine import DesiredOrder, LivePosition, MultipairEngine
from .exchange import PairMeta, round_price, round_volume
from .kraken_private import KrakenPrivateClient
from .kraken_rest import is_rate_limit_error
from .market import TickerSnap
from .portfolio import DEFAULT_STATE_PATH, Portfolio
from .quote_policy import (
    QuotePolicy,
    is_post_only_reject,
    load_quote_policy,
    nudge_buy_limit_away_from_mid,
    should_replace_limit,
)

log = logging.getLogger("stink_quoter.live.broker")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)

# userref namespace for stink buys (Kraken int32) — legacy open orders.
# New live placements use cl_ord_id via KrakenRestClient (prefix sk/ex).
USERREF_STINK = 71001
USERREF_EXIT = 71002
CL_ORD_PREFIX_STINK = "sk"


def _is_stink_entry(row: dict[str, Any], uref: int) -> bool:
    """True for stink buys (cl_ord_id sk* or legacy USERREF_STINK)."""
    cid = str(row.get("cl_ord_id") or "")
    if cid.startswith(CL_ORD_PREFIX_STINK):
        return True
    if cid.startswith("ex"):
        return False
    return uref == USERREF_STINK


@dataclass
class ManagedOrder:
    txid: str
    pair: str
    side: str
    price: float
    volume: float
    vol_exec: float = 0.0
    userref: int = USERREF_STINK
    cl_ord_id: str | None = None


@dataclass
class BrokerState:
    open_buys: dict[str, ManagedOrder] = field(default_factory=dict)  # txid → order
    pending_entry_txids: dict[str, DesiredOrder] = field(default_factory=dict)
    kill_latched: bool = False
    # When True, resting buys already cleared for unarmed/inventory-full — skip cancel spam.
    buys_cleared: bool = True
    # pair → unix ts until which we skip re-posts after post-only reject
    post_only_cooldown_until: dict[str, float] = field(default_factory=dict)
    # pair → cumulative extra stink nudge (bps) applied on next place
    post_only_nudge_bps: dict[str, float] = field(default_factory=dict)


class LiveBroker:
    """Places / cancels post-only GTC buys; market-sells timed exits."""

    def __init__(
        self,
        client: KrakenPrivateClient,
        engine: MultipairEngine,
        pair_meta: dict[str, PairMeta],
        *,
        max_open_orders: int = 7,
        price_replace_bps: float | None = None,
        dry_validate_only: bool = False,
        portfolio: Portfolio | None = None,
        state_path: Path | None = None,
        cancel_remainder_on_partial: bool = True,
        quote_policy: QuotePolicy | None = None,
    ) -> None:
        self.client = client
        self.engine = engine
        self.pair_meta = pair_meta
        self.max_open_orders = max_open_orders
        self.policy = quote_policy or load_quote_policy()
        # Prefer explicit arg; else policy.amend_bps (default 12, was 5).
        self.price_replace_bps = (
            float(price_replace_bps)
            if price_replace_bps is not None
            else float(self.policy.amend_bps)
        )
        self.dry_validate_only = dry_validate_only
        self.state = BrokerState()
        # Optional mid hints for post-only nudge (pair → mid); set by runner each cycle.
        self._mids: dict[str, float] = {}
        # Min seconds between OpenOrders REST polls (WS mid cycles are ~2–3s).
        self.order_sync_min_s = max(0.0, _env_float("STINK_ORDER_SYNC_MIN_S", 10.0))
        self._last_order_sync_mono = 0.0
        self._cached_open_raw: dict[str, dict[str, Any]] = {}
        self.exit_mkt_fallback_s = max(
            1.0, _env_float("STINK_SPOT_EXIT_MKT_FALLBACK_S", 45.0)
        )
        self.exit_requote_bps = max(0.0, _env_float("STINK_SPOT_EXIT_REQUOTE_BPS", 5.0))
        if portfolio is not None:
            self.portfolio = portfolio
        else:
            path = Path(state_path or DEFAULT_STATE_PATH)
            self.portfolio = Portfolio.load(
                path, cancel_remainder_on_partial=cancel_remainder_on_partial
            )
            self.portfolio.cancel_remainder_on_partial = cancel_remainder_on_partial
        self._restore_engine_from_portfolio()

    def set_mids(self, mids: dict[str, float]) -> None:
        """Update mid hints used for post-only stink nudges."""
        self._mids = {str(k): float(v) for k, v in mids.items() if v and float(v) > 0}

    def persist(self) -> None:
        """Write lightweight portfolio state (inventory + working entries)."""
        # Mirror trail book / PnL from engine into portfolio before save
        for pos in self.engine.state.open_positions:
            book = pos.exit_book
            self.portfolio.sync_exit_book(
                pos.pair,
                peak_px=book.peak_px if book else None,
                trail_stop=book.trail_stop if book else None,
                trail_armed=book.trail_armed if book else None,
                tp_px=book.tp_px if book else None,
                scaled_out=book.scaled_out if book else None,
            )
            lot = self.portfolio.inventory.get(pos.pair)
            if lot is not None:
                lot.qty = float(pos.size)
                lot.avg_entry = float(pos.fill_px)
                lot.exit_ts = float(pos.exit_ts)
                lot.fill_ts = float(pos.fill_ts)
                lot.depth = float(pos.depth)
                lot.ref_high = float(pos.ref_high_at_fill)
                lot.orig_size = float(pos.orig_size or pos.size)
                lot.entry_txid = pos.entry_txid or lot.entry_txid
        self.portfolio.realized_pnl = float(self.engine.state.realized_pnl)
        self.portfolio.day_pnl = float(self.engine.state.day_pnl)
        self.portfolio.day_key = str(self.engine.state.day_key)
        try:
            self.portfolio.save()
        except Exception:
            log.exception("portfolio persist failed")

    def _restore_engine_from_portfolio(self) -> None:
        """Seed engine open positions from persisted inventory (restart safety)."""
        if not self.portfolio.inventory:
            return
        # Rehydrate pending entries for fill sync
        for leg in self.portfolio.entries.values():
            if leg.txid not in self.state.pending_entry_txids:
                self.state.pending_entry_txids[leg.txid] = DesiredOrder(
                    pair=leg.pair,
                    depth=leg.depth,
                    limit=leg.limit or leg.avg_entry,
                    size=leg.desired_qty,
                    ref_high=leg.ref_high if leg.ref_high == leg.ref_high else 0.0,
                    risk_usd=0.0,
                    sizing="resume",
                )
        for pair, lot in self.portfolio.inventory.items():
            if lot.qty <= 0:
                continue
            if self.engine.open_position_for(pair) is not None:
                continue
            book = ExitBook(
                tp_px=lot.tp_px,
                peak_px=lot.peak_px if lot.peak_px == lot.peak_px else lot.avg_entry,
                trail_stop=lot.trail_stop,
                trail_armed=lot.trail_armed,
                scaled_out=lot.scaled_out,
                ref_high_at_fill=lot.ref_high,
            )
            self.engine.register_fill(
                pair,
                fill_px=lot.avg_entry,
                size=lot.qty,
                depth=lot.depth,
                now=lot.fill_ts or time.time(),
                entry_txid=lot.entry_txid,
                ref_high=lot.ref_high,
                exit_ts=lot.exit_ts,
                exit_book=book,
            )
            # Preserve original exit clock / size
            pos = self.engine.open_position_for(pair)
            if pos is not None:
                if lot.exit_ts > 0:
                    pos.exit_ts = float(lot.exit_ts)
                if lot.fill_ts > 0:
                    pos.fill_ts = float(lot.fill_ts)
                pos.orig_size = float(lot.orig_size or lot.qty)
            log.info(
                "restored inventory pair=%s qty=%.8g avg=%.6g exit_ts=%.0f",
                pair,
                lot.qty,
                lot.avg_entry,
                lot.exit_ts,
            )

    def sync_open_orders(self, *, force: bool = False) -> dict[str, dict[str, Any]]:
        """Refresh local open-buy book from OpenOrders.

        Gated by ``STINK_ORDER_SYNC_MIN_S`` (default 10s) so fast WS-mid cycles do
        not REST-poll every wake. Pass ``force=True`` after sends/cancels or when
        reconciling must see a fresh exchange book.
        """
        now = time.monotonic()
        min_s = float(self.order_sync_min_s)
        # Slightly tighter while entries are working so fills aren't lagged a full window.
        if self.state.pending_entry_txids and min_s > 5.0:
            min_s = 5.0
        if (
            not force
            and min_s > 0
            and self._last_order_sync_mono > 0
            and (now - self._last_order_sync_mono) < min_s
        ):
            self._apply_open_orders_raw(self._cached_open_raw)
            return self._cached_open_raw
        try:
            raw = self.client.open_orders()
        except Exception as e:
            if is_rate_limit_error(str(e)):
                log.warning(
                    "OpenOrders rate-limited; keeping local book (n=%d) err=%s",
                    len(self._cached_open_raw),
                    e,
                )
                self._apply_open_orders_raw(self._cached_open_raw)
                return self._cached_open_raw
            log.exception("OpenOrders sync failed")
            self._apply_open_orders_raw(self._cached_open_raw)
            return self._cached_open_raw
        self._cached_open_raw = dict(raw or {})
        self._last_order_sync_mono = now
        self._apply_open_orders_raw(self._cached_open_raw)
        return self._cached_open_raw

    def _apply_open_orders_raw(self, raw: dict[str, dict[str, Any]]) -> None:
        buys: dict[str, ManagedOrder] = {}
        for txid, row in raw.items():
            descr = row.get("descr") or {}
            if str(descr.get("type") or "").lower() != "buy":
                continue
            pair = str(descr.get("pair") or "")
            meta = self.pair_meta.get(pair)
            alt = meta.altname if meta else pair
            try:
                px = float(descr.get("price") or row.get("avg_price") or 0)
                vol = float(row.get("vol") or 0)
                vol_exec = float(row.get("vol_exec") or 0)
                rem = vol - vol_exec
            except (TypeError, ValueError):
                continue
            if rem <= 0 and vol_exec <= 0:
                continue
            uref = int(row.get("userref") or 0) or USERREF_STINK
            cid = str(row.get("cl_ord_id") or "") or None
            buys[txid] = ManagedOrder(
                txid=txid,
                pair=alt,
                side="buy",
                price=px,
                volume=rem if rem > 0 else vol,
                vol_exec=vol_exec,
                userref=uref,
                cl_ord_id=cid,
            )
            # Restart resilience: track unknown open stink buys for fill detect
            if txid not in self.state.pending_entry_txids and _is_stink_entry(row, uref):
                self.state.pending_entry_txids[txid] = DesiredOrder(
                    pair=alt,
                    depth=0.02,
                    limit=px,
                    size=vol if vol > 0 else rem,
                    ref_high=px / 0.98 if px else 0.0,
                    risk_usd=0.0,
                    sizing="resume",
                )
            if txid not in self.portfolio.entries and _is_stink_entry(row, uref):
                self.portfolio.track_entry(
                    txid,
                    alt,
                    desired_qty=vol if vol > 0 else rem + vol_exec,
                    depth=0.02,
                    limit=px,
                    ref_high=px / 0.98 if px else None,
                )
        self.state.open_buys = buys

    def detect_fills(self) -> None:
        """Sync partial/full fills from open + closed entry orders; cancel remainders."""
        # Single OpenOrders fetch (gated); previously called sync + open_orders again.
        open_raw = self.sync_open_orders()
        still_open = set(open_raw.keys())

        # 1) Sync still-open tracked entries (partial vol_exec while resting)
        for txid in list(self.state.pending_entry_txids.keys()):
            if txid not in still_open:
                continue
            row = open_raw.get(txid) or {}
            self._apply_order_row(txid, row, status=str(row.get("status") or "open"))

        # 2) Query orders that left the open book (filled / canceled / expired)
        check = [txid for txid in self.state.pending_entry_txids if txid not in still_open]
        # Also query portfolio entries not in pending (restart edge)
        for txid in list(self.portfolio.entries.keys()):
            if txid not in still_open and txid not in check:
                check.append(txid)
        if check:
            try:
                details = self.client.query_orders(check)
            except Exception:
                log.exception("QueryOrders failed for fill detect")
                details = {}
            for txid in check:
                row = details.get(txid) or {}
                status = str(row.get("status") or "")
                self._apply_order_row(txid, row, status=status)
                # Stop tracking terminal empties; keep until promoted+handled
                leg = self.portfolio.entries.get(txid)
                if leg is None:
                    self.state.pending_entry_txids.pop(txid, None)
                elif leg.status in ("filled", "canceled") and (
                    leg.remainder_cancelled or leg.remaining_qty <= 1e-12 or leg.filled_qty <= 1e-12
                ):
                    self.state.pending_entry_txids.pop(txid, None)
                    if leg.filled_qty <= 1e-12:
                        self.portfolio.drop_entry(txid)

        self.persist()

    def _apply_order_row(self, txid: str, row: dict[str, Any], *, status: str) -> None:
        od = self.state.pending_entry_txids.get(txid)
        if txid not in self.portfolio.entries:
            if od is None and not row:
                return
            pair = od.pair if od else str((row.get("descr") or {}).get("pair") or "")
            meta = self.pair_meta.get(pair)
            if meta:
                pair = meta.altname
            try:
                vol = float(row.get("vol") or (od.size if od else 0) or 0)
            except (TypeError, ValueError):
                vol = float(od.size) if od else 0.0
            self.portfolio.track_entry(
                txid,
                pair,
                desired_qty=vol,
                depth=float(od.depth) if od else 0.02,
                limit=float(od.limit) if od else float((row.get("descr") or {}).get("price") or 0),
                ref_high=float(od.ref_high) if od is not None else None,
            )

        try:
            vol = float(row.get("vol") or 0)
            vol_exec = float(row.get("vol_exec") or 0)
            avg = float(row.get("avg_price") or 0)
        except (TypeError, ValueError):
            return

        result = self.portfolio.sync_order(
            txid, vol=vol or None, vol_exec=vol_exec, avg_price=avg, status=status
        )
        leg = result.leg
        if result.kind == "none" and not result.cancel_remainder:
            return

        if result.kind in ("promote", "resize") and leg.filled_qty > 0 and leg.avg_entry > 0:
            if len(self.engine.state.open_positions) >= self.engine.params.max_positions:
                if self.engine.open_position_for(leg.pair) is None:
                    log.warning(
                        "fill on %s but inventory full — leaving base untracked qty=%.8g",
                        leg.pair,
                        leg.filled_qty,
                    )
                else:
                    self.engine.register_fill(
                        leg.pair,
                        fill_px=leg.avg_entry,
                        size=leg.filled_qty,
                        depth=leg.depth,
                        entry_txid=txid,
                        ref_high=leg.ref_high if leg.ref_high == leg.ref_high else None,
                    )
            else:
                self.engine.register_fill(
                    leg.pair,
                    fill_px=leg.avg_entry,
                    size=leg.filled_qty,
                    depth=leg.depth,
                    entry_txid=txid,
                    ref_high=leg.ref_high if leg.ref_high == leg.ref_high else None,
                )
            # Align portfolio exit clock with engine
            pos = self.engine.open_position_for(leg.pair)
            if pos is not None:
                lot = self.portfolio.inventory.get(leg.pair)
                if lot is not None:
                    lot.exit_ts = float(pos.exit_ts)
                    lot.fill_ts = float(pos.fill_ts)
                    lot.qty = float(pos.size)
                    lot.avg_entry = float(pos.fill_px)

        if result.cancel_remainder:
            self._cancel_remainder(txid, reason="partial_fill")

        # Global max1: after any inventory promote, cancel other resting buys
        if result.kind == "promote" and self.engine.params.max_positions <= 1:
            self.cancel_all_buys(reason="post_fill", except_txid=txid)
            # except_txid already cancelled as remainder; ensure it's marked
            if txid in self.state.open_buys:
                self._cancel_remainder(txid, reason="post_fill")

    def _cancel_remainder(self, txid: str, *, reason: str) -> None:
        try:
            if not self.dry_validate_only:
                self.client.cancel_order(txid)
            log.info("cancelled remainder txid=%s reason=%s", txid, reason)
        except Exception:
            log.exception("cancel remainder failed txid=%s", txid)
        self.portfolio.mark_remainder_cancelled(txid)
        self.state.open_buys.pop(txid, None)

    def cancel_all_buys(
        self,
        *,
        reason: str = "",
        except_txid: str | None = None,
        force: bool = False,
    ) -> None:
        """Cancel resting stink buys once.

        When ``buys_cleared`` is already True and local book is empty, skip the
        OpenOrders + Cancel round-trip unless ``force`` (or ``except_txid``).
        """
        if (
            not force
            and except_txid is None
            and self.state.buys_cleared
            and not self.state.open_buys
        ):
            return
        self.sync_open_orders()
        if not self.state.open_buys and except_txid is None:
            self.state.buys_cleared = True
            return
        for txid in list(self.state.open_buys.keys()):
            if except_txid and txid == except_txid:
                continue
            try:
                if not self.dry_validate_only:
                    self.client.cancel_order(txid)
                log.info("cancelled buy %s reason=%s", txid, reason)
            except Exception:
                log.exception("cancel failed txid=%s", txid)
            self.portfolio.mark_remainder_cancelled(txid)
            self.state.pending_entry_txids.pop(txid, None)
        if except_txid:
            self.state.open_buys = {
                k: v for k, v in self.state.open_buys.items() if k == except_txid
            }
            self.state.buys_cleared = len(self.state.open_buys) == 0
        else:
            self.state.open_buys.clear()
            self.state.buys_cleared = True

    def kill(self) -> None:
        self.state.kill_latched = True
        try:
            self.client.cancel_all()
        except Exception:
            log.exception("CancelAll failed; falling back to per-order cancel")
            self.cancel_all_buys(reason="kill", force=True)
        self.state.buys_cleared = True
        log.error("KILL SWITCH engaged — all orders cancelled")
        self.persist()

    def _pair_in_cooldown(self, pair: str, *, now: float) -> bool:
        until = self.state.post_only_cooldown_until.get(pair, 0.0)
        return until > now

    def _note_post_only_reject(self, pair: str, *, now: float) -> None:
        cool = float(self.policy.post_only_cooldown_s)
        self.state.post_only_cooldown_until[pair] = now + cool
        bump = float(self.policy.post_only_nudge_bps)
        prev = self.state.post_only_nudge_bps.get(pair, 0.0)
        # Cap cumulative nudge so we don't chase off into dust forever.
        self.state.post_only_nudge_bps[pair] = min(50.0, prev + bump)
        log.warning(
            "post-only reject pair=%s cooldown=%.0fs nudge_bps=%.1f",
            pair,
            cool,
            self.state.post_only_nudge_bps[pair],
        )

    def _clear_post_only_nudge(self, pair: str) -> None:
        self.state.post_only_nudge_bps.pop(pair, None)
        self.state.post_only_cooldown_until.pop(pair, None)

    def reconcile_buys(self, desired: list[DesiredOrder]) -> None:
        if self.state.kill_latched:
            return
        now = time.time()
        if len(self.engine.state.open_positions) >= self.engine.params.max_positions:
            self.cancel_all_buys(reason="inventory_full")
            self.persist()
            return

        desired_by_pair = {d.pair: d for d in desired}
        # Cap count
        if len(desired_by_pair) > self.max_open_orders:
            # Keep highest depth (deepest stink) first — more selective
            ranked = sorted(desired_by_pair.values(), key=lambda d: d.depth, reverse=True)
            desired_by_pair = {d.pair: d for d in ranked[: self.max_open_orders]}

        # Unarmed / no desired quotes: cancel resting once, then idle (no CancelAll spam).
        if not desired_by_pair:
            self.cancel_all_buys(reason="unarmed")
            self.persist()
            return

        self.state.buys_cleared = False
        self.sync_open_orders()

        # Cancel buys for pairs no longer desired or price drifted past amend threshold.
        for txid, mo in list(self.state.open_buys.items()):
            want = desired_by_pair.get(mo.pair)
            if want is None:
                try:
                    if not self.dry_validate_only:
                        self.client.cancel_order(txid)
                    log.info("cancelled obsolete buy %s pair=%s", txid, mo.pair)
                except Exception:
                    log.exception("cancel obsolete %s", txid)
                self.portfolio.mark_remainder_cancelled(txid)
                self.state.pending_entry_txids.pop(txid, None)
                self.state.open_buys.pop(txid, None)
                continue
            if mo.price > 0 and should_replace_limit(
                mo.price, want.limit, self.price_replace_bps
            ):
                drift_bps = abs(want.limit - mo.price) / mo.price * 1e4
                try:
                    if not self.dry_validate_only:
                        self.client.cancel_order(txid)
                    log.info(
                        "replace cancel %s drift_bps=%.1f amend_thr=%.1f old=%.6g new=%.6g",
                        txid,
                        drift_bps,
                        self.price_replace_bps,
                        mo.price,
                        want.limit,
                    )
                except Exception:
                    log.exception("cancel for replace failed %s", txid)
                self.portfolio.mark_remainder_cancelled(txid)
                self.state.pending_entry_txids.pop(txid, None)
                self.state.open_buys.pop(txid, None)
            # else: within amend threshold — leave resting (no cancel+repost)

        self.sync_open_orders(force=True)
        resting_pairs = {mo.pair for mo in self.state.open_buys.values()}

        for pair, od in desired_by_pair.items():
            if pair in resting_pairs:
                continue
            if self._pair_in_cooldown(pair, now=now):
                rem = self.state.post_only_cooldown_until[pair] - now
                log.debug("skip place %s post-only cooldown %.1fs left", pair, rem)
                continue
            if len(self.state.open_buys) >= self.max_open_orders:
                break
            meta = self.pair_meta.get(pair)
            if meta is None:
                log.warning("no meta for %s; skip place", pair)
                continue
            limit = float(od.limit)
            extra_nudge = self.state.post_only_nudge_bps.get(pair, 0.0)
            if extra_nudge > 0:
                mid = self._mids.get(pair)
                limit = nudge_buy_limit_away_from_mid(limit, mid, extra_nudge)
            px = round_price(limit, meta)
            vol = round_volume(od.size, meta)
            if vol < meta.ordermin:
                log.warning("skip %s vol %.8g < ordermin %.8g", pair, vol, meta.ordermin)
                continue
            px_s = f"{px:.{meta.pair_decimals}f}"
            vol_s = f"{vol:.{meta.lot_decimals}f}"
            try:
                if self.dry_validate_only:
                    self.client.add_order(
                        pair=pair,
                        side="buy",
                        volume=vol_s,
                        price=px_s,
                        oflags="post",
                        validate=True,
                        userref=USERREF_STINK,
                    )
                    continue
                result = self.client.add_order(
                    pair=pair,
                    side="buy",
                    volume=vol_s,
                    price=px_s,
                    oflags="post",
                    validate=False,
                    userref=USERREF_STINK,
                )
                txids = result.get("txid") or []
                place_od = od
                if extra_nudge > 0 and abs(limit - od.limit) > 0:
                    place_od = DesiredOrder(
                        pair=od.pair,
                        depth=od.depth,
                        limit=float(limit),
                        size=od.size,
                        ref_high=od.ref_high,
                        risk_usd=od.risk_usd,
                        sizing=od.sizing,
                        bumped_min=od.bumped_min,
                    )
                for txid in txids:
                    self.state.pending_entry_txids[txid] = place_od
                    self.portfolio.track_entry(
                        txid,
                        pair,
                        desired_qty=float(vol),
                        depth=od.depth,
                        limit=float(px),
                        ref_high=od.ref_high,
                    )
                    self.state.open_buys[txid] = ManagedOrder(
                        txid=txid, pair=pair, side="buy", price=px, volume=vol
                    )
                # Successful place clears reject nudge / cooldown for this pair.
                self._clear_post_only_nudge(pair)
            except Exception as e:
                if is_post_only_reject(e):
                    self._note_post_only_reject(pair, now=now)
                else:
                    log.warning("AddOrder failed pair=%s: %s", pair, e)
        self.persist()

    def _spot_exit_qty(self, pos: LivePosition) -> tuple[float, float, PairMeta] | None:
        meta = self.pair_meta.get(pos.pair)
        if meta is None:
            log.error("cannot exit %s — missing meta", pos.pair)
            return None
        frac = float(getattr(pos, "pending_exit_frac", 1.0) or 1.0)
        frac = min(max(frac, 0.0), 1.0)
        inv = self.portfolio.inventory_qty(pos.pair)
        base_qty = float(pos.size)
        if inv > 0:
            base_qty = min(base_qty, inv) if base_qty > 0 else inv
            if abs(float(pos.size) - inv) > 1e-12:
                pos.size = inv
                base_qty = inv
        qty = base_qty * frac
        vol = round_volume(qty, meta)
        if vol <= 0:
            return None
        rem = float(base_qty) - vol
        if 0 < rem < float(meta.ordermin or 0):
            vol = round_volume(float(base_qty), meta)
            frac = 1.0
        return float(vol), frac, meta

    def _fee_hurdle_allows_market(self, pos: LivePosition, ticker: TickerSnap) -> bool:
        reason = str(getattr(pos, "pending_exit_reason", "") or "")
        if reason == "sl":
            return True
        from stink_quoter.strategy.exit_logic import exit_gross_meets_min

        px = float(ticker.last) if ticker.last > 0 else float(ticker.mid)
        return exit_gross_meets_min(self.engine.params, pos.fill_px, px, long=True)

    def _cancel_spot_exit_maker(self, pos: LivePosition) -> None:
        txid = str(pos.exit_maker_txid or "")
        if not txid:
            pos.exit_maker_txid = ""
            pos.exit_maker_deadline = 0.0
            return
        if self.dry_validate_only:
            pos.exit_maker_txid = ""
            return
        try:
            self.client.cancel_order(txid)
        except Exception:
            log.warning("cancel spot exit maker failed pair=%s txid=%s", pos.pair, txid, exc_info=True)
        pos.exit_maker_txid = ""
        pos.exit_maker_deadline = 0.0

    def _place_spot_exit_maker(
        self, pos: LivePosition, ticker: TickerSnap, vol: float, meta: PairMeta, reason: str
    ) -> bool:
        bid = float(ticker.bid) if ticker.bid > 0 else float(ticker.mid)
        px = round_price(bid, meta)
        mid = float(ticker.mid) if ticker.mid > 0 else px
        now = time.time()
        if pos.exit_arm_ts <= 0:
            pos.exit_arm_ts = now
        pos.exit_maker_limit_px = px
        pos.exit_maker_mid_at_place = mid
        pos.exit_maker_deadline = now + float(self.exit_mkt_fallback_s)
        vol_s = f"{vol:.{meta.lot_decimals}f}"
        px_s = f"{px:.{meta.pair_decimals}f}"
        try:
            if self.dry_validate_only:
                self.client.add_order(
                    pair=pos.pair,
                    side="sell",
                    volume=vol_s,
                    price=px_s,
                    oflags="post",
                    validate=True,
                    userref=USERREF_EXIT,
                )
                self.engine.close_position(pos, px, f"{reason}_validate", size=vol)
                self.portfolio.apply_exit(pos.pair, vol)
                return True
            result = self.client.add_order(
                pair=pos.pair,
                side="sell",
                volume=vol_s,
                price=px_s,
                oflags="post",
                validate=False,
                userref=USERREF_EXIT,
            )
            txids = result.get("txid") or []
            txid = txids[0] if txids else ""
            log.info(
                "EXIT_ORDER type=lmt pair=%s px=%s vol=%s reason=%s txid=%s",
                pos.pair,
                px_s,
                vol_s,
                reason,
                txid or "-",
            )
            if txid:
                pos.exit_maker_txid = txid
            return bool(txid)
        except Exception:
            log.exception("spot exit maker failed pair=%s", pos.pair)
            return False

    def _place_spot_exit_market(
        self, pos: LivePosition, ticker: TickerSnap, vol: float, meta: PairMeta, reason: str
    ) -> None:
        vol_s = f"{vol:.{meta.lot_decimals}f}"
        px = float(ticker.last) if ticker.last > 0 else float(ticker.mid)
        try:
            if self.dry_validate_only:
                self.client.add_market_order(
                    pair=pos.pair, side="sell", volume=vol_s, validate=True, userref=USERREF_EXIT
                )
                self.engine.close_position(pos, px, f"{reason}_validate", size=vol)
                self.portfolio.apply_exit(pos.pair, vol)
                return
            result = self.client.add_market_order(
                pair=pos.pair, side="sell", volume=vol_s, validate=False, userref=USERREF_EXIT
            )
            txids = result.get("txid") or []
            exit_txid = txids[0] if txids else ""
            log.info(
                "EXIT_ORDER type=mkt pair=%s vol=%s reason=%s txid=%s",
                pos.pair,
                vol_s,
                reason,
                exit_txid or "-",
            )
            if exit_txid:
                try:
                    time.sleep(0.4)
                    det = self.client.query_orders([exit_txid])
                    row = det.get(exit_txid) or {}
                    if float(row.get("avg_price") or 0) > 0:
                        px = float(row["avg_price"])
                except Exception:
                    log.exception("exit QueryOrders failed")
            fee = self.engine.fee
            notional_in = pos.fill_px * vol
            notional_out = px * vol
            pnl = (px - pos.fill_px) * vol - fee * (notional_in + notional_out)
            self.engine.close_position(pos, px, reason, exit_txid=exit_txid, size=vol)
            self.portfolio.apply_exit(pos.pair, vol, pnl=float(pnl))
        except Exception:
            log.exception("spot exit market failed pair=%s", pos.pair)

    def advance_exit_orders(self, tickers: dict[str, TickerSnap]) -> None:
        for pos in list(self.engine.state.open_positions):
            if not pos.exit_maker_txid or not pos.open:
                continue
            ticker = tickers.get(pos.pair)
            if ticker is None:
                continue
            reason = str(getattr(pos, "pending_exit_reason", "") or "timeout")
            pack = self._spot_exit_qty(pos)
            if pack is None:
                continue
            vol, _frac, meta = pack
            mid = float(ticker.mid) if ticker.mid > 0 else float(ticker.last)
            now = time.time()
            if (
                pos.exit_maker_mid_at_place > 0
                and mid > 0
                and self.exit_requote_bps > 0
                and now < float(pos.exit_maker_deadline)
            ):
                drift_bps = abs(mid - pos.exit_maker_mid_at_place) / mid * 1e4
                if drift_bps >= self.exit_requote_bps:
                    self._cancel_spot_exit_maker(pos)
                    self._place_spot_exit_maker(pos, ticker, vol, meta, reason)
                    continue
            if now < float(pos.exit_maker_deadline):
                continue
            if not self._fee_hurdle_allows_market(pos, ticker):
                log.info("exit_mkt_fallback blocked fee_hurdle pair=%s", pos.pair)
                self._cancel_spot_exit_maker(pos)
                continue
            log.info("EXIT_MKT_FALLBACK pair=%s reason=%s", pos.pair, reason)
            self._cancel_spot_exit_maker(pos)
            self._place_spot_exit_market(pos, ticker, vol, meta, reason)

    def execute_exits(
        self,
        due: list[LivePosition],
        tickers: dict[str, TickerSnap],
    ) -> None:
        for pos in due:
            if not pos.open:
                continue
            if pos.exit_maker_txid:
                continue
            ticker = tickers.get(pos.pair)
            if ticker is None:
                continue
            reason = str(getattr(pos, "pending_exit_reason", "") or "timeout")
            pack = self._spot_exit_qty(pos)
            if pack is None:
                continue
            vol, _frac, meta = pack
            self._place_spot_exit_maker(pos, ticker, vol, meta, reason)
        self.advance_exit_orders(tickers)
        self.persist()
