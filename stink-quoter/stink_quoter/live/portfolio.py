"""Partial-fill accounting and inventory-correct exit sizes for live stink.

Per entry order we track desired / filled / remaining qty and avg entry.
On each poll the broker syncs ``vol`` / ``vol_exec`` / ``avg_price`` from
Kraken OpenOrders + QueryOrders.

**Partial-fill policy (default):** ``cancel_remainder_on_partial=True``.
Once any base quantity executes on an entry (``filled_qty > 0``), cancel the
unfilled remainder and treat **actual filled qty** as inventory for trail /
timeout market sells — never the intended order size.

Lightweight state is persisted to ``logs/stink_live_state.json`` so a restart
keeps inventory awareness (qty, avg entry, exit horizon clock).
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

log = logging.getLogger("stink_quoter.live.portfolio")

STATE_VERSION = 1
DEFAULT_STATE_PATH = Path(__file__).resolve().parents[2] / "logs" / "stink_live_state.json"

_EPS = 1e-12

FillKind = Literal["none", "promote", "resize", "closed_flat"]


@dataclass(slots=True)
class EntryLeg:
    """Working (or recently completed) entry order fill state."""

    txid: str
    pair: str
    desired_qty: float
    filled_qty: float = 0.0
    avg_entry: float = 0.0
    depth: float = 0.02
    ref_high: float = float("nan")
    limit: float = 0.0
    status: str = "pending"  # pending | open | partial | filled | canceled
    remainder_cancelled: bool = False
    promoted: bool = False  # mirrored into engine inventory

    @property
    def remaining_qty(self) -> float:
        return max(0.0, float(self.desired_qty) - float(self.filled_qty))

    def to_dict(self) -> dict[str, Any]:
        return {
            "txid": self.txid,
            "pair": self.pair,
            "desired_qty": float(self.desired_qty),
            "filled_qty": float(self.filled_qty),
            "remaining_qty": float(self.remaining_qty),
            "avg_entry": float(self.avg_entry),
            "depth": float(self.depth),
            "ref_high": _json_float(self.ref_high),
            "limit": float(self.limit),
            "status": self.status,
            "remainder_cancelled": bool(self.remainder_cancelled),
            "promoted": bool(self.promoted),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EntryLeg:
        return cls(
            txid=str(d["txid"]),
            pair=str(d["pair"]),
            desired_qty=float(d.get("desired_qty") or 0),
            filled_qty=float(d.get("filled_qty") or 0),
            avg_entry=float(d.get("avg_entry") or 0),
            depth=float(d.get("depth") or 0.02),
            ref_high=float(d["ref_high"]) if d.get("ref_high") is not None else float("nan"),
            limit=float(d.get("limit") or 0),
            status=str(d.get("status") or "pending"),
            remainder_cancelled=bool(d.get("remainder_cancelled", False)),
            promoted=bool(d.get("promoted", False)),
        )


@dataclass(slots=True)
class InventoryLot:
    """Open base inventory from (possibly partial) entry fills."""

    pair: str
    qty: float
    avg_entry: float
    entry_txid: str
    fill_ts: float
    exit_ts: float
    depth: float = 0.02
    ref_high: float = float("nan")
    orig_size: float = 0.0
    # Trail / exit book snapshot for restart
    peak_px: float = float("nan")
    trail_stop: float = float("nan")
    trail_armed: bool = False
    tp_px: float = float("nan")
    scaled_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair": self.pair,
            "qty": float(self.qty),
            "avg_entry": float(self.avg_entry),
            "entry_txid": self.entry_txid,
            "fill_ts": float(self.fill_ts),
            "exit_ts": float(self.exit_ts),
            "depth": float(self.depth),
            "ref_high": _json_float(self.ref_high),
            "orig_size": float(self.orig_size or self.qty),
            "peak_px": _json_float(self.peak_px),
            "trail_stop": _json_float(self.trail_stop),
            "trail_armed": bool(self.trail_armed),
            "tp_px": _json_float(self.tp_px),
            "scaled_out": bool(self.scaled_out),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> InventoryLot:
        qty = float(d.get("qty") or 0)
        return cls(
            pair=str(d["pair"]),
            qty=qty,
            avg_entry=float(d.get("avg_entry") or 0),
            entry_txid=str(d.get("entry_txid") or ""),
            fill_ts=float(d.get("fill_ts") or 0),
            exit_ts=float(d.get("exit_ts") or 0),
            depth=float(d.get("depth") or 0.02),
            ref_high=float(d["ref_high"]) if d.get("ref_high") is not None else float("nan"),
            orig_size=float(d.get("orig_size") or qty),
            peak_px=float(d["peak_px"]) if d.get("peak_px") is not None else float("nan"),
            trail_stop=float(d["trail_stop"]) if d.get("trail_stop") is not None else float("nan"),
            trail_armed=bool(d.get("trail_armed", False)),
            tp_px=float(d["tp_px"]) if d.get("tp_px") is not None else float("nan"),
            scaled_out=bool(d.get("scaled_out", False)),
        )


@dataclass(slots=True)
class FillSyncResult:
    """Outcome of syncing one entry order against the exchange."""

    kind: FillKind
    leg: EntryLeg
    cancel_remainder: bool = False
    filled_delta: float = 0.0


@dataclass
class Portfolio:
    """Per-pair entry fill accounting + open inventory for correct exits.

    Default policy: **cancel unfilled remainder after first fill starts**.
    """

    cancel_remainder_on_partial: bool = True
    entries: dict[str, EntryLeg] = field(default_factory=dict)  # txid → leg
    inventory: dict[str, InventoryLot] = field(default_factory=dict)  # pair → lot
    realized_pnl: float = 0.0
    day_pnl: float = 0.0
    day_key: str = ""
    updated_ts: float = 0.0
    state_path: Path = field(default_factory=lambda: DEFAULT_STATE_PATH)

    # --- mutations ---------------------------------------------------------

    def track_entry(
        self,
        txid: str,
        pair: str,
        desired_qty: float,
        *,
        depth: float = 0.02,
        limit: float = 0.0,
        ref_high: float | None = None,
    ) -> EntryLeg:
        leg = EntryLeg(
            txid=txid,
            pair=pair,
            desired_qty=float(desired_qty),
            depth=float(depth),
            limit=float(limit),
            ref_high=float(ref_high) if ref_high is not None else float("nan"),
            status="open",
        )
        self.entries[txid] = leg
        self.touch()
        return leg

    def sync_order(
        self,
        txid: str,
        *,
        vol: float | None = None,
        vol_exec: float,
        avg_price: float,
        status: str,
        now: float | None = None,
    ) -> FillSyncResult:
        """Update leg from Kraken order row; return promote/resize/cancel hints."""
        now = float(now if now is not None else time.time())
        leg = self.entries.get(txid)
        if leg is None:
            # Unknown txid — ignore (caller may seed via track_entry / resume)
            return FillSyncResult(kind="none", leg=EntryLeg(txid=txid, pair="", desired_qty=0.0))

        prev = float(leg.filled_qty)
        if vol is not None and float(vol) > 0:
            leg.desired_qty = float(vol)
        exec_qty = max(0.0, float(vol_exec))
        leg.filled_qty = exec_qty
        if float(avg_price) > 0:
            leg.avg_entry = float(avg_price)
        elif leg.avg_entry <= 0 and leg.limit > 0 and exec_qty > 0:
            leg.avg_entry = float(leg.limit)

        st = (status or "").lower()
        if exec_qty <= _EPS:
            leg.status = "canceled" if st in ("canceled", "cancelled", "expired") else (
                "filled" if st == "closed" else (st or leg.status)
            )
        elif leg.remaining_qty <= _EPS or st == "closed":
            leg.status = "filled"
        elif st in ("canceled", "cancelled", "expired"):
            leg.status = "canceled"
        else:
            leg.status = "partial"

        delta = exec_qty - prev
        if delta < 0:
            delta = 0.0

        cancel = False
        if (
            self.cancel_remainder_on_partial
            and exec_qty > _EPS
            and leg.remaining_qty > _EPS
            and not leg.remainder_cancelled
            and leg.status in ("open", "partial", "pending")
        ):
            cancel = True

        kind: FillKind = "none"
        if exec_qty > _EPS and not leg.promoted:
            leg.promoted = True
            kind = "promote"
            self._upsert_inventory_from_leg(leg, now=now)
        elif delta > _EPS and leg.promoted:
            kind = "resize"
            self._upsert_inventory_from_leg(leg, now=now)
        elif exec_qty <= _EPS and st in ("canceled", "cancelled", "expired", "closed"):
            kind = "closed_flat"
            # Drop empty working entry
            self.entries.pop(txid, None)

        # Terminal with inventory already promoted: prune entry after cancel/fill
        if kind in ("promote", "resize", "none") and leg.status in ("filled", "canceled"):
            if leg.remaining_qty <= _EPS or leg.remainder_cancelled or leg.status == "filled":
                # Keep briefly for idempotency; mark done by leaving status
                pass

        self.touch(now)
        return FillSyncResult(kind=kind, leg=leg, cancel_remainder=cancel, filled_delta=delta)

    def mark_remainder_cancelled(self, txid: str) -> None:
        leg = self.entries.get(txid)
        if leg is None:
            return
        leg.remainder_cancelled = True
        if leg.filled_qty > _EPS:
            leg.status = "filled" if leg.remaining_qty <= _EPS else "partial"
        self.touch()

    def drop_entry(self, txid: str) -> None:
        self.entries.pop(txid, None)
        self.touch()

    def inventory_qty(self, pair: str) -> float:
        lot = self.inventory.get(pair)
        return float(lot.qty) if lot is not None else 0.0

    def exit_qty(self, pair: str, frac: float = 1.0) -> float:
        """Base qty to market-sell — **filled inventory**, never desired size."""
        qty = self.inventory_qty(pair)
        frac = min(max(float(frac), 0.0), 1.0)
        return max(0.0, qty * frac)

    def apply_exit(self, pair: str, qty: float, *, pnl: float = 0.0, now: float | None = None) -> float:
        """Reduce inventory after a market sell; returns qty actually removed."""
        now = float(now if now is not None else time.time())
        lot = self.inventory.get(pair)
        if lot is None or lot.qty <= _EPS:
            return 0.0
        take = min(float(qty), float(lot.qty))
        lot.qty = float(lot.qty) - take
        self.realized_pnl += float(pnl)
        self._bump_day(float(pnl), now)
        if lot.qty <= _EPS:
            del self.inventory[pair]
            # Clear matching entry legs that were fully flattened
            for txid, leg in list(self.entries.items()):
                if leg.pair == pair and leg.promoted:
                    self.entries.pop(txid, None)
        self.touch(now)
        return take

    def sync_exit_book(
        self,
        pair: str,
        *,
        peak_px: float | None = None,
        trail_stop: float | None = None,
        trail_armed: bool | None = None,
        tp_px: float | None = None,
        scaled_out: bool | None = None,
    ) -> None:
        lot = self.inventory.get(pair)
        if lot is None:
            return
        if peak_px is not None:
            lot.peak_px = float(peak_px)
        if trail_stop is not None:
            lot.trail_stop = float(trail_stop)
        if trail_armed is not None:
            lot.trail_armed = bool(trail_armed)
        if tp_px is not None:
            lot.tp_px = float(tp_px)
        if scaled_out is not None:
            lot.scaled_out = bool(scaled_out)
        self.touch()

    def _upsert_inventory_from_leg(self, leg: EntryLeg, *, now: float) -> None:
        if leg.filled_qty <= _EPS or leg.avg_entry <= 0:
            return
        existing = self.inventory.get(leg.pair)
        if existing is None:
            # exit_ts set by caller/engine; placeholder until promote wires horizon
            self.inventory[leg.pair] = InventoryLot(
                pair=leg.pair,
                qty=float(leg.filled_qty),
                avg_entry=float(leg.avg_entry),
                entry_txid=leg.txid,
                fill_ts=now,
                exit_ts=now,  # overwritten on promote into engine
                depth=float(leg.depth),
                ref_high=float(leg.ref_high),
                orig_size=float(leg.filled_qty),
                peak_px=float(leg.avg_entry),
            )
        else:
            # Same entry txid: replace with exchange cumulative (authoritative)
            if existing.entry_txid == leg.txid or not existing.entry_txid:
                existing.qty = float(leg.filled_qty)
                existing.avg_entry = float(leg.avg_entry)
                existing.entry_txid = leg.txid
                if existing.orig_size < existing.qty:
                    existing.orig_size = float(existing.qty)
            else:
                # Different entry on same pair (shouldn't happen at max_positions=1)
                existing.qty = float(leg.filled_qty)
                existing.avg_entry = float(leg.avg_entry)
                existing.entry_txid = leg.txid

    def _bump_day(self, pnl: float, now: float) -> None:
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if self.day_key != day:
            self.day_key = day
            self.day_pnl = 0.0
        self.day_pnl += float(pnl)

    def touch(self, now: float | None = None) -> None:
        self.updated_ts = float(now if now is not None else time.time())

    # --- persistence -------------------------------------------------------

    def to_state(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "updated_ts": float(self.updated_ts),
            "policy": {
                "cancel_remainder_on_partial": bool(self.cancel_remainder_on_partial),
            },
            "entries": [leg.to_dict() for leg in self.entries.values()],
            "inventory": [lot.to_dict() for lot in self.inventory.values()],
            "realized_pnl": float(self.realized_pnl),
            "day_pnl": float(self.day_pnl),
            "day_key": self.day_key,
        }

    def load_state(self, data: dict[str, Any]) -> None:
        pol = data.get("policy") or {}
        if "cancel_remainder_on_partial" in pol:
            self.cancel_remainder_on_partial = bool(pol["cancel_remainder_on_partial"])
        self.entries = {
            e["txid"]: EntryLeg.from_dict(e) for e in (data.get("entries") or []) if e.get("txid")
        }
        self.inventory = {
            inv["pair"]: InventoryLot.from_dict(inv)
            for inv in (data.get("inventory") or [])
            if inv.get("pair") and float(inv.get("qty") or 0) > _EPS
        }
        self.realized_pnl = float(data.get("realized_pnl") or 0)
        self.day_pnl = float(data.get("day_pnl") or 0)
        self.day_key = str(data.get("day_key") or "")
        self.updated_ts = float(data.get("updated_ts") or 0)

    def save(self, path: Path | None = None) -> Path:
        path = Path(path or self.state_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.touch()
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_state(), indent=2, sort_keys=True) + "\n")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path | None = None, **kwargs: Any) -> Portfolio:
        path = Path(path or DEFAULT_STATE_PATH)
        port = cls(state_path=path, **kwargs)
        if not path.is_file():
            return port
        try:
            data = json.loads(path.read_text())
            port.load_state(data)
            log.info(
                "loaded portfolio state path=%s entries=%d inventory=%d",
                path,
                len(port.entries),
                len(port.inventory),
            )
        except Exception:
            log.exception("failed to load portfolio state from %s", path)
        return port


def _json_float(x: float) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


__all__ = [
    "DEFAULT_STATE_PATH",
    "EntryLeg",
    "FillSyncResult",
    "InventoryLot",
    "Portfolio",
    "STATE_VERSION",
]
