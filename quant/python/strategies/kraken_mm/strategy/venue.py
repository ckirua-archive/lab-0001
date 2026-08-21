"""Venue-validity helpers: order-size lot snapping and send/edit reject reading.

Kraken Futures rejects any quantity that is not a multiple of the instrument's
lot (``contractValueTradePrecision`` -> ``size_decimals``) with ``invalidSize``,
and the venue has no separate minimum-quantity field: the minimum tradable
quantity *is* one lot. Every venue-facing size must therefore pass through
``plan_flatten_size`` (or ``round_size`` for fixed clips) before it is sent.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

# Terminal venue answers: retrying the identical request cannot succeed.
TERMINAL_REJECT_STATUSES: frozenset[str] = frozenset(
    {
        "invalidsize",
        "invalidprice",
        "invalidargument",
        "wouldnotreduceposition",
        "marketsuspended",
        "marketnotfound",
        "clientorderidalreadyexist",
        "clientorderidinvalid",
        "insufficientavailablefunds",
        "toomanysmallorders",
        "wouldcauseselfmatch",
    }
)

# Statuses that mean the venue took the order (or intentionally declined a
# post-only cross, which the quote path already handles by re-pricing).
ACCEPTED_ORDER_STATUSES: frozenset[str] = frozenset(
    {
        "placed",
        "filled",
        "partiallyfilled",
        "edited",
        "cancelled",
        "untouched",
        "postwouldexecute",
        "orderforeditnotfound",
    }
)

# Statuses the *runner* produced itself (safety gates, reduce-only mismatch
# replaces). They are decisions, not venue refusals, and must not feed a
# reject breaker.
LOCAL_STATUS_PREFIXES: tuple[str, ...] = ("blocked:", "cancelled")


def lot_size(size_decimals: int) -> float:
    """Venue quantity increment == minimum tradable quantity (10^-decimals)."""
    return 10.0 ** (-max(0, int(size_decimals)))


def _quantize(size: float, size_decimals: int) -> float:
    """Kill binary-float residue so ``0.0004`` is not sent as ``0.00039999``."""
    return round(float(size), max(0, int(size_decimals)))


def snap_down(size: float, size_decimals: int) -> float:
    lot = lot_size(size_decimals)
    if lot <= 0:
        return max(0.0, float(size))
    return _quantize(math.floor(max(0.0, float(size)) / lot + 1e-9) * lot, size_decimals)


def snap_up(size: float, size_decimals: int) -> float:
    lot = lot_size(size_decimals)
    if lot <= 0:
        return max(0.0, float(size))
    return _quantize(math.ceil(max(0.0, float(size)) / lot - 1e-9) * lot, size_decimals)


def is_lot_aligned(size: float, size_decimals: int) -> bool:
    return abs(float(size) - snap_down(size, size_decimals)) <= 1e-12


def order_status(result: object) -> str:
    """Read the venue status out of a send/edit RPC result (``""`` if absent)."""
    if not isinstance(result, dict):
        return ""
    if result.get("dry_run"):
        return "dry_run"
    for key in ("sendStatus", "editStatus"):
        block = result.get(key)
        if isinstance(block, dict):
            status = block.get("status") or block.get("order_state") or block.get("state")
            if status:
                return str(status)
    status = result.get("status") or result.get("order_state") or result.get("state")
    if status:
        return str(status)
    if result.get("error") or result.get("message"):
        return str(result.get("error") or result.get("message"))
    return ""


def is_reject(status: str) -> bool:
    """True when the venue refused the order outright."""
    key = str(status or "").strip().lower()
    if not key or key == "dry_run":
        return False
    if key in ACCEPTED_ORDER_STATUSES:
        return False
    if key.startswith(LOCAL_STATUS_PREFIXES):
        return False
    return True


def is_terminal_reject(status: str) -> bool:
    """True when resending the *identical* request is guaranteed to fail again."""
    return str(status or "").strip().lower() in TERMINAL_REJECT_STATUSES


@dataclass(frozen=True)
class FlattenSizePlan:
    """Outcome of snapping a desired flatten delta onto the venue lot grid."""

    size: float
    status: str  # "ok" | "dust" | "flat"
    reason: str

    @property
    def sendable(self) -> bool:
        return self.status == "ok" and self.size > 0.0


def plan_flatten_size(
    *,
    delta: float,
    position: float,
    size_decimals: int,
) -> FlattenSizePlan:
    """Snap a reduce-only flatten quantity onto the instrument's lot grid.

    ``delta`` is the desired signed position change, ``position`` the signed
    exposure we actually hold. The returned size is always

      * a whole number of lots (never an ``invalidSize`` reject),
      * at least one lot when we hold at least one lot (never rounds down to
        zero and re-enters the retry loop), and
      * never larger than the lots we actually hold (never overshoots into a
        flipped position).

    When the residual exposure is under one lot it is untradeable dust:
    ``status="dust"`` tells the caller to stop retrying instead of spinning.
    """
    lot = lot_size(size_decimals)
    want = abs(float(delta))
    exposure = abs(float(position))

    if exposure <= 0.0:
        return FlattenSizePlan(0.0, "flat", "no position to reduce")
    # Lots we can actually deliver without flipping the sign of the position.
    deliverable = snap_down(exposure, size_decimals)
    if deliverable < lot - 1e-12:
        return FlattenSizePlan(
            0.0,
            "dust",
            f"residual {exposure:.10g} below venue lot {lot:.10g}",
        )
    if want <= 0.0:
        return FlattenSizePlan(0.0, "flat", "no delta to reduce")

    # Round the requested reduction *up* so a partial lot still clears the fuse,
    # then clamp to what we hold. Both ends are lot-aligned by construction.
    size = min(snap_up(want, size_decimals), deliverable)
    if size < lot - 1e-12:
        size = lot
    return FlattenSizePlan(
        _quantize(size, size_decimals),
        "ok",
        f"lot={lot:.10g} want={want:.10g} exposure={exposure:.10g}",
    )


def snap_flatten_deltas(
    deltas: Mapping[str, float],
    positions: Mapping[str, float],
    *,
    size_decimals: Mapping[str, int],
    default_decimals: int = 4,
) -> dict[str, float]:
    """Lot-snap a whole ``target_flatten_sizes`` map, dropping untradeable dust.

    Keeps the sign convention of ``deltas`` (signed position change).
    """
    out: dict[str, float] = {}
    for name, delta in deltas.items():
        decimals = int(size_decimals.get(name, default_decimals))
        plan = plan_flatten_size(
            delta=float(delta),
            position=float(positions.get(name, 0.0)),
            size_decimals=decimals,
        )
        if plan.sendable:
            out[name] = math.copysign(plan.size, float(delta))
    return out
