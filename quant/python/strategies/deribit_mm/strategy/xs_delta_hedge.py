"""Cross-sectional delta-hedged MM portfolio engine (Deribit BTC futures).

Treats perp + dated futures as **one** portfolio in BTC Δ (Δ≈1). Soft/hard
abs-net bands, inventory-withdraw adverse-side cancel, and per-name
reduce-only closing-side flags (margin-aware, Kraken-style) live here.

Behind ``DERIBIT_MM_XS_DELTA_HEDGE=0`` (default **off** — LIVE profile stays
unchanged until explicitly enabled on paper).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Mapping, Sequence

from deribit_mm.strategy.inventory_withdraw import (
    InventoryWithdrawConfig,
    InventoryWithdrawDecision,
    evaluate_inventory_withdraw,
)
from deribit_mm.strategy.portfolio import (
    BandMode,
    DeltaState,
    HedgeSide,
    band_mode,
    build_delta_state,
    hedge_side,
    soft_band_btc,
)
from deribit_mm.strategy.risk import reserve_hedge_side_clips

DEFAULT_ENABLED = False
DEFAULT_PREFER_CLOSE = True
DEFAULT_RO_ON_CLOSE = True
DEFAULT_RESERVE_HEDGE = True
# Kraken-like local close-side RO on maker quotes. Master switch for *all*
# local closing-side RO tagging (XS plan flags included): default ON so
# LIVE/paper inventory-reducing clips never increase without the venue
# reduce_only flag; ``DERIBIT_MM_INVENTORY_REDUCE_ONLY=0`` disarms the path.
DEFAULT_INVENTORY_REDUCE_ONLY = True

# A closing clip must be a whole contract-step multiple and clear the venue
# min order. Deribit BTC ``amount`` is USD stepped by ``contract_size`` (10),
# but 1-lot inventory reported in BTC * mark often lands at 9.99…, so accept
# 99% of one lot rather than dropping the only inventory-reducing clip.
CLOSING_CLIP_TOL = 0.99
# Fallback |position| epsilon when no usable price is available to convert the
# contract step into BTC (keeps the old exact-zero semantics).
DUST_EPS_BTC = 1e-15


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def xs_delta_hedge_enabled() -> bool:
    """``DERIBIT_MM_XS_DELTA_HEDGE=1`` turns the portfolio hedge engine on."""
    return _env_bool("DERIBIT_MM_XS_DELTA_HEDGE", DEFAULT_ENABLED)


def inventory_reduce_only_enabled() -> bool:
    """``DERIBIT_MM_INVENTORY_REDUCE_ONLY`` — tag local closing-side clips RO.

    Default **on**. Closing side when positioned (long→asks, short→bids) is
    placed with ``reduce_only=True`` alongside post_only. Join/add clips stay
    non-RO.

    This is the **master** switch for local closing-side RO: at ``0`` no clip
    is tagged, including the flags the XS plan derives from local inventory.
    ``DERIBIT_MM_XS_REDUCE_ONLY`` only further gates the XS-plan path.
    """
    return _env_bool(
        "DERIBIT_MM_INVENTORY_REDUCE_ONLY", DEFAULT_INVENTORY_REDUCE_ONLY
    )


@dataclass(frozen=True)
class XsDeltaConfig:
    """Env knobs for cross-sectional delta hedge."""

    enabled: bool = DEFAULT_ENABLED
    prefer_close: bool = DEFAULT_PREFER_CLOSE
    reduce_only_on_close: bool = DEFAULT_RO_ON_CLOSE
    reserve_hedge_clips: bool = DEFAULT_RESERVE_HEDGE
    inventory_withdraw: bool = True
    # Master disarm for local closing-side RO (DERIBIT_MM_INVENTORY_REDUCE_ONLY).
    inventory_reduce_only: bool = DEFAULT_INVENTORY_REDUCE_ONLY

    @property
    def close_side_ro(self) -> bool:
        """Effective local closing-side RO: master switch AND XS sub-switch."""
        return bool(self.inventory_reduce_only and self.reduce_only_on_close)

    @classmethod
    def from_env(cls) -> XsDeltaConfig:
        enabled = xs_delta_hedge_enabled()
        inv_raw = os.environ.get("DERIBIT_MM_INVENTORY_WITHDRAW", "").strip()
        if inv_raw:
            inv = _env_bool("DERIBIT_MM_INVENTORY_WITHDRAW", False)
        else:
            inv = enabled
        return cls(
            enabled=enabled,
            prefer_close=_env_bool(
                "DERIBIT_MM_XS_PREFER_CLOSE", DEFAULT_PREFER_CLOSE
            ),
            reduce_only_on_close=_env_bool(
                "DERIBIT_MM_XS_REDUCE_ONLY", DEFAULT_RO_ON_CLOSE
            ),
            reserve_hedge_clips=_env_bool(
                "DERIBIT_MM_XS_RESERVE_HEDGE", DEFAULT_RESERVE_HEDGE
            ),
            inventory_withdraw=inv,
            inventory_reduce_only=inventory_reduce_only_enabled(),
        )


@dataclass(frozen=True)
class InstrumentHedgePlan:
    """Per-name quote policy given portfolio net Δ."""

    instrument: str
    local_btc: float
    place_bids: bool
    place_asks: bool
    bid_reduce_only: bool
    ask_reduce_only: bool
    closes_portfolio: bool
    size_mult: float = 1.0
    reason: str = "ok"


@dataclass(frozen=True)
class XsDeltaDecision:
    """Portfolio-level hedge decision for one book cycle."""

    delta: DeltaState
    band: BandMode
    hedge: HedgeSide | None
    flatten_required: bool
    inv_withdraw: InventoryWithdrawDecision | None
    plans: dict[str, InstrumentHedgePlan]

    @property
    def net(self) -> float:
        return float(self.delta.net)

    @property
    def soft_band(self) -> float:
        return float(self.delta.soft_band)

    @property
    def hard_band(self) -> float:
        return float(self.delta.hard_band)


def closing_clip_min_usd(
    *, min_order_usd: float = 10.0, contract_size: float = 10.0
) -> float:
    """Smallest USD notional that can still be placed as one closing clip."""
    step = float(contract_size) if contract_size and contract_size > 0 else 10.0
    min_usd = float(min_order_usd) if min_order_usd and min_order_usd > 0 else step
    return CLOSING_CLIP_TOL * max(step, min_usd)


def dust_threshold_btc(
    *,
    spot: float,
    min_order_usd: float = 10.0,
    contract_size: float = 10.0,
) -> float:
    """|position| below which no closing clip can be formed, in BTC.

    Derived from the venue contract step / min order rather than a fixed
    epsilon, so it tracks spot: at $113k one 10 USD lot is ~8.8e-5 BTC, at
    $50k it is ~2.0e-4 BTC.
    """
    px = float(spot)
    if not math.isfinite(px) or px <= 0.0:
        return DUST_EPS_BTC
    usd = closing_clip_min_usd(
        min_order_usd=min_order_usd, contract_size=contract_size
    )
    return max(DUST_EPS_BTC, usd / px)


def is_dust_position(
    local_btc: float,
    *,
    spot: float,
    min_order_usd: float = 10.0,
    contract_size: float = 10.0,
) -> bool:
    """True when the position is too small to close with one contract-step clip.

    Such a position must be treated as **flat**: tagging a closing side
    reduce-only for it yields an unsizable clip and takes both sides of the
    quote down with it.
    """
    thresh = dust_threshold_btc(
        spot=spot, min_order_usd=min_order_usd, contract_size=contract_size
    )
    return abs(float(local_btc)) < thresh


def _pos_eps(dust_btc: float) -> float:
    d = float(dust_btc)
    return max(DUST_EPS_BTC, d) if math.isfinite(d) and d > 0.0 else DUST_EPS_BTC


def local_reduce_only_flags(
    local_btc: float, *, dust_btc: float = 0.0
) -> tuple[bool, bool]:
    """Kraken-style: closing side is always reduce-only when positioned.

    Long → asks RO; short → bids RO; flat → neither. ``dust_btc`` (see
    :func:`dust_threshold_btc`) is the |position| below which the closing clip
    cannot be sized at all — such inventory counts as flat.
    """
    pos = float(local_btc)
    eps = _pos_eps(dust_btc)
    if pos > eps:
        return False, True
    if pos < -eps:
        return True, False
    return False, False


def closes_portfolio_delta(
    *, local_btc: float, net_delta: float, dust_btc: float = 0.0
) -> bool:
    """Local close on this name moves portfolio |net| toward zero."""
    net = float(net_delta)
    loc = float(local_btc)
    eps = _pos_eps(dust_btc)
    if abs(net) <= 1e-15 or abs(loc) <= eps:
        return False
    return (net > 0.0 and loc > 0.0) or (net < 0.0 and loc < 0.0)


def plan_instrument(
    *,
    instrument: str,
    local_btc: float,
    net_delta: float,
    band: BandMode,
    hedge: HedgeSide | None,
    soft_band: float,
    hard_band: float,
    config: XsDeltaConfig | None = None,
    inv_withdraw: InventoryWithdrawDecision | None = None,
    nbids: int = 1,
    nasks: int = 1,
    dust_btc: float = 0.0,
) -> InstrumentHedgePlan:
    """Build per-name place/RO plan for one instrument.

    ``dust_btc`` is the |position| below which no closing clip can be sized
    (see :func:`dust_threshold_btc`); such inventory is treated as flat.
    """
    cfg = config or XsDeltaConfig()
    loc = float(local_btc)
    net = float(net_delta)
    eps = _pos_eps(dust_btc)
    bid_ro, ask_ro = local_reduce_only_flags(loc, dust_btc=eps)
    if not cfg.close_side_ro:
        bid_ro, ask_ro = False, False

    place_bids = nbids > 0
    place_asks = nasks > 0
    reason = "ok"
    closes = closes_portfolio_delta(local_btc=loc, net_delta=net, dust_btc=eps)

    if band == "hard" or (hard_band > 0 and abs(net) >= hard_band - 1e-15):
        return InstrumentHedgePlan(
            instrument=instrument,
            local_btc=loc,
            place_bids=False,
            place_asks=False,
            bid_reduce_only=bid_ro,
            ask_reduce_only=ask_ro,
            closes_portfolio=closes,
            size_mult=0.0,
            reason="hard_fuse",
        )

    if band == "soft" and hedge is not None:
        if hedge == "ask":
            place_bids = False
            place_asks = True
            reason = "soft_hedge_ask"
        else:
            place_asks = False
            place_bids = True
            reason = "soft_hedge_bid"

    size_mult = 1.0
    if inv_withdraw is not None and inv_withdraw.reason not in ("disabled", "bad_band"):
        if inv_withdraw.no_trade_bid:
            place_bids = False
            reason = inv_withdraw.reason or "inv_withdraw_bid"
        if inv_withdraw.no_trade_ask:
            place_asks = False
            reason = inv_withdraw.reason or "inv_withdraw_ask"
        size_mult = float(inv_withdraw.size_mult)

    if cfg.prefer_close and closes and hedge is not None:
        if hedge == "ask" and place_asks:
            size_mult = max(size_mult, 1.0) * 1.25
            reason = f"{reason}+prefer_close" if reason != "ok" else "prefer_close"
        elif hedge == "bid" and place_bids:
            size_mult = max(size_mult, 1.0) * 1.25
            reason = f"{reason}+prefer_close" if reason != "ok" else "prefer_close"
        elif band == "ok" and abs(net) > 0.25 * max(soft_band, 1e-12):
            if not closes:
                if net > 0.0:
                    place_bids = False
                    reason = "xs_pause_add_long"
                elif net < 0.0:
                    place_asks = False
                    reason = "xs_pause_add_short"

    # Never go dark on the local closing side (RO clip). Dust cannot be closed
    # with a whole contract, so it must not commandeer a side.
    if loc > eps and not place_asks and band != "hard":
        place_asks = True
        ask_ro = True if cfg.close_side_ro else ask_ro
        reason = f"{reason}+keep_close_ask"
    elif loc < -eps and not place_bids and band != "hard":
        place_bids = True
        bid_ro = True if cfg.close_side_ro else bid_ro
        reason = f"{reason}+keep_close_bid"

    return InstrumentHedgePlan(
        instrument=instrument,
        local_btc=loc,
        place_bids=place_bids,
        place_asks=place_asks,
        bid_reduce_only=bid_ro,
        ask_reduce_only=ask_ro,
        closes_portfolio=closes,
        size_mult=float(size_mult),
        reason=reason,
    )


def evaluate_xs_delta(
    sizes_btc: Mapping[str, float],
    *,
    equity_btc: float,
    hard_btc: float,
    soft_btc: float | None = None,
    config: XsDeltaConfig | None = None,
    inv_config: InventoryWithdrawConfig | None = None,
    dust_btc: float = 0.0,
) -> XsDeltaDecision:
    """Portfolio decision + per-name plans for all instruments in ``sizes_btc``."""
    cfg = config or XsDeltaConfig.from_env()
    hard = max(0.0, float(hard_btc))
    soft = (
        max(0.0, float(soft_btc))
        if soft_btc is not None
        else soft_band_btc(hard)
    )
    if hard > 0.0 and soft > hard:
        soft = hard
    sizes = {str(k): float(v) for k, v in sizes_btc.items()}
    net = float(sum(sizes.values()))
    delta = build_delta_state(
        net=net,
        equity_btc=float(equity_btc),
        hard_btc=hard,
        soft_btc=soft,
        sizes_btc=sizes,
    )
    band = delta.band
    hs = delta.hedge
    flatten = band == "hard"

    inv_dec: InventoryWithdrawDecision | None = None
    if cfg.inventory_withdraw and soft > 0.0:
        base = inv_config or InventoryWithdrawConfig.from_env()
        inv_cfg = InventoryWithdrawConfig(
            enabled=True,
            soft_frac=base.soft_frac,
            hard_frac=base.hard_frac,
        )
        inv_dec = evaluate_inventory_withdraw(net, soft, config=inv_cfg)

    plans: dict[str, InstrumentHedgePlan] = {}
    for name, loc in sizes.items():
        plans[name] = plan_instrument(
            instrument=name,
            local_btc=loc,
            net_delta=net,
            band=band,
            hedge=hs,
            soft_band=soft,
            hard_band=hard,
            config=cfg,
            inv_withdraw=inv_dec,
            dust_btc=dust_btc,
        )
    return XsDeltaDecision(
        delta=delta,
        band=band,
        hedge=hs,
        flatten_required=flatten,
        inv_withdraw=inv_dec,
        plans=plans,
    )


def apply_plan_to_clips(
    *,
    plan: InstrumentHedgePlan,
    nbids: int,
    nasks: int,
    net_delta: float,
    reserve_hedge: bool = True,
    dust_btc: float = 0.0,
) -> tuple[int, int]:
    """Map an instrument plan onto layer counts (optionally reserve hedge clips)."""
    bid = max(0, int(nbids)) if plan.place_bids else 0
    ask = max(0, int(nasks)) if plan.place_asks else 0
    eps = _pos_eps(dust_btc)
    if reserve_hedge and abs(float(net_delta)) > 1e-15:
        bid, ask = reserve_hedge_side_clips(bid, ask, float(net_delta))
        if not plan.place_bids:
            bid = 0
        if not plan.place_asks:
            ask = 0
        if plan.local_btc > eps and plan.place_asks and ask < 1:
            ask = 1
        if plan.local_btc < -eps and plan.place_bids and bid < 1:
            bid = 1
    return bid, ask


def tag_layers_reduce_only(
    layers: Sequence[object],
    *,
    reduce_only: bool,
    local_btc: float,
    spot: float,
    min_order_usd: float = 10.0,
    contract_size: float = 10.0,
) -> list[object]:
    """Copy layers with ``reduce_only`` and cap RO size to |local| BTC."""
    if not layers:
        return []
    out: list[object] = []
    budget = abs(float(local_btc))
    for ly in layers:
        side = str(getattr(ly, "side", "") or "")
        price = float(getattr(ly, "price", 0.0) or 0.0)
        amount = float(getattr(ly, "amount", 0.0) or 0.0)
        layer = int(getattr(ly, "layer", 0) or 0)
        if reduce_only and budget > 1e-15 and price > 0.0 and spot > 0.0:
            max_usd = budget * float(spot)
            con = float(contract_size) if contract_size > 0 else 10.0
            # Floor with a small epsilon: 1-lot Deribit inventory is exact in
            # USD ``size`` but ``size_currency`` * mark often lands at 9.99…
            # which would otherwise drop the only closing clip (leaving the
            # add side naked — the opposite of reduce-only discipline).
            n_con = int(math.floor(max_usd / con + 1e-6)) if con > 0 else 0
            floor_usd = closing_clip_min_usd(
                min_order_usd=min_order_usd, contract_size=con
            )
            if n_con < 1 and max_usd + 1e-9 >= floor_usd:
                n_con = 1
            cap = float(n_con * con) if n_con >= 1 else 0.0
            if min_order_usd > 0 and cap + 1e-12 < min_order_usd:
                continue
            amount = min(amount, cap) if cap > 0 else 0.0
            if amount <= 0:
                continue
            used_btc = amount / price if price > 0 else 0.0
            budget = max(0.0, budget - used_btc)
        elif reduce_only and budget <= 1e-15:
            continue
        cls = type(ly)
        try:
            out.append(
                cls(
                    side=side,
                    price=price,
                    amount=amount,
                    layer=layer,
                    reduce_only=bool(reduce_only),
                )
            )
        except TypeError:
            obj = cls(side, price, amount, layer)
            try:
                object.__setattr__(obj, "reduce_only", bool(reduce_only))
            except Exception:
                pass
            out.append(obj)
    return out


def band_label(abs_net: float, soft: float, hard: float) -> BandMode:
    return band_mode(abs_net, soft, hard)


def correcting_side(net: float) -> HedgeSide | None:
    return hedge_side(net)
