"""Pure multi-name MM engine for Kraken linear futures.

Ports Deribit MM *policy shape*: soft/hard net-delta bands, hedge-only soft,
flatten_required on hard. Quote models:

- ``flat``: half = max(QUOTE_BPS, fee_floor), then widen to book½+join
- ``join_as`` (LIVE default): half = max(fee_floor, book½+join[, κ intensity])
  + light AS inventory/portfolio reservation on the quote center
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from kraken_mm.strategy.as_quote import (
    FITTED_KAPPA_PER_BP,
    AsParams,
    fee_floor_bps,
    join_half_spread_bps,
    light_reservation,
)
from kraken_mm.strategy.instruments import InstrumentSpec
from kraken_mm.strategy.portfolio import build_delta_state
from kraken_mm.strategy.risk import reserve_hedge_side_clips

BP = 1e-4
SKEW_REASON_EPS_BPS = 0.25


@dataclass(frozen=True)
class EngineConfig:
    max_layers: int = 1
    quote_bps: float = 8.0
    maker_fee_bps: float = 2.0
    fee_buffer_bps: float = 0.5
    clip_coin: float = 0.0002
    max_position_coin: float = 0.004
    max_net_delta_coin: float = 0.002
    soft_net_delta_coin: float | None = None
    soft_net_delta_frac: float = 0.6
    inventory_skew_bps: float = 5.0
    portfolio_skew_bps: float = 8.0
    # Per-name capacity as fraction of equity_coin when equity provided; else clip-based.
    pct_lim_long: float = 0.5
    pct_lim_short: float = 1.0
    # Live book awareness: never overcut inside a wide book.
    # If book_spread_bps > max_book_spread_bps → skip name (unless
    # max_book_spread_bps_by_symbol overrides per name).
    # join_as: L0 joins BBO; fee floor only pushes *outside* touch.
    max_book_spread_bps: float = 25.0
    # Optional per-symbol book-width caps (e.g. Sep FF opportunistic).
    max_book_spread_bps_by_symbol: dict[str, float] = field(default_factory=dict)
    # Above this book width (bps), join_as uses opportunistic wide-book mode
    # (join touch; reason wide_book_join). 0 = use max_book_spread_bps default.
    wide_book_opportunistic_bps: float = 55.0
    book_join_buffer_bps: float = 1.0
    # flat | join_as
    quote_model: str = "join_as"
    as_gamma: float = 0.1
    as_kappa: float = FITTED_KAPPA_PER_BP
    as_horizon_s: float = 3600.0
    as_sigma: float = 0.4
    as_max_shift_bps: float = 25.0
    as_use_vol_term: bool = True
    # When True, join_as half also floors on AS intensity (1/γ)ln(1+γ/κ).
    # Kill-switch: KRAKEN_MM_AS_KAPPA_WIDTH=0.
    as_kappa_width: bool = True
    # Absolute half-distance from fair per layer (bps). Empty → legacy
    # ``half * (1 + 0.25*i)`` (tight twin clips). With stink grids use e.g.
    # ``(0, 50, 150)``: L0 uses join/fee half; L1/L2 sit at 50/150 bps (wick tips).
    # Values ``<=0`` at any index fall back to L0 half for that layer.
    layer_offset_bps: tuple[float, ...] = ()
    # Min L0↔L1 separation (bps). 0 = only require one tick (legacy).
    # Prevents wick/join from collapsing L1 onto L0 outside antifarm.
    min_layer_sep_bps: float = 0.0
    # Extra outside-touch L0 widen on the *add* side as |net|/soft → 1.
    # Closing / RO side stays at join (want fills). 0 = off.
    l0_inv_widen_bps: float = 0.0
    # Fraction of soft band where add-side L0 is suppressed (keep outer L1 +
    # closing side). 0 = off; 0.5 = start at half soft (before soft hedge).
    early_soft_frac: float = 0.0
    # Cap non-reduce-only layers per side (0 = unlimited). LIVE: 2 = L0+L1.
    max_same_side_non_ro: int = 0
    # When True with early_soft_frac>0: thin add-side *outers* first as
    # |net|/soft rises (keep L0 longer). Default False = legacy blank-L0.
    inv_outer_first: bool = False
    # When True: if toxic_active is passed to compute_quotes, blank the
    # entire add side (RO close only). Default False — LIVE unchanged.
    toxic_inv_withdraw: bool = False
    # When True with early_soft_frac>0: once |net|/soft >= early_soft_frac,
    # quote close-only (strict flat preference). Default False.
    strict_flat_early_soft: bool = False
    # Flip / PF+FF churn (default off).
    flip_cooldown_s: float = 0.0  # consumed by runner latch
    inv_skew_loaded_mult: float = 1.0
    pf_first: bool = False
    ff_join_extra_bps: float = 0.0
    ff_skip_add: bool = False

    @property
    def fee_floor_bps(self) -> float:
        return fee_floor_bps(self.maker_fee_bps, self.fee_buffer_bps)

    @property
    def half_spread_bps(self) -> float:
        """Flat-model floor (fee + optional QUOTE_BPS). join_as ignores quote_bps."""
        return max(float(self.quote_bps), self.fee_floor_bps)


@dataclass(frozen=True)
class QuoteLayer:
    side: str  # buy | sell
    price: float
    size: float  # coin
    layer: int = 0
    reduce_only: bool = False


@dataclass
class QuoteIntent:
    symbol: str
    bids: list[QuoteLayer] = field(default_factory=list)
    asks: list[QuoteLayer] = field(default_factory=list)
    cancel_all: bool = False
    cancel_instrument: bool = False
    no_trade: bool = False
    flatten_required: bool = False
    mid: float | None = None
    reason: str = ""
    band: str = "ok"
    hedge: str | None = None
    half_bps: float | None = None
    skew_bps: float | None = None
    fee_floor_bps: float | None = None
    book_spread_bps: float | None = None
    quote_model: str = ""
    # Hard band quoted as soft because the flatten path is blocked.
    degraded_hard_band: bool = False
    # Trend / fair regulator (KRAKEN_MM_TREND_FAIR=1; default off).
    trend_regime: str = ""
    trend_z: float | None = None
    trend_skew_bps: float | None = None
    trend_q_target: float | None = None
    trend_width_pad_bps: float | None = None


def _quantize_tick(price: float, tick: float) -> float:
    """Collapse binary-float residue so venue rejects less often (invalidPrice)."""
    if tick <= 0:
        return float(price)
    if tick >= 1.0:
        return float(round(price))
    decimals = max(0, int(round(-math.log10(tick))))
    return round(float(price), decimals)


def tick_floor(price: float, tick: float) -> float:
    if tick <= 0:
        return float(price)
    return _quantize_tick(math.floor(price / tick + 1e-12) * tick, tick)


def tick_ceil(price: float, tick: float) -> float:
    if tick <= 0:
        return float(price)
    return _quantize_tick(math.ceil(price / tick - 1e-12) * tick, tick)


def round_size(size: float, decimals: int) -> float:
    if decimals < 0:
        return float(size)
    q = 10 ** int(decimals)
    return math.floor(abs(size) * q + 1e-12) / q


def min_size_for_decimals(decimals: int) -> float:
    d = max(0, int(decimals))
    return 10.0 ** (-d)


def parse_layer_offset_bps(raw: str | None) -> tuple[float, ...]:
    """Parse ``KRAKEN_MM_LAYER_OFFSET_BPS`` CSV (e.g. ``0,50,150``)."""
    if raw is None:
        return ()
    text = str(raw).strip()
    if not text:
        return ()
    out: list[float] = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        try:
            out.append(float(p))
        except ValueError:
            continue
    return tuple(out)


def parse_symbol_float_map(raw: str | None) -> dict[str, float]:
    """Parse ``SYM:val,SYM:val`` maps (e.g. max book spread by symbol)."""
    if raw is None:
        return {}
    text = str(raw).strip()
    if not text:
        return {}
    out: dict[str, float] = {}
    for part in text.split(","):
        p = part.strip()
        if not p or ":" not in p:
            continue
        sym, _, val = p.partition(":")
        sym = sym.strip()
        try:
            out[sym] = float(val.strip())
        except ValueError:
            continue
    return out


def max_book_spread_for(
    symbol: str,
    *,
    default_bps: float,
    by_symbol: Mapping[str, float] | None = None,
) -> float:
    """Per-instrument book-width cap; falls back to ``default_bps``."""
    overrides = by_symbol or {}
    if symbol in overrides:
        return float(overrides[symbol])
    return float(default_bps or 0.0)


def layer_half_bps(
    layer: int,
    half_bps: float,
    offsets: tuple[float, ...] | None = None,
) -> float:
    """Half-distance (bps from fair) for layer ``i``.

    - No offsets: legacy tight ladder ``half * (1 + 0.25*i)``.
    - Offsets set: index ``i`` uses ``max(half, offset_i)`` when offset>0;
      ``offset<=0`` (typical L0) keeps competitive ``half``.
    """
    h = max(0.0, float(half_bps))
    i = max(0, int(layer))
    offs = tuple(offsets or ())
    if not offs:
        return h * (1.0 + 0.25 * float(i))
    if i < len(offs):
        off = float(offs[i])
    else:
        off = float(offs[-1])
    if off <= 0.0:
        return h
    return max(h, off)


def inventory_soft_progress(net_delta: float, soft_coin: float) -> float:
    """``|net| / soft`` clipped to ``[0, 1]`` (0 when soft disabled)."""
    soft = float(soft_coin)
    if soft <= 0.0:
        return 0.0
    return min(1.0, abs(float(net_delta)) / soft)


def push_outside_bps(
    price: float,
    *,
    side: str,
    mid: float,
    tick: float,
    extra_bps: float,
) -> float:
    """Step a quote further from mid by ``extra_bps`` (buy↓ / sell↑)."""
    px = float(price)
    extra = max(0.0, float(extra_bps))
    m = float(mid)
    if px <= 0.0 or extra <= 0.0 or m <= 0.0:
        return px
    if side == "buy":
        return tick_floor(px * (1.0 - extra * BP), tick)
    return tick_ceil(px * (1.0 + extra * BP), tick)


def enforce_layer_sep(
    l0_px: float | None,
    l1_px: float,
    *,
    side: str,
    mid: float,
    tick: float,
    min_sep_bps: float,
) -> float | None:
    """Push L1 outside L0 by at least ``min_sep_bps`` (or one tick).

    Returns ``None`` if the result would cross mid / be invalid.
    """
    px = float(l1_px)
    m = float(mid)
    if px <= 0.0 or m <= 0.0:
        return None
    t = max(float(tick), 0.0)
    min_gap = max(t if t > 0.0 else 0.0, m * max(0.0, float(min_sep_bps)) * BP)
    if l0_px is not None and float(l0_px) > 0.0:
        l0 = float(l0_px)
        if side == "buy":
            # More outside = lower; must stay strictly below L0.
            cap = tick_floor(l0 - max(min_gap, t if t > 0.0 else 1e-9), tick)
            px = tick_floor(min(px, cap), tick) if tick > 0 else min(px, cap)
        else:
            floor_px = tick_ceil(l0 + max(min_gap, t if t > 0.0 else 1e-9), tick)
            px = tick_ceil(max(px, floor_px), tick) if tick > 0 else max(px, floor_px)
    elif min_sep_bps > 0.0:
        # No L0: still keep outer meaningful distance from mid.
        if side == "buy":
            cap = tick_floor(m * (1.0 - float(min_sep_bps) * BP), tick)
            px = tick_floor(min(px, cap), tick) if tick > 0 else min(px, cap)
        else:
            floor_px = tick_ceil(m * (1.0 + float(min_sep_bps) * BP), tick)
            px = tick_ceil(max(px, floor_px), tick) if tick > 0 else max(px, floor_px)
    if side == "buy" and px >= m:
        return None
    if side == "sell" and px <= m:
        return None
    if px <= 0.0:
        return None
    return px


def _trim_same_side_non_ro(
    layers: list[QuoteLayer],
    max_non_ro: int,
) -> list[QuoteLayer]:
    """Keep all RO layers; cap non-RO to ``max_non_ro`` (0 = unlimited)."""
    cap = int(max_non_ro)
    if cap <= 0:
        return layers
    out: list[QuoteLayer] = []
    non_ro = 0
    for ly in layers:
        if ly.reduce_only:
            out.append(ly)
            continue
        if non_ro >= cap:
            continue
        out.append(ly)
        non_ro += 1
    return out


def outer_first_keep_non_ro(
    inv_prog: float,
    early_frac: float,
    max_layers: int,
) -> int | None:
    """Max add-side non-RO layers to keep under outer-first inventory.

    Returns ``None`` when the policy is inactive (below early_frac).
    Maps ``[early_frac, 1]`` → ``[max_layers-1, 0]`` (drop outermost first).
    """
    ef = max(0.0, float(early_frac))
    if ef <= 0.0:
        return None
    prog = min(1.0, max(0.0, float(inv_prog)))
    if prog + 1e-15 < ef:
        return None
    n = max(1, int(max_layers))
    span = max(1e-9, 1.0 - ef)
    t = min(1.0, max(0.0, (prog - ef) / span))
    # t=0 → keep n-1 (just hit early: drop one outer); t=1 → keep 0.
    keep = int(math.floor((1.0 - t) * (n - 1) + 1e-12))
    return max(0, keep)


def _keep_innermost_non_ro(
    layers: list[QuoteLayer],
    keep_n: int,
) -> list[QuoteLayer]:
    """Keep all RO; among non-RO keep the ``keep_n`` lowest layer indices."""
    cap = max(0, int(keep_n))
    ro = [ly for ly in layers if ly.reduce_only]
    non_ro = sorted(
        (ly for ly in layers if not ly.reduce_only),
        key=lambda ly: int(ly.layer),
    )
    kept = non_ro[:cap]
    return sorted(ro + kept, key=lambda ly: int(ly.layer))


class MarketMakerEngine:
    """Stateless-ish quote calculator for one name given portfolio net."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        # Per-name trend regulator (noop unless KRAKEN_MM_TREND_FAIR=1).
        self._trend_fair: dict[str, Any] = {}
        self._last_trend_snap: dict[str, Any] = {}

    def compute_quotes(
        self,
        instrument: InstrumentSpec | Mapping[str, Any],
        *,
        bid: float | None,
        ask: float | None,
        spot: float,
        position_size: float,
        n_instruments: int,
        portfolio_net_delta: float = 0.0,
        equity_coin: float | None = None,
        now: datetime | None = None,
        stink_bid_px: float | None = None,
        stink_ask_px: float | None = None,
        degrade_hard_band: bool = False,
        toxic_active: bool = False,
    ) -> QuoteIntent:
        meta = self._as_meta(instrument)
        name = meta.symbol
        cfg = self.config
        model = (cfg.quote_model or "join_as").strip().lower()
        if model not in ("flat", "join_as"):
            model = "join_as"
        intent = QuoteIntent(symbol=name, quote_model=model)
        now = now or datetime.now(timezone.utc)

        if spot <= 0:
            intent.reason = "no_spot"
            intent.no_trade = True
            return intent

        soft = cfg.soft_net_delta_coin
        hard = float(cfg.max_net_delta_coin or 0.0)
        if soft is None:
            soft = hard * float(cfg.soft_net_delta_frac) if hard > 0 else 0.0
        delta = build_delta_state(
            net=float(portfolio_net_delta),
            hard_coin=hard,
            soft_coin=float(soft),
            underlying=meta.underlying,
        )
        intent.band = delta.band
        intent.hedge = delta.hedge
        soft_btc = float(delta.soft_band)
        hard_btc = float(delta.hard_band)
        mode = delta.band
        hs = delta.hedge

        if mode == "hard":
            if not degrade_hard_band:
                intent.reason = "max_net_delta"
                intent.flatten_required = True
                intent.cancel_all = True
                intent.no_trade = True
                return intent
            # Flatten is blocked (dust residual or reject breaker). Going dark
            # over the hard band is worse than working the position off
            # passively, so fall through as if we were in the soft band: one
            # correcting-side clip only. The caller keeps just the reduce-only
            # layers.
            mode = "soft"
            intent.degraded_hard_band = True

        clip = max(1e-12, float(cfg.clip_coin))
        pos = float(position_size)
        at_max_pos = (
            cfg.max_position_coin > 0 and abs(pos) >= float(cfg.max_position_coin) - 1e-15
        )
        n_inst = max(1, int(n_instruments))
        if equity_coin is not None and equity_coin > 0:
            lim_long = float(equity_coin) * float(cfg.pct_lim_long) / n_inst
            lim_short = float(equity_coin) * float(cfg.pct_lim_short) / n_inst
        else:
            lim_long = clip * max(1, cfg.max_layers) * 4
            lim_short = clip * max(1, cfg.max_layers) * 4

        port_share = float(portfolio_net_delta) / float(n_inst)
        inv_for_lim = pos + port_share
        lim_long = max(0.0, lim_long - inv_for_lim)
        lim_short = max(0.0, lim_short + inv_for_lim)

        # Cap (and floor) by per-name max_position headroom. Do not blank the
        # closing side at max — that side is quoted reduce-only below.
        if cfg.max_position_coin > 0:
            pos_room_long = max(0.0, float(cfg.max_position_coin) - pos)
            pos_room_short = max(0.0, float(cfg.max_position_coin) + pos)
            lim_long = min(lim_long, pos_room_long)
            lim_short = min(lim_short, pos_room_short)
            # Float residue (0.0005-0.0004) can sit a hair under one clip.
            if pos_room_long + 1e-12 >= clip:
                lim_long = max(lim_long, clip)
            if pos_room_short + 1e-12 >= clip:
                lim_short = max(lim_short, clip)

        nbids = min(
            int(math.floor((lim_long + 1e-12) / clip)) if clip > 0 else 0,
            cfg.max_layers,
        )
        nasks = min(
            int(math.floor((lim_short + 1e-12) / clip)) if clip > 0 else 0,
            cfg.max_layers,
        )
        if hard_btc > 0:
            room_long = hard_btc - float(portfolio_net_delta)
            room_short = hard_btc + float(portfolio_net_delta)
            if room_long < clip:
                nbids = 0
            if room_short < clip:
                nasks = 0

        hedge_mode = mode == "soft" and hs is not None
        if hedge_mode:
            if hs == "ask":
                nbids = 0
                if nasks < 1 and (hard_btc <= 0 or (hard_btc + float(portfolio_net_delta)) >= clip):
                    nasks = 1
                nasks = min(nasks, 1)
            elif hs == "bid":
                nasks = 0
                if nbids < 1 and (hard_btc <= 0 or (hard_btc - float(portfolio_net_delta)) >= clip):
                    nbids = 1
                nbids = min(nbids, 1)

        nbids, nasks = reserve_hedge_side_clips(
            nbids, nasks, float(portfolio_net_delta) if mode == "ok" else 0.0
        )
        if hedge_mode:
            if hs == "ask":
                nbids = 0
            elif hs == "bid":
                nasks = 0

        # Inventory reduce-only policy: at max_pos suppress adds; always keep a
        # closing clip when positioned (join-BBO RO — never go dark on close).
        if pos > 1e-15:
            if at_max_pos:
                nbids = 0
            if nasks < 1:
                nasks = 1
        elif pos < -1e-15:
            if at_max_pos:
                nasks = 0
            if nbids < 1:
                nbids = 1

        # Early soft / outer-first inventory:
        # - legacy (inv_outer_first=0): blank add-side L0 at early_frac, keep outers
        # - outer-first: keep L0; thin add-side outers as |net|/soft rises
        inv_prog = inventory_soft_progress(float(portfolio_net_delta), soft_btc)
        early_frac = max(0.0, float(cfg.early_soft_frac or 0.0))
        outer_first = bool(getattr(cfg, "inv_outer_first", False))
        suppress_add_l0 = (
            mode == "ok"
            and (not outer_first)
            and early_frac > 0.0
            and soft_btc > 0.0
            and inv_prog + 1e-15 >= early_frac
        )
        outer_keep: int | None = None
        if (
            outer_first
            and mode == "ok"
            and early_frac > 0.0
            and soft_btc > 0.0
        ):
            outer_keep = outer_first_keep_non_ro(
                inv_prog, early_frac, int(cfg.max_layers)
            )
        # Add side is the inventory-increasing side (long → bids add).
        add_side_is_bid = float(portfolio_net_delta) > 1e-15
        add_side_is_ask = float(portfolio_net_delta) < -1e-15
        # Extra L0 widen on add side only (closing side stays join-tight).
        add_l0_widen = inv_prog * max(0.0, float(cfg.l0_inv_widen_bps or 0.0))

        # Strict flat preference: above early soft → close-only (blank add).
        strict_flat = (
            bool(getattr(cfg, "strict_flat_early_soft", False))
            and mode == "ok"
            and early_frac > 0.0
            and soft_btc > 0.0
            and inv_prog + 1e-15 >= early_frac
        )
        # Toxic inventory withdraw (flag + runtime latch): blank add / RO only.
        toxic_withdraw = (
            bool(getattr(cfg, "toxic_inv_withdraw", False))
            and bool(toxic_active)
            and mode == "ok"
        )
        if strict_flat or toxic_withdraw:
            if add_side_is_bid:
                nbids = 0
            elif add_side_is_ask:
                nasks = 0
            # Ensure a closing clip remains when positioned.
            if pos > 1e-15 and nasks < 1:
                nasks = 1
            elif pos < -1e-15 and nbids < 1:
                nbids = 1

        if nbids <= 0 and nasks <= 0:
            intent.reason = (
                "max_position"
                if at_max_pos
                else ("hedge_mode" if hedge_mode else "position_limits")
            )
            if hedge_mode or at_max_pos:
                intent.cancel_instrument = True
            intent.no_trade = True
            return intent

        bid_mkt, ask_mkt = bid, ask
        if bid_mkt is None and ask_mkt is None:
            bid_mkt = ask_mkt = spot
        elif bid_mkt is None:
            bid_mkt = min(spot, float(ask_mkt))
        elif ask_mkt is None:
            ask_mkt = max(spot, float(bid_mkt))
        mid = 0.5 * (float(bid_mkt) + float(ask_mkt))
        intent.mid = mid

        book_spread_bps = 0.0
        if (
            bid is not None
            and ask is not None
            and float(bid) > 0.0
            and float(ask) > float(bid)
            and mid > 0.0
        ):
            book_spread_bps = (float(ask) - float(bid)) / mid * 1e4
        intent.book_spread_bps = book_spread_bps
        max_book = max_book_spread_for(
            name,
            default_bps=float(cfg.max_book_spread_bps or 0.0),
            by_symbol=cfg.max_book_spread_bps_by_symbol,
        )
        if max_book > 0.0 and book_spread_bps > max_book + 1e-9:
            intent.reason = "book_too_wide"
            intent.cancel_instrument = True
            intent.no_trade = True
            return intent

        floor = cfg.fee_floor_bps
        intent.fee_floor_bps = floor
        wide_thresh = float(cfg.wide_book_opportunistic_bps or 0.0)
        wide_book = wide_thresh > 0.0 and book_spread_bps > wide_thresh + 1e-9

        if model == "join_as":
            # half is informational / outer-layer fallback; L0 joins BBO.
            half_bps = join_half_spread_bps(
                fee_floor=floor,
                book_spread_bps=book_spread_bps,
                join_buffer_bps=float(cfg.book_join_buffer_bps or 0.0),
                kappa=float(cfg.as_kappa),
                gamma=float(cfg.as_gamma),
                use_kappa_width=bool(cfg.as_kappa_width),
            )
            as_params = AsParams(
                gamma=float(cfg.as_gamma),
                kappa=float(cfg.as_kappa),
                horizon_s=float(cfg.as_horizon_s),
                sigma=float(cfg.as_sigma),
                max_shift_bps=float(cfg.as_max_shift_bps),
            )
            fair, skew_bps = light_reservation(
                mid,
                local_coin=float(position_size),
                net_delta_coin=float(portfolio_net_delta),
                equity_coin=float(equity_coin or 0.0),
                soft_coin=float(soft_btc),
                max_position_coin=float(cfg.max_position_coin or 0.0),
                inventory_skew_bps=float(cfg.inventory_skew_bps),
                portfolio_skew_bps=float(cfg.portfolio_skew_bps),
                params=as_params,
                use_as_term=bool(cfg.as_use_vol_term),
            )
            intent.skew_bps = skew_bps
            if hedge_mode:
                intent.reason = "hedge_mode"
            elif wide_book:
                intent.reason = "wide_book_join"
            elif abs(skew_bps) >= SKEW_REASON_EPS_BPS:
                intent.reason = "as_skew"
            else:
                intent.reason = "as_join"
        else:
            # flat: QUOTE_BPS floor then book widen (legacy)
            half_bps = float(cfg.half_spread_bps)
            if book_spread_bps > 0.0:
                half_bps = max(
                    half_bps,
                    0.5 * book_spread_bps + float(cfg.book_join_buffer_bps or 0.0),
                )
            skew_bps = 0.0
            if cfg.max_position_coin > 0:
                skew_bps += float(cfg.inventory_skew_bps) * (
                    float(position_size) / float(cfg.max_position_coin)
                )
            if soft_btc > 0:
                skew_bps += float(cfg.portfolio_skew_bps) * (
                    float(portfolio_net_delta) / soft_btc
                )
            fair = mid * (1.0 - skew_bps * BP)
            intent.skew_bps = skew_bps
            intent.reason = "hedge_mode" if hedge_mode else "quote"

        # Optional VWAP/EMA/HMA trend regulator (default OFF).
        fair, half_bps, skew_bps = self._apply_trend_fair(
            name,
            mid=float(mid),
            fair=float(fair),
            half_bps=float(half_bps),
            skew_bps=float(skew_bps),
            soft_coin=float(soft_btc),
            now=now,
            intent=intent,
        )
        # Stronger lean when short/long (env KRAKEN_MM_INV_SKEW_LOADED_MULT).
        loaded_mult = float(getattr(cfg, "inv_skew_loaded_mult", 1.0) or 1.0)
        if loaded_mult > 0.0 and abs(loaded_mult - 1.0) > 1e-15:
            if abs(float(portfolio_net_delta)) > 1e-15:
                skew_bps = float(skew_bps) * loaded_mult
                fair = float(mid) * (1.0 - float(skew_bps) * BP)
        intent.skew_bps = skew_bps

        intent.half_bps = half_bps
        tick = float(meta.tick_size)
        # Venue lot is 10^-size_decimals (ETH PF_ = 3 → 0.001). Never send
        # a sub-lot clip that survived as float noise after round_size→0.
        lot = min_size_for_decimals(meta.size_decimals)
        base_size = round_size(max(float(clip), lot), meta.size_decimals)
        if base_size < lot:
            base_size = lot

        # Closing side is always reduce-only when positioned (never RO to add/flip).
        bid_ro = pos < -1e-15
        ask_ro = pos > 1e-15
        ro_budget = abs(pos)

        def _take_size(*, reduce_only: bool, budget: float) -> tuple[float, float]:
            """Return (size, remaining_budget). Size 0 → skip layer."""
            if reduce_only:
                raw = min(float(base_size), float(budget))
            else:
                raw = float(base_size)
            sz = round_size(raw, meta.size_decimals)
            if sz < lot - 1e-15:
                return 0.0, budget
            if reduce_only:
                budget = max(0.0, float(budget) - sz)
            return sz, budget

        offsets = tuple(cfg.layer_offset_bps or ())
        # join_as L0 must see a real BBO. Never fall back to fair±half (skew
        # pulls the ask inside a wide Dec-style book: half~24 on book~45).
        have_bbo = (
            bid is not None
            and ask is not None
            and float(bid) > 0.0
            and float(ask) > float(bid)
        )
        if model == "join_as" and not have_bbo:
            intent.bids.clear()
            intent.asks.clear()
            intent.no_trade = True
            intent.reason = "no_bbo"
            return intent
        join_bbo = model == "join_as" and have_bbo
        # join_as: L0 only in the main ladder; optional wick L1 appended below.
        bid_layers = min(1, nbids) if model == "join_as" else nbids
        ask_layers = min(1, nasks) if model == "join_as" else nasks
        bid_budget = ro_budget if bid_ro else 0.0
        ask_budget = ro_budget if ask_ro else 0.0
        skip_bid_l0 = suppress_add_l0 and add_side_is_bid and not bid_ro
        skip_ask_l0 = suppress_add_l0 and add_side_is_ask and not ask_ro
        min_sep = max(0.0, float(cfg.min_layer_sep_bps or 0.0))
        for layer in range(bid_layers):
            if layer == 0 and skip_bid_l0:
                continue
            if join_bbo and layer == 0:
                px = _join_bbo_bid(
                    mid=mid,
                    best_bid=float(bid),
                    best_ask=float(ask),
                    fee_floor_bps=floor,
                    tick=tick,
                )
            else:
                step_bps = layer_half_bps(layer, half_bps, offsets)
                step = step_bps * BP
                px = tick_floor(fair * (1.0 - step), tick)
                # Never improve inside the touch (skew/fair can otherwise cut).
                if layer == 0 and bid is not None and float(bid) > 0.0:
                    px = min(px, tick_floor(float(bid), tick))
                if layer == 0 and ask is not None and float(ask) > 0.0 and px >= float(ask):
                    px = tick_floor(float(ask) - tick, tick)
            if layer == 0 and add_l0_widen > 0.0 and add_side_is_bid and not bid_ro:
                px = push_outside_bps(
                    px, side="buy", mid=mid, tick=tick, extra_bps=add_l0_widen
                )
            if px > 0:
                sz, bid_budget = _take_size(reduce_only=bid_ro, budget=bid_budget)
                if sz > 0:
                    intent.bids.append(
                        QuoteLayer("buy", px, sz, layer, reduce_only=bid_ro)
                    )
        for layer in range(ask_layers):
            if layer == 0 and skip_ask_l0:
                continue
            if join_bbo and layer == 0:
                px = _join_bbo_ask(
                    mid=mid,
                    best_bid=float(bid),
                    best_ask=float(ask),
                    fee_floor_bps=floor,
                    tick=tick,
                )
            else:
                step_bps = layer_half_bps(layer, half_bps, offsets)
                step = step_bps * BP
                px = tick_ceil(fair * (1.0 + step), tick)
                # Never improve inside the touch (skew/fair can otherwise cut).
                if layer == 0 and ask is not None and float(ask) > 0.0:
                    px = max(px, tick_ceil(float(ask), tick))
                if layer == 0 and bid is not None and float(bid) > 0.0 and px <= float(bid):
                    px = tick_ceil(float(bid) + tick, tick)
            if layer == 0 and add_l0_widen > 0.0 and add_side_is_ask and not ask_ro:
                px = push_outside_bps(
                    px, side="sell", mid=mid, tick=tick, extra_bps=add_l0_widen
                )
            if px > 0:
                sz, ask_budget = _take_size(reduce_only=ask_ro, budget=ask_budget)
                if sz > 0:
                    intent.asks.append(
                        QuoteLayer("sell", px, sz, layer, reduce_only=ask_ro)
                    )

        # Optional wick-tip L1 (side-specific). Capacity needs a second clip
        # (nbids/nasks >= 2). Never a fixed 50/150 grid.
        if int(cfg.max_layers) >= 2:
            l0_bid = intent.bids[0].price if intent.bids else None
            l0_ask = intent.asks[0].price if intent.asks else None
            used_wick = False
            if (
                nbids >= 2
                and stink_bid_px is not None
                and float(stink_bid_px) > 0.0
            ):
                spx = tick_floor(float(stink_bid_px), tick)
                spx_sep = enforce_layer_sep(
                    l0_bid,
                    spx,
                    side="buy",
                    mid=mid,
                    tick=tick,
                    min_sep_bps=min_sep,
                )
                if spx_sep is not None and spx_sep < mid:
                    if ask is None or spx_sep < float(ask):
                        sz, bid_budget = _take_size(reduce_only=bid_ro, budget=bid_budget)
                        if sz > 0:
                            intent.bids.append(
                                QuoteLayer("buy", spx_sep, sz, 1, reduce_only=bid_ro)
                            )
                            used_wick = True
            if (
                nasks >= 2
                and stink_ask_px is not None
                and float(stink_ask_px) > 0.0
            ):
                spx = tick_ceil(float(stink_ask_px), tick)
                spx_sep = enforce_layer_sep(
                    l0_ask,
                    spx,
                    side="sell",
                    mid=mid,
                    tick=tick,
                    min_sep_bps=min_sep,
                )
                if spx_sep is not None and spx_sep > mid:
                    if bid is None or spx_sep > float(bid):
                        sz, ask_budget = _take_size(reduce_only=ask_ro, budget=ask_budget)
                        if sz > 0:
                            intent.asks.append(
                                QuoteLayer("sell", spx_sep, sz, 1, reduce_only=ask_ro)
                            )
                            used_wick = True
            # Research/sim fallback: explicit layer_offset_bps when no wick.
            if not used_wick and offsets:
                for layer in range(1, nbids):
                    step_bps = layer_half_bps(layer, half_bps, offsets)
                    px = tick_floor(fair * (1.0 - step_bps * BP), tick)
                    px = enforce_layer_sep(
                        l0_bid,
                        px,
                        side="buy",
                        mid=mid,
                        tick=tick,
                        min_sep_bps=min_sep,
                    )
                    if px is not None and px > 0:
                        sz, bid_budget = _take_size(reduce_only=bid_ro, budget=bid_budget)
                        if sz > 0:
                            intent.bids.append(
                                QuoteLayer("buy", px, sz, layer, reduce_only=bid_ro)
                            )
                for layer in range(1, nasks):
                    step_bps = layer_half_bps(layer, half_bps, offsets)
                    px = tick_ceil(fair * (1.0 + step_bps * BP), tick)
                    px = enforce_layer_sep(
                        l0_ask,
                        px,
                        side="sell",
                        mid=mid,
                        tick=tick,
                        min_sep_bps=min_sep,
                    )
                    if px is not None and px > 0:
                        sz, ask_budget = _take_size(reduce_only=ask_ro, budget=ask_budget)
                        if sz > 0:
                            intent.asks.append(
                                QuoteLayer("sell", px, sz, layer, reduce_only=ask_ro)
                            )

        # Cap concurrent same-side non-RO (leave budget for later / follow).
        max_non_ro = int(cfg.max_same_side_non_ro or 0)
        if max_non_ro > 0:
            intent.bids = _trim_same_side_non_ro(intent.bids, max_non_ro)
            intent.asks = _trim_same_side_non_ro(intent.asks, max_non_ro)

        # Outer-first: thin add-side outers before blanking L0 (flags default off).
        thinned_outers = False
        if outer_keep is not None and (add_side_is_bid or add_side_is_ask):
            if add_side_is_bid and not bid_ro:
                before = len(intent.bids)
                intent.bids = _keep_innermost_non_ro(intent.bids, outer_keep)
                thinned_outers = thinned_outers or len(intent.bids) < before
            if add_side_is_ask and not ask_ro:
                before = len(intent.asks)
                intent.asks = _keep_innermost_non_ro(intent.asks, outer_keep)
                thinned_outers = thinned_outers or len(intent.asks) < before

        if at_max_pos and (intent.bids or intent.asks):
            intent.reason = "max_position_ro"
        elif toxic_withdraw and intent.reason in (
            "as_join",
            "as_skew",
            "wide_book_join",
            "quote",
            "",
            "early_soft",
            "inv_outer_first",
        ):
            intent.reason = "toxic_inv_withdraw"
        elif strict_flat and intent.reason in (
            "as_join",
            "as_skew",
            "wide_book_join",
            "quote",
            "",
            "early_soft",
            "inv_outer_first",
        ):
            intent.reason = "strict_flat"
        elif suppress_add_l0 and (skip_bid_l0 or skip_ask_l0) and intent.reason in (
            "as_join",
            "as_skew",
            "wide_book_join",
            "quote",
            "",
        ):
            intent.reason = "early_soft"
        elif thinned_outers and intent.reason in (
            "as_join",
            "as_skew",
            "wide_book_join",
            "quote",
            "",
            "early_soft",
        ):
            intent.reason = (
                "early_soft" if outer_keep == 0 else "inv_outer_first"
            )
        # PF-first: stagger dated FF L0 so it does not twin-join PF mid.
        if bool(getattr(cfg, "pf_first", False)) and not bool(
            getattr(meta, "is_perp", name.upper().startswith("PF_"))
        ):
            from kraken_mm.strategy.inventory_churn import (
                apply_ff_join_stagger,
                apply_ff_skip_add,
            )

            intent = apply_ff_join_stagger(
                intent,
                mid=float(mid),
                tick=float(tick),
                extra_bps=float(getattr(cfg, "ff_join_extra_bps", 0.0) or 0.0),
                is_perp=False,
                enabled=True,
            )
            intent = apply_ff_skip_add(
                intent,
                net=float(portfolio_net_delta),
                is_perp=False,
                enabled=bool(getattr(cfg, "ff_skip_add", False)),
            )
        if not intent.bids and not intent.asks:
            intent.no_trade = True
            intent.reason = intent.reason or "empty_book"
        return intent

    def _apply_trend_fair(
        self,
        name: str,
        *,
        mid: float,
        fair: float,
        half_bps: float,
        skew_bps: float,
        soft_coin: float,
        now: datetime,
        intent: QuoteIntent,
    ) -> tuple[float, float, float]:
        """Additive trend overlay behind ``KRAKEN_MM_TREND_FAIR`` (default off)."""
        try:
            from kraken_mm.strategy.trend_fair import (
                apply_trend_fair_half_spread,
                apply_trend_fair_reservation,
                q_target_coin,
                trend_fair_enabled,
                TrendFairTracker,
            )
        except ImportError:
            return fair, half_bps, skew_bps
        if not trend_fair_enabled():
            return fair, half_bps, skew_bps
        tr = self._trend_fair.get(name)
        if tr is None:
            tr = TrendFairTracker.from_env()
            self._trend_fair[name] = tr
        try:
            ts = float(now.timestamp())
        except Exception:
            ts = 0.0
        try:
            snap = tr.evaluate(float(mid), now=ts, soft_btc=float(soft_coin))
        except Exception:
            return fair, half_bps, skew_bps
        self._last_trend_snap[name] = snap
        intent.trend_regime = str(getattr(snap, "regime", "") or "")
        intent.trend_z = float(getattr(snap, "z", 0.0) or 0.0)
        intent.trend_skew_bps = float(getattr(snap, "skew_bps", 0.0) or 0.0)
        intent.trend_width_pad_bps = float(getattr(snap, "width_pad_bps", 0.0) or 0.0)
        q_tgt = 0.0
        if str(getattr(snap, "regime", "")) == "reversion":
            try:
                q_tgt = float(q_target_coin(snap, soft_coin))
            except Exception:
                q_tgt = 0.0
        intent.trend_q_target = q_tgt
        try:
            fair2 = apply_trend_fair_reservation(float(fair), float(mid), snap)
            half2 = apply_trend_fair_half_spread(float(half_bps), snap)
        except Exception:
            return fair, half_bps, skew_bps
        skew2 = float(skew_bps) + float(getattr(snap, "skew_bps", 0.0) or 0.0)
        # Recompute skew vs mid when fair moved.
        if float(mid) > 0.0 and math.isfinite(fair2):
            skew2 = (float(mid) - float(fair2)) / float(mid) / BP
        return float(fair2), float(half2), float(skew2)

    @staticmethod
    def _as_meta(instrument: InstrumentSpec | Mapping[str, Any]) -> InstrumentSpec:
        if isinstance(instrument, InstrumentSpec):
            return instrument
        from kraken_mm.strategy.instruments import catalog_from_symbols

        sym = str(instrument.get("symbol") or instrument.get("instrument_name") or "")
        specs = catalog_from_symbols([sym])
        if not specs:
            raise ValueError(f"unknown instrument: {instrument!r}")
        return specs[0]


def _join_bbo_bid(
    *,
    mid: float,
    best_bid: float,
    best_ask: float,
    fee_floor_bps: float,
    tick: float,
) -> float:
    """Join best bid; if fee floor vs mid is violated, step *outside* (down)."""
    px = tick_floor(float(best_bid), tick) if float(best_bid) > 0 else 0.0
    if mid > 0.0 and float(fee_floor_bps) > 0.0:
        floor_px = tick_floor(mid * (1.0 - float(fee_floor_bps) * BP), tick)
        if px > floor_px + 1e-12:
            px = floor_px
    # Post-only: never cross or match the ask.
    if float(best_ask) > 0.0 and px >= float(best_ask):
        px = tick_floor(float(best_ask) - max(tick, 0.0), tick) if tick > 0 else float(best_ask)
        if mid > 0.0 and float(fee_floor_bps) > 0.0:
            floor_px = tick_floor(mid * (1.0 - float(fee_floor_bps) * BP), tick)
            px = min(px, floor_px)
    return px


def _join_bbo_ask(
    *,
    mid: float,
    best_bid: float,
    best_ask: float,
    fee_floor_bps: float,
    tick: float,
) -> float:
    """Join best ask; if fee floor vs mid is violated, step *outside* (up)."""
    px = tick_ceil(float(best_ask), tick) if float(best_ask) > 0 else 0.0
    if mid > 0.0 and float(fee_floor_bps) > 0.0:
        floor_px = tick_ceil(mid * (1.0 + float(fee_floor_bps) * BP), tick)
        if px + 1e-12 < floor_px:
            px = floor_px
    if float(best_bid) > 0.0 and px <= float(best_bid):
        px = tick_ceil(float(best_bid) + max(tick, 0.0), tick) if tick > 0 else float(best_bid)
        if mid > 0.0 and float(fee_floor_bps) > 0.0:
            floor_px = tick_ceil(mid * (1.0 + float(fee_floor_bps) * BP), tick)
            px = max(px, floor_px)
    return px
