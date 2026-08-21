"""Live Kraken flex equity -> MM clip / net / pos sizing.

Architecture
------------
The MM **consumes** an equity budget; it does not allocate across strategies.
Until a separate risk/allocator layer assigns a per-strategy budget, LIVE sizes
off the full flex futures account equity from the gateway.

Gateway field
-------------
``futures.flex_margin.portfolio_value`` — mark-to-market flex account equity
(USD). Chosen over ``available_margin`` (free IM after open risk), which
shrinks as inventory grows and would circularly de-lever the book.
``balance_value`` / ``collateral_value`` are related cash/collateral views;
portfolio_value is the PnL-consistent equity already used for ClickHouse
snapshots.

Env bootstrap (``KRAKEN_MM_EQUITY_USD`` + clip/net/pos) is only the **reference
shape** and the fallback when the gateway equity read fails or fails sanity.

Lean clip (``KRAKEN_MM_CLIP_FOLLOWS_EQUITY=0``)
----------------------------------------------
When off, portfolio_value still scales soft/hard/max_pos, but clip stays at the
bootstrap ``ref_clip`` (LIVE drop-in: 0.0001). Default is on (legacy: clip
scales with equity). Leave off until lean-clip / surf research PASSes.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping

log = logging.getLogger("kraken_mm.live_equity")

# Documented sizing source (see module docstring).
EQUITY_FIELD = "portfolio_value"

# $100 micro-LIVE reference shape (drop-in bootstrap defaults).
DEFAULT_REF_EQUITY_USD = 100.0
DEFAULT_REF_CLIP = 0.0001
DEFAULT_REF_NET = 0.001
DEFAULT_REF_POS = 0.001


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def live_equity_enabled(*, live_orders: bool | None = None) -> bool:
    """On by default whenever LIVE_ORDERS is set; override with LIVE_EQUITY=0."""
    if live_orders is None:
        live_orders = _env_bool("KRAKEN_MM_LIVE_ORDERS", False)
    if not live_orders:
        return _env_bool("KRAKEN_MM_LIVE_EQUITY", False)
    return _env_bool("KRAKEN_MM_LIVE_EQUITY", True)


def clip_follows_equity(*, default: bool = True) -> bool:
    """When False, equity scales bands only; clip stays at bootstrap ref."""
    return _env_bool("KRAKEN_MM_CLIP_FOLLOWS_EQUITY", default)


def extract_portfolio_equity_usd(margin: Mapping[str, Any] | None) -> float | None:
    """Return ``portfolio_value`` when present and finite, else None."""
    if not isinstance(margin, Mapping):
        return None
    raw = margin.get(EQUITY_FIELD)
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def floor_to_lot(size: float, *, size_decimals: int = 4) -> float:
    """Floor coin size to venue lot (BTC LIVE: 4 decimals -> 0.0001)."""
    dec = max(0, int(size_decimals))
    lot = 10.0 ** (-dec)
    if size <= 0.0 or not math.isfinite(size):
        return 0.0
    # Round back to `dec` places so 0.0029 is exact (avoid binary float dust).
    return round(math.floor(size / lot + 1e-15) * lot, dec)


@dataclass(frozen=True)
class EquitySizing:
    equity_usd: float
    clip_coin: float
    max_net_delta_coin: float
    max_position_coin: float
    source: str  # portfolio_value | bootstrap | last_good


def scale_knobs(
    equity_usd: float,
    *,
    ref_equity_usd: float = DEFAULT_REF_EQUITY_USD,
    ref_clip: float = DEFAULT_REF_CLIP,
    ref_net: float = DEFAULT_REF_NET,
    ref_pos: float = DEFAULT_REF_POS,
    size_decimals: int = 4,
    source: str = EQUITY_FIELD,
    clip_follows: bool = True,
) -> EquitySizing:
    """Scale the $100 micro book proportionally; snap clip to lot.

    When ``clip_follows`` is False (lean mode), soft/hard/max_pos still scale
    with equity but clip stays at bootstrap ``ref_clip`` (lot-snapped).
    """
    eq = max(0.0, float(equity_usd))
    ref_eq = max(1e-9, float(ref_equity_usd))
    scale = eq / ref_eq
    lot = 10.0 ** (-max(0, int(size_decimals)))
    if clip_follows:
        raw_clip = max(0.0, float(ref_clip) * scale)
        clip = floor_to_lot(raw_clip, size_decimals=size_decimals)
        if clip < lot and raw_clip > 0.0:
            # Sub-lot equity: keep one lot so OE stays valid; still below prior
            # hardcoding once equity >= ref.
            clip = lot
    else:
        # Lean: fixed bootstrap clip; bands grow with wallet for more layers.
        raw_clip = max(0.0, float(ref_clip))
        clip = floor_to_lot(raw_clip, size_decimals=size_decimals)
        if clip < lot and raw_clip > 0.0:
            clip = lot
    net = floor_to_lot(float(ref_net) * scale, size_decimals=size_decimals)
    pos = floor_to_lot(float(ref_pos) * scale, size_decimals=size_decimals)
    # Keep net/pos at least 10x clip when refs had that ratio (100-book).
    min_band = floor_to_lot(10.0 * clip, size_decimals=size_decimals)
    if net < min_band:
        net = min_band
    if pos < min_band:
        pos = min_band
    return EquitySizing(
        equity_usd=eq,
        clip_coin=clip,
        max_net_delta_coin=net,
        max_position_coin=pos,
        source=source,
    )


@dataclass
class LiveEquityTracker:
    """Periodic flex equity refresh with last-good floor and jump sanity."""

    ref_equity_usd: float
    ref_clip: float
    ref_net: float
    ref_pos: float
    refresh_s: float = 15.0
    min_equity_usd: float = 1.0
    min_ratio: float = 0.25
    max_ratio: float = 4.0
    size_decimals: int = 4
    clip_follows: bool = True

    def __post_init__(self) -> None:
        self._last: EquitySizing | None = None
        self._last_mono: float = 0.0
        self._bootstrap = scale_knobs(
            self.ref_equity_usd,
            ref_equity_usd=self.ref_equity_usd,
            ref_clip=self.ref_clip,
            ref_net=self.ref_net,
            ref_pos=self.ref_pos,
            size_decimals=self.size_decimals,
            source="bootstrap",
            clip_follows=self.clip_follows,
        )

    @classmethod
    def from_env(
        cls,
        *,
        cfg_equity: float,
        cfg_clip: float,
        cfg_net: float,
        cfg_pos: float,
    ) -> "LiveEquityTracker":
        return cls(
            ref_equity_usd=max(1e-9, float(cfg_equity)),
            ref_clip=max(0.0, float(cfg_clip)),
            ref_net=max(0.0, float(cfg_net)),
            ref_pos=max(0.0, float(cfg_pos)),
            refresh_s=max(1.0, _env_float("KRAKEN_MM_EQUITY_REFRESH_S", 15.0)),
            min_equity_usd=max(0.0, _env_float("KRAKEN_MM_EQUITY_MIN_USD", 1.0)),
            min_ratio=max(0.01, _env_float("KRAKEN_MM_EQUITY_SANITY_MIN_RATIO", 0.25)),
            max_ratio=max(1.0, _env_float("KRAKEN_MM_EQUITY_SANITY_MAX_RATIO", 4.0)),
            size_decimals=max(0, int(_env_float("KRAKEN_MM_SIZE_DECIMALS", 4))),
            # Default ON preserves current LIVE clip scaling until research PASS.
            clip_follows=clip_follows_equity(default=True),
        )

    @property
    def last(self) -> EquitySizing | None:
        return self._last

    def current(self) -> EquitySizing:
        return self._last if self._last is not None else self._bootstrap

    def _sane(self, new_eq: float, prev_eq: float) -> bool:
        if prev_eq <= 0.0:
            return True
        ratio = new_eq / prev_eq
        return self.min_ratio <= ratio <= self.max_ratio

    def refresh(
        self,
        margin: Mapping[str, Any] | None,
        *,
        now_mono: float,
        force: bool = False,
    ) -> EquitySizing:
        if (
            not force
            and self._last is not None
            and (now_mono - self._last_mono) < self.refresh_s
        ):
            return self._last

        eq = extract_portfolio_equity_usd(margin)
        if eq is None or eq < self.min_equity_usd:
            out = self._last if self._last is not None else self._bootstrap
            if self._last is not None:
                out = EquitySizing(
                    equity_usd=out.equity_usd,
                    clip_coin=out.clip_coin,
                    max_net_delta_coin=out.max_net_delta_coin,
                    max_position_coin=out.max_position_coin,
                    source="last_good",
                )
            log.warning(
                "live_equity unavailable field=%s raw=%r -> using %s equity=%.4f",
                EQUITY_FIELD,
                None if margin is None else margin.get(EQUITY_FIELD),
                out.source,
                out.equity_usd,
            )
            self._last_mono = now_mono
            return out

        if self._last is not None and not self._sane(eq, self._last.equity_usd):
            log.warning(
                "live_equity sanity reject new=%.4f last=%.4f "
                "(allowed ratio [%.2f, %.2f]) — keeping last_good",
                eq,
                self._last.equity_usd,
                self.min_ratio,
                self.max_ratio,
            )
            kept = EquitySizing(
                equity_usd=self._last.equity_usd,
                clip_coin=self._last.clip_coin,
                max_net_delta_coin=self._last.max_net_delta_coin,
                max_position_coin=self._last.max_position_coin,
                source="last_good",
            )
            self._last_mono = now_mono
            return kept

        sizing = scale_knobs(
            eq,
            ref_equity_usd=self.ref_equity_usd,
            ref_clip=self.ref_clip,
            ref_net=self.ref_net,
            ref_pos=self.ref_pos,
            size_decimals=self.size_decimals,
            source=EQUITY_FIELD,
            clip_follows=self.clip_follows,
        )
        prev = self._last
        self._last = sizing
        self._last_mono = now_mono
        if (
            prev is None
            or abs(prev.equity_usd - sizing.equity_usd) > 0.5
            or prev.clip_coin != sizing.clip_coin
        ):
            log.info(
                "live_equity source=%s equity=%.4f clip=%.6g net=%.6g pos=%.6g "
                "(ref_eq=%.2f refresh_s=%.1f clip_follows=%s)",
                sizing.source,
                sizing.equity_usd,
                sizing.clip_coin,
                sizing.max_net_delta_coin,
                sizing.max_position_coin,
                self.ref_equity_usd,
                self.refresh_s,
                self.clip_follows,
            )
        return sizing
