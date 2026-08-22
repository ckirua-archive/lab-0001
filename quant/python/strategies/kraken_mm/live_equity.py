"""Live Kraken flex equity → MM clip / soft-hard nets (USD-first).

Architecture
------------
The MM **consumes** a USD sleeve of account equity; it does not invent a fake
``EQUITY_USD=100`` book. Gateway ``futures.flex_margin.portfolio_value`` is the
PnL-consistent equity source (same field as account snapshots).

USD-first mode (``KRAKEN_MM_EQUITY_MODE=usd``, default when LIVE_EQUITY is on)
---------------------------------------------------------------------------
::

    util   = E * UTIL_FRAC                 # default 0.70 of portfolio_value
    sleeve = util * SLEEVE_FRAC            # this runner's BTC or ETH share
    clip_usd = min(sleeve * CLIP_USD_FRAC, MAX_CLIP_USD)
    clip_coin = lot_floor(clip_usd / mid)  # capped by MAX_CLIP_COIN
    hard_usd = sleeve * HARD_NET_USD_FRAC
    hard_coin = lot_floor(hard_usd / mid)  # soft = hard * SOFT_NET_DELTA_FRAC in cfg

**More orders / less size:** growing ``E`` widens soft/hard **room** (sleeve),
not per-order clip. Clip stays a small USD fraction of the sleeve and is hard-
capped (default ``MAX_CLIP_USD=12``). Proportional ``ref_clip * E/100`` fattening
is the legacy ``scale`` path and must stay off for dual-live.

Sleeve split (thin shared-budget wire; SHARED_RISK order enforcement is OE-wired when enabled)
------------------------------------------------------------------------------
Defaults match ``SHARED_BTC_ETH_RISK.md`` util spirit: ~70% of ``E`` is tradable
budget; BTC/ETH drop-ins set ``SLEEVE_FRAC`` (e.g. 0.55 / 0.45) so neither
runner assumes the full wallet. Full ``SharedRiskAggregator`` OE gating remains
behind ``KRAKEN_MM_SHARED_RISK=1`` (live OE flock budget-epoch when enabled).

Legacy ``scale`` mode
---------------------
``KRAKEN_MM_EQUITY_MODE=scale`` keeps the old $100-reference proportional knobs
(optional ``CLIP_FOLLOWS_EQUITY=0`` lean clip). Do not use for concurrent LIVE.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping

from kraken_mm.strategy.shared_risk import allocate_util_sleeves

log = logging.getLogger("kraken_mm.live_equity")

# Documented sizing source (see module docstring).
EQUITY_FIELD = "portfolio_value"

# $100 micro-LIVE reference shape (bootstrap / legacy scale only).
DEFAULT_REF_EQUITY_USD = 100.0
DEFAULT_REF_CLIP = 0.0001
DEFAULT_REF_NET = 0.001
DEFAULT_REF_POS = 0.001

# USD-first defaults — more orders / less size.
DEFAULT_UTIL_FRAC = 0.70
DEFAULT_SLEEVE_FRAC = 1.0
DEFAULT_CLIP_USD_FRAC = 0.05
DEFAULT_MAX_CLIP_USD = 12.0
DEFAULT_HARD_NET_USD_FRAC = 0.50
# Absolute coin ceilings (never re-enter 0.0003 BTC clip territory).
DEFAULT_MAX_CLIP_COIN_XBT = 0.0002
DEFAULT_MAX_CLIP_COIN_ETH = 0.006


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
    """Legacy scale-mode only: when False, equity scales bands; clip stays ref."""
    return _env_bool("KRAKEN_MM_CLIP_FOLLOWS_EQUITY", default)


def equity_mode(*, default: str = "usd") -> str:
    """``usd`` (default) or legacy ``scale``."""
    raw = os.environ.get("KRAKEN_MM_EQUITY_MODE", "").strip().lower()
    if not raw:
        return default
    if raw in ("usd", "usd_first", "sleeve"):
        return "usd"
    if raw in ("scale", "legacy", "ref"):
        return "scale"
    return default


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


def extract_available_margin_usd(margin: Mapping[str, Any] | None) -> float | None:
    """Optional telemetry; sizing source of truth remains portfolio_value."""
    if not isinstance(margin, Mapping):
        return None
    raw = margin.get("available_margin")
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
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
    mode: str = "usd"
    sleeve_usd: float = 0.0
    util_usd: float = 0.0
    clip_usd: float = 0.0
    hard_net_usd: float = 0.0
    mid: float = 0.0
    available_margin_usd: float = 0.0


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
    """Legacy: scale the $100 micro book proportionally; snap clip to lot.

    When ``clip_follows`` is False (lean mode), soft/hard/max_pos still scale
    with equity but clip stays at bootstrap ``ref_clip`` (lot-snapped).
    Prefer :func:`usd_knobs` for LIVE.
    """
    eq = max(0.0, float(equity_usd))
    ref_eq = max(1e-9, float(ref_equity_usd))
    scale = eq / ref_eq
    lot = 10.0 ** (-max(0, int(size_decimals)))
    if clip_follows:
        raw_clip = max(0.0, float(ref_clip) * scale)
        clip = floor_to_lot(raw_clip, size_decimals=size_decimals)
        if clip < lot and raw_clip > 0.0:
            clip = lot
    else:
        raw_clip = max(0.0, float(ref_clip))
        clip = floor_to_lot(raw_clip, size_decimals=size_decimals)
        if clip < lot and raw_clip > 0.0:
            clip = lot
    net = floor_to_lot(float(ref_net) * scale, size_decimals=size_decimals)
    pos = floor_to_lot(float(ref_pos) * scale, size_decimals=size_decimals)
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
        mode="scale",
        sleeve_usd=eq,
        util_usd=eq,
        clip_usd=0.0,
        hard_net_usd=0.0,
        mid=0.0,
    )


def usd_knobs(
    equity_usd: float,
    mid: float,
    *,
    util_frac: float = DEFAULT_UTIL_FRAC,
    sleeve_frac: float = DEFAULT_SLEEVE_FRAC,
    clip_usd_frac: float = DEFAULT_CLIP_USD_FRAC,
    max_clip_usd: float = DEFAULT_MAX_CLIP_USD,
    hard_net_usd_frac: float = DEFAULT_HARD_NET_USD_FRAC,
    max_clip_coin: float | None = None,
    size_decimals: int = 4,
    source: str = EQUITY_FIELD,
    available_margin_usd: float = 0.0,
) -> EquitySizing:
    """USD-first clip/net from real equity + mid (more orders / less size)."""
    eq = max(0.0, float(equity_usd))
    px = max(0.0, float(mid))
    if px <= 0.0 or not math.isfinite(px):
        raise ValueError("usd_knobs requires a positive mid")

    sleeves = allocate_util_sleeves(
        eq, util_frac=float(util_frac), sleeve_frac=float(sleeve_frac)
    )
    util = float(sleeves["util_usd"])
    sleeve = float(sleeves["sleeve_usd"])

    raw_clip_usd = max(0.0, sleeve * max(0.0, float(clip_usd_frac)))
    clip_usd = min(raw_clip_usd, max(0.0, float(max_clip_usd)))
    hard_usd = max(0.0, sleeve * max(0.0, float(hard_net_usd_frac)))

    lot = 10.0 ** (-max(0, int(size_decimals)))
    clip = floor_to_lot(clip_usd / px, size_decimals=size_decimals)
    if clip < lot and clip_usd > 0.0:
        # One venue lot minimum so OE stays valid; still USD-capped below.
        one_lot_usd = lot * px
        if one_lot_usd <= max(0.0, float(max_clip_usd)) * 1.25 + 1e-9:
            clip = lot
        # else leave sub-lot zero — caller must not quote (equity too thin)

    if max_clip_coin is not None and max_clip_coin > 0.0 and clip > max_clip_coin + 1e-15:
        log.warning(
            "live_equity clip_coin %.6g > max_clip_coin %.6g — clamping "
            "(usd=%.2f mid=%.2f)",
            clip,
            max_clip_coin,
            clip_usd,
            px,
        )
        clip = floor_to_lot(float(max_clip_coin), size_decimals=size_decimals)

    net = floor_to_lot(hard_usd / px, size_decimals=size_decimals)
    pos = net
    # Keep net/pos at least 10× clip when clip is live (inventory headroom).
    if clip > 0.0:
        min_band = floor_to_lot(10.0 * clip, size_decimals=size_decimals)
        if net < min_band:
            net = min_band
            hard_usd = net * px
        if pos < min_band:
            pos = min_band

    return EquitySizing(
        equity_usd=eq,
        clip_coin=clip,
        max_net_delta_coin=net,
        max_position_coin=pos,
        source=source,
        mode="usd",
        sleeve_usd=sleeve,
        util_usd=util,
        clip_usd=clip * px if clip > 0.0 else clip_usd,
        hard_net_usd=net * px,
        mid=px,
        available_margin_usd=max(0.0, float(available_margin_usd)),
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
    clip_follows: bool = False
    mode: str = "usd"
    util_frac: float = DEFAULT_UTIL_FRAC
    sleeve_frac: float = DEFAULT_SLEEVE_FRAC
    clip_usd_frac: float = DEFAULT_CLIP_USD_FRAC
    max_clip_usd: float = DEFAULT_MAX_CLIP_USD
    hard_net_usd_frac: float = DEFAULT_HARD_NET_USD_FRAC
    max_clip_coin: float = DEFAULT_MAX_CLIP_COIN_XBT

    def __post_init__(self) -> None:
        self._last: EquitySizing | None = None
        self._last_mono: float = 0.0
        self._bootstrap = self._bootstrap_sizing()

    def _bootstrap_sizing(self) -> EquitySizing:
        """Safe fallback: env micro clip/net/pos — never fatten from fake E."""
        clip = floor_to_lot(self.ref_clip, size_decimals=self.size_decimals)
        net = floor_to_lot(self.ref_net, size_decimals=self.size_decimals)
        pos = floor_to_lot(self.ref_pos, size_decimals=self.size_decimals)
        lot = 10.0 ** (-max(0, int(self.size_decimals)))
        if clip < lot and self.ref_clip > 0.0:
            clip = lot
        if self.max_clip_coin > 0.0 and clip > self.max_clip_coin:
            clip = floor_to_lot(self.max_clip_coin, size_decimals=self.size_decimals)
        return EquitySizing(
            equity_usd=max(0.0, float(self.ref_equity_usd)),
            clip_coin=clip,
            max_net_delta_coin=net,
            max_position_coin=pos,
            source="bootstrap",
            mode=self.mode,
            sleeve_usd=0.0,
            util_usd=0.0,
            clip_usd=0.0,
            hard_net_usd=0.0,
            mid=0.0,
        )

    @classmethod
    def from_env(
        cls,
        *,
        cfg_equity: float,
        cfg_clip: float,
        cfg_net: float,
        cfg_pos: float,
        size_decimals: int | None = None,
        max_clip_coin: float | None = None,
    ) -> "LiveEquityTracker":
        mode = equity_mode(default="usd")
        dec = (
            int(size_decimals)
            if size_decimals is not None
            else max(0, int(_env_float("KRAKEN_MM_SIZE_DECIMALS", 4)))
        )
        # Infer a safe coin ceiling from decimals when unset.
        if max_clip_coin is not None:
            max_cc = float(max_clip_coin)
        else:
            env_cc = os.environ.get("KRAKEN_MM_MAX_CLIP_COIN", "").strip()
            if env_cc:
                max_cc = float(env_cc)
            else:
                max_cc = (
                    DEFAULT_MAX_CLIP_COIN_ETH
                    if dec <= 3
                    else DEFAULT_MAX_CLIP_COIN_XBT
                )
        return cls(
            ref_equity_usd=max(1e-9, float(cfg_equity)),
            ref_clip=max(0.0, float(cfg_clip)),
            ref_net=max(0.0, float(cfg_net)),
            ref_pos=max(0.0, float(cfg_pos)),
            refresh_s=max(1.0, _env_float("KRAKEN_MM_EQUITY_REFRESH_S", 15.0)),
            min_equity_usd=max(0.0, _env_float("KRAKEN_MM_EQUITY_MIN_USD", 1.0)),
            min_ratio=max(0.01, _env_float("KRAKEN_MM_EQUITY_SANITY_MIN_RATIO", 0.25)),
            max_ratio=max(1.0, _env_float("KRAKEN_MM_EQUITY_SANITY_MAX_RATIO", 4.0)),
            size_decimals=dec,
            # Lean default: never proportional-fatten clip in legacy scale mode.
            clip_follows=clip_follows_equity(default=False),
            mode=mode,
            util_frac=max(0.01, min(1.0, _env_float("KRAKEN_MM_UTIL_FRAC", DEFAULT_UTIL_FRAC))),
            sleeve_frac=max(
                0.01, min(1.0, _env_float("KRAKEN_MM_SLEEVE_FRAC", DEFAULT_SLEEVE_FRAC))
            ),
            clip_usd_frac=max(
                0.0, _env_float("KRAKEN_MM_CLIP_USD_FRAC", DEFAULT_CLIP_USD_FRAC)
            ),
            max_clip_usd=max(
                0.0, _env_float("KRAKEN_MM_MAX_CLIP_USD", DEFAULT_MAX_CLIP_USD)
            ),
            hard_net_usd_frac=max(
                0.0,
                _env_float("KRAKEN_MM_HARD_NET_USD_FRAC", DEFAULT_HARD_NET_USD_FRAC),
            ),
            max_clip_coin=max(0.0, max_cc),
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

    def _compute(
        self,
        eq: float,
        *,
        mid: float | None,
        source: str,
        available_margin_usd: float = 0.0,
    ) -> EquitySizing:
        if self.mode == "usd":
            if mid is None or mid <= 0.0:
                raise ValueError("usd mode requires mid")
            return usd_knobs(
                eq,
                float(mid),
                util_frac=self.util_frac,
                sleeve_frac=self.sleeve_frac,
                clip_usd_frac=self.clip_usd_frac,
                max_clip_usd=self.max_clip_usd,
                hard_net_usd_frac=self.hard_net_usd_frac,
                max_clip_coin=self.max_clip_coin,
                size_decimals=self.size_decimals,
                source=source,
                available_margin_usd=available_margin_usd,
            )
        return scale_knobs(
            eq,
            ref_equity_usd=self.ref_equity_usd,
            ref_clip=self.ref_clip,
            ref_net=self.ref_net,
            ref_pos=self.ref_pos,
            size_decimals=self.size_decimals,
            source=source,
            clip_follows=self.clip_follows,
        )

    def refresh(
        self,
        margin: Mapping[str, Any] | None,
        *,
        now_mono: float,
        force: bool = False,
        mid: float | None = None,
    ) -> EquitySizing:
        if (
            not force
            and self._last is not None
            and (now_mono - self._last_mono) < self.refresh_s
        ):
            return self._last

        avail = extract_available_margin_usd(margin) or 0.0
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
                    mode=out.mode,
                    sleeve_usd=out.sleeve_usd,
                    util_usd=out.util_usd,
                    clip_usd=out.clip_usd,
                    hard_net_usd=out.hard_net_usd,
                    mid=out.mid,
                    available_margin_usd=out.available_margin_usd,
                )
            log.warning(
                "live_equity unavailable field=%s raw=%r -> using %s equity=%.4f "
                "clip=%.6g mode=%s",
                EQUITY_FIELD,
                None if margin is None else margin.get(EQUITY_FIELD),
                out.source,
                out.equity_usd,
                out.clip_coin,
                out.mode,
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
                mode=self._last.mode,
                sleeve_usd=self._last.sleeve_usd,
                util_usd=self._last.util_usd,
                clip_usd=self._last.clip_usd,
                hard_net_usd=self._last.hard_net_usd,
                mid=self._last.mid,
                available_margin_usd=self._last.available_margin_usd,
            )
            self._last_mono = now_mono
            return kept

        use_mid = mid if mid is not None and mid > 0.0 else (
            self._last.mid if self._last is not None and self._last.mid > 0.0 else None
        )
        try:
            sizing = self._compute(
                eq, mid=use_mid, source=EQUITY_FIELD, available_margin_usd=avail
            )
        except ValueError as exc:
            out = self._last if self._last is not None else self._bootstrap
            log.warning(
                "live_equity compute failed (%s) — using %s clip=%.6g",
                exc,
                out.source,
                out.clip_coin,
            )
            self._last_mono = now_mono
            return out

        # Hard stop: never allow BTC-scale fat clips through.
        if self.max_clip_coin > 0.0 and sizing.clip_coin > self.max_clip_coin + 1e-15:
            log.error(
                "live_equity ABORT fat clip=%.6g > max_clip_coin=%.6g "
                "(E=%.2f sleeve=%.2f mid=%.2f) — keeping last_good/bootstrap",
                sizing.clip_coin,
                self.max_clip_coin,
                sizing.equity_usd,
                sizing.sleeve_usd,
                sizing.mid,
            )
            out = self._last if self._last is not None else self._bootstrap
            self._last_mono = now_mono
            return out

        prev = self._last
        self._last = sizing
        self._last_mono = now_mono
        if (
            prev is None
            or abs(prev.equity_usd - sizing.equity_usd) > 0.5
            or prev.clip_coin != sizing.clip_coin
            or abs(prev.sleeve_usd - sizing.sleeve_usd) > 0.5
        ):
            log.info(
                "live_equity mode=%s source=%s equity=%.4f avail=%.4f util=%.2f "
                "sleeve=%.2f sleeve_frac=%.2f mid=%.2f clip_usd=%.2f clip=%.6g "
                "hard_usd=%.2f net=%.6g pos=%.6g (max_clip_usd=%.2f "
                "clip_usd_frac=%.3f hard_frac=%.2f refresh_s=%.1f)",
                sizing.mode,
                sizing.source,
                sizing.equity_usd,
                sizing.available_margin_usd,
                sizing.util_usd,
                sizing.sleeve_usd,
                self.sleeve_frac,
                sizing.mid,
                sizing.clip_usd,
                sizing.clip_coin,
                sizing.hard_net_usd,
                sizing.max_net_delta_coin,
                sizing.max_position_coin,
                self.max_clip_usd,
                self.clip_usd_frac,
                self.hard_net_usd_frac,
                self.refresh_s,
            )
        return sizing
