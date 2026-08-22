"""Risk guards for the event+SHM MM path (kill / stale MD / position units)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Mapping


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


def kill_switch_active() -> bool:
    """``DERIBIT_MM_KILL=1`` forces cancel / no new quotes."""
    return _env_bool("DERIBIT_MM_KILL", False)


@dataclass(frozen=True)
class MaxLossConfig:
    """Hard fee-on PnL kill in USD (session and/or UTC daily equity Δ).

    When ``max_loss_usd > 0`` and either session or daily fee-on PnL
    (equity mark, already net of fees) converts to USD ≤ ``-max_loss_usd``,
    the runner latches a kill: cancel resting, optional reduce-only flatten,
    then pause new quotes (same posture as ``DERIBIT_MM_KILL=1``).

    Disarm: set ``DERIBIT_MM_MAX_LOSS_USD=0`` (or raise the limit) and restart
    the unit — the latch is in-process and clears on restart only.
    """

    max_loss_usd: float = 0.0
    flatten: bool = True

    @classmethod
    def from_env(cls) -> MaxLossConfig:
        return cls(
            max_loss_usd=max(0.0, _env_float("DERIBIT_MM_MAX_LOSS_USD", 0.0)),
            flatten=_env_bool("DERIBIT_MM_MAX_LOSS_FLATTEN", True),
        )


def fee_on_pnl_usd(
    *,
    session_pnl_btc: float | None,
    daily_pnl_btc: float | None,
    spot_usd: float,
) -> tuple[float | None, str]:
    """Worst (most negative) fee-on PnL in USD from session / daily BTC marks.

    Returns ``(pnl_usd, source)`` where ``source`` is ``session``, ``daily``,
    ``session+daily``, or ``none``. ``spot_usd`` must be > 0 to convert.
    """
    spot = float(spot_usd)
    if spot <= 0.0:
        return None, "none"
    cands: list[tuple[float, str]] = []
    if session_pnl_btc is not None:
        cands.append((float(session_pnl_btc) * spot, "session"))
    if daily_pnl_btc is not None:
        cands.append((float(daily_pnl_btc) * spot, "daily"))
    if not cands:
        return None, "none"
    worst_usd, worst_src = min(cands, key=lambda x: x[0])
    if len(cands) == 2:
        return worst_usd, "session+daily" if cands[0][0] != cands[1][0] else worst_src
    return worst_usd, worst_src


def max_loss_breach(
    *,
    session_pnl_btc: float | None,
    daily_pnl_btc: float | None,
    spot_usd: float,
    max_loss_usd: float,
) -> tuple[bool, float | None, str]:
    """True when fee-on PnL USD ≤ ``-max_loss_usd`` (``max_loss_usd`` ≤ 0 → off)."""
    limit = float(max_loss_usd)
    if limit <= 0.0:
        return False, None, "off"
    pnl_usd, src = fee_on_pnl_usd(
        session_pnl_btc=session_pnl_btc,
        daily_pnl_btc=daily_pnl_btc,
        spot_usd=spot_usd,
    )
    if pnl_usd is None:
        return False, None, src
    return pnl_usd <= -limit, pnl_usd, src


@dataclass(frozen=True)
class FlattenConfig:
    """Auto reduce-only flatten when hard net-delta fuse trips.

    ``DERIBIT_MM_AUTO_FLATTEN`` defaults **on** (``1``). Cooldown spaces
    flatten bursts; timeout bounds one burst.
    """

    enabled: bool = True
    cooldown_s: float = 5.0
    timeout_s: float = 30.0
    poll_s: float = 0.25

    @classmethod
    def from_env(cls) -> FlattenConfig:
        return cls(
            enabled=_env_bool("DERIBIT_MM_AUTO_FLATTEN", True),
            cooldown_s=max(0.0, _env_float("DERIBIT_MM_FLATTEN_COOLDOWN_S", 5.0)),
            timeout_s=max(0.5, _env_float("DERIBIT_MM_FLATTEN_TIMEOUT_S", 30.0)),
            poll_s=max(0.05, _env_float("DERIBIT_MM_FLATTEN_POLL_S", 0.25)),
        )


def reserve_hedge_side_clips(
    bid_clips: int,
    ask_clips: int,
    net_delta_btc: float,
) -> tuple[int, int]:
    """Always reserve ≥1 clip for the correcting side when ``|net| > 0``.

    Net long → asks/shorts; net short → bids/longs. Does not shrink the
    opposite side (runner may already have charged resting).
    """
    bid = max(0, int(bid_clips))
    ask = max(0, int(ask_clips))
    net = float(net_delta_btc)
    if net > 0.0 and ask < 1:
        ask = 1
    elif net < 0.0 and bid < 1:
        bid = 1
    return bid, ask


@dataclass
class MdFreshnessConfig:
    """Local age gate for SHM MD ticks (venue lag is separate)."""

    stale_ms: float = 2000.0
    require_shm_md: bool = False

    @classmethod
    def from_env(cls) -> MdFreshnessConfig:
        return cls(
            stale_ms=_env_float("DERIBIT_MM_MD_STALE_MS", 2000.0),
            require_shm_md=_env_bool("DERIBIT_MM_REQUIRE_SHM_MD", False),
        )


@dataclass
class MdQuote:
    instrument: str
    bid: float | None
    ask: float | None
    mid: float | None
    ts_ns: int
    mono_recv: float


class ShmMdCache:
    """Drain SHM MD ticks into a per-instrument cache; age vs local receive time."""

    def __init__(self, config: MdFreshnessConfig | None = None) -> None:
        self.config = config or MdFreshnessConfig.from_env()
        self._by_inst: dict[str, MdQuote] = {}

    def drain(self) -> int:
        try:
            from deribit_mm import shm_binder
        except ImportError:
            return 0
        if not shm_binder.md_ring_available():
            return 0
        ticks = shm_binder.poll_md_ticks(max_n=256)
        now = time.monotonic()
        n = 0
        for t in ticks:
            name = str(t.get("instrument") or "")
            if not name:
                continue
            bid = t.get("bid")
            ask = t.get("ask")
            mid = t.get("mid")
            bid_f = float(bid) if bid is not None else None
            ask_f = float(ask) if ask is not None else None
            mid_f = float(mid) if mid is not None else None
            if mid_f is None and bid_f is not None and ask_f is not None:
                mid_f = 0.5 * (bid_f + ask_f)
            self._by_inst[name] = MdQuote(
                instrument=name,
                bid=bid_f,
                ask=ask_f,
                mid=mid_f,
                ts_ns=int(t.get("ts_ns") or 0),
                mono_recv=now,
            )
            n += 1
        return n

    def get(self, instrument: str) -> MdQuote | None:
        return self._by_inst.get(instrument)

    def age_ms(self, instrument: str) -> float | None:
        q = self._by_inst.get(instrument)
        if q is None:
            return None
        return (time.monotonic() - q.mono_recv) * 1000.0

    def is_fresh(self, instrument: str) -> bool:
        age = self.age_ms(instrument)
        if age is None:
            return False
        return age <= float(self.config.stale_ms)


def position_size_btc(pos: Mapping[str, Any] | None, spot: float) -> float:
    """Normalize Deribit position to BTC for engine limits.

    Prefer ``size_currency`` (BTC). Else treat ``size`` as USD notional when
    ``|size|`` looks like USD relative to spot; otherwise pass through as BTC.
    """
    if not pos:
        return 0.0
    sc = pos.get("size_currency")
    if sc is not None:
        try:
            return float(sc)
        except (TypeError, ValueError):
            pass
    raw = pos.get("size")
    if raw is None:
        return 0.0
    try:
        size = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if spot > 0 and abs(size) >= max(1.0, 0.05 * spot):
        # Inverse BTC futures report size in USD.
        return size / spot
    return size
