"""Gateway MD vs picows mid resolution for inventory MM."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

log = logging.getLogger("stink_quoter.futures.inventory_mm.mid_source")

# pair -> (mid, recv_mono)
_md_cache: dict[str, tuple[float, float]] = {}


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


def md_via_gateway() -> bool:
    return _env_bool("STINK_MD_VIA_GATEWAY", False)


def md_fallback_picows() -> bool:
    return _env_bool("STINK_MD_FALLBACK_PICOWS", True)


def md_stale_ms() -> float:
    return _env_float("STINK_MD_STALE_MS", 500.0)


def drain_gateway_md(*, max_n: int = 128) -> int:
    """Poll gateway MD ring into local cache; return ticks drained."""
    if not md_via_gateway() and not _env_bool("STINK_MD_SHADOW", False):
        return 0
    try:
        from stink_quoter.gateway import shm_binder

        ticks = shm_binder.poll_md_ticks(max_n=max_n)
    except Exception:
        log.debug("md poll unavailable", exc_info=True)
        return 0
    now = time.monotonic()
    n = 0
    for tick in ticks:
        sym = str(tick.get("symbol") or "")
        mid = float(tick.get("mid") or 0.0)
        if sym and mid > 0:
            _md_cache[sym] = (mid, now)
            n += 1
    return n


def resolve_mid(pair: str, kraken: Any) -> tuple[float, str]:
    """Return (mid, source) — gateway shm when enabled, picows fallback when stale."""
    drain_gateway_md()
    if md_via_gateway():
        cached = _md_cache.get(pair)
        if cached is not None:
            mid, ts = cached
            age_ms = (time.monotonic() - ts) * 1000.0
            if age_ms <= md_stale_ms():
                return mid, "gateway"
            if not md_fallback_picows():
                return mid, "gateway_stale"
    kt = kraken.tickers([pair]).get(pair)
    if kt is not None and float(getattr(kt, "mid", 0.0) or 0.0) > 0:
        return float(kt.mid), "picows"
    if md_via_gateway():
        cached = _md_cache.get(pair)
        if cached is not None and cached[0] > 0:
            return cached[0], "gateway_stale"
    return 0.0, "none"


def clear_md_cache() -> None:
    _md_cache.clear()
