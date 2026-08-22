"""Gateway MD shadow compare vs picows (read-only; does not switch quote source).

Enabled when ``STINK_MD_SHADOW=1``. Drains ``shm_binder.poll_md_ticks()`` each cycle
and logs mid delta bps vs picows tickers. Requires gateway MD ring (``STINK_MD_VIA_GATEWAY=1``
on gateway) — prod gateway keeps MD off until Wave C; wiring stays no-op until then.
"""

from __future__ import annotations

import logging
import os
import statistics
import time
from typing import Any

log = logging.getLogger("stink_quoter.gateway.md_shadow")


def md_shadow_enabled() -> bool:
    v = os.environ.get("STINK_MD_SHADOW", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _spot_symbol_aliases(pair: str) -> set[str]:
    from stink_quoter.live.ws_market import rest_altname_to_ws_symbol

    aliases = {pair}
    if "/" not in pair and len(pair) >= 6:
        base, quote = pair[:-4], pair[-4:]
        if quote in ("USDC", "ZUSD", "USD"):
            q = "USD" if quote in ("ZUSD", "USD") else quote
            aliases.add(f"{base}/{q}")
            try:
                aliases.add(rest_altname_to_ws_symbol(f"{base}/{q}"))
            except Exception:
                pass
    else:
        try:
            aliases.add(rest_altname_to_ws_symbol(pair))
        except Exception:
            pass
    return aliases


def _ref_mid(tickers: dict[str, Any], pair: str, symbol: str, venue: str) -> float:
    if venue == "futures":
        snap = tickers.get(symbol) or tickers.get(pair)
    else:
        snap = tickers.get(pair)
        if snap is None:
            for p, t in tickers.items():
                if symbol in _spot_symbol_aliases(p):
                    snap = t
                    break
    if snap is None:
        return 0.0
    mid = getattr(snap, "mid", None)
    if mid is None and isinstance(snap, dict):
        mid = snap.get("mid")
    return float(mid or 0.0)


def compare_md_shadow(
    tickers: dict[str, Any],
    *,
    pairs: list[str],
    venue: str,
    max_n: int = 64,
) -> list[float]:
    """Return mid delta bps samples (gateway shm vs picows) for this cycle."""
    if not md_shadow_enabled():
        return []
    try:
        from stink_quoter.gateway import shm_binder
    except ImportError:
        return []
    if not shm_binder.open_md_client():
        return []
    want_fut = venue == "futures"
    spot_aliases: dict[str, set[str]] = {}
    if not want_fut:
        spot_aliases = {p: _spot_symbol_aliases(p) for p in pairs}
    diffs: list[float] = []
    for tick in shm_binder.poll_md_ticks(max_n=max_n):
        tick_venue = str(tick.get("venue") or "")
        if want_fut:
            if tick_venue != "futures":
                continue
        elif tick_venue != "spot":
            continue
        sym = str(tick.get("symbol") or "")
        gw_mid = float(tick.get("mid") or 0.0)
        if gw_mid <= 0.0 or not sym:
            continue
        if want_fut:
            if sym not in pairs:
                continue
            ref = _ref_mid(tickers, sym, sym, venue)
        else:
            matched = any(sym in spot_aliases.get(p, set()) for p in pairs)
            if not matched:
                continue
            ref = _ref_mid(tickers, sym, sym, venue)
        if ref <= 0.0:
            continue
        diffs.append(abs(gw_mid - ref) / ref * 1e4)
    return diffs


def log_md_shadow_cycle(
    tickers: dict[str, Any],
    *,
    pairs: list[str],
    venue: str,
    logger: logging.Logger | None = None,
    last_log_mono: float = 0.0,
    interval_s: float | None = None,
) -> float:
    """Accumulate shadow samples; log summary at ``interval_s`` cadence."""
    lg = logger or log
    if not md_shadow_enabled():
        return last_log_mono
    if interval_s is None:
        raw = os.environ.get("STINK_MD_SHADOW_LOG_INTERVAL_S", "").strip()
        interval_s = float(raw) if raw else 60.0
    diffs = compare_md_shadow(tickers, pairs=pairs, venue=venue)
    if not diffs:
        return last_log_mono
    now = time.monotonic()
    if last_log_mono > 0.0 and (now - last_log_mono) < max(5.0, float(interval_s)):
        return last_log_mono
    p50 = statistics.median(diffs)
    p99 = sorted(diffs)[max(0, int(len(diffs) * 0.99) - 1)]
    lg.info(
        "md_shadow venue=%s n=%d mid_bps p50=%.2f p99=%.2f (picows ref; quote unchanged)",
        venue,
        len(diffs),
        p50,
        p99,
    )
    return now
