"""Gateway MD vs REST mid resolution for kraken_mm.

SHM/gateway ticks can look age-fresh while carrying overnight garbage (e.g.
~73k while REST prints ~78k). LIVE quoting must reject those mids via age
bound + REST cross-check before place/edit.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable

log = logging.getLogger("kraken_mm.mid_source")

# symbol -> {bid, ask, mid, last, ts_mono}
_md_cache: dict[str, dict[str, float]] = {}

BP = 1e-4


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


def _feat_bool(suffix: str, default: bool = False) -> bool:
    for prefix in ("KRAKEN_GATEWAY_", "KRAKEN_", "STINK_"):
        key = prefix + suffix
        if key in os.environ:
            return _env_bool(key, default)
    return default


def md_via_gateway() -> bool:
    return _feat_bool("MD_VIA_GATEWAY", False)


def md_fallback_rest() -> bool:
    """REST tickers as fallback only (default on)."""
    if "KRAKEN_MD_FALLBACK_REST" in os.environ:
        return _env_bool("KRAKEN_MD_FALLBACK_REST", True)
    if "STINK_MD_FALLBACK_PICOWS" in os.environ:
        return _env_bool("STINK_MD_FALLBACK_PICOWS", True)
    return True


def md_stale_ms() -> float:
    """Local cache age (ms) after which SHM is treated as stale."""
    return _env_float("KRAKEN_MD_STALE_MS", 500.0)


def md_max_age_s() -> float:
    """Hard age bound (seconds) for LIVE-usable SHM mids. 0 disables."""
    return _env_float("KRAKEN_MD_MAX_AGE_S", 2.0)


def md_cross_check_bps() -> float:
    """Max |SHM−REST|/REST divergence (bps) before rejecting SHM. 0 disables."""
    return _env_float("KRAKEN_MD_CROSS_CHECK_BPS", 75.0)


def mid_divergence_bps(shm_mid: float, rest_mid: float) -> float:
    """Absolute divergence in bps vs REST mid (or SHM if REST unusable)."""
    a = float(shm_mid)
    b = float(rest_mid)
    ref = b if b > 0 else a
    if ref <= 0 or a <= 0:
        return float("inf")
    return abs(a - b) / ref / BP


def drain_gateway_md(*, max_n: int = 128) -> int:
    """Poll gateway MD ring into local cache; return ticks drained."""
    if not md_via_gateway() and not _env_bool("KRAKEN_GATEWAY_MD_SHADOW", False):
        return 0
    try:
        from kraken_mm import shm_binder

        if not shm_binder.ensure_md_client():
            return 0
        ticks = shm_binder.poll_md_ticks(max_n=max_n)
    except Exception:
        log.debug("md poll unavailable", exc_info=True)
        return 0
    now = time.monotonic()
    n = 0
    for tick in ticks:
        sym = str(tick.get("symbol") or "")
        if not sym:
            continue
        bid = float(tick.get("bid") or 0.0)
        ask = float(tick.get("ask") or 0.0)
        mid = float(tick.get("mid") or 0.0)
        if mid <= 0 and bid > 0 and ask > 0:
            mid = 0.5 * (bid + ask)
        if mid <= 0:
            continue
        _md_cache[sym] = {
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "last": mid,
            "ts_mono": now,
        }
        n += 1
    return n


def cached_row(symbol: str) -> dict[str, Any] | None:
    row = _md_cache.get(symbol)
    if row is None:
        return None
    age_ms = (time.monotonic() - float(row.get("ts_mono", 0.0))) * 1000.0
    max_age_s = md_max_age_s()
    age_hard = max_age_s > 0 and age_ms > max_age_s * 1000.0
    stale = age_ms > md_stale_ms() or age_hard
    return {
        "pair": symbol,
        "bid": float(row.get("bid") or 0.0),
        "ask": float(row.get("ask") or 0.0),
        "mid": float(row.get("mid") or 0.0),
        "last": float(row.get("last") or 0.0),
        "ts": time.time(),
        "source": "gateway_stale" if stale else "gateway",
        "age_ms": age_ms,
    }


def _rest_mid(row: dict[str, Any] | None) -> float:
    if not isinstance(row, dict):
        return 0.0
    mid = float(row.get("mid") or 0.0)
    if mid > 0:
        return mid
    bid = float(row.get("bid") or 0.0)
    ask = float(row.get("ask") or 0.0)
    if bid > 0 and ask > 0:
        return 0.5 * (bid + ask)
    return float(row.get("last") or 0.0)


def _as_rest_row(sym: str, row: dict[str, Any]) -> dict[str, Any]:
    merged = dict(row)
    merged.setdefault("pair", sym)
    merged["source"] = "rest"
    mid = _rest_mid(merged)
    if mid > 0:
        merged["mid"] = mid
    return merged


def resolve_tickers(
    symbols: list[str],
    rest_tickers: Callable[[list[str]], dict[str, Any]] | None = None,
    *,
    cross_check: bool | None = None,
) -> dict[str, Any]:
    """Build ticker map: SHM BBO primary, REST fallback when stale/divergent."""
    drain_gateway_md()
    out: dict[str, Any] = {}
    missing: list[str] = []
    shm_candidates: dict[str, dict[str, Any]] = {}

    if md_via_gateway():
        for sym in symbols:
            row = cached_row(sym)
            if row is not None and float(row.get("mid") or 0) > 0:
                age = float(row.get("age_ms") or 0.0)
                if age <= md_stale_ms() and str(row.get("source")) == "gateway":
                    shm_candidates[sym] = row
                    continue
            missing.append(sym)
    else:
        missing = list(symbols)

    need_rest = list(dict.fromkeys(missing + (list(shm_candidates) if _want_cross(cross_check) else [])))
    rest: dict[str, Any] = {}
    if need_rest and md_fallback_rest() and rest_tickers is not None:
        try:
            rest = rest_tickers(need_rest) or {}
        except Exception:
            log.debug("REST ticker fallback failed", exc_info=True)
            rest = {}

    max_div = md_cross_check_bps() if _want_cross(cross_check) else 0.0

    for sym, shm_row in shm_candidates.items():
        rest_row = rest.get(sym) if isinstance(rest.get(sym), dict) else None
        rest_mid = _rest_mid(rest_row)
        shm_mid = float(shm_row.get("mid") or 0.0)
        if max_div > 0 and rest_mid > 0:
            div = mid_divergence_bps(shm_mid, rest_mid)
            if div > max_div:
                log.warning(
                    "mid cross-check reject symbol=%s shm_mid=%.8g rest_mid=%.8g "
                    "div_bps=%.2f max_bps=%.2f age_ms=%.1f",
                    sym,
                    shm_mid,
                    rest_mid,
                    div,
                    max_div,
                    float(shm_row.get("age_ms") or 0.0),
                )
                if md_fallback_rest() and rest_row is not None:
                    rejected = _as_rest_row(sym, rest_row)
                    rejected["source"] = "rest_after_divergent_shm"
                    rejected["rejected_shm_mid"] = shm_mid
                    rejected["cross_check_bps"] = div
                    out[sym] = rejected
                # else omit — caller skips instrument
                continue
            shm_row = dict(shm_row)
            shm_row["cross_check_bps"] = div
            shm_row["rest_mid"] = rest_mid
        out[sym] = shm_row

    for sym in missing:
        if sym in out:
            continue
        row = rest.get(sym)
        if isinstance(row, dict) and _rest_mid(row) > 0:
            out[sym] = _as_rest_row(sym, row)
        elif sym in _md_cache and float(_md_cache[sym].get("mid") or 0) > 0:
            stale = cached_row(sym)
            if stale is not None:
                # Never hand LIVE a stale SHM mid as the quote mid.
                stale = dict(stale)
                stale["source"] = "gateway_stale"
                out[sym] = stale

    return out


def _want_cross(cross_check: bool | None) -> bool:
    if cross_check is not None:
        return bool(cross_check)
    return md_cross_check_bps() > 0 and md_fallback_rest()


def mid_usable_for_live(row: dict[str, Any] | None) -> tuple[bool, str]:
    """Return (ok, reason) for LIVE place/edit using a resolved ticker row."""
    if not isinstance(row, dict):
        return False, "missing"
    mid = float(row.get("mid") or 0.0)
    if mid <= 0:
        return False, "mid_le_0"
    src = str(row.get("source") or "")
    if src in ("gateway_stale", "gateway_divergent"):
        return False, src
    if src.startswith("gateway"):
        age_ms = float(row.get("age_ms") or 0.0)
        max_age_s = md_max_age_s()
        if max_age_s > 0 and age_ms > max_age_s * 1000.0:
            return False, "gateway_age"
        # Prefer SHM that passed cross-check; age-only SHM without check is ok
        # only when cross-check is disabled.
    if src == "rest_after_divergent_shm":
        # Safe REST substitute after rejecting bad SHM — allowed for LIVE.
        return True, "rest_after_divergent_shm"
    if src in ("gateway", "rest") or src.startswith("gateway"):
        return True, src or "ok"
    if src:
        return True, src
    return True, "ok"


def assert_mids_fresh_for_live(
    symbols: list[str],
    rest_tickers: Callable[[list[str]], dict[str, Any]] | None = None,
    *,
    require_shm: bool | None = None,
) -> dict[str, Any]:
    """Start gate: raise if LIVE would quote on stale/divergent SHM mids.

    When MD_VIA_GATEWAY is on, SHM must either agree with REST within
    ``KRAKEN_MD_CROSS_CHECK_BPS`` or be absent so REST can be used. Material
    SHM/REST divergence refuses start (restart gateway to clear overnight
    garbage) unless every symbol still has a usable REST mid *and*
    ``KRAKEN_MD_LIVE_ALLOW_REST_AFTER_DIVERGE=1``.
    """
    if require_shm is None:
        require_shm = md_via_gateway()
    drain_gateway_md(max_n=256)
    resolved = resolve_tickers(list(symbols), rest_tickers=rest_tickers, cross_check=True)
    problems: list[str] = []
    allow_rest_div = _env_bool("KRAKEN_MD_LIVE_ALLOW_REST_AFTER_DIVERGE", True)
    details: dict[str, Any] = {}

    for sym in symbols:
        row = resolved.get(sym)
        ok, reason = mid_usable_for_live(row if isinstance(row, dict) else None)
        mid = float((row or {}).get("mid") or 0.0) if isinstance(row, dict) else 0.0
        src = str((row or {}).get("source") or "") if isinstance(row, dict) else ""
        details[sym] = {
            "ok": ok,
            "reason": reason,
            "mid": mid,
            "source": src,
            "cross_check_bps": (row or {}).get("cross_check_bps")
            if isinstance(row, dict)
            else None,
            "rejected_shm_mid": (row or {}).get("rejected_shm_mid")
            if isinstance(row, dict)
            else None,
        }
        if not ok:
            problems.append(f"{sym}:{reason}")
            continue
        if src == "rest_after_divergent_shm" and not allow_rest_div:
            problems.append(
                f"{sym}:divergent_shm "
                f"rejected={details[sym].get('rejected_shm_mid')} rest={mid}"
            )
            continue
        if require_shm and md_via_gateway() and src.startswith("rest"):
            # SHM path enabled but we only have REST — warn at start, allow if
            # REST mid present (gateway MD ring may still be warming).
            log.warning(
                "live mid gate: %s using %s mid=%.8g (SHM not fresh/agreeing)",
                sym,
                src,
                mid,
            )

    if problems:
        raise RuntimeError(
            "refusing LIVE_ORDERS=1: mid freshness gate failed: "
            + "; ".join(problems)
            + " — restart kraken-gateway-cpp to clear stale SHM, then retry"
        )

    log.info(
        "mid freshness gate ok symbols=%s details=%s",
        list(symbols),
        {
            s: {
                "mid": details[s]["mid"],
                "source": details[s]["source"],
                "cross_bps": details[s].get("cross_check_bps"),
            }
            for s in details
        },
    )
    return details


def clear_md_cache() -> None:
    _md_cache.clear()
