"""Causal liquidation-cluster reversal overlay (default off).

Primary tape is Binance UM ``forceOrder``. Optional CM and Kraken Futures
prints tagged ``type=liquidation`` only refine the local magnet price.
The module never submits or amends orders. L0 width is not reduced below
the maker fee floor; the overlay is side-asymmetric:

* cascade (cluster still accelerating) → withdraw the swept side
* fade (rate falling after a one-sided cluster) → keep fade-side join,
  optional L1 at cluster VWAP, keep cascade side withdrawn
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer
from kraken_mm.strategy.instruments import parse_underlying

BP = 1e-4

UM_BY_UNDERLYING: dict[str, str] = {"XBT": "BTCUSDT", "ETH": "ETHUSDT"}
UNDERLYING_BY_UM: dict[str, str] = {
    "BTCUSDT": "XBT",
    "BTCUSDC": "XBT",
    "ETHUSDT": "ETH",
    "ETHUSDC": "ETH",
}


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in {"1", "true", "yes", "on"}


def _asof_ts(now: float | None) -> float:
    """Wall-clock asof; never ``float(None)`` (crashes LIVE poll/requote)."""
    if now is None:
        return time.time()
    try:
        ts = float(now)
    except (TypeError, ValueError):
        return time.time()
    if not math.isfinite(ts):
        return time.time()
    return ts


def _safe_mid(mid: float | None) -> float | None:
    """Coerce mid for through/stink gates; None/invalid → skip mid-dependent logic."""
    if mid is None:
        return None
    try:
        m = float(mid)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(m) or m <= 0.0:
        return None
    return m


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, float(default)))


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if abs(float(den)) > 1e-12 else 0.0


def _norm_side(raw: object) -> str:
    s = str(raw or "").strip().lower()
    if s.startswith("b"):
        return "buy"
    if s.startswith("s"):
        return "sell"
    return ""


def um_symbol_for_kraken(symbol: str) -> str | None:
    """Map PF_/FF_ Kraken names onto Binance UM linear perps."""
    und = parse_underlying(symbol)
    if und is None:
        return None
    return UM_BY_UNDERLYING.get(und)


def underlying_for_binance(symbol: str) -> str | None:
    s = str(symbol or "").upper().replace("_PERP", "").replace("USD_PERP", "USD")
    if s in UNDERLYING_BY_UM:
        return UNDERLYING_BY_UM[s]
    if s.startswith("BTC"):
        return "XBT"
    if s.startswith("ETH"):
        return "ETH"
    return parse_underlying(s)


def min_notional_for(underlying: str, cfg: "LiqReversalConfig") -> float:
    und = str(underlying).upper()
    if und in ("ETH",):
        return max(0.0, float(cfg.min_notional_eth_usd))
    return max(0.0, float(cfg.min_notional_btc_usd))


@dataclass(frozen=True)
class LiqSparseFilterConfig:
    """Causal tail + episode gate. Default off so LIVE / shadow stay unchanged."""

    enabled: bool = False
    baseline_s: float = 3600.0
    min_baseline: int = 20
    notional_z: float = 0.0
    notional_quantile: float = 0.90
    min_dominance: float = 0.72
    min_quiet_lag_s: float = 5.0
    wick_extreme_bps: float = 15.0
    range_lookback_s: float = 1800.0
    episode_gap_s: float = 120.0
    episode_ttl_s: float = 60.0
    cooldown_s: float = 90.0
    require_cascade_first: bool = False

    @classmethod
    def from_env(cls) -> "LiqSparseFilterConfig":
        return cls(
            enabled=_env_bool("KRAKEN_MM_LIQ_SPARSE", False),
            baseline_s=max(60.0, _env_float("KRAKEN_MM_LIQ_SPARSE_BASELINE_S", 3600.0)),
            min_baseline=max(1, _env_int("KRAKEN_MM_LIQ_SPARSE_MIN_BASELINE", 20)),
            notional_z=max(0.0, _env_float("KRAKEN_MM_LIQ_SPARSE_Z", 0.0)),
            notional_quantile=min(
                0.99, max(0.0, _env_float("KRAKEN_MM_LIQ_SPARSE_QUANTILE", 0.90))
            ),
            min_dominance=min(
                1.0, max(0.0, _env_float("KRAKEN_MM_LIQ_SPARSE_MIN_DOMINANCE", 0.72))
            ),
            min_quiet_lag_s=max(0.0, _env_float("KRAKEN_MM_LIQ_SPARSE_MIN_QUIET_S", 5.0)),
            wick_extreme_bps=max(0.0, _env_float("KRAKEN_MM_LIQ_SPARSE_WICK_BPS", 15.0)),
            range_lookback_s=max(
                60.0, _env_float("KRAKEN_MM_LIQ_SPARSE_RANGE_S", 1800.0)
            ),
            episode_gap_s=max(0.0, _env_float("KRAKEN_MM_LIQ_SPARSE_EPISODE_GAP_S", 120.0)),
            episode_ttl_s=max(1.0, _env_float("KRAKEN_MM_LIQ_SPARSE_EPISODE_TTL_S", 60.0)),
            cooldown_s=max(0.0, _env_float("KRAKEN_MM_LIQ_SPARSE_COOLDOWN_S", 90.0)),
            require_cascade_first=_env_bool("KRAKEN_MM_LIQ_SPARSE_REQUIRE_CASCADE", False),
        )


def default_sparse_presets() -> dict[str, "LiqSparseFilterConfig"]:
    """Research bake-off arms. ``none`` is the unfiltered overlay."""
    return {
        "none": LiqSparseFilterConfig(enabled=False),
        "episode": LiqSparseFilterConfig(
            enabled=True,
            notional_z=0.0,
            notional_quantile=0.0,
            min_baseline=1,
            min_dominance=0.70,
            min_quiet_lag_s=5.0,
            wick_extreme_bps=0.0,
            episode_gap_s=120.0,
            episode_ttl_s=60.0,
            cooldown_s=90.0,
        ),
        "q90_episode": LiqSparseFilterConfig(
            enabled=True,
            notional_quantile=0.90,
            notional_z=0.0,
            min_baseline=20,
            min_dominance=0.72,
            min_quiet_lag_s=5.0,
            wick_extreme_bps=0.0,
            episode_gap_s=120.0,
            episode_ttl_s=60.0,
            cooldown_s=90.0,
        ),
        "q90_episode_wick": LiqSparseFilterConfig(
            enabled=True,
            notional_quantile=0.90,
            notional_z=0.0,
            min_baseline=20,
            min_dominance=0.72,
            min_quiet_lag_s=5.0,
            wick_extreme_bps=15.0,
            range_lookback_s=1800.0,
            episode_gap_s=120.0,
            episode_ttl_s=60.0,
            cooldown_s=90.0,
        ),
        "q90_cascade_fade": LiqSparseFilterConfig(
            enabled=True,
            notional_quantile=0.90,
            notional_z=0.0,
            min_baseline=20,
            min_dominance=0.72,
            min_quiet_lag_s=5.0,
            wick_extreme_bps=0.0,
            episode_gap_s=120.0,
            episode_ttl_s=60.0,
            cooldown_s=90.0,
            require_cascade_first=True,
        ),
    }


@dataclass(frozen=True)
class LiqReversalConfig:
    enabled: bool = False
    apply_paper: bool = False
    apply_live: bool = False
    window_s: float = 15.0
    min_count: int = 3
    min_notional_btc_usd: float = 75_000.0
    min_notional_eth_usd: float = 40_000.0
    two_way_frac: float = 0.35
    ttl_s: float = 30.0
    exhaustion_ratio: float = 0.55
    exhaustion_lag_s: float = 1.5
    through_bps: float = 12.0
    min_stink_bps: float = 8.0
    max_stink_bps: float = 80.0
    include_cm: bool = False
    um_symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
    sparse: LiqSparseFilterConfig = field(default_factory=LiqSparseFilterConfig)

    @classmethod
    def from_env(cls) -> "LiqReversalConfig":
        raw_syms = os.environ.get("KRAKEN_MM_LIQ_UM_SYMBOLS", "").strip()
        if raw_syms:
            um_symbols = tuple(s.strip().upper() for s in raw_syms.split(",") if s.strip())
        else:
            um_symbols = ("BTCUSDT", "ETHUSDT")
        # Live/dry runner master flag (aliases). Shadow collector stays separate.
        live_on = _env_bool("KRAKEN_MM_LIQ_REVERSAL", False) or _env_bool(
            "LIQ_REVERSAL", False
        )
        shadow_on = _env_bool("KRAKEN_MM_LIQ_REVERSAL_SHADOW", False)
        apply_paper = _env_bool("KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", False)
        apply_live = _env_bool("KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE", False)
        return cls(
            enabled=live_on or shadow_on or apply_paper or apply_live,
            apply_paper=apply_paper,
            apply_live=apply_live,
            window_s=max(1.0, _env_float("KRAKEN_MM_LIQ_WINDOW_S", 15.0)),
            min_count=max(1, _env_int("KRAKEN_MM_LIQ_MIN_COUNT", 3)),
            min_notional_btc_usd=max(
                0.0, _env_float("KRAKEN_MM_LIQ_MIN_NOTIONAL_BTC_USD", 75_000.0)
            ),
            min_notional_eth_usd=max(
                0.0, _env_float("KRAKEN_MM_LIQ_MIN_NOTIONAL_ETH_USD", 40_000.0)
            ),
            two_way_frac=min(0.5, max(0.0, _env_float("KRAKEN_MM_LIQ_TWO_WAY_FRAC", 0.35))),
            ttl_s=max(1.0, _env_float("KRAKEN_MM_LIQ_TTL_S", 30.0)),
            exhaustion_ratio=min(
                1.0, max(0.05, _env_float("KRAKEN_MM_LIQ_EXHAUSTION_RATIO", 0.55))
            ),
            exhaustion_lag_s=max(0.0, _env_float("KRAKEN_MM_LIQ_EXHAUSTION_LAG_S", 1.5)),
            through_bps=max(0.0, _env_float("KRAKEN_MM_LIQ_THROUGH_BPS", 12.0)),
            min_stink_bps=max(0.0, _env_float("KRAKEN_MM_LIQ_MIN_STINK_BPS", 8.0)),
            max_stink_bps=max(1.0, _env_float("KRAKEN_MM_LIQ_MAX_STINK_BPS", 80.0)),
            include_cm=_env_bool("KRAKEN_MM_LIQ_CM", False),
            um_symbols=um_symbols or ("BTCUSDT", "ETHUSDT"),
            sparse=LiqSparseFilterConfig.from_env(),
        )


@dataclass(frozen=True)
class LiqPrint:
    ts: float
    symbol: str
    underlying: str
    side: str
    price: float
    qty: float
    notional: float
    source: str
    event_id: str = ""


@dataclass(frozen=True)
class LiqCluster:
    underlying: str
    asof_ts: float
    window_s: float
    buy_notional: float
    sell_notional: float
    buy_count: int
    sell_count: int
    total_notional: float
    signed_notional: float
    cluster_score: float
    intensity: float
    peak_intensity: float
    exhaustion: bool
    vwap: float
    last_ts: float
    n: int
    dominant_side: str
    sources: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LiqDecision:
    enabled: bool
    armed: bool
    regime: str
    fade_side: str
    cascade_side: str
    withdraw_bid: bool
    withdraw_ask: bool
    keep_fade_join: bool
    stink_bid: float | None
    stink_ask: float | None
    cluster: LiqCluster | None
    reason: str = "disabled"
    episode_id: int = 0
    notional_z: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if self.cluster is not None:
            out["cluster"] = self.cluster.as_dict()
        return out


def _event_id(source: str, symbol: str, ts: float, side: str, price: float, qty: float) -> str:
    raw = f"{source}|{symbol}|{ts:.6f}|{side}|{price:.8f}|{qty:.8f}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def parse_binance_force_order(
    payload: Mapping[str, Any] | Sequence[Any] | None,
    *,
    source: str = "um",
    recv_ts: float | None = None,
) -> tuple[LiqPrint, ...]:
    """Normalize UM/CM forceOrder WS payloads (single, array, combined stream)."""
    del recv_ts
    if payload is None:
        return ()
    rows: list[Any]
    if isinstance(payload, Mapping):
        data = payload.get("data") if isinstance(payload.get("data"), (dict, list)) else payload
        if isinstance(data, list):
            rows = list(data)
        elif isinstance(data, Mapping) and data.get("e") == "forceOrder":
            rows = [data]
        elif isinstance(payload, Mapping) and payload.get("e") == "forceOrder":
            rows = [payload]
        else:
            inner = payload.get("o") if isinstance(payload.get("o"), Mapping) else None
            rows = [payload] if inner is not None else []
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        rows = list(payload)
    else:
        return ()

    out: list[LiqPrint] = []
    for row in rows:
        parsed = _parse_force_order_row(row, source=source)
        if parsed is not None:
            out.append(parsed)
    return tuple(out)


def _parse_force_order_row(row: object, *, source: str) -> LiqPrint | None:
    if not isinstance(row, Mapping):
        return None
    body = row.get("o") if isinstance(row.get("o"), Mapping) else row
    if not isinstance(body, Mapping):
        return None
    symbol = str(body.get("s") or body.get("symbol") or "").upper()
    und = underlying_for_binance(symbol)
    side = _norm_side(body.get("S") or body.get("side"))
    try:
        avg = float(body.get("ap") or body.get("p") or body.get("price") or 0.0)
        qty = float(
            body.get("z")
            or body.get("l")
            or body.get("q")
            or body.get("quantity")
            or 0.0
        )
        ts_raw = body.get("T") or row.get("E") or row.get("T") or 0
        ts = float(ts_raw)
        if ts > 1e12:
            ts /= 1000.0
    except (TypeError, ValueError):
        return None
    if und is None or side not in ("buy", "sell") or avg <= 0.0 or qty <= 0.0 or ts <= 0.0:
        return None
    if not math.isfinite(avg) or not math.isfinite(qty):
        return None
    notional = avg * qty
    if not math.isfinite(notional) or notional <= 0.0:
        return None
    src = "cm" if source == "cm" else "um"
    return LiqPrint(
        ts=ts,
        symbol=symbol,
        underlying=und,
        side=side,
        price=avg,
        qty=qty,
        notional=notional,
        source=src,
        event_id=_event_id(src, symbol, ts, side, avg, qty),
    )


def parse_kraken_liq_trade(
    row: Mapping[str, Any] | None,
    *,
    symbol: str = "",
) -> LiqPrint | None:
    """Kraken public trade / history row tagged as a liquidation."""
    if not isinstance(row, Mapping):
        return None
    kind = str(row.get("type") or row.get("execType") or row.get("kind") or "").lower()
    # Kraken history tags both full and partial liquidations.
    if kind not in ("liquidation", "partial liquidation", "partial_liquidation"):
        return None
    sym = str(row.get("product_id") or row.get("symbol") or symbol or "")
    und = parse_underlying(sym)
    side = _norm_side(row.get("side"))
    try:
        price = float(row.get("price") or 0.0)
        qty = float(row.get("qty") or row.get("size") or row.get("quantity") or 0.0)
        ts_raw = row.get("time") or row.get("ts") or 0
        if isinstance(ts_raw, str):
            from datetime import datetime, timezone

            t_str = ts_raw.replace("Z", "+00:00")
            dt = datetime.fromisoformat(t_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            ts = dt.timestamp()
        else:
            ts = float(ts_raw)
            if ts > 1e12:
                ts /= 1000.0
    except (TypeError, ValueError):
        return None
    if und is None or side not in ("buy", "sell") or price <= 0.0 or qty <= 0.0 or ts <= 0.0:
        return None
    notional = price * qty
    if not math.isfinite(notional) or notional <= 0.0:
        return None
    return LiqPrint(
        ts=ts,
        symbol=sym,
        underlying=und,
        side=side,
        price=price,
        qty=qty,
        notional=notional,
        source="kraken",
        event_id=str(row.get("uid") or _event_id("kraken", sym, ts, side, price, qty)),
    )


def _empty_cluster(underlying: str, asof_ts: float, window_s: float) -> LiqCluster:
    return LiqCluster(
        underlying=underlying,
        asof_ts=asof_ts,
        window_s=window_s,
        buy_notional=0.0,
        sell_notional=0.0,
        buy_count=0,
        sell_count=0,
        total_notional=0.0,
        signed_notional=0.0,
        cluster_score=0.0,
        intensity=0.0,
        peak_intensity=0.0,
        exhaustion=False,
        vwap=0.0,
        last_ts=0.0,
        n=0,
        dominant_side="",
        sources=(),
    )


def _aggregate(
    prints: Sequence[LiqPrint],
    *,
    underlying: str,
    asof_ts: float,
    window_s: float,
    peak_intensity: float,
    exhaustion_ratio: float,
    exhaustion_lag_s: float,
) -> LiqCluster:
    del exhaustion_ratio
    buy_n = sell_n = 0.0
    buy_c = sell_c = 0
    buy_pxq = sell_pxq = 0.0
    last_ts = 0.0
    sources: list[str] = []
    for p in prints:
        if p.side == "buy":
            buy_n += p.notional
            buy_c += 1
            buy_pxq += p.price * p.qty
        else:
            sell_n += p.notional
            sell_c += 1
            sell_pxq += p.price * p.qty
        last_ts = max(last_ts, p.ts)
        if p.source not in sources:
            sources.append(p.source)
    total = buy_n + sell_n
    signed = buy_n - sell_n
    n = buy_c + sell_c
    intensity = _safe_div(total, max(window_s, 1e-6))
    peak = max(float(peak_intensity), intensity)
    quiet = last_ts > 0.0 and (asof_ts - last_ts) >= max(0.0, exhaustion_lag_s)
    exhaustion = n >= 2 and quiet
    if sell_n > buy_n:
        dominant = "sell"
        vwap = _safe_div(sell_pxq, sum(p.qty for p in prints if p.side == "sell"))
    elif buy_n > sell_n:
        dominant = "buy"
        vwap = _safe_div(buy_pxq, sum(p.qty for p in prints if p.side == "buy"))
    else:
        dominant = ""
        vwap = 0.0
    return LiqCluster(
        underlying=underlying,
        asof_ts=asof_ts,
        window_s=window_s,
        buy_notional=buy_n,
        sell_notional=sell_n,
        buy_count=buy_c,
        sell_count=sell_c,
        total_notional=total,
        signed_notional=signed,
        cluster_score=-_safe_div(signed, total),
        intensity=intensity,
        peak_intensity=peak,
        exhaustion=exhaustion,
        vwap=float(vwap),
        last_ts=last_ts,
        n=n,
        dominant_side=dominant,
        sources=tuple(sources),
    )


def _stink_for_fade(
    *,
    fade_side: str,
    vwap: float,
    mid: float | None,
    min_bps: float,
    max_bps: float,
) -> tuple[float | None, float | None]:
    if vwap <= 0.0 or fade_side not in ("buy", "sell"):
        return None, None
    if mid is None or mid <= 0.0:
        return (vwap, None) if fade_side == "buy" else (None, vwap)
    dist = abs(vwap - mid) / mid / BP
    if dist < min_bps or dist > max_bps:
        return None, None
    if fade_side == "buy" and vwap < mid:
        return vwap, None
    if fade_side == "sell" and vwap > mid:
        return None, vwap
    return None, None


def cluster_dominance(cluster: LiqCluster) -> float:
    """|signed| / total in ``[0, 1]``. 1 = perfectly one-sided."""
    return abs(_safe_div(cluster.signed_notional, cluster.total_notional))


def tail_notional_ok(
    value: float,
    past: Sequence[float],
    *,
    min_samples: int,
    z_min: float,
    quantile: float,
) -> tuple[bool, float, float]:
    """Causal tail gate. ``past`` must contain only samples with ``ts < now``."""
    if z_min <= 0.0 and quantile <= 0.0:
        return True, 0.0, 0.0
    if len(past) < max(1, int(min_samples)):
        return False, 0.0, 0.0
    arr = sorted(float(x) for x in past)
    n = len(arr)
    mean = sum(arr) / n
    var = sum((x - mean) ** 2 for x in arr) / max(n - 1, 1)
    std = math.sqrt(var) if var > 0.0 else 0.0
    z = _safe_div(float(value) - mean, std) if std > 1e-12 else 0.0
    z_ok = True if z_min <= 0.0 else z >= z_min
    if quantile > 0.0:
        idx = min(n - 1, max(0, int(round(quantile * (n - 1)))))
        thresh = arr[idx]
        q_ok = float(value) + 1e-12 >= thresh
    else:
        thresh = 0.0
        q_ok = True
    return z_ok and q_ok, z, thresh


def at_wick_extreme(
    *,
    vwap: float,
    dominant: str,
    range_high: float | None,
    range_low: float | None,
    extreme_bps: float,
) -> bool:
    """True if cluster VWAP sits at the rolling range extreme on the sweep side."""
    if extreme_bps <= 0.0:
        return True
    if vwap <= 0.0 or range_high is None or range_low is None:
        return False
    if range_high <= 0.0 or range_low <= 0.0 or range_high < range_low:
        return False
    thresh = extreme_bps * BP
    if dominant == "sell":
        return vwap <= range_low * (1.0 + thresh)
    if dominant == "buy":
        return vwap >= range_high * (1.0 - thresh)
    return False


def count_regime_episodes(episode_ids: Sequence[int]) -> int:
    return len({int(i) for i in episode_ids if int(i) > 0})


def is_late_cascade(
    *,
    intensity: float,
    peak_intensity: float,
    intensity_peak_frac: float = 0.7,
    cascade_age_s: float = 0.0,
    min_cascade_age_s: float = 0.0,
    quiet_s: float = 0.0,
    quiet_late_s: float = 0.0,
) -> bool:
    """True when cascade notional intensity has rolled off peak (still cascading).

    Causal: compares current intensity to the episode peak already observed.
    ``intensity_peak_frac`` default 0.7 = join fade side once intensity ≤ 70% of peak.

    Also true (OR) when:
    * ``cascade_age_s >= min_cascade_age_s`` (multi-bar cascade aged in), or
    * ``quiet_s >= quiet_late_s > 0`` (prints going quiet; about to flip to fade).
    """
    if float(min_cascade_age_s) > 0.0 and float(cascade_age_s) + 1e-12 >= float(
        min_cascade_age_s
    ):
        return True
    if float(quiet_late_s) > 0.0 and float(quiet_s) + 1e-12 >= float(quiet_late_s):
        return True
    peak = float(peak_intensity)
    if peak <= 0.0 or float(intensity_peak_frac) <= 0.0:
        return False
    if float(intensity) > peak * float(intensity_peak_frac) + 1e-12:
        return False
    # Intensity roll-off alone requires a prior higher peak (intensity < peak).
    return float(intensity) + 1e-12 < peak


def _disarm(decision: LiqDecision, reason: str) -> LiqDecision:
    return replace(
        decision,
        armed=False,
        regime="idle",
        fade_side="",
        cascade_side="",
        withdraw_bid=False,
        withdraw_ask=False,
        keep_fade_join=False,
        stink_bid=None,
        stink_ask=None,
        reason=reason,
        episode_id=0,
    )


def _as_cascade(decision: LiqDecision) -> LiqDecision:
    fade = decision.fade_side if decision.fade_side in ("buy", "sell") else decision.cascade_side
    if fade not in ("buy", "sell"):
        return decision
    return replace(
        decision,
        regime="cascade",
        fade_side=fade,
        cascade_side=fade,
        keep_fade_join=False,
        withdraw_bid=fade == "buy",
        withdraw_ask=fade == "sell",
        stink_bid=None,
        stink_ask=None,
        reason="cascade",
    )


@dataclass
class _UndSparseState:
    notionals: deque[tuple[float, float]] = field(default_factory=deque)
    highs: deque[tuple[float, float]] = field(default_factory=deque)
    lows: deque[tuple[float, float]] = field(default_factory=deque)
    episode_id: int = 0
    ep_start: float = 0.0
    ep_last: float = 0.0
    ep_end: float = 0.0
    ep_side: str = ""
    ep_saw_cascade: bool = False
    ep_saw_fade: bool = False


class SparseLiqFilter:
    """Keep tail one-sided clusters and collapse overlapping bars into episodes.

    Baseline samples and range bars with ``ts >= asof`` are ignored (no lookahead).
    """

    def __init__(self, config: LiqSparseFilterConfig | None = None) -> None:
        self.config = config or LiqSparseFilterConfig()
        self._state: dict[str, _UndSparseState] = {}

    def _st(self, underlying: str) -> _UndSparseState:
        return self._state.setdefault(str(underlying), _UndSparseState())

    def observe_range(self, underlying: str, ts: float, high: float, low: float) -> None:
        if ts <= 0.0 or high <= 0.0 or low <= 0.0 or high < low:
            return
        st = self._st(underlying)
        st.highs.append((float(ts), float(high)))
        st.lows.append((float(ts), float(low)))
        self._trim_range(st, float(ts))

    def rolling_range(self, underlying: str, asof_ts: float) -> tuple[float | None, float | None]:
        st = self._st(underlying)
        look = max(60.0, float(self.config.range_lookback_s))
        start = float(asof_ts) - look
        highs = [h for ts, h in st.highs if start <= ts < float(asof_ts)]
        lows = [lo for ts, lo in st.lows if start <= ts < float(asof_ts)]
        if not highs or not lows:
            return None, None
        return max(highs), min(lows)

    def _trim_range(self, st: _UndSparseState, asof_ts: float) -> None:
        look = max(60.0, float(self.config.range_lookback_s))
        cut = float(asof_ts) - look
        while st.highs and st.highs[0][0] < cut:
            st.highs.popleft()
        while st.lows and st.lows[0][0] < cut:
            st.lows.popleft()

    def _observe_notional(self, st: _UndSparseState, ts: float, notional: float) -> None:
        if ts <= 0.0 or notional < 0.0:
            return
        st.notionals.append((float(ts), float(notional)))
        cut = float(ts) - max(60.0, float(self.config.baseline_s))
        while st.notionals and st.notionals[0][0] < cut:
            st.notionals.popleft()

    def _past_notionals(self, st: _UndSparseState, asof_ts: float) -> list[float]:
        cut = float(asof_ts) - max(60.0, float(self.config.baseline_s))
        return [n for ts, n in st.notionals if cut <= ts < float(asof_ts)]

    def gate(self, decision: LiqDecision) -> LiqDecision:
        """Downgrade a raw tracker decision. No-op when the filter is disabled."""
        cfg = self.config
        cluster = decision.cluster
        if cluster is None:
            return decision
        st = self._st(cluster.underlying)
        now = float(cluster.asof_ts)
        past = self._past_notionals(st, now)
        if cluster.n > 0:
            self._observe_notional(st, now, cluster.total_notional)

        if not cfg.enabled or not decision.enabled:
            return decision
        if not decision.armed or decision.regime == "idle":
            return replace(decision, episode_id=0)

        dominance = cluster_dominance(cluster)
        if dominance + 1e-12 < cfg.min_dominance or not cluster.dominant_side:
            return _disarm(decision, "sparse_dominance")
        if decision.regime == "two_way":
            return _disarm(decision, "sparse_two_way")

        tail_ok, z, _thresh = tail_notional_ok(
            cluster.total_notional,
            past,
            min_samples=cfg.min_baseline,
            z_min=cfg.notional_z,
            quantile=cfg.notional_quantile,
        )
        rh, rl = self.rolling_range(cluster.underlying, now)
        wick_ok = at_wick_extreme(
            vwap=cluster.vwap,
            dominant=cluster.dominant_side,
            range_high=rh,
            range_low=rl,
            extreme_bps=cfg.wick_extreme_bps,
        )

        collapse = cfg.episode_gap_s > 0.0
        same_cluster = bool(
            collapse
            and st.episode_id > 0
            and st.ep_side == cluster.dominant_side
            and now - st.ep_last <= cfg.episode_gap_s
        )
        overlay_open = bool(
            same_cluster
            and (cfg.episode_ttl_s <= 0.0 or now - st.ep_start <= cfg.episode_ttl_s)
        )
        cooling = bool(
            collapse
            and cfg.cooldown_s > 0.0
            and st.ep_end > 0.0
            and not same_cluster
            and 0.0 <= now - st.ep_end < cfg.cooldown_s
        )

        if not same_cluster:
            if not tail_ok:
                return replace(_disarm(decision, "sparse_tail"), notional_z=z)
            if not wick_ok:
                return replace(_disarm(decision, "sparse_wick"), notional_z=z)
            if cooling:
                return replace(_disarm(decision, "sparse_cooldown"), notional_z=z)

        gated = replace(decision, notional_z=z)
        quiet = (now - cluster.last_ts) if cluster.last_ts > 0.0 else 0.0
        if (
            cfg.min_quiet_lag_s > 0.0
            and gated.regime == "fade"
            and quiet < cfg.min_quiet_lag_s
        ):
            gated = _as_cascade(gated)

        if same_cluster:
            st.ep_last = now
            if (st.ep_saw_fade and gated.regime == "fade") or not overlay_open:
                return replace(_disarm(decision, "sparse_overlap"), notional_z=z)
            # Cold-start fade inside an open episode: force cascade first.
            if (
                cfg.require_cascade_first
                and gated.regime == "fade"
                and not st.ep_saw_cascade
            ):
                gated = _as_cascade(gated)

        if not same_cluster:
            st.episode_id += 1
            st.ep_start = now
            st.ep_side = cluster.dominant_side
            st.ep_saw_cascade = False
            st.ep_saw_fade = False
            st.ep_end = 0.0
            # Brand-new episode that arrives already exhausted: cascade first.
            if cfg.require_cascade_first and gated.regime == "fade":
                gated = _as_cascade(gated)

        st.ep_last = now
        if gated.regime == "cascade":
            st.ep_saw_cascade = True
        elif gated.regime == "fade":
            st.ep_saw_fade = True
            st.ep_end = now
        return replace(gated, episode_id=st.episode_id, reason=gated.regime)


def _through_cluster(*, mid: float | None, vwap: float, dominant: str, through_bps: float) -> bool:
    if mid is None or mid <= 0.0 or vwap <= 0.0 or through_bps <= 0.0:
        return False
    thresh = through_bps * BP
    if dominant == "sell" and mid < vwap * (1.0 - thresh):
        return True
    if dominant == "buy" and mid > vwap * (1.0 + thresh):
        return True
    return False


class LiqReversalTracker:
    """Per-underlying rolling cluster. Prints with ``ts > asof`` are ignored."""

    def __init__(self, config: LiqReversalConfig | None = None) -> None:
        self.config = config or LiqReversalConfig.from_env()
        self._prints: dict[str, deque[LiqPrint]] = {}
        self._ids: dict[str, set[str]] = {}
        self._peak: dict[str, float] = {}
        self._last: dict[str, LiqDecision] = {}
        self.sparse = SparseLiqFilter(self.config.sparse)

    def observe_range(self, underlying: str, ts: float, high: float, low: float) -> None:
        """Record a completed bar for the causal rolling-range wick gate."""
        self.sparse.observe_range(underlying, ts, high, low)

    def push(self, print_: LiqPrint) -> bool:
        if print_.side not in ("buy", "sell"):
            return False
        if print_.notional <= 0.0 or print_.ts <= 0.0:
            return False
        und = str(print_.underlying)
        seen = self._ids.setdefault(und, set())
        if print_.event_id and print_.event_id in seen:
            return False
        if print_.event_id:
            seen.add(print_.event_id)
        bucket = self._prints.setdefault(und, deque())
        bucket.append(print_)
        return True

    def push_many(self, prints: Iterable[LiqPrint]) -> int:
        n = 0
        for p in prints:
            n += int(self.push(p))
        return n

    def _trim(self, underlying: str, asof_ts: float) -> None:
        window = max(1.0, float(self.config.window_s))
        ttl = max(window, float(self.config.ttl_s))
        cut = asof_ts - ttl
        bucket = self._prints.get(underlying)
        if not bucket:
            return
        while bucket and bucket[0].ts < cut:
            old = bucket.popleft()
            ids = self._ids.get(underlying)
            if ids is not None:
                ids.discard(old.event_id)

    def evaluate(
        self,
        underlying: str,
        *,
        now: float | None = None,
        mid: float | None = None,
    ) -> LiqDecision:
        cfg = self.config
        und = str(underlying)
        asof = _asof_ts(now)
        mid = _safe_mid(mid)
        if not cfg.enabled:
            decision = LiqDecision(
                False, False, "idle", "", "", False, False, False, None, None, None, "disabled"
            )
            self._last[und] = decision
            return decision

        self._trim(und, asof)
        window = max(1.0, float(cfg.window_s))
        start = asof - window
        active = tuple(
            p
            for p in self._prints.get(und, ())
            if start <= p.ts <= asof
        )
        if not active:
            self._peak[und] = 0.0
            decision = LiqDecision(
                True,
                False,
                "idle",
                "",
                "",
                False,
                False,
                False,
                None,
                None,
                _empty_cluster(und, asof, window),
                "no_prints",
            )
            self._last[und] = decision
            return decision

        prev_peak = self._peak.get(und, 0.0)
        cluster = _aggregate(
            active,
            underlying=und,
            asof_ts=asof,
            window_s=window,
            peak_intensity=prev_peak,
            exhaustion_ratio=cfg.exhaustion_ratio,
            exhaustion_lag_s=cfg.exhaustion_lag_s,
        )
        min_notional = min_notional_for(und, cfg)
        fresh = cluster.last_ts > 0.0 and (asof - cluster.last_ts) <= cfg.ttl_s
        armed = (
            cluster.total_notional >= min_notional
            and cluster.n >= int(cfg.min_count)
            and fresh
        )
        if not armed:
            self._peak[und] = 0.0
            decision = LiqDecision(
                True,
                False,
                "idle",
                "",
                "",
                False,
                False,
                False,
                None,
                None,
                cluster,
                "below_threshold" if cluster.n else "no_prints",
            )
            decision = self.sparse.gate(decision)
            self._last[und] = decision
            return decision

        self._peak[und] = cluster.peak_intensity
        if _through_cluster(
            mid=mid,
            vwap=cluster.vwap,
            dominant=cluster.dominant_side,
            through_bps=cfg.through_bps,
        ):
            self._peak[und] = 0.0
            decision = LiqDecision(
                True,
                False,
                "idle",
                "",
                "",
                False,
                False,
                False,
                None,
                None,
                cluster,
                "through_cluster",
            )
            decision = self.sparse.gate(decision)
            self._last[und] = decision
            return decision

        minority = min(cluster.buy_notional, cluster.sell_notional)
        two_way = cluster.total_notional > 0.0 and minority / cluster.total_notional >= cfg.two_way_frac
        if two_way or not cluster.dominant_side:
            decision = LiqDecision(
                True,
                True,
                "two_way",
                "",
                "",
                False,
                False,
                False,
                None,
                None,
                cluster,
                "two_way",
            )
            decision = self.sparse.gate(decision)
            self._last[und] = decision
            return decision

        # Dominant SELL liqs sweep bids; fade by buying that cluster.
        # Dominant BUY liqs sweep asks; fade by selling.
        reversal_side = "buy" if cluster.dominant_side == "sell" else "sell"
        other_side = "sell" if reversal_side == "buy" else "buy"
        if cluster.exhaustion:
            regime = "fade"
            fade_side = reversal_side
            cascade_side = other_side
            keep_fade = True
            withdraw_bid = fade_side != "buy"
            withdraw_ask = fade_side != "sell"
            stink_bid, stink_ask = _stink_for_fade(
                fade_side=fade_side,
                vwap=cluster.vwap,
                mid=mid,
                min_bps=cfg.min_stink_bps,
                max_bps=cfg.max_stink_bps,
            )
            reason = "fade"
        else:
            regime = "cascade"
            fade_side = reversal_side
            cascade_side = reversal_side
            keep_fade = False
            withdraw_bid = reversal_side == "buy"
            withdraw_ask = reversal_side == "sell"
            stink_bid = stink_ask = None
            reason = "cascade"

        decision = LiqDecision(
            True,
            True,
            regime,
            fade_side,
            cascade_side,
            withdraw_bid,
            withdraw_ask,
            keep_fade,
            stink_bid,
            stink_ask,
            cluster,
            reason,
        )
        decision = self.sparse.gate(decision)
        self._last[und] = decision
        return decision

    def last(self, underlying: str) -> LiqDecision | None:
        return self._last.get(str(underlying))


# Research E_fade_join size-up on the kept fade side (join L0; no stink park).
FADE_JOIN_CLIP_MULT = 1.5


def apply_liq_reversal(intent: QuoteIntent, decision: LiqDecision) -> tuple[QuoteIntent, str | None]:
    """E_fade_join semantics: strip swept/other side; never pull L0 inward.

    On fade with ``keep_fade_join``, bump remaining fade-side clip by
    ``FADE_JOIN_CLIP_MULT`` (research prior). Stink VWAP parking is not applied
    here — join L0 only.
    """
    if not decision.enabled or not decision.armed or decision.regime in ("idle", "two_way"):
        return intent, None
    note: list[str] = []
    if decision.withdraw_bid and intent.bids:
        intent.bids = []
        note.append("withdraw_bid")
    if decision.withdraw_ask and intent.asks:
        intent.asks = []
        note.append("withdraw_ask")
    if decision.keep_fade_join and decision.regime == "fade":
        mult = FADE_JOIN_CLIP_MULT
        if decision.fade_side == "buy" and intent.bids:
            intent.bids = [
                QuoteLayer(ly.side, ly.price, ly.size * mult, ly.layer, ly.reduce_only)
                for ly in intent.bids
            ]
            note.append("fade_join_clip")
        elif decision.fade_side == "sell" and intent.asks:
            intent.asks = [
                QuoteLayer(ly.side, ly.price, ly.size * mult, ly.layer, ly.reduce_only)
                for ly in intent.asks
            ]
            note.append("fade_join_clip")
    if not note:
        return intent, None
    tag = f"liq_{decision.regime}"
    intent.reason = f"{intent.reason}+{tag}" if intent.reason else tag
    if not intent.bids and not intent.asks:
        intent.no_trade = True
    return intent, ",".join(note)


__all__ = [
    "FADE_JOIN_CLIP_MULT",
    "LiqCluster",
    "LiqDecision",
    "LiqPrint",
    "LiqReversalConfig",
    "LiqReversalTracker",
    "LiqSparseFilterConfig",
    "SparseLiqFilter",
    "UM_BY_UNDERLYING",
    "apply_liq_reversal",
    "at_wick_extreme",
    "cluster_dominance",
    "count_regime_episodes",
    "default_sparse_presets",
    "is_late_cascade",
    "parse_binance_force_order",
    "parse_kraken_liq_trade",
    "tail_notional_ok",
    "um_symbol_for_kraken",
    "underlying_for_binance",
]
