"""Cross-venue fair mid for native HYPE paper MM (signal only).

Default **OFF** (``HYPE_MM_FAIR_CROSS=0``). Compose::

    f = Σ w_v · m_v  / Σ w_v   over non-stale venues {HL, Kraken, Binance}
    reservation mid = clip_basis(f, hl_mid, max_basis_skew_bps)

Inventory skew stays local HL; this module never places OE.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

BP = 1e-4

DEFAULT_ENABLED = False
DEFAULT_W_HL = 0.40
DEFAULT_W_KRAKEN = 0.30
DEFAULT_W_BN = 0.30
DEFAULT_MAX_BASIS_SKEW_BPS = 15.0
DEFAULT_STALE_MS = 3000.0
DEFAULT_KRAKEN_SYMBOL = "PF_HYPEUSD"
DEFAULT_BN_SYMBOL = "HYPEUSDT"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def fair_cross_enabled() -> bool:
    return _env_bool("HYPE_MM_FAIR_CROSS", DEFAULT_ENABLED)


@dataclass(frozen=True)
class FairCrossConfig:
    enabled: bool = DEFAULT_ENABLED
    w_hl: float = DEFAULT_W_HL
    w_kraken: float = DEFAULT_W_KRAKEN
    w_bn: float = DEFAULT_W_BN
    max_basis_skew_bps: float = DEFAULT_MAX_BASIS_SKEW_BPS
    stale_ms: float = DEFAULT_STALE_MS
    kraken_symbol: str = DEFAULT_KRAKEN_SYMBOL
    bn_symbol: str = DEFAULT_BN_SYMBOL
    kraken_poll_ms: float = 400.0
    use_kraken: bool = True
    use_binance: bool = True

    @classmethod
    def from_env(cls) -> "FairCrossConfig":
        return cls(
            enabled=fair_cross_enabled(),
            w_hl=max(0.0, _env_float("HYPE_MM_FAIR_W_HL", DEFAULT_W_HL)),
            w_kraken=max(0.0, _env_float("HYPE_MM_FAIR_W_KRAKEN", DEFAULT_W_KRAKEN)),
            w_bn=max(0.0, _env_float("HYPE_MM_FAIR_W_BN", DEFAULT_W_BN)),
            max_basis_skew_bps=max(
                0.0, _env_float("HYPE_MM_FAIR_MAX_BASIS_SKEW_BPS", DEFAULT_MAX_BASIS_SKEW_BPS)
            ),
            stale_ms=max(0.0, _env_float("HYPE_MM_FAIR_STALE_MS", DEFAULT_STALE_MS)),
            kraken_symbol=(
                os.environ.get("HYPE_MM_FAIR_KRAKEN_SYMBOL", DEFAULT_KRAKEN_SYMBOL).strip()
                or DEFAULT_KRAKEN_SYMBOL
            ),
            bn_symbol=(
                os.environ.get("HYPE_MM_FAIR_BN_SYMBOL", DEFAULT_BN_SYMBOL).strip()
                or DEFAULT_BN_SYMBOL
            ),
            kraken_poll_ms=max(
                50.0, _env_float("HYPE_MM_FAIR_KRAKEN_POLL_MS", 400.0)
            ),
            use_kraken=_env_bool("HYPE_MM_FAIR_USE_KRAKEN", True),
            use_binance=_env_bool("HYPE_MM_FAIR_USE_BN", True),
        )


@dataclass(frozen=True)
class FairCrossSnapshot:
    fair: float
    hl_mid: float
    kraken_mid: float | None
    bn_mid: float | None
    blend: float
    basis_skew_bps: float
    basis_skew_clipped_bps: float
    reason: str
    stale_reject: bool


def _finite_pos(x: float | None) -> float | None:
    if x is None:
        return None
    v = float(x)
    if not math.isfinite(v) or v <= 0.0:
        return None
    return v


def compose_fair_cross(
    hl_mid: float,
    *,
    kraken_mid: float | None = None,
    bn_mid: float | None = None,
    w_hl: float = DEFAULT_W_HL,
    w_kraken: float = DEFAULT_W_KRAKEN,
    w_bn: float = DEFAULT_W_BN,
    max_basis_skew_bps: float = DEFAULT_MAX_BASIS_SKEW_BPS,
    use_kraken: bool = True,
    use_binance: bool = True,
) -> FairCrossSnapshot:
    """Pure blend + basis clip. Degrades to HL mid when cross feeds missing."""
    m = float(hl_mid)
    if not math.isfinite(m) or m <= 0.0:
        return FairCrossSnapshot(
            fair=m,
            hl_mid=m,
            kraken_mid=None,
            bn_mid=None,
            blend=m,
            basis_skew_bps=0.0,
            basis_skew_clipped_bps=0.0,
            reason="invalid_hl_mid",
            stale_reject=False,
        )

    kr = _finite_pos(kraken_mid) if use_kraken else None
    bn = _finite_pos(bn_mid) if use_binance else None

    parts: list[tuple[str, float, float]] = [("hl", float(w_hl), m)]
    if kr is not None and float(w_kraken) > 0.0:
        parts.append(("kraken", float(w_kraken), kr))
    if bn is not None and float(w_bn) > 0.0:
        parts.append(("bn", float(w_bn), bn))

    w_sum = sum(w for _, w, _ in parts if w > 0.0)
    if w_sum <= 0.0:
        blend = m
        reason = "hl_only"
    else:
        blend = sum(w * px for _, w, px in parts if w > 0.0) / w_sum
        names = [n for n, w, _ in parts if w > 0.0]
        reason = "blend:" + "+".join(names) if len(names) > 1 else names[0]

    raw_bps = (blend - m) / m / BP
    cap = max(0.0, float(max_basis_skew_bps))
    if cap > 0.0:
        clipped_bps = max(-cap, min(cap, raw_bps))
    else:
        clipped_bps = raw_bps
    fair = m * (1.0 + clipped_bps * BP)
    if not math.isfinite(fair) or fair <= 0.0:
        fair = m
        clipped_bps = 0.0
        reason = "fallback_hl"

    return FairCrossSnapshot(
        fair=float(fair),
        hl_mid=m,
        kraken_mid=kr,
        bn_mid=bn,
        blend=float(blend),
        basis_skew_bps=float(raw_bps),
        basis_skew_clipped_bps=float(clipped_bps),
        reason=reason,
        stale_reject=False,
    )


__all__ = [
    "BP",
    "FairCrossConfig",
    "FairCrossSnapshot",
    "compose_fair_cross",
    "fair_cross_enabled",
]
