"""Env-driven knobs for native HYPE paper MM. LIVE_ORDERS stays off."""

from __future__ import annotations

import os
from dataclasses import dataclass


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


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class HypeMmConfig:
    coin: str = "HYPE"
    live_orders: bool = False
    quote_model: str = "join_as"
    maker_fee_bps: float = 1.5
    fee_buffer_bps: float = 0.5
    book_join_buffer_bps: float = 0.5
    gamma: float = 0.1
    # Placeholder until research fit; paper unit should set HYPE_MM_KAPPA from bakeoff.
    kappa: float = 0.0
    as_kappa_width: bool = False
    inventory_skew_bps: float = 8.0
    soft_frac: float = 0.6
    hard_frac: float = 1.0
    inventory_withdraw: bool = False
    funding_tilt_bps: float = 0.0
    clip_coin: float = 1.0
    max_position_coin: float = 20.0
    equity_usd: float = 500.0
    log_every_n: int = 50
    wait_ms: int = 50
    clickhouse: bool = False
    gateway_url: str = "unix:///tmp/hype-gateway.sock"
    # Cross-venue fair (Kraken PF_HYPEUSD + Binance HYPEUSDT) — signal only.
    fair_cross: bool = False
    # Sober stack: toxicity + optional light OLS fair offset.
    toxicity: bool = False
    signal_ols: bool = False
    # Demoted exotic arms (default off; do not enable on paper primary).
    as_reservation: bool = False
    as_reservation_weight: float = 0.35
    as_sigma: float = 0.8
    as_horizon_s: float = 3600.0
    use_gueant: bool = False
    gueant_A: float = 1.0
    ofi_skew_bps: float = 0.0

    @classmethod
    def from_env(cls) -> "HypeMmConfig":
        live = _env_bool("HL_LIVE_ORDERS", False) or _env_bool("HYPE_MM_LIVE_ORDERS", False)
        if live and not _env_bool("HYPE_MM_ALLOW_LIVE", False):
            live = False
        return cls(
            coin=os.environ.get("HYPE_MM_COIN", "HYPE").strip() or "HYPE",
            live_orders=live,
            quote_model=os.environ.get("HYPE_MM_QUOTE_MODEL", "join_as").strip() or "join_as",
            maker_fee_bps=_env_float("HYPE_MM_MAKER_FEE_BPS", 1.5),
            fee_buffer_bps=_env_float("HYPE_MM_FEE_BUFFER_BPS", 0.5),
            book_join_buffer_bps=_env_float("HYPE_MM_BOOK_JOIN_BUFFER_BPS", 0.5),
            gamma=_env_float("HYPE_MM_GAMMA", 0.1),
            kappa=_env_float("HYPE_MM_KAPPA", 0.0),
            as_kappa_width=_env_bool("HYPE_MM_AS_KAPPA_WIDTH", False),
            inventory_skew_bps=_env_float("HYPE_MM_INVENTORY_SKEW_BPS", 8.0),
            soft_frac=_env_float("HYPE_MM_SOFT_FRAC", 0.6),
            hard_frac=_env_float("HYPE_MM_HARD_FRAC", 1.0),
            inventory_withdraw=_env_bool("HYPE_MM_INVENTORY_WITHDRAW", False),
            funding_tilt_bps=_env_float("HYPE_MM_FUNDING_TILT_BPS", 0.0),
            clip_coin=_env_float("HYPE_MM_CLIP_COIN", 1.0),
            max_position_coin=_env_float("HYPE_MM_MAX_POSITION_COIN", 20.0),
            equity_usd=_env_float("HYPE_MM_EQUITY_USD", 500.0),
            log_every_n=max(1, _env_int("HYPE_MM_LOG_EVERY", 50)),
            wait_ms=max(1, _env_int("HYPE_MM_WAIT_MS", 50)),
            clickhouse=_env_bool("HYPE_MM_CLICKHOUSE", False),
            gateway_url=(
                os.environ.get("HL_GATEWAY_URL", "unix:///tmp/hype-gateway.sock").strip()
                or "unix:///tmp/hype-gateway.sock"
            ),
            fair_cross=_env_bool("HYPE_MM_FAIR_CROSS", False),
            toxicity=_env_bool("HYPE_MM_TOXICITY", False),
            signal_ols=_env_bool("HYPE_MM_SIGNAL_OLS", False),
            as_reservation=_env_bool("HYPE_MM_AS_RESERVATION", False),
            as_reservation_weight=_env_float("HYPE_MM_AS_RESERVATION_WEIGHT", 0.35),
            as_sigma=_env_float("HYPE_MM_AS_SIGMA", 0.8),
            as_horizon_s=_env_float("HYPE_MM_AS_HORIZON_S", 3600.0),
            use_gueant=_env_bool("HYPE_MM_GUEANT", False),
            gueant_A=_env_float("HYPE_MM_GUEANT_A", 1.0),
            ofi_skew_bps=_env_float("HYPE_MM_OFI_SKEW_BPS", 0.0),
        )
