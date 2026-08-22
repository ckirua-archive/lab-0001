"""Kraken MM config — sim/paper + gateway live (LIVE_ORDERS default 0)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Sequence

from kraken_mm.strategy.engine import parse_layer_offset_bps, parse_symbol_float_map
from kraken_mm.strategy.instruments import (
    DEFAULT_SPAIN_CATALOG,
    InstrumentSpec,
    catalog_from_symbols,
    default_spain_symbols,
)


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
        return int(float(raw))
    except ValueError:
        return default


def live_orders_enabled() -> bool:
    """True only when ``KRAKEN_MM_LIVE_ORDERS`` is explicitly on (default off)."""
    return _env_bool("KRAKEN_MM_LIVE_ORDERS", False)


def live_enabled() -> bool:
    """True if any live-related flag is set (sim path must refuse OE flags)."""
    return _env_bool("KRAKEN_MM_LIVE", False) or live_orders_enabled()


@dataclass(frozen=True)
class MmConfig:
    """Runtime knobs for the multi-name Kraken MM (sim or gateway)."""

    live: bool = False
    mode: str = "sim"  # sim | dry | public | live
    symbols: tuple[str, ...] = field(default_factory=default_spain_symbols)
    portfolio_mode: str = "auto"  # auto | all | csv
    soft_net_delta_frac: float = 0.6
    # Per-underlying hard abs-net in coin units (BTC for XBT, ETH for ETH).
    max_net_delta_coin: float = 0.002
    soft_net_delta_coin: float | None = None
    max_position_coin: float = 0.004
    quote_bps: float = 8.0
    maker_fee_bps: float = 2.0
    fee_buffer_bps: float = 0.5
    clip_coin: float = 0.0002
    max_layers: int = 1
    equity_usd: float = 500.0
    portfolio_min_names: int = 2
    portfolio_max_n: int = 4
    seed: int = 42
    sim_steps: int = 80
    sim_dt_s: float = 1.0
    use_public_md: bool = False
    public_poll_sleep_s: float = 0.35
    public_poll_trades: bool = True
    # Long-running public/paper loop for systemd (ignores sim_steps).
    continuous: bool = False
    # Skip quoting when live book wider than this (bps). 0 disables skip.
    max_book_spread_bps: float = 25.0
    # Per-symbol overrides: ``SYM:bps,SYM:bps`` (Sep opportunistic wide books).
    max_book_spread_bps_by_symbol: dict[str, float] = field(default_factory=dict)
    # join_as marks wide_book_join above this book width (bps).
    wide_book_opportunistic_bps: float = 55.0
    # Widen half-spread to >= book_half + buffer (bps) so we do not overcut.
    book_join_buffer_bps: float = 1.0
    # flat | join_as (LIVE uses join_as: join BBO + fee floor outside + light AS)
    quote_model: str = "join_as"
    inventory_skew_bps: float = 5.0
    portfolio_skew_bps: float = 8.0
    as_gamma: float = 0.1
    # κ per bp (fill_rate_vs_depth_kappa median); was dead default 50.0.
    as_kappa: float = 0.17
    as_horizon_s: float = 3600.0
    as_sigma: float = 0.4
    as_max_shift_bps: float = 25.0
    as_use_vol_term: bool = True
    # Include AS intensity term in join_as half. Set 0 to disable.
    as_kappa_width: bool = True
    # Stink outer ladder: absolute bps from fair per layer (CSV env).
    # Empty = legacy tight ``half*(1+0.25*i)``. Example: ``0,50,150``.
    layer_offset_bps: tuple[float, ...] = ()
    # Inventory / spacing controls (0 = legacy off; LIVE drop-in enables).
    min_layer_sep_bps: float = 0.0
    l0_inv_widen_bps: float = 0.0
    early_soft_frac: float = 0.0
    max_same_side_non_ro: int = 0
    # Thin add-side outers before blanking L0 (default off).
    inv_outer_first: bool = False
    # Toxic inventory withdraw / strict flat (default off — hygiene only).
    toxic_inv_withdraw: bool = False
    strict_flat_early_soft: bool = False
    # Inventory flip / PF+FF same-L0 churn (default off — ETH drop-in enables).
    flip_cooldown_s: float = 0.0
    inv_skew_loaded_mult: float = 1.0
    pf_first: bool = False
    ff_join_extra_bps: float = 0.0
    ff_skip_add: bool = False
    # Mid-follow requote threshold in bps (0 = off; event loop uses this
    # when set, else legacy MID_DRIFT_BPS).
    mid_follow_requote_bps: float = 0.0
    # When True and LAYER_OFFSET_BPS empty: apply dense 0/8/20/40/80 grid.
    dense_offsets: bool = False
    pct_lim_long: float = 0.5
    pct_lim_short: float = 1.0
    # Causal order-flow model is shadow-only by default. ``apply_paper`` may
    # affect paper quotes, but is never an authorization to submit live orders.
    orderflow_shadow: bool = False
    orderflow_apply_paper: bool = False
    orderflow_model_path: str = ""
    # Binance UM liquidation clusters → fade/cascade overlay.
    # Track via KRAKEN_MM_LIQ_REVERSAL / LIQ_REVERSAL. Apply needs an explicit
    # APPLY_PAPER (sim) or APPLY_LIVE flag — LIVE_ORDERS alone never applies.
    liq_reversal: bool = False
    liq_reversal_shadow: bool = False
    liq_reversal_apply_paper: bool = False
    liq_reversal_apply_live: bool = False
    # ATR / volume-profile / Bayes toxic overlays (research; default OFF).
    atr_width: bool = False
    volume_node_outers: bool = False
    profile_tail_outers: bool = False
    bayes_toxic_gate: bool = False
    # Profile-salad normalize / imbalance overlays (research; default OFF).
    imbalance_outers: bool = False
    imbalance_toxic: bool = False
    norm_atr_width: bool = False
    # v11 high-σ step-behind (research PASS on BTC). Default OFF.
    vol_regime_width: bool = False

    @classmethod
    def from_env(cls) -> MmConfig:
        sym_raw = os.environ.get("KRAKEN_MM_INSTRUMENTS", "").strip()
        if sym_raw:
            symbols = tuple(s.strip() for s in sym_raw.split(",") if s.strip())
        else:
            symbols = default_spain_symbols()
        soft_abs = os.environ.get("KRAKEN_MM_SOFT_NET_DELTA_COIN", "").strip()
        soft_coin = float(soft_abs) if soft_abs else None
        mode = os.environ.get("KRAKEN_MM_MODE", "sim").strip().lower() or "sim"
        if mode not in ("sim", "dry", "paper", "public", "live"):
            mode = "sim"
        use_public = _env_bool("KRAKEN_MM_PUBLIC_MD", False) or mode == "public"
        continuous = _env_bool("KRAKEN_MM_LOOP", False)
        return cls(
            live=False,  # OE gated by live_orders_enabled(); config.live unused for OE
            mode=mode,
            symbols=symbols,
            portfolio_mode=os.environ.get("KRAKEN_MM_PORTFOLIO", "auto").strip() or "auto",
            soft_net_delta_frac=_env_float("KRAKEN_MM_SOFT_NET_DELTA_FRAC", 0.6),
            max_net_delta_coin=_env_float("KRAKEN_MM_MAX_NET_DELTA_COIN", 0.002),
            soft_net_delta_coin=soft_coin,
            max_position_coin=_env_float("KRAKEN_MM_MAX_POSITION_COIN", 0.004),
            quote_bps=_env_float("KRAKEN_MM_QUOTE_BPS", 8.0),
            maker_fee_bps=_env_float("KRAKEN_MM_MAKER_FEE_BPS", 2.0),
            fee_buffer_bps=_env_float("KRAKEN_MM_FEE_BUFFER_BPS", 0.5),
            clip_coin=_env_float("KRAKEN_MM_CLIP_COIN", 0.0002),
            max_layers=max(1, _env_int("KRAKEN_MM_MAX_LAYERS", 1)),
            equity_usd=_env_float("KRAKEN_MM_EQUITY_USD", 500.0),
            portfolio_min_names=max(1, _env_int("KRAKEN_MM_PORTFOLIO_MIN_NAMES", 2)),
            portfolio_max_n=max(1, _env_int("KRAKEN_MM_PORTFOLIO_MAX_N", 4)),
            seed=_env_int("KRAKEN_MM_SIM_SEED", 42),
            sim_steps=max(1, _env_int("KRAKEN_MM_SIM_STEPS", 80)),
            sim_dt_s=max(0.01, _env_float("KRAKEN_MM_SIM_DT_S", 1.0)),
            use_public_md=use_public,
            public_poll_sleep_s=max(0.0, _env_float("KRAKEN_MM_PUBLIC_POLL_S", 0.35)),
            public_poll_trades=_env_bool("KRAKEN_MM_PUBLIC_POLL_TRADES", True),
            continuous=continuous,
            max_book_spread_bps=_env_float("KRAKEN_MM_MAX_BOOK_SPREAD_BPS", 25.0),
            max_book_spread_bps_by_symbol=parse_symbol_float_map(
                os.environ.get("KRAKEN_MM_MAX_BOOK_SPREAD_BPS_BY_SYMBOL", "")
            ),
            wide_book_opportunistic_bps=_env_float(
                "KRAKEN_MM_WIDE_BOOK_OPPORTUNISTIC_BPS", 55.0
            ),
            book_join_buffer_bps=_env_float("KRAKEN_MM_BOOK_JOIN_BUFFER_BPS", 1.0),
            quote_model=(os.environ.get("KRAKEN_MM_QUOTE_MODEL", "join_as").strip().lower() or "join_as"),
            inventory_skew_bps=_env_float("KRAKEN_MM_INVENTORY_SKEW_BPS", 5.0),
            portfolio_skew_bps=_env_float("KRAKEN_MM_PORTFOLIO_SKEW_BPS", 8.0),
            as_gamma=_env_float("KRAKEN_MM_AS_GAMMA", 0.1),
            as_kappa=_env_float("KRAKEN_MM_AS_KAPPA", 0.17),
            as_horizon_s=_env_float("KRAKEN_MM_AS_HORIZON_S", 3600.0),
            as_sigma=_env_float("KRAKEN_MM_AS_SIGMA", 0.4),
            as_max_shift_bps=_env_float("KRAKEN_MM_AS_MAX_SHIFT_BPS", 25.0),
            as_use_vol_term=_env_bool("KRAKEN_MM_AS_USE_VOL_TERM", True),
            as_kappa_width=_env_bool("KRAKEN_MM_AS_KAPPA_WIDTH", True),
            layer_offset_bps=(
                parse_layer_offset_bps(
                    os.environ.get("KRAKEN_MM_LAYER_OFFSET_BPS", "")
                )
                or (
                    (0.0, 8.0, 20.0, 40.0, 80.0)
                    if _env_bool("KRAKEN_MM_DENSE_OFFSETS", False)
                    else ()
                )
            ),
            min_layer_sep_bps=max(
                0.0, _env_float("KRAKEN_MM_MIN_LAYER_SEP_BPS", 0.0)
            ),
            l0_inv_widen_bps=max(
                0.0, _env_float("KRAKEN_MM_L0_INV_WIDEN_BPS", 0.0)
            ),
            early_soft_frac=max(
                0.0, min(1.0, _env_float("KRAKEN_MM_EARLY_SOFT_FRAC", 0.0))
            ),
            max_same_side_non_ro=max(
                0, _env_int("KRAKEN_MM_MAX_SAME_SIDE_NON_RO", 0)
            ),
            inv_outer_first=_env_bool("KRAKEN_MM_INV_OUTER_FIRST", False),
            toxic_inv_withdraw=_env_bool("KRAKEN_MM_TOXIC_INV_WITHDRAW", False),
            strict_flat_early_soft=_env_bool("KRAKEN_MM_STRICT_FLAT_EARLY_SOFT", False),
            flip_cooldown_s=max(0.0, _env_float("KRAKEN_MM_FLIP_COOLDOWN_S", 0.0)),
            inv_skew_loaded_mult=max(
                0.0, _env_float("KRAKEN_MM_INV_SKEW_LOADED_MULT", 1.0)
            ),
            pf_first=_env_bool("KRAKEN_MM_PF_FIRST", False),
            ff_join_extra_bps=max(
                0.0, _env_float("KRAKEN_MM_FF_JOIN_EXTRA_BPS", 0.0)
            ),
            ff_skip_add=_env_bool("KRAKEN_MM_FF_SKIP_ADD", False),
            mid_follow_requote_bps=max(
                0.0, _env_float("KRAKEN_MM_MID_FOLLOW_REQUOTE_BPS", 0.0)
            ),
            dense_offsets=_env_bool("KRAKEN_MM_DENSE_OFFSETS", False),
            pct_lim_long=_env_float("KRAKEN_MM_PCT_LIM_LONG", 0.5),
            pct_lim_short=_env_float("KRAKEN_MM_PCT_LIM_SHORT", 1.0),
            orderflow_shadow=_env_bool("KRAKEN_MM_ORDERFLOW_SHADOW", False),
            orderflow_apply_paper=_env_bool("KRAKEN_MM_ORDERFLOW_APPLY_PAPER", False),
            orderflow_model_path=os.environ.get("KRAKEN_MM_ORDERFLOW_MODEL", "").strip(),
            liq_reversal=_env_bool("KRAKEN_MM_LIQ_REVERSAL", False)
            or _env_bool("LIQ_REVERSAL", False)
            or _env_bool("KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", False)
            or _env_bool("KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE", False),
            liq_reversal_shadow=_env_bool("KRAKEN_MM_LIQ_REVERSAL_SHADOW", False),
            liq_reversal_apply_paper=_env_bool(
                "KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", False
            ),
            liq_reversal_apply_live=_env_bool(
                "KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE", False
            ),
            atr_width=_env_bool("KRAKEN_MM_ATR_WIDTH", False),
            volume_node_outers=_env_bool("KRAKEN_MM_VOLUME_NODE_OUTERS", False),
            profile_tail_outers=_env_bool("KRAKEN_MM_PROFILE_TAIL_OUTERS", False),
            bayes_toxic_gate=_env_bool("KRAKEN_MM_BAYES_TOXIC_GATE", False),
            imbalance_outers=_env_bool("KRAKEN_MM_IMBALANCE_OUTERS", False),
            imbalance_toxic=_env_bool("KRAKEN_MM_IMBALANCE_TOXIC", False),
            norm_atr_width=_env_bool("KRAKEN_MM_NORM_ATR_WIDTH", False),
            vol_regime_width=_env_bool("KRAKEN_MM_VOL_REGIME_WIDTH", False)
            or _env_bool("VOL_REGIME_WIDTH", False),
        )

    def soft_hard(self) -> tuple[float, float]:
        hard = max(0.0, float(self.max_net_delta_coin))
        if self.soft_net_delta_coin is not None:
            soft = max(0.0, min(hard, float(self.soft_net_delta_coin)))
        else:
            soft = max(0.0, min(hard, hard * float(self.soft_net_delta_frac)))
        return soft, hard

    def fee_floor_bps(self) -> float:
        return float(self.maker_fee_bps) + float(self.fee_buffer_bps)

    def half_spread_bps(self) -> float:
        """Flat-model floor. join_as uses fee_floor_bps + book join instead."""
        return max(float(self.quote_bps), self.fee_floor_bps())

    def instrument_catalog(self) -> list[InstrumentSpec]:
        if self.symbols:
            return catalog_from_symbols(self.symbols, fallback=DEFAULT_SPAIN_CATALOG)
        return list(DEFAULT_SPAIN_CATALOG)


def assert_paper_only(cfg: MmConfig | None = None) -> None:
    """Raise if any live-order flag is set. Call before sim/dry runners."""
    if live_enabled() or (cfg is not None and cfg.live):
        raise RuntimeError(
            "KRAKEN_MM live orders are disabled "
            "(unset KRAKEN_MM_LIVE / KRAKEN_MM_LIVE_ORDERS for --sim; use --live for gateway dry)."
        )
