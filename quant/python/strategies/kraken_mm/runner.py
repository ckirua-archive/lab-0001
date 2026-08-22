"""Live / dry MM runner over kraken-gateway-cpp (edit requote; cancel on pull).

``KRAKEN_MM_LIVE_ORDERS`` defaults to 0: poll BBO + positions, compute quotes via
``strategy/engine.py``, log intents — no ``futures.send_order``. Set to 1 only
after gateway health is green and operator policy allows tiny clips.
"""

from __future__ import annotations

import logging
import math
import os
import signal
import json
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from kraken_mm.config import MmConfig
from kraken_mm.strategy.clip_pace import (
    ClipPaceConfig,
    ClipPaceState,
    apply_clip_pace,
    effective_clip_coin,
    record_clip_pace_fill,
)
from kraken_mm.event_loop import MmEventLoop, MmEventLoopConfig
from kraken_mm.gateway.client import GatewayClient, live_orders_enabled
from kraken_mm import mid_source
from kraken_mm.live_equity import (
    LiveEquityTracker,
    live_equity_enabled,
)
from kraken_mm.strategy.shared_risk_runtime import (
    SharedRiskGate,
    shared_risk_enabled,
)
from kraken_mm.markout import MarkoutLogger, markout_log_enabled
from kraken_mm.strategy import (
    AntifarmConfig,
    LastFill,
    reverse_gross_edge_bps,
    unsafe_reverse,
)
from kraken_mm.strategy.engine import (
    EngineConfig,
    MarketMakerEngine,
    QuoteIntent,
    QuoteLayer,
    inventory_soft_progress,
    tick_ceil,
    tick_floor,
)
from kraken_mm.strategy.inventory_toxicity import (
    ToxicInventoryConfig,
    ToxicInventoryGate,
)
from kraken_mm.strategy.instruments import (
    InstrumentSpec,
    group_by_underlying,
    parse_underlying,
)
from kraken_mm.liq_feed import LiqReversalFeed, liq_reversal_enabled
from kraken_mm.strategy.vol_regime_width import (
    TrailingVol,
    apply_vol_regime_width,
    vol_ref_bps,
    vol_regime_hi,
    vol_regime_lo,
    vol_regime_width_enabled,
)
from kraken_mm.strategy.portfolio import (
    futures_deltas,
    hedge_side,
    select_portfolio,
    soft_band_coin,
    target_flatten_sizes,
)
from kraken_mm.strategy.pair_residual import (
    apply_pair_residual_intent,
    consumer_early_soft_boost,
    epoch_is_fresh,
    pair_residual_enabled,
    read_epoch,
    with_early_soft_boost,
)
from kraken_mm.strategy.risk import (
    FlattenConfig,
    GapKillConfig,
    MidJumpDetector,
    kill_switch_active,
)
from kraken_mm.strategy.venue import (
    is_reject,
    is_terminal_reject,
    order_status,
    plan_flatten_size,
    snap_down,
)
from kraken_mm.strategy.external_bbo import join_touch_bbo
from kraken_mm.strategy.wick_quote import (
    attach_stink_prices,
    compute_wick_levels,
    fetch_candles,
    wick_enabled,
)

log = logging.getLogger("kraken_mm.runner")

CLI_PREFIX = "kmm"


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


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _order_result_summary(result: Any) -> str:
    if not isinstance(result, dict):
        return repr(result)
    if result.get("dry_run"):
        return "dry_run"
    err = result.get("error") or result.get("message")
    if err:
        return f"error={err}"
    for key in ("editStatus", "sendStatus"):
        block = result.get(key)
        if isinstance(block, dict):
            oid = block.get("order_id") or block.get("orderId")
            state = block.get("status") or block.get("order_state") or block.get("state")
            if oid or state:
                return f"order_id={oid} state={state}"
    send = result if isinstance(result, dict) else None
    if isinstance(send, dict):
        oid = send.get("order_id") or send.get("orderId")
        state = send.get("status") or send.get("order_state") or send.get("state")
        if oid or state:
            return f"order_id={oid} state={state}"
    return "ok"


def _edit_status(result: Any) -> str:
    if not isinstance(result, dict):
        return ""
    block = result.get("editStatus")
    if isinstance(block, dict):
        return str(block.get("status") or "")
    return str(result.get("status") or "")


def _post_only_safe(
    side: str, price: float, bid: float | None, ask: float | None
) -> bool:
    """True iff a post-only re-place at ``price`` would not take liquidity."""
    px = float(price)
    if side == "buy":
        return ask is not None and float(ask) > 0 and px < float(ask)
    if side == "sell":
        return bid is not None and float(bid) > 0 and px > float(bid)
    return False


def _order_side(order: dict[str, Any]) -> str:
    raw = str(order.get("side") or order.get("direction") or "").lower()
    if raw in ("buy", "bid", "long", "b"):
        return "buy"
    if raw in ("sell", "ask", "short", "s"):
        return "sell"
    return raw


def _order_id(order: dict[str, Any]) -> str:
    return str(order.get("order_id") or order.get("orderId") or "")


def _order_price(order: dict[str, Any]) -> float:
    for key in ("limitPrice", "limit_price", "price"):
        raw = order.get(key)
        if raw is not None:
            try:
                return float(raw)
            except (TypeError, ValueError):
                continue
    return 0.0


def _order_size(order: dict[str, Any]) -> float:
    for key in ("unfilledSize", "remaining_size", "size", "qty", "quantity"):
        raw = order.get(key)
        if raw is not None:
            try:
                return float(raw)
            except (TypeError, ValueError):
                continue
    return 0.0


def _order_reduce_only(order: dict[str, Any]) -> bool:
    raw = order.get("reduceOnly", order.get("reduce_only"))
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _fill_wall_ts(fill: dict[str, Any]) -> float:
    """Extract a non-overflowing venue fill timestamp."""
    raw_iso = str(fill.get("fillTime") or fill.get("fill_time") or "").strip()
    if raw_iso:
        try:
            return datetime.fromisoformat(raw_iso.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    for key in ("time", "timestamp", "ts"):
        try:
            value = float(fill.get(key) or 0.0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value / 1000.0 if value > 1e12 else value
    return 0.0


def _cli_id(symbol: str, side: str) -> str:
    tag = symbol.replace("PF_", "").replace("FF_", "").replace("_", "")[:8]
    return f"{CLI_PREFIX}{tag}{side[0]}{uuid.uuid4().hex[:6]}"


def layer_within_tick(
    *,
    opx: float,
    oamt: float,
    price: float,
    amount: float,
    tick: float,
    size_decimals: int,
    tick_eps: float = 1.0,
) -> bool:
    t = float(tick) if tick and tick > 0 else 0.0
    if t > 0:
        px_ok = abs(float(opx) - float(price)) < t * max(0.0, float(tick_eps))
    else:
        px_ok = abs(float(opx) - float(price)) < 1e-9
    step = 10 ** (-max(0, int(size_decimals))) if size_decimals >= 0 else 1e-8
    amt_ok = abs(float(oamt) - float(amount)) < max(1e-12, 0.5 * step)
    return px_ok and amt_ok


def _engine_cfg(cfg: MmConfig) -> EngineConfig:
    soft, hard = cfg.soft_hard()
    return EngineConfig(
        max_layers=cfg.max_layers,
        quote_bps=cfg.quote_bps,
        maker_fee_bps=cfg.maker_fee_bps,
        fee_buffer_bps=cfg.fee_buffer_bps,
        clip_coin=cfg.clip_coin,
        max_position_coin=cfg.max_position_coin,
        max_net_delta_coin=hard,
        soft_net_delta_coin=soft,
        soft_net_delta_frac=cfg.soft_net_delta_frac,
        inventory_skew_bps=cfg.inventory_skew_bps,
        portfolio_skew_bps=cfg.portfolio_skew_bps,
        pct_lim_long=float(getattr(cfg, "pct_lim_long", 0.5)),
        pct_lim_short=float(getattr(cfg, "pct_lim_short", 1.0)),
        max_book_spread_bps=cfg.max_book_spread_bps,
        max_book_spread_bps_by_symbol=dict(
            getattr(cfg, "max_book_spread_bps_by_symbol", {}) or {}
        ),
        wide_book_opportunistic_bps=float(
            getattr(cfg, "wide_book_opportunistic_bps", 55.0) or 0.0
        ),
        book_join_buffer_bps=cfg.book_join_buffer_bps,
        quote_model=cfg.quote_model,
        as_gamma=cfg.as_gamma,
        as_kappa=cfg.as_kappa,
        as_horizon_s=cfg.as_horizon_s,
        as_sigma=cfg.as_sigma,
        as_max_shift_bps=cfg.as_max_shift_bps,
        as_use_vol_term=cfg.as_use_vol_term,
        as_kappa_width=bool(getattr(cfg, "as_kappa_width", True)),
        layer_offset_bps=tuple(getattr(cfg, "layer_offset_bps", ()) or ()),
        min_layer_sep_bps=float(getattr(cfg, "min_layer_sep_bps", 0.0) or 0.0),
        l0_inv_widen_bps=float(getattr(cfg, "l0_inv_widen_bps", 0.0) or 0.0),
        early_soft_frac=float(getattr(cfg, "early_soft_frac", 0.0) or 0.0),
        max_same_side_non_ro=int(getattr(cfg, "max_same_side_non_ro", 0) or 0),
        inv_outer_first=bool(getattr(cfg, "inv_outer_first", False)),
        toxic_inv_withdraw=bool(getattr(cfg, "toxic_inv_withdraw", False)),
        strict_flat_early_soft=bool(getattr(cfg, "strict_flat_early_soft", False)),
        flip_cooldown_s=float(getattr(cfg, "flip_cooldown_s", 0.0) or 0.0),
        inv_skew_loaded_mult=float(getattr(cfg, "inv_skew_loaded_mult", 1.0) or 1.0),
        pf_first=bool(getattr(cfg, "pf_first", False)),
        ff_join_extra_bps=float(getattr(cfg, "ff_join_extra_bps", 0.0) or 0.0),
        ff_skip_add=bool(getattr(cfg, "ff_skip_add", False)),
    )


def _layer_dist_bps(layers: list, mid: float | None) -> str:
    """Compact ``L0=-4.0 L1=-50.1 L2=-150.0`` signed (px−mid)/mid for journals."""
    if not layers or mid is None or float(mid) <= 0:
        return "-"
    m = float(mid)
    parts: list[str] = []
    for ly in layers:
        px = float(ly.price)
        bps = (px - m) / m * 1e4
        parts.append(f"L{int(ly.layer)}={bps:+.1f}")
    return " ".join(parts)


def _spots_from_tickers(
    tickers: dict[str, Any], selected: list[InstrumentSpec]
) -> dict[str, float]:
    by_und = group_by_underlying(selected)
    out: dict[str, float] = {}
    for und, insts in by_und.items():
        perp = next((i for i in insts if i.is_perp), None)
        candidates = ([perp] if perp else []) + [i for i in insts if i is not perp]
        for i in candidates:
            if i is None or i.symbol not in tickers:
                continue
            row = tickers[i.symbol]
            if not isinstance(row, dict):
                continue
            mid = float(row.get("mid") or 0)
            if mid <= 0:
                bid, ask = float(row.get("bid") or 0), float(row.get("ask") or 0)
                if bid > 0 and ask > 0:
                    mid = 0.5 * (bid + ask)
                else:
                    mid = float(row.get("last") or 0)
            if mid > 0:
                out[und] = mid
                break
    return out


def preferred_pf_symbols(
    selected: list[InstrumentSpec],
) -> dict[str, str]:
    """Return the perpetual wick anchor for each selected underlying."""
    out: dict[str, str] = {}
    for underlying, insts in group_by_underlying(selected).items():
        perp = next((inst for inst in insts if inst.is_perp), None)
        if perp is not None:
            out[underlying] = perp.symbol
    return out


def _bbo(row: dict[str, Any] | None) -> tuple[float | None, float | None]:
    if not isinstance(row, dict):
        return None, None
    bid = float(row.get("bid") or 0) or None
    ask = float(row.get("ask") or 0) or None
    return bid, ask


@dataclass(frozen=True)
class FlattenBlock:
    """Why the reduce-only flatten for one underlying stopped making progress.

    ``kind="dust"``   residual exposure is under the venue lot — untradeable.
    ``kind="reject"`` the venue refused the same order ``count`` times.

    While a block is set the runner does **not** resend the failing order and
    does **not** sit dark: quoting for that underlying degrades to a single
    reduce-only correcting clip (see ``_auto_flatten``).
    """

    kind: str
    symbol: str
    side: str
    size: float
    status: str
    count: int
    net: float
    hard: float
    mono: float

    def summary(self) -> str:
        return (
            f"flatten_blocked kind={self.kind} symbol={self.symbol} "
            f"side={self.side} size={self.size:.8g} status={self.status} "
            f"rejects={self.count} net={self.net:.6g} hard={self.hard:.6g}"
        )


class MarketMakerRunner:
    """Poll gateway BBO/positions -> engine -> edit requote (or dry log)."""

    def __init__(
        self,
        gateway: GatewayClient | None = None,
        engine: MarketMakerEngine | None = None,
        cfg: MmConfig | None = None,
        *,
        run_seconds: float | None = None,
        dry_run: bool | None = None,
    ) -> None:
        self.cfg = cfg or MmConfig.from_env()
        self.gw = gateway or GatewayClient()
        self.engine = engine or MarketMakerEngine(_engine_cfg(self.cfg))
        self._live_equity: LiveEquityTracker | None = None
        if live_equity_enabled(live_orders=live_orders_enabled()):
            self._live_equity = LiveEquityTracker.from_env(
                cfg_equity=float(self.cfg.equity_usd),
                cfg_clip=float(self.cfg.clip_coin),
                cfg_net=float(self.cfg.max_net_delta_coin),
                cfg_pos=float(self.cfg.max_position_coin),
            )
        self._stop = False
        self._flatten_cfg = FlattenConfig.from_env()
        self._flatten_mono = 0.0
        # Per-symbol consecutive-reject tracking for the flatten breaker, and
        # the per-underlying blocked state it (or untradeable dust) produces.
        self._flatten_rejects: dict[str, tuple[str, int]] = {}
        self._flatten_blocked: dict[str, FlattenBlock] = {}
        self._flatten_block_log_mono: dict[str, float] = {}
        # Consecutive venue rejects per (symbol, side) on the quote path.
        self._quote_rejects: dict[tuple[str, str], int] = {}
        self._quote_reject_until: dict[tuple[str, str], float] = {}
        self._quote_reject_max = max(1, _env_int("KRAKEN_MM_QUOTE_MAX_REJECTS", 3))
        self._quote_reject_cooldown_s = max(
            0.0, _env_float("KRAKEN_MM_QUOTE_REJECT_COOLDOWN_S", 60.0)
        )
        self._book_cancel_mono = 0.0
        self._book_cancel_reason = ""
        self._book_cancel_cooldown_s = _env_float("KRAKEN_MM_BOOK_CANCEL_COOLDOWN_S", 5.0)
        # Legacy REST poll; used only when SHM notify/MD is unhealthy.
        self._poll_s = _env_float("KRAKEN_MM_POLL_S", 0.75)
        self._events = MmEventLoop(config=MmEventLoopConfig.from_env())
        # Inventory-hygiene toxic gate (default off). When armed, compute_quotes
        # blanks the add side / RO-close only — never an edge overlay.
        self._toxic_inv = ToxicInventoryGate(
            ToxicInventoryConfig(
                enabled=bool(getattr(self.cfg, "toxic_inv_withdraw", False)),
                adverse_markout_bps=_env_float(
                    "KRAKEN_MM_TOXIC_MARKOUT_BPS", 2.0
                ),
                flow_imbalance=_env_float("KRAKEN_MM_TOXIC_FLOW_IMB", 0.70),
                soft_pressure_frac=_env_float(
                    "KRAKEN_MM_TOXIC_SOFT_FRAC", 0.50
                ),
                cooldown=max(1, _env_int("KRAKEN_MM_TOXIC_COOLDOWN", 5)),
            )
        )
        self._toxic_last_mid: dict[str, float] = {}
        # Binance forceOrder → fade/cascade overlay (C++ SHM; default off).
        self._liq: LiqReversalFeed | None = None
        if liq_reversal_enabled() or bool(
            getattr(self.cfg, "liq_reversal", False)
        ):
            self._liq = LiqReversalFeed()
        # v11 vol-regime width (high-σ step-behind; fee floor kept).
        self._vol_regime = bool(
            vol_regime_width_enabled()
            or getattr(self.cfg, "vol_regime_width", False)
        )
        self._vol_trk: dict[str, TrailingVol] = {}
        self._vol_log_mono = 0.0
        self._vol_quiet_s = max(
            5.0, _env_float("KRAKEN_MM_VOL_QUIET_LOG_S", 60.0)
        )
        # Pair residual epoch consumer (worsen-only; backstop_clip log-only).
        self._pair_residual = bool(pair_residual_enabled())
        self._pair_ep = None
        self._pair_ep_mono = 0.0
        self._pair_log_mono = 0.0
        self._pair_clip_log_mono = 0.0
        self._pair_overlay_log: dict[str, float] = {}
        self._tick_eps = _env_float("KRAKEN_MM_REQUOTE_TICK_EPS", 1.0)
        self._wake_reason: str = "idle"
        # Persistent post-fill round-trip guard (definitions in strategy package).
        self._antifarm = AntifarmConfig(
            enabled=_env_bool("KRAKEN_MM_ANTIFARM", True),
            cooldown_s=_env_float("KRAKEN_MM_ANTIFARM_COOLDOWN_S", 60.0),
            min_edge_bps=_env_float("KRAKEN_MM_ANTIFARM_MIN_EDGE_BPS", 4.0),
            maker_fee_bps=float(self.cfg.maker_fee_bps),
            fee_buffer_bps=float(self.cfg.fee_buffer_bps),
            ban_ticks=max(0, _env_int("KRAKEN_MM_ANTIFARM_BAN_TICKS", 2)),
            memory_ttl_s=max(
                0.0, _env_float("KRAKEN_MM_ANTIFARM_MEMORY_TTL_S", 900.0)
            ),
            memory_max_fills=max(
                1, _env_int("KRAKEN_MM_ANTIFARM_MEMORY_MAX_FILLS", 64)
            ),
        )
        self._last_fill: dict[str, LastFill] = {}
        self._fill_memory: dict[str, list[LastFill]] = {}
        self._fill_cursor: int | None = None
        self._fill_seen: set[str] = set()
        # B_clip_schedule anti-stack (default OFF — paper unit only).
        self._clip_pace_cfg = ClipPaceConfig.from_env()
        self._clip_pace_state = ClipPaceState()
        if self._clip_pace_cfg.enabled:
            base = float(self.cfg.clip_coin)
            eff = effective_clip_coin(base, self._clip_pace_cfg)
            if abs(eff - base) > 1e-15:
                self.cfg = replace(self.cfg, clip_coin=eff)
                self.engine = MarketMakerEngine(_engine_cfg(self.cfg))
            log.info(
                "clip_pace ON (B_clip_schedule) base_clip=%.6g eff_clip=%.6g "
                "mult=%.3f band_bps=%.1f window_s=%.1f band_max_mult=%.2f "
                "flow_trail=%s — paper/promote only; not on LIVE drop-ins",
                base,
                float(self.cfg.clip_coin),
                self._clip_pace_cfg.clip_mult,
                self._clip_pace_cfg.band_bps,
                self._clip_pace_cfg.band_window_s,
                self._clip_pace_cfg.band_max_mult,
                int(self._clip_pace_cfg.flow_trail),
            )
        self._markout: MarkoutLogger | None = None
        self._last_mids: dict[str, float] = {}
        self._antifarm_state_path = Path(
            os.path.expanduser(
                os.environ.get(
                    "KRAKEN_MM_ANTIFARM_STATE_PATH",
                    "~/.local/state/kraken-mm/antifarm.json",
                )
            )
        )
        self._load_antifarm_state()
        self._deadman_s = _env_int(
            "KRAKEN_MM_DEADMAN_S",
            _env_int("KRAKEN_GATEWAY_DEADMAN_S", _env_int("STINK_FUTURES_DEADMAN_S", 90)),
        )
        self._arm_deadman = _env_bool("KRAKEN_MM_ARM_DEADMAN", True)
        if run_seconds is None:
            raw = os.environ.get("KRAKEN_MM_RUN_SECONDS", "").strip()
            self.run_seconds = float(raw) if raw else None
        else:
            self.run_seconds = run_seconds
        if dry_run is None:
            self.dry_run = not live_orders_enabled()
        else:
            self.dry_run = bool(dry_run)
        self._selected: list[InstrumentSpec] = []
        self._meta: dict[str, InstrumentSpec] = {}
        self._ch_snapshot_mono = 0.0
        self._ch_hb_mono = 0.0
        self._ch_hb_every_s = float(os.environ.get("KRAKEN_MM_CLICKHOUSE_HB_S", "30") or 30)
        self._equity_init: float | None = None
        self._day_open = None
        try:
            from kraken_mm.clickhouse import DayOpenEquityTracker, daily_pnl_enabled

            if daily_pnl_enabled():
                self._day_open = DayOpenEquityTracker()
        except Exception:
            log.debug("daily_pnl tracker init skipped", exc_info=True)

        self._shared_risk: SharedRiskGate | None = None
        self._shared_risk_margin: dict[str, Any] | None = None
        self._shared_risk_connected = True
        self._shared_risk_pos: list[dict[str, Any]] = []
        self._shared_risk_oo: list[dict[str, Any]] = []
        self._shared_risk_tickers: dict[str, Any] = {}
        # Edge-trigger keys so soft/hard/emergency/gap do not cancel-spam.
        self._shared_risk_withdraw_key: tuple[Any, ...] | None = None
        self._shared_risk_flatten_key: tuple[Any, ...] | None = None
        self._shared_risk_emergency_key: tuple[Any, ...] | None = None
        self._gap_cfg = GapKillConfig.from_env()
        self._gap_detector = MidJumpDetector(self._gap_cfg)
        self._gap_panic_until = 0.0
        # Inventory flip cooldown (per underlying). Env-gated; 0 = off.
        self._flip_cooldown_s = max(
            0.0, float(getattr(self.cfg, "flip_cooldown_s", 0.0) or 0.0)
        )
        self._flip_state: dict[str, Any] = {}
        if shared_risk_enabled():
            unit = os.environ.get("KRAKEN_MM_UNIT", "").strip() or (
                "kraken-mm-eth"
                if "ETH" in (os.environ.get("KRAKEN_MM_INSTRUMENTS", "") or "").upper()
                else "kraken-mm"
            )
            self._shared_risk = SharedRiskGate(unit=unit)

    def stop(self) -> None:
        self._stop = True
        self._events.request_stop()
        if self._markout is not None:
            try:
                self._markout.stop()
            except Exception:
                pass

    def _equity_mark_mid(self) -> float | None:
        """PF mid for USD-first sizing (last loop mid, else gateway ticker)."""
        pf_syms: list[str] = []
        if self._selected:
            pf_syms = [s.symbol for s in self._selected if s.is_perp]
            if not pf_syms:
                pf_syms = [self._selected[0].symbol]
            for sym in pf_syms:
                m = float(self._last_mids.get(sym) or 0.0)
                if m > 0.0:
                    return m
        if not pf_syms:
            return None
        try:
            tickers = self.gw.tickers(pf_syms[:1])
        except Exception:
            log.warning("live_equity ticker mid failed", exc_info=True)
            return None
        row = tickers.get(pf_syms[0]) if isinstance(tickers, dict) else None
        if not isinstance(row, dict):
            return None
        mid = float(row.get("mid") or 0.0)
        if mid > 0.0:
            return mid
        bid = float(row.get("bid") or 0.0)
        ask = float(row.get("ask") or 0.0)
        if bid > 0.0 and ask > 0.0:
            return 0.5 * (bid + ask)
        return None

    def _apply_live_equity(self, *, force: bool = False) -> None:
        """Refresh clip/net/pos from real flex portfolio_value (USD-first)."""
        tracker = self._live_equity
        if tracker is None:
            return
        now_mono = time.monotonic()
        if (
            not force
            and tracker.last is not None
            and (now_mono - tracker._last_mono) < tracker.refresh_s
        ):
            return
        # Align lot decimals with the selected book (XBT=4, ETH=3).
        if self._selected:
            dec = int(self._selected[0].size_decimals)
            tracker.size_decimals = dec
            if not os.environ.get("KRAKEN_MM_MAX_CLIP_COIN", "").strip():
                tracker.max_clip_coin = 0.006 if dec <= 3 else 0.0002
        margin = None
        try:
            margin = self.gw.flex_margin()
        except Exception:
            log.warning("live_equity flex_margin failed", exc_info=True)
        mid = self._equity_mark_mid()
        sizing = tracker.refresh(
            margin, now_mono=now_mono, force=force, mid=mid
        )
        if (
            abs(float(self.cfg.equity_usd) - sizing.equity_usd) < 1e-9
            and abs(float(self.cfg.clip_coin) - sizing.clip_coin) < 1e-15
            and abs(float(self.cfg.max_net_delta_coin) - sizing.max_net_delta_coin) < 1e-15
            and abs(float(self.cfg.max_position_coin) - sizing.max_position_coin) < 1e-15
        ):
            return
        paced_clip = float(sizing.clip_coin)
        if self._clip_pace_cfg.enabled:
            paced_clip = effective_clip_coin(paced_clip, self._clip_pace_cfg)
        self.cfg = replace(
            self.cfg,
            equity_usd=float(sizing.equity_usd),
            clip_coin=paced_clip,
            max_net_delta_coin=float(sizing.max_net_delta_coin),
            max_position_coin=float(sizing.max_position_coin),
        )
        self.engine.config = _engine_cfg(self.cfg)

    def _refresh_pair_residual_epoch(self) -> Any:
        """Read shared pair residual epoch at most ~1Hz; None when disabled/stale."""
        if not self._pair_residual:
            return None
        now_m = time.monotonic()
        if self._pair_ep is not None and (now_m - self._pair_ep_mono) < 1.0:
            return self._pair_ep if epoch_is_fresh(self._pair_ep) else None
        self._pair_ep_mono = now_m
        try:
            ep = read_epoch()
        except Exception:
            log.debug("pair_residual read_epoch failed", exc_info=True)
            ep = None
        self._pair_ep = ep
        if ep is None or not epoch_is_fresh(ep):
            return None
        now_m2 = time.monotonic()
        if (now_m2 - self._pair_log_mono) >= 30.0:
            self._pair_log_mono = now_m2
            age = time.time() - float(ep.ts_unix)
            xbt = ep.units.get("XBT")
            eth = ep.units.get("ETH")
            log.info(
                "pair_residual epoch=%d age_s=%.1f r=%.2f Br=%.1f beta=%.3f "
                "kappa=%.3f backstop=%d XBT_skew_bps=%.2f ETH_skew_bps=%.2f "
                "live_orders=%s (clip OE disabled)",
                int(ep.epoch),
                age,
                float(ep.residual_usd),
                float(ep.Br_usd),
                float(ep.beta),
                float(ep.kappa_ou),
                int(bool(ep.backstop_clip)),
                float(getattr(xbt, "portfolio_skew_bps", 0.0) or 0.0),
                float(getattr(eth, "portfolio_skew_bps", 0.0) or 0.0),
                0 if self.dry_run else 1,
            )
        if ep.backstop_clip and (now_m2 - self._pair_clip_log_mono) >= 15.0:
            self._pair_clip_log_mono = now_m2
            log.info(
                "pair_residual backstop_clip shadow-only target_usd=%.2f r=%.2f "
                "(no OE; LIVE_ORDERS must stay 0 for soak)",
                float(ep.backstop_target_usd),
                float(ep.residual_usd),
            )
        return ep

    def _apply_pair_residual_overlay(
        self, intent: Any, *, underlying: str, ep: Any
    ) -> Any:
        """Worsen-only skew overlay from epoch; never acts on backstop_clip."""
        if ep is None:
            return intent
        try:
            intent, lean = apply_pair_residual_intent(intent, ep, underlying)
        except Exception:
            log.debug(
                "pair_residual overlay failed und=%s", underlying, exc_info=True
            )
            return intent
        if abs(lean) >= 0.05:
            now_m = time.monotonic()
            last = float(self._pair_overlay_log.get(str(underlying), 0.0) or 0.0)
            if (now_m - last) >= 15.0:
                self._pair_overlay_log[str(underlying)] = now_m
                unit = (ep.units or {}).get(str(underlying).upper())
                prefer = (
                    getattr(unit, "prefer_side", None) if unit is not None else None
                )
                if prefer is None and isinstance(unit, Mapping):
                    prefer = unit.get("prefer_side")
                log.info(
                    "pair_residual overlay und=%s lean_bps=%+.2f skew_bps=%s "
                    "prefer=%s reason=%s",
                    underlying,
                    lean,
                    getattr(intent, "skew_bps", None),
                    prefer or "flat",
                    getattr(intent, "reason", ""),
                )
        return intent

    def _select_portfolio(self) -> list[InstrumentSpec]:
        catalog = self.cfg.instrument_catalog()
        selected: list[InstrumentSpec] = []
        for und, insts in group_by_underlying(catalog).items():
            picked, reason = select_portfolio(
                insts,
                mode=self.cfg.portfolio_mode,
                max_n=self.cfg.portfolio_max_n,
                min_names=min(self.cfg.portfolio_min_names, len(insts)),
                underlying=und,
            )
            log.info(
                "portfolio und=%s reason=%s names=%s",
                und,
                reason,
                [i.symbol for i in picked],
            )
            selected.extend(picked)
        if not selected:
            raise RuntimeError("empty portfolio")
        return selected

    def _refresh_meta(self, symbols: list[str]) -> None:
        try:
            raw = self.gw.instrument_meta(symbols)
        except Exception:
            log.debug("instrument_meta failed; using catalog ticks", exc_info=True)
            return
        for sym, row in raw.items():
            if not isinstance(row, dict):
                continue
            base = self._meta.get(sym) or next(
                (s for s in self._selected if s.symbol == sym), None
            )
            if base is None:
                continue
            tick = float(row.get("tick_size") or base.tick_size)
            sd = row.get("size_decimals")
            size_decimals = int(sd) if sd is not None else base.size_decimals
            self._meta[sym] = InstrumentSpec(
                symbol=base.symbol,
                underlying=base.underlying,
                kind=base.kind,
                tick_size=tick if tick > 0 else base.tick_size,
                size_decimals=size_decimals,
                contract_size=float(row.get("contract_size") or base.contract_size),
                expiration=base.expiration,
                tradeable=bool(row.get("tradeable", base.tradeable)),
            )

    def _cancel_on_stop(self) -> None:
        try:
            cancel_own = _env_bool("KRAKEN_MM_CANCEL_OWN_SYMBOLS", False)
            if self.dry_run:
                log.info(
                    "cancel_on_stop skipped dry_run=1 cancel_own=%s",
                    cancel_own,
                )
            elif cancel_own:
                # Dual-live: cancel only this unit's symbols; leave sibling book + deadman.
                for sym in self.cfg.symbols:
                    result = self.gw.cancel_all_orders(symbol=str(sym))
                    log.info("cancel_own on stop symbol=%s: %s", sym, result)
            else:
                result = self.gw.cancel_all_orders()
                log.info("cancel_all on stop: %s", result)
            # Shared deadman stays armed when cancel_own (sibling MM still live).
            if self._arm_deadman and not cancel_own:
                try:
                    self.gw.disarm_deadman()
                except Exception:
                    log.debug("disarm_deadman on stop failed", exc_info=True)
        except Exception:
            log.warning("cancel_on_stop failed", exc_info=True)

    def _cancel_book_once(self, reason: str) -> None:
        """Cancel resting orders for this unit only (symbol-scoped).

        Dual-live safe default: never ``cancel_all`` account-wide (that wiped
        the sibling underlying in the Sept ETH hard-flatten incident). Opt into
        account-wide wipe only with ``KRAKEN_MM_CANCEL_ALL_ACCOUNT=1``.
        """
        now = time.monotonic()
        if (
            reason == self._book_cancel_reason
            and (now - self._book_cancel_mono) < self._book_cancel_cooldown_s
        ):
            return
        self._book_cancel_mono = now
        self._book_cancel_reason = reason
        account_wide = _env_bool("KRAKEN_MM_CANCEL_ALL_ACCOUNT", False)
        if self.dry_run:
            log.warning(
                "cancel_book once reason=%s dry_run=1 account_wide=%s",
                reason,
                account_wide,
            )
            return
        try:
            if account_wide:
                result = self.gw.cancel_all_orders()
                log.warning("cancel_all once reason=%s result=%s", reason, result)
                return
            for sym in self.cfg.symbols:
                result = self.gw.cancel_all_orders(symbol=str(sym))
                log.warning(
                    "cancel_own once reason=%s symbol=%s result=%s",
                    reason,
                    sym,
                    result,
                )
        except Exception:
            log.warning("cancel_book failed reason=%s", reason, exc_info=True)

    def _local_lot_coin(self) -> float:
        clip = float(getattr(self.cfg, "clip_coin", 0.0) or 0.0)
        if clip > 0.0:
            return clip
        return 1e-12

    def _flatten_local_nets(
        self,
        sizes: dict[str, float],
        *,
        reason: str,
        soft: float | None = None,
        hard: float | None = None,
    ) -> None:
        """RO flatten each local underlying with |net| > lot (reuse _auto_flatten)."""
        soft_v, hard_v = self.cfg.soft_hard()
        soft_use = float(soft if soft is not None else soft_v)
        hard_use = float(hard if hard is not None else hard_v)
        lot = self._local_lot_coin()
        for und, insts in group_by_underlying(self._selected).items():
            names = [i.symbol for i in insts]
            net = float(sum(float(sizes.get(n, 0.0)) for n in names))
            if abs(net) <= lot:
                continue
            self._auto_flatten(
                names,
                {n: float(sizes.get(n, 0.0)) for n in names},
                reason=reason,
                soft=soft_use if soft_use > 0 else soft_band_coin(hard_use),
                hard=hard_use,
                underlying=und,
            )

    def _cancel_withdraw_add_sides(
        self,
        withdraw: Mapping[str, str],
        *,
        epoch: int,
        mode: str,
    ) -> int:
        """Cancel resting orders on this unit matching shared_risk add-sides."""
        local_syms = {i.symbol for i in self._selected}
        cancelled = 0
        sides_hit: dict[str, str] = {}
        syms_hit: list[str] = []
        for order in self._shared_risk_oo:
            if not isinstance(order, dict):
                continue
            sym = str(order.get("symbol") or order.get("instrument") or "")
            if not sym or sym not in local_syms:
                continue
            und = parse_underlying(sym)
            if und is None:
                continue
            want = withdraw.get(und)
            if not want:
                continue
            side = _order_side(order)
            if side != str(want).lower():
                continue
            try:
                self._cancel_order(order)
            except Exception:
                log.warning(
                    "shared_risk_withdraw cancel failed %s %s",
                    side,
                    sym,
                    exc_info=True,
                )
                continue
            cancelled += 1
            sides_hit[und] = str(want)
            if sym not in syms_hit:
                syms_hit.append(sym)
        if cancelled or sides_hit:
            log.warning(
                "shared_risk_withdraw side=%s symbols=%s epoch=%d mode=%s n=%d",
                sides_hit or dict(withdraw),
                ",".join(syms_hit) if syms_hit else "-",
                int(epoch),
                mode,
                cancelled,
            )
        return cancelled

    @staticmethod
    def _shared_risk_hard_flatten(decision: Any) -> bool:
        """True when close_only / hard / drawdown should kick inventory flatten."""
        if decision is None:
            return False
        mode = str(getattr(decision, "mode", "") or "")
        reasons = tuple(getattr(decision, "reasons", ()) or ())
        has_dd = "drawdown_hard" in reasons
        if has_dd and not _env_bool("KRAKEN_MM_SHARED_DD_FLATTEN", True):
            # DD flatten explicitly off — still allow other hard if enabled.
            pass
        elif has_dd and _env_bool("KRAKEN_MM_SHARED_DD_FLATTEN", True):
            return True
        if mode == "close_only" and _env_bool("KRAKEN_MM_SHARED_HARD_FLATTEN", True):
            return True
        hard_reason = any(
            r == "margin_hard" or str(r).endswith("_hard") for r in reasons
        )
        if hard_reason and _env_bool("KRAKEN_MM_SHARED_HARD_FLATTEN", True):
            return True
        return False

    def _apply_shared_risk_book_actions(
        self,
        snap: Any,
        sizes: dict[str, float],
        *,
        soft: float,
        hard: float,
    ) -> bool:
        """Act on shared_risk decision. Returns True if poll should stop quoting."""
        decision = getattr(snap, "decision", None)
        if decision is None:
            return False
        epoch = int(getattr(snap, "epoch", 0) or 0)
        mode = str(decision.mode)
        withdraw = dict(getattr(decision, "withdraw_add_sides", {}) or {})

        if decision.cancel_all:
            emerg_key = (epoch, mode, "emergency")
            self._cancel_book_once("shared_risk_emergency")
            if emerg_key != self._shared_risk_emergency_key:
                self._shared_risk_emergency_key = emerg_key
                self._flatten_local_nets(
                    sizes, reason="shared_risk_emergency", soft=soft, hard=hard
                )
            return True

        if mode in ("soft", "close_only") and withdraw:
            wkey = (epoch, mode, tuple(sorted((k, v) for k, v in withdraw.items())))
            if wkey != self._shared_risk_withdraw_key:
                self._shared_risk_withdraw_key = wkey
                self._cancel_withdraw_add_sides(withdraw, epoch=epoch, mode=mode)

        if self._shared_risk_hard_flatten(decision):
            fkey = (epoch, mode, "hard_flatten")
            if fkey != self._shared_risk_flatten_key:
                self._shared_risk_flatten_key = fkey
                self._cancel_book_once("shared_risk_hard")
                self._flatten_local_nets(
                    sizes, reason="shared_risk_hard", soft=soft, hard=hard
                )
        return False

    def _observe_gap_kill(
        self,
        sizes: dict[str, float],
        *,
        soft: float,
        hard: float,
    ) -> bool:
        """Mid-jump detector → cancel_all + flatten + quote latch. True = stop."""
        now = time.monotonic()
        if now < self._gap_panic_until:
            self._cancel_book_once("gap_kill_latch")
            return True
        if not self._gap_cfg.enabled:
            return False
        pf_syms = preferred_pf_symbols(self._selected)
        tripped: list[tuple[str, float]] = []
        for und, sym in pf_syms.items():
            mid = float(self._last_mids.get(sym) or 0.0)
            if mid <= 0.0:
                continue
            gap = self._gap_detector.observe(sym, mid, now_mono=now)
            if gap is not None:
                tripped.append((sym, float(gap)))
        if not tripped:
            return False
        sym, gap_bps = max(tripped, key=lambda x: x[1])
        self._gap_panic_until = now + float(self._gap_cfg.latch_s)
        log.warning(
            "gap_kill symbol=%s gap_bps=%.1f threshold=%.1f window_s=%.1f "
            "latch_s=%.1f — cancel_all+flatten",
            sym,
            gap_bps,
            self._gap_cfg.gap_bps,
            self._gap_cfg.window_s,
            self._gap_cfg.latch_s,
        )
        self._cancel_book_once("gap_kill")
        self._flatten_local_nets(sizes, reason="gap_kill", soft=soft, hard=hard)
        return True

    def _emergency_flatten_from_gate(self, *, reason: str) -> None:
        """Kick flatten after emergency cancel_all when local net ≠ 0."""
        symbols = [s.symbol for s in self._selected]
        if not symbols:
            return
        sizes = futures_deltas(self._shared_risk_pos, names=symbols)
        soft, hard = self.cfg.soft_hard()
        gate = self._shared_risk
        epoch = 0
        if gate is not None and gate._last is not None:
            epoch = int(gate._last.epoch)
        key = (epoch, reason)
        if key == self._shared_risk_emergency_key:
            return
        self._shared_risk_emergency_key = key
        self._flatten_local_nets(sizes, reason=reason, soft=soft, hard=hard)

    def _unsafe_fill_for_order(
        self,
        *,
        symbol: str,
        side: str,
        price: float,
        tick: float | None = None,
    ) -> tuple[LastFill, float, float] | None:
        """Find fills making a reversal unsafe; return the *strictest* bound.

        Newest-only bounds left LIVE dark: step to fill A's bound, then final
        gate blocked on older fill B with a tighter reverse price.
        """
        if not self._antifarm.enabled or float(price) <= 0:
            return None
        if tick is None:
            meta = self._meta.get(symbol)
            tick = float(meta.tick_size) if meta is not None else 0.0
        now = time.monotonic()
        fills = self._fill_memory.get(str(symbol), [])
        if not fills and str(symbol) in self._last_fill:
            fills = [self._last_fill[str(symbol)]]
        side_l = str(side).lower()
        best: tuple[LastFill, float, float] | None = None
        for fill in fills:
            unsafe, edge, bound = unsafe_reverse(
                fill,
                side=side_l,
                price=float(price),
                now_mono=now,
                tick=float(tick or 0.0),
                cfg=self._antifarm,
            )
            if not unsafe or not bound:
                continue
            edge_f = float(edge if edge is not None else float("-inf"))
            if best is None:
                best = (fill, edge_f, float(bound))
                continue
            _bf, _be, bb = best
            if side_l in ("sell", "ask", "short", "s"):
                if float(bound) > bb:
                    best = (fill, edge_f, float(bound))
            else:
                if float(bound) < bb:
                    best = (fill, edge_f, float(bound))
        return best

    def _final_safety_gate(
        self,
        *,
        symbol: str,
        side: str,
        price: float | None,
        layer: int | None,
        source: str,
    ) -> tuple[bool, str]:
        """Last instruction before every place/edit/replace mutation."""
        if self._stop:
            log.warning(
                "mutation_block stop=1 symbol=%s side=%s layer=%s source=%s px=%s",
                symbol,
                side,
                layer,
                source,
                price,
            )
            return False, "stopping"
        if price is None:
            return True, ""
        blocked = self._unsafe_fill_for_order(
            symbol=symbol, side=side, price=float(price)
        )
        if blocked is None:
            return True, ""
        fill, edge, bound = blocked
        log.warning(
            "antifarm_final_block symbol=%s side=%s layer=%s source=%s "
            "proposed_px=%.8g fill_side=%s fill_px=%.8g gross_edge_bps=%.3f "
            "required_edge_bps=%.3f bound=%.8g age_s=%.3f",
            symbol,
            side,
            layer,
            source,
            float(price),
            fill.side,
            fill.price,
            edge,
            self._antifarm.required_edge_bps,
            bound,
            time.monotonic() - fill.mono,
        )
        return False, "antifarm"

    def _snap_to_venue_grid(
        self,
        *,
        symbol: str,
        side: str,
        size: float,
        price: float | None,
    ) -> tuple[float, float | None, str]:
        """Last line of defence before any order leaves the runner.

        Every caller is expected to have snapped already; this only removes
        float residue and catches a new unsnapped code path before the venue
        answers ``invalidSize``/``invalidPrice``. Both adjustments are
        conservative: size only ever rounds *down* to a whole lot, price only
        ever moves to the passive side of its tick.
        """
        decimals = self._size_decimals_for(symbol)
        snapped = snap_down(float(size), decimals)
        note = ""
        if abs(snapped - float(size)) > 1e-12:
            note = f"size {float(size):.10g} -> {snapped:.10g} lot=10^-{decimals}"
        out_px = price
        meta = self._meta.get(symbol)
        tick = float(meta.tick_size) if meta is not None else 0.0
        if price is not None and tick > 0:
            out_px = (
                tick_floor(float(price), tick)
                if str(side).lower() == "buy"
                else tick_ceil(float(price), tick)
            )
            if abs(float(out_px) - float(price)) > 1e-12:
                note = f"{note}; px {float(price):.10g} -> {float(out_px):.10g} tick={tick:.10g}"
        if note:
            log.warning("venue_grid_snap %s %s %s", side, symbol, note)
        return snapped, out_px, note or "sub-lot size"


    def _shared_risk_allows(
        self,
        *,
        symbol: str,
        side: str,
        size: float,
        reduce_only: bool,
        replace_order_id: str | None = None,
    ) -> tuple[bool, str]:
        """Account-level SharedRiskAggregator OE gate (no-op when disabled)."""
        gate = self._shared_risk
        if gate is None:
            return True, ""
        try:
            ok, reason, decision = gate.permits(
                symbol=symbol,
                side=side,
                size=float(size),
                reduce_only=bool(reduce_only),
                positions=self._shared_risk_pos,
                open_orders=self._shared_risk_oo,
                tickers=self._shared_risk_tickers or {},
                margin=self._shared_risk_margin,
                connected=bool(self._shared_risk_connected),
                last_mids=self._last_mids,
                replace_order_id=replace_order_id,
            )
        except Exception:
            log.exception("shared_risk permits failed — fail closed")
            return False, "shared_risk:error"
        if decision is not None and decision.cancel_all:
            try:
                self._cancel_book_once("shared_risk_emergency")
                self._emergency_flatten_from_gate(reason="shared_risk_emergency")
            except Exception:
                log.exception("shared_risk emergency cancel/flatten failed")
            return False, reason
        return ok, ("" if ok else reason)

    def _send(
        self,
        *,
        symbol: str,
        side: str,
        size: float,
        price: float | None,
        order_type: str,
        post_only: bool = True,
        reduce_only: bool = False,
        layer: int | None = None,
        source: str = "send",
    ) -> dict[str, Any]:
        allowed, reason = self._final_safety_gate(
            symbol=symbol,
            side=side,
            price=price,
            layer=layer,
            source=source,
        )
        if not allowed:
            return {"sendStatus": {"status": f"blocked:{reason}"}}
        ok_sr, reason_sr = self._shared_risk_allows(
            symbol=symbol,
            side=side,
            size=float(size),
            reduce_only=bool(reduce_only),
        )
        if not ok_sr:
            log.warning(
                "shared_risk_block send %s %s size=%.8g source=%s reason=%s",
                side,
                symbol,
                size,
                source,
                reason_sr,
            )
            return {"sendStatus": {"status": f"blocked:{reason_sr}"}}
        size, price, snap_note = self._snap_to_venue_grid(
            symbol=symbol, side=side, size=size, price=price
        )
        if size <= 0.0:
            log.error(
                "send refused %s %s size=%.10g px=%s source=%s: %s",
                side,
                symbol,
                size,
                price,
                source,
                snap_note,
            )
            return {"sendStatus": {"status": "blocked:sub_lot_size"}}
        if self.dry_run:
            out = {
                "dry_run": True,
                "symbol": symbol,
                "side": side,
                "size": size,
                "limitPrice": price,
                "orderType": order_type,
            }
            log.info(
                "dry %s %s size=%.8g px=%s type=%s post_only=%s reduce_only=%s",
                side,
                symbol,
                size,
                price,
                order_type,
                post_only,
                reduce_only,
            )
            return out
        params: dict[str, Any] = {
            "orderType": order_type,
            "symbol": symbol,
            "side": side,
            "size": size,
            "cliOrdId": _cli_id(symbol, side),
        }
        if order_type == "lmt" and price is not None:
            params["limitPrice"] = price
            # Always post-only on limit quotes / exits (Kraken rejects if would take).
            params["postOnly"] = "true"
        if reduce_only:
            params["reduceOnly"] = "true"
        return self.gw.send_order(**params)

    def _cancel_order(self, order: dict[str, Any]) -> None:
        if self._stop:
            log.info("cancel skipped stopping oid=%s", _order_id(order) or None)
            return
        oid = _order_id(order)
        cli = str(order.get("cliOrdId") or order.get("cli_ord_id") or "")
        if self.dry_run:
            log.info("dry cancel oid=%s cli=%s", oid or None, cli or None)
            return
        self.gw.cancel_order(order_id=oid or None, cli_ord_id=cli or None)

    def _edit(
        self,
        order: dict[str, Any],
        *,
        symbol: str,
        side: str,
        size: float,
        price: float,
        bid: float | None = None,
        ask: float | None = None,
        layer: int | None = None,
        source: str = "edit",
        reduce_only: bool = False,
    ) -> dict[str, Any]:
        allowed, reason = self._final_safety_gate(
            symbol=symbol,
            side=side,
            price=price,
            layer=layer,
            source=source,
        )
        if not allowed:
            if reason == "antifarm":
                self._cancel_order(order)
            return {"editStatus": {"status": f"blocked:{reason}"}}
        ok_sr, reason_sr = self._shared_risk_allows(
            symbol=symbol,
            side=side,
            size=float(size),
            reduce_only=bool(reduce_only),
            replace_order_id=_order_id(order) or None,
        )
        if not ok_sr:
            log.warning(
                "shared_risk_block edit %s %s size=%.8g source=%s reason=%s",
                side,
                symbol,
                size,
                source,
                reason_sr,
            )
            return {"editStatus": {"status": f"blocked:{reason_sr}"}}
        oid = _order_id(order)
        cli = str(order.get("cliOrdId") or order.get("cli_ord_id") or "")
        if self.dry_run:
            log.info(
                "dry edit oid=%s cli=%s %s %s size=%.8g px=%s reduce_only=%s",
                oid or None,
                cli or None,
                side,
                symbol,
                size,
                price,
                reduce_only,
            )
            return {
                "dry_run": True,
                "edit": True,
                "orderId": oid,
                "cliOrdId": cli,
                "size": size,
                "limitPrice": price,
                "reduceOnly": bool(reduce_only),
            }
        # Edit cannot flip reduceOnly — cancel + post-only replace when flag drifts.
        if bool(reduce_only) != _order_reduce_only(order):
            self._cancel_order(order)
            if not _post_only_safe(side, price, bid, ask):
                return {"editStatus": {"status": "cancelledReduceOnlyMismatch"}}
            return self._send(
                symbol=symbol,
                side=side,
                size=size,
                price=price,
                order_type="lmt",
                post_only=True,
                reduce_only=reduce_only,
                layer=layer,
                source=f"{source}:reduce_only_replace",
            )
        old_price = _order_price(order)
        more_aggressive = (
            old_price > 0
            and (
                (str(side).lower() == "buy" and price > old_price)
                or (str(side).lower() == "sell" and price < old_price)
            )
        )
        if more_aggressive:
            # Kraken edit can produce takerAfterEdit. Cancel first, then use a
            # fresh post-only send so an inward requote cannot consume liquidity.
            self._cancel_order(order)
            if not _post_only_safe(side, price, bid, ask):
                log.info(
                    "edit inward cancel_only %s %s old_px=%s px=%s bid=%s ask=%s",
                    side,
                    symbol,
                    old_price,
                    price,
                    bid,
                    ask,
                )
                return {"editStatus": {"status": "cancelledUnsafeInward"}}
            log.info(
                "edit inward cancel_post %s %s old_px=%s px=%s",
                side,
                symbol,
                old_price,
                price,
            )
            return self._send(
                symbol=symbol,
                side=side,
                size=size,
                price=price,
                order_type="lmt",
                post_only=True,
                reduce_only=reduce_only,
                layer=layer,
                source=f"{source}:inward_replace",
            )
        res = self.gw.edit_order(
            order_id=oid or None,
            cli_ord_id=cli or None,
            size=size,
            limit_price=price,
            qty_mode="RELATIVE",
        )
        status = _edit_status(res)
        if status == "postWouldExecute":
            # Venue cancelled the resting post-only order. Re-place only if
            # the new price is still on the safe side of the book.
            if _post_only_safe(side, price, bid, ask):
                log.info(
                    "edit postWouldExecute replace %s %s size=%.8g px=%s",
                    side,
                    symbol,
                    size,
                    price,
                )
                return self._send(
                    symbol=symbol,
                    side=side,
                    size=size,
                    price=price,
                    order_type="lmt",
                    post_only=True,
                    reduce_only=reduce_only,
                    layer=layer,
                    source=f"{source}:postWouldExecute_replace",
                )
            log.info(
                "edit postWouldExecute skip %s %s size=%.8g px=%s bid=%s ask=%s",
                side,
                symbol,
                size,
                price,
                bid,
                ask,
            )
        elif status == "orderForEditNotFound":
            # WS/REST OO cache can retain ghosts after venue cancel. Drop the
            # phantom and re-place when the quote is still post-only safe.
            if _post_only_safe(side, price, bid, ask):
                log.info(
                    "edit orderForEditNotFound replace %s %s size=%.8g px=%s",
                    side,
                    symbol,
                    size,
                    price,
                )
                return self._send(
                    symbol=symbol,
                    side=side,
                    size=size,
                    price=price,
                    order_type="lmt",
                    post_only=True,
                    reduce_only=reduce_only,
                    layer=layer,
                    source=f"{source}:notFound_replace",
                )
            log.info(
                "edit orderForEditNotFound skip %s %s size=%.8g px=%s bid=%s ask=%s",
                side,
                symbol,
                size,
                price,
                bid,
                ask,
            )
        return res

    def _size_decimals_for(self, name: str) -> int:
        """Venue lot decimals from gateway ``futures.instrument_meta``.

        ``_refresh_meta`` fills ``self._meta`` from the gateway at startup; the
        static catalog spec is the fallback when that RPC failed.
        """
        meta = self._meta.get(name)
        if meta is None:
            meta = next((s for s in self._selected if s.symbol == name), None)
        return int(meta.size_decimals) if meta is not None else 4

    def flatten_blocked_for(self, underlying: str) -> FlattenBlock | None:
        return self._flatten_blocked.get(str(underlying))

    def _clear_flatten_block(self, underlying: str, why: str) -> None:
        block = self._flatten_blocked.pop(str(underlying), None)
        self._flatten_block_log_mono.pop(str(underlying), None)
        if block is not None:
            log.warning(
                "flatten_breaker cleared underlying=%s why=%s previous=%s",
                underlying,
                why,
                block.summary(),
            )

    def _log_flatten_block(self, underlying: str, block: FlattenBlock) -> None:
        """Loud, rate-limited operator signal for a latched flatten block."""
        key = str(underlying)
        now = time.monotonic()
        last = self._flatten_block_log_mono.get(key, 0.0)
        if last > 0.0 and (now - last) < self._flatten_cfg.breaker_log_every_s:
            return
        self._flatten_block_log_mono[key] = now
        log.error(
            "%s underlying=%s action=stop_retrying quoting=reduce_only_hedge_only "
            "operator=verify_position_then_restart_or_flatten_manually",
            block.summary(),
            underlying,
        )
        # Surface on the existing heartbeat/alert path (kraken_mm.heartbeats
        # last_error, read by the Grafana ops board) without waiting 30s.
        self._ch_hb_mono = 0.0
        self._maybe_emit_heartbeat_ch(now)

    def _set_flatten_block(self, underlying: str, block: FlattenBlock) -> None:
        """Latch the blocked state so the retry loop stops, and alert."""
        self._flatten_blocked[str(underlying)] = block
        self._log_flatten_block(underlying, block)

    def _note_flatten_result(
        self,
        *,
        underlying: str,
        name: str,
        side: str,
        size: float,
        status: str,
        net: float,
        hard: float,
    ) -> bool:
        """Feed a venue answer back into control flow. True when accepted."""
        key = f"{side}:{size:.10g}"
        if not is_reject(status):
            self._flatten_rejects.pop(name, None)
            self._clear_flatten_block(underlying, "flatten accepted")
            return True
        prev_key, prev_n = self._flatten_rejects.get(name, ("", 0))
        count = prev_n + 1 if prev_key == key else 1
        self._flatten_rejects[name] = (key, count)
        log.warning(
            "flatten reject %s %s size=%.8g status=%s terminal=%s consecutive=%d/%d",
            side,
            name,
            size,
            status,
            is_terminal_reject(status),
            count,
            self._flatten_cfg.max_rejects,
        )
        if count >= self._flatten_cfg.max_rejects:
            self._set_flatten_block(
                underlying,
                FlattenBlock(
                    kind="reject",
                    symbol=name,
                    side=side,
                    size=float(size),
                    status=str(status),
                    count=int(count),
                    net=float(net),
                    hard=float(hard),
                    mono=time.monotonic(),
                ),
            )
        return False


    def _flatten_passive_price(self, symbol: str, side: str) -> float | None:
        """Join-touch post-only price for a reduce-only flatten limit.

        Sell joins the ask; buy joins the bid. Falls back to last mid ± one tick
        when BBO is missing. Returns None if we cannot price safely (caller must
        not silently escalate to mkt unless ``FLATTEN_MKT=1``).
        """
        bid = ask = None
        row = None
        tickers = getattr(self, "_shared_risk_tickers", None) or {}
        if isinstance(tickers, dict):
            row = tickers.get(symbol)
        if isinstance(row, dict):
            bid, ask = _bbo(row)
        mid = float(self._last_mids.get(symbol) or 0.0)
        meta = self._meta.get(symbol)
        tick = float(getattr(meta, "tick_size", 0.0) or 0.0) if meta is not None else 0.0
        if tick <= 0.0:
            tick = 1.0
        side_l = str(side).lower()
        if side_l == "sell":
            if ask is not None and float(ask) > 0.0:
                return float(ask)
            if mid > 0.0:
                return tick_ceil(mid, tick)
            return None
        if side_l == "buy":
            if bid is not None and float(bid) > 0.0:
                return float(bid)
            if mid > 0.0:
                return tick_floor(mid, tick)
            return None
        return None

    def _auto_flatten(
        self,
        names: list[str],
        sizes: dict[str, float],
        *,
        reason: str,
        soft: float,
        hard: float,
        underlying: str = "",
    ) -> None:
        und = str(underlying or (names[0] if names else ""))
        if self._flatten_blocked.get(und) is not None:
            # Breaker latched: never resend the failing order. Quoting for this
            # underlying degrades to reduce-only hedge-only in _poll_and_requote.
            return
        self._cancel_book_once(reason)
        if not self._flatten_cfg.enabled:
            log.warning("flatten skipped auto_flatten=0 reason=%s", reason)
            return
        now = time.monotonic()
        if self._flatten_mono > 0 and (now - self._flatten_mono) < self._flatten_cfg.cooldown_s:
            log.info(
                "flatten cooldown remaining=%.1fs reason=%s",
                self._flatten_cfg.cooldown_s - (now - self._flatten_mono),
                reason,
            )
            return
        self._flatten_mono = now

        net = float(sum(sizes.get(n, 0.0) for n in names))
        # Clip-sized step per cooldown (not soft*0.5 of full net in one shot).
        clip = max(0.0, float(getattr(self.cfg, "clip_coin", 0.0) or 0.0))
        clip_budget = clip * float(getattr(self._flatten_cfg, "clip_mult", 1.0) or 1.0)
        if clip_budget > 0.0:
            target_abs_net = max(0.0, abs(net) - clip_budget)
        else:
            target_abs_net = max(0.0, soft * 0.5)
        targets = target_flatten_sizes(
            names,
            sizes,
            target_abs_net=target_abs_net,
            min_clip=clip if clip > 0.0 else 1e-6,
        )
        if not targets:
            log.warning(
                "flatten no targets net=%.6g soft=%.6g reason=%s", net, soft, reason
            )
            return

        hs = hedge_side(net)
        placed = 0
        dust: list[tuple[str, str, float]] = []
        for name, delta in targets.items():
            side = "sell" if delta < 0 else "buy"
            position = float(sizes.get(name, 0.0))
            decimals = self._size_decimals_for(name)
            plan = plan_flatten_size(
                delta=float(delta), position=position, size_decimals=decimals
            )
            if not plan.sendable:
                if plan.status == "dust":
                    dust.append((name, side, position))
                    log.warning(
                        "flatten dust %s %s position=%.10g delta=%.10g "
                        "size_decimals=%d: %s",
                        side,
                        name,
                        position,
                        float(delta),
                        decimals,
                        plan.reason,
                    )
                continue
            size = plan.size
            use_mkt = bool(getattr(self._flatten_cfg, "use_mkt", False))
            price: float | None = None
            order_type = "mkt"
            if not use_mkt:
                price = self._flatten_passive_price(name, side)
                if price is None or float(price) <= 0.0:
                    log.warning(
                        "flatten skip no passive px %s %s size=%.8g reason=%s "
                        "(set KRAKEN_MM_FLATTEN_MKT=1 for emergency taker)",
                        side,
                        name,
                        size,
                        reason,
                    )
                    continue
                order_type = "lmt"
            try:
                res = self._send(
                    symbol=name,
                    side=side,
                    size=size,
                    price=price,
                    order_type=order_type,
                    post_only=(order_type == "lmt"),
                    reduce_only=True,
                    source="flatten",
                )
            except Exception as e:
                log.warning("flatten send failed %s %s size=%.8g: %s", side, name, size, e)
                self._note_flatten_result(
                    underlying=und,
                    name=name,
                    side=side,
                    size=size,
                    status=f"exception:{type(e).__name__}",
                    net=net,
                    hard=hard,
                )
                continue
            status = order_status(res)
            accepted = self._note_flatten_result(
                underlying=und,
                name=name,
                side=side,
                size=size,
                status=status,
                net=net,
                hard=hard,
            )
            if accepted:
                placed += 1
            log.warning(
                "flatten %s %s size=%.8g delta=%.6g net=%.6g hedge=%s accepted=%s -> %s",
                side,
                name,
                size,
                delta,
                net,
                hs,
                accepted,
                _order_result_summary(res),
            )
        if not placed and dust and not self._flatten_blocked.get(und):
            # Every contributing leg is under the venue lot. No order can ever
            # reduce this, so stop the retry loop and tell the operator.
            name, side, position = dust[0]
            self._set_flatten_block(
                und,
                FlattenBlock(
                    kind="dust",
                    symbol=name,
                    side=side,
                    size=abs(position),
                    status="below_min_size",
                    count=0,
                    net=net,
                    hard=hard,
                    mono=time.monotonic(),
                ),
            )
        if placed:
            self._emit_fills_ch(
                [
                    {
                        "ts": time.time(),
                        "instrument": "",
                        "side": "",
                        "trade_id": f"flatten:{reason}",
                        "src": "flatten",
                    }
                ],
                src="flatten",
            )
        log.warning(
            "flatten done net=%.6g soft=%.6g hard=%.6g placed=%d reason=%s dry=%s",
            net,
            soft,
            hard,
            placed,
            reason,
            self.dry_run,
        )

    def _reconcile_side(
        self,
        *,
        name: str,
        side: str,
        desired: list[QuoteLayer],
        resting: list[dict[str, Any]],
        tick: float,
        size_decimals: int,
        bid: float | None = None,
        ask: float | None = None,
        source: str = "reconcile",
    ) -> None:
        """Edit a resting order on drift; send if none; cancel excess/dead."""
        if self._stop:
            return
        # Refresh fills, then independently validate every desired and resting
        # level. Never infer unsafe resting identity from a desired-list index.
        self._ingest_fills()
        bound_constrained = any(
            self._unsafe_fill_for_order(
                symbol=name,
                side=side,
                price=float(layer.price),
                tick=float(tick),
            )
            is not None
            for layer in desired
        )
        if bound_constrained and len(desired) > 1:
            log.info(
                "antifarm_layer_cap symbol=%s side=%s desired=%d kept=1",
                name,
                side,
                len(desired),
            )
            desired = desired[:1]
        safe_desired: list[QuoteLayer] = []
        for layer in desired:
            blocked = self._unsafe_fill_for_order(
                symbol=name,
                side=side,
                price=float(layer.price),
                tick=float(tick),
            )
            if blocked is None:
                safe_desired.append(layer)
                continue
            fill, edge, bound = blocked
            log.warning(
                "antifarm_block symbol=%s side=%s layer=%s source=%s "
                "proposed_px=%.8g fill_side=%s fill_px=%.8g gross_edge_bps=%.3f "
                "required_edge_bps=%.3f bound=%.8g",
                name,
                side,
                layer.layer,
                source,
                layer.price,
                fill.side,
                fill.price,
                edge,
                self._antifarm.required_edge_bps,
                bound,
            )
            # Step to antifarm-safe bound instead of going dark on that side.
            # Sell after buy → ask at >= bound; buy after sell → bid at <= bound.
            # Never improve inside the live touch while stepping (bound alone can
            # sit inside BBO and pull a joined ask inward).
            if bound and float(bound) > 0:
                from kraken_mm.strategy.engine import tick_ceil, tick_floor

                if side == "sell":
                    safe_px = tick_ceil(float(bound), float(tick)) if tick else float(bound)
                    if ask is not None and float(ask) > 0.0:
                        touch = tick_ceil(float(ask), float(tick)) if tick else float(ask)
                        if touch > safe_px:
                            safe_px = touch
                    # Skip duplicate price after antifarm collapsed L0/L1.
                    if any(abs(float(x.price) - safe_px) <= max(float(tick), 1e-9) for x in safe_desired):
                        continue
                    if safe_px + 1e-12 >= float(bound):
                        safe_desired.append(
                            QuoteLayer(
                                layer.side,
                                safe_px,
                                layer.size,
                                layer.layer,
                                reduce_only=bool(getattr(layer, "reduce_only", False)),
                            )
                        )
                        log.info(
                            "antifarm_step symbol=%s side=sell layer=%s "
                            "from=%.8g to=%.8g",
                            name,
                            layer.layer,
                            layer.price,
                            safe_px,
                        )
                elif side == "buy":
                    safe_px = tick_floor(float(bound), float(tick)) if tick else float(bound)
                    if bid is not None and float(bid) > 0.0:
                        touch = tick_floor(float(bid), float(tick)) if tick else float(bid)
                        if touch < safe_px:
                            safe_px = touch
                    if any(abs(float(x.price) - safe_px) <= max(float(tick), 1e-9) for x in safe_desired):
                        continue
                    if safe_px - 1e-12 <= float(bound):
                        safe_desired.append(
                            QuoteLayer(
                                layer.side,
                                safe_px,
                                layer.size,
                                layer.layer,
                                reduce_only=bool(getattr(layer, "reduce_only", False)),
                            )
                        )
                        log.info(
                            "antifarm_step symbol=%s side=buy layer=%s "
                            "from=%.8g to=%.8g",
                            name,
                            layer.layer,
                            layer.price,
                            safe_px,
                        )
        desired = safe_desired

        safe_resting: list[dict[str, Any]] = []
        for order in resting:
            blocked = self._unsafe_fill_for_order(
                symbol=name,
                side=_order_side(order),
                price=_order_price(order),
                tick=float(tick),
            )
            if blocked is not None:
                try:
                    fill, edge, _bound = blocked
                    log.warning(
                        "antifarm_cancel_resting symbol=%s side=%s layer=unknown "
                        "source=resting proposed_px=%.8g fill_side=%s fill_px=%.8g "
                        "gross_edge_bps=%.3f required_edge_bps=%.3f",
                        name,
                        _order_side(order),
                        _order_price(order),
                        fill.side,
                        fill.price,
                        edge,
                        self._antifarm.required_edge_bps,
                    )
                    self._cancel_order(order)
                except Exception:
                    log.warning("antifarm resting cancel failed %s", name, exc_info=True)
                continue
            safe_resting.append(order)
        resting = safe_resting
        if self._quote_send_suppressed(name, side):
            # Venue kept rejecting this side; cancel what is resting and wait
            # out the cooldown instead of re-sending the same reject.
            for o in resting:
                try:
                    self._cancel_order(o)
                except Exception:
                    log.debug("suppressed-side cancel failed", exc_info=True)
            return
        for i, layer in enumerate(desired):
            if self._stop:
                return
            if i < len(resting):
                o = resting[i]
                if layer_within_tick(
                    opx=_order_price(o),
                    oamt=_order_size(o),
                    price=float(layer.price),
                    amount=float(layer.size),
                    tick=tick,
                    size_decimals=size_decimals,
                    tick_eps=self._tick_eps,
                ) and _order_reduce_only(o) == bool(
                    getattr(layer, "reduce_only", False)
                ):
                    continue
                try:
                    res = self._edit(
                        o,
                        symbol=name,
                        side=side,
                        size=float(layer.size),
                        price=float(layer.price),
                        bid=bid,
                        ask=ask,
                        layer=int(layer.layer),
                        source=f"{source}:edit",
                        reduce_only=bool(getattr(layer, "reduce_only", False)),
                    )
                    summary = _order_result_summary(res)
                    self._note_quote_result(name, side, order_status(res))
                    log.info(
                        "edit %s %s size=%.8g px=%s ro=%s cli=%s -> %s",
                        side,
                        name,
                        layer.size,
                        layer.price,
                        bool(getattr(layer, "reduce_only", False)),
                        o.get("cliOrdId") or o.get("cli_ord_id") or "",
                        summary,
                    )
                    if "state=filled" in summary:
                        self._note_fill(
                            symbol=name,
                            side=side,
                            price=_order_price(o) or float(layer.price),
                            source="edit_filled",
                            provisional=True,
                        )
                except Exception as e:
                    log.warning(
                        "edit reject %s %s size=%.8g px=%s: %s",
                        side,
                        name,
                        layer.size,
                        layer.price,
                        e,
                    )
                continue
            try:
                ro = bool(getattr(layer, "reduce_only", False))
                res = self._send(
                    symbol=name,
                    side=side,
                    size=float(layer.size),
                    price=float(layer.price),
                    order_type="lmt",
                    post_only=True,
                    reduce_only=ro,
                    layer=int(layer.layer),
                    source=f"{source}:place",
                )
                self._note_quote_result(name, side, order_status(res))
                log.info(
                    "%s %s size=%.8g px=%s ro=%s -> %s",
                    side,
                    name,
                    layer.size,
                    layer.price,
                    ro,
                    _order_result_summary(res),
                )
            except Exception as e:
                log.warning(
                    "%s reject %s %s size=%.8g px=%s: %s",
                    side,
                    name,
                    layer.size,
                    layer.price,
                    e,
                )
        for o in resting[len(desired) :]:
            try:
                self._cancel_order(o)
            except Exception:
                log.debug("excess cancel failed", exc_info=True)

    def _quote_send_suppressed(self, name: str, side: str) -> bool:
        until = self._quote_reject_until.get((name, side), 0.0)
        return until > 0.0 and time.monotonic() < until

    def _note_quote_result(self, name: str, side: str, status: str) -> bool:
        """Feed quote-path venue answers back so a reject cannot spin forever."""
        key = (name, side)
        if not is_reject(status):
            self._quote_rejects.pop(key, None)
            self._quote_reject_until.pop(key, None)
            return True
        count = self._quote_rejects.get(key, 0) + 1
        self._quote_rejects[key] = count
        if count >= self._quote_reject_max:
            self._quote_reject_until[key] = (
                time.monotonic() + self._quote_reject_cooldown_s
            )
            self._quote_rejects[key] = 0
            log.error(
                "quote_reject_breaker symbol=%s side=%s status=%s consecutive=%d "
                "action=pause_side_s=%.0f",
                name,
                side,
                status,
                count,
                self._quote_reject_cooldown_s,
            )
        return False

    def _cancel_instrument(self, name: str) -> int:
        n = 0
        try:
            for o in self.gw.open_orders(name) or []:
                if not isinstance(o, dict):
                    continue
                try:
                    self._cancel_order(o)
                    n += 1
                except Exception:
                    log.debug("cancel %s failed", name, exc_info=True)
        except Exception:
            log.debug("open_orders failed for %s", name, exc_info=True)
        return n

    def _load_antifarm_state(self) -> None:
        if not self._antifarm.enabled:
            return
        try:
            payload = json.loads(self._antifarm_state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except Exception:
            log.warning("antifarm state load failed path=%s", self._antifarm_state_path)
            return
        now_wall = time.time()
        now_mono = time.monotonic()
        rows = payload.get("memory", payload.get("fills", payload)) if isinstance(payload, dict) else {}
        if not isinstance(rows, dict):
            return
        for symbol, raw_rows in rows.items():
            candidates = raw_rows if isinstance(raw_rows, list) else [raw_rows]
            for row in candidates:
                if not isinstance(row, dict):
                    continue
                try:
                    ts = float(row.get("ts") or 0.0)
                    price = float(row.get("price") or 0.0)
                except (TypeError, ValueError):
                    continue
                side = str(row.get("side") or "").lower()
                age = max(0.0, now_wall - ts)
                if (
                    ts <= 0
                    or price <= 0
                    or side not in ("buy", "sell")
                    or age > self._antifarm.memory_ttl_s
                ):
                    continue
                fill = LastFill(
                    str(symbol),
                    side,
                    price,
                    now_mono - age,
                    ts,
                    bool(row.get("provisional", False)),
                )
                self._fill_memory.setdefault(str(symbol), []).append(fill)
                self._last_fill[str(symbol)] = fill
        if self._last_fill:
            log.info(
                "antifarm state loaded path=%s symbols=%s",
                self._antifarm_state_path,
                sorted(self._last_fill),
            )

    def _persist_antifarm_state(self) -> None:
        if not self._antifarm.enabled:
            return
        payload = {
            "version": 2,
            "memory": {
                symbol: [
                    {
                        "ts": fill.ts,
                        "side": fill.side,
                        "price": fill.price,
                        "provisional": fill.provisional,
                    }
                    for fill in fills[-self._antifarm.memory_max_fills :]
                    if fill.ts > 0
                ]
                for symbol, fills in self._fill_memory.items()
            },
        }
        try:
            self._antifarm_state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._antifarm_state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self._antifarm_state_path)
        except Exception:
            log.warning("antifarm state persist failed path=%s", self._antifarm_state_path)

    def _cancel_unsafe_resting_after_fill(self, fill: LastFill) -> int:
        """Immediately pull strategy orders made unsafe by a confirmed fill."""
        if self.dry_run or self._stop:
            return 0
        cancelled = 0
        try:
            orders = self.gw.open_orders(fill.symbol) or []
        except Exception:
            log.warning("antifarm resting scan failed symbol=%s", fill.symbol, exc_info=True)
            return 0
        for order in orders:
            if not isinstance(order, dict):
                continue
            cli = str(order.get("cliOrdId") or order.get("cli_ord_id") or "")
            if not cli.startswith(CLI_PREFIX):
                continue
            side = _order_side(order)
            price = _order_price(order)
            unsafe, edge, _bound = unsafe_reverse(
                fill,
                side=side,
                price=price,
                now_mono=time.monotonic(),
                tick=float(getattr(self._meta.get(fill.symbol), "tick_size", 0.0)),
                cfg=self._antifarm,
            )
            if not unsafe:
                continue
            log.warning(
                "antifarm_fill_cancel symbol=%s side=%s layer=unknown source=resting "
                "proposed_px=%.8g fill_side=%s fill_px=%.8g gross_edge_bps=%.3f "
                "required_edge_bps=%.3f",
                fill.symbol,
                side,
                price,
                fill.side,
                fill.price,
                float(edge if edge is not None else float("-inf")),
                self._antifarm.required_edge_bps,
            )
            try:
                self._cancel_order(order)
                cancelled += 1
            except Exception:
                log.warning("antifarm immediate cancel failed", exc_info=True)
        return cancelled

    def _note_fill(
        self,
        *,
        symbol: str,
        side: str,
        price: float,
        fill_id: str | None = None,
        source: str = "fills",
        wall_ts: float | None = None,
        provisional: bool = False,
        size: float | None = None,
    ) -> bool:
        """Record a maker/taker fill for antifarm (our kmm clips only)."""
        sym = str(symbol or "")
        if not sym or (self._selected and sym not in self._meta):
            return False
        sd = str(side or "").lower()
        if sd in ("bid", "long", "b"):
            sd = "buy"
        elif sd in ("ask", "short", "s"):
            sd = "sell"
        if sd not in ("buy", "sell"):
            return False
        try:
            px = float(price)
        except (TypeError, ValueError):
            return False
        if px <= 0:
            return False
        if self._clip_pace_cfg.enabled and not provisional:
            try:
                sz = abs(float(size)) if size is not None else float(self.cfg.clip_coin)
            except (TypeError, ValueError):
                sz = float(self.cfg.clip_coin)
            record_clip_pace_fill(
                self._clip_pace_state,
                side=sd,
                price=px,
                size=sz,
                ts=float(wall_ts or time.time()),
                reduce_only=False,
            )
        if not self._antifarm.enabled:
            return bool(self._clip_pace_cfg.enabled)
        fid = str(fill_id or "")
        if fid:
            if fid in self._fill_seen:
                return False
            self._fill_seen.add(fid)
            if len(self._fill_seen) > 4096:
                self._fill_seen = set(list(self._fill_seen)[-2048:])
        now_wall = time.time()
        ts = float(wall_ts or now_wall)
        if ts > now_wall + 5.0:
            ts = now_wall
        previous = self._last_fill.get(sym)
        if (
            previous is not None
            and previous.ts > 0
            and ts <= previous.ts
            and not (previous.provisional and not provisional)
        ):
            return False
        age = max(0.0, now_wall - ts)
        now_mono = time.monotonic()
        recorded = LastFill(
            symbol=sym,
            side=sd,
            price=px,
            mono=now_mono - age,
            ts=ts,
            provisional=provisional,
        )
        self._last_fill[sym] = recorded
        memory = self._fill_memory.setdefault(sym, [])
        memory.append(recorded)
        cutoff = now_mono - self._antifarm.memory_ttl_s
        self._fill_memory[sym] = [
            item for item in memory if item.mono >= cutoff
        ][-self._antifarm.memory_max_fills :]
        self._persist_antifarm_state()
        log.info(
            "antifarm arm %s %s@%.8g fill_ts=%.3f cooldown=%.1fs "
            "required_edge_bps=%.2f ban_ticks=%d src=%s",
            sd,
            sym,
            px,
            ts,
            self._antifarm.cooldown_s,
            self._antifarm.required_edge_bps,
            self._antifarm.ban_ticks,
            source,
        )
        if not provisional:
            self._cancel_unsafe_resting_after_fill(recorded)
            if self._toxic_inv.config.enabled:
                # Causal fill notify; markout filled in later poll vs mid.
                self._toxic_inv.on_fill(
                    side=sd,
                    notional=float(px),
                    markout_bps=None,
                )
        return True

    def _ingest_fills(self) -> int:
        """Pull gateway fills_since and arm antifarm on new kmm fills."""
        if not self._antifarm.enabled and not self._clip_pace_cfg.enabled:
            return 0
        try:
            payload = self.gw.fills_since(self._fill_cursor)
        except Exception:
            log.debug("fills_since failed", exc_info=True)
            return 0
        cursor = payload.get("cursor")
        if cursor is not None:
            try:
                self._fill_cursor = int(cursor)
            except (TypeError, ValueError):
                pass
        fills = payload.get("fills") or []
        n = 0
        ordered = sorted(
            (f for f in fills if isinstance(f, dict)),
            key=_fill_wall_ts,
        )
        for f in ordered:
            if not isinstance(f, dict):
                continue
            cli = str(f.get("cliOrdId") or f.get("cli_ord_id") or "")
            if not cli.startswith(CLI_PREFIX):
                continue
            sym = str(f.get("symbol") or "")
            side = str(f.get("side") or "")
            try:
                px = float(f.get("price") or 0)
            except (TypeError, ValueError):
                continue
            fid = str(f.get("fill_id") or f.get("fillId") or "")
            noted = self._note_fill(
                symbol=sym,
                side=side,
                price=px,
                fill_id=fid or None,
                source=str(f.get("fill_type") or "fills"),
                wall_ts=_fill_wall_ts(f) or None,
            )
            if noted:
                n += 1
                self._emit_fills_ch([f], src=str(f.get("fill_type") or "fills"))
        return n


    def _emit_fills_ch(self, fills: list[dict[str, Any]], *, src: str = "live") -> None:
        try:
            from kraken_mm.clickhouse import emit_fills, enrich_fill_row

            rows = [enrich_fill_row(f, src=src) for f in fills if isinstance(f, dict)]
            if rows:
                emit_fills(rows)
                if self._markout is not None:
                    try:
                        self._markout.schedule_fills(
                            rows,
                            mids_by_instrument=dict(self._last_mids),
                            live=live_orders_enabled(),
                        )
                    except Exception:
                        log.debug("markout schedule skipped", exc_info=True)
        except Exception:
            log.debug("clickhouse fill emit skipped", exc_info=True)

    def _mid_for_markout(self, instrument: str) -> float | None:
        name = str(instrument)
        mid = self._last_mids.get(name)
        if mid is not None and mid > 0:
            return float(mid)
        try:
            tickers = mid_source.resolve_tickers(
                [name], rest_tickers=self.gw.tickers
            )
        except Exception:
            return None
        row = tickers.get(name) if isinstance(tickers, dict) else None
        if not isinstance(row, dict):
            return None
        mid_v = float(row.get("mid") or 0)
        if mid_v > 0:
            return mid_v
        bid, ask = _bbo(row)
        if bid is not None and ask is not None and float(ask) > float(bid):
            return 0.5 * (float(bid) + float(ask))
        if bid is not None and float(bid) > 0:
            return float(bid)
        if ask is not None and float(ask) > 0:
            return float(ask)
        return None

    def _maybe_emit_account_ch(
        self,
        *,
        sizes: dict[str, float],
        pos_list: list[Any],
        open_orders_count: int,
        now_mono: float,
    ) -> None:
        try:
            from kraken_mm.clickhouse import (
                account_snapshot_from_margin,
                clickhouse_enabled,
                emit_legs,
                emit_snapshots,
                snapshot_interval_s,
            )

            if not clickhouse_enabled():
                return
            if self._ch_snapshot_mono > 0 and (now_mono - self._ch_snapshot_mono) < snapshot_interval_s():
                return
            try:
                margin = self.gw.flex_margin()
            except Exception:
                log.debug("flex_margin failed", exc_info=True)
                return
            equity = float(margin.get("portfolio_value") or 0.0)
            if self._equity_init is None and equity > 0:
                self._equity_init = equity
                log.info("pnl equity_init=%.4f", equity)
            day_key = ""
            day_open = None
            daily = None
            if self._day_open is not None and equity > 0:
                day_key, day_open, daily = self._day_open.update(equity)
            symbols = [s.symbol for s in self._selected]
            net = float(sum(sizes.get(n, 0.0) for n in symbols))
            row = account_snapshot_from_margin(
                margin,
                net_delta=net,
                equity_init=self._equity_init,
                daily_pnl=daily,
                day_open_equity=day_open,
                day_key=day_key,
                open_positions_count=len(pos_list or []),
                open_orders_count=int(open_orders_count),
                maker_fee_bps=float(self.cfg.maker_fee_bps),
                src="live" if not self.dry_run else "dry",
            )
            emit_snapshots([row])
            by_sym = {
                str(p.get("symbol") or ""): p
                for p in (pos_list or [])
                if isinstance(p, dict)
            }
            leg_rows: list[dict[str, Any]] = []
            for sym in symbols:
                p = by_sym.get(sym) or {}
                leg_rows.append(
                    {
                        "ts": time.time(),
                        "instrument": sym,
                        "underlying": "XBT",
                        "size": float(sizes.get(sym, 0.0)),
                        "entry_px": p.get("entryPrice") or p.get("price"),
                        "mark_px": p.get("mark_price"),
                        "leg_pnl_usd": p.get("pnl"),
                        "src": "live" if not self.dry_run else "dry",
                    }
                )
            if leg_rows:
                emit_legs(leg_rows)
            self._ch_snapshot_mono = now_mono
            log.info(
                "pnl equity=%.4f upl=%.4f session_pnl=%s daily_pnl=%s net_delta=%.6g pos=%d oo=%d",
                row["equity"],
                row["session_upl"],
                row.get("session_pnl"),
                row.get("daily_pnl"),
                net,
                len(pos_list or []),
                open_orders_count,
            )
        except Exception:
            log.debug("clickhouse account snapshot skipped", exc_info=True)

    def _last_error_text(self) -> str:
        """Operator-visible condition for the heartbeat row (Grafana ops board)."""
        if not self._flatten_blocked:
            return ""
        return " | ".join(
            block.summary() for _, block in sorted(self._flatten_blocked.items())
        )[:512]

    def _maybe_emit_heartbeat_ch(self, now_mono: float) -> None:
        if self._ch_hb_every_s <= 0:
            return
        if self._ch_hb_mono > 0 and (now_mono - self._ch_hb_mono) < self._ch_hb_every_s:
            return
        try:
            from kraken_mm.clickhouse import clickhouse_enabled, emit_heartbeat

            if not clickhouse_enabled():
                return
            health: dict[str, Any] = {}
            try:
                h = self.gw.health()
                if isinstance(h, dict):
                    health = h
            except Exception:
                log.debug("heartbeat health rpc failed", exc_info=True)
            shm_ok = bool(getattr(self._events, "shm_healthy", False))
            metrics = health.get("metrics") if isinstance(health.get("metrics"), dict) else {}
            ops = metrics.get("ops") if isinstance(metrics.get("ops"), dict) else {}
            send = ops.get("submit.futures.send_order") if isinstance(ops, dict) else None
            edit = ops.get("submit.futures.edit_order") if isinstance(ops, dict) else None
            emit_heartbeat(
                {
                    "ts": time.time(),
                    "impl": str(health.get("impl") or "cpp"),
                    "component": "mm",
                    "ok": health.get("ok"),
                    "connected": health.get("ok") or health.get("connected"),
                    "authed": 1 if (health.get("private_ws") or health.get("futures_private")) else 0,
                    "live_orders": 0 if self.dry_run else 1,
                    "shm_notify": shm_ok,
                    "use_prod": 1,
                    "uptime_s": health.get("uptime_s"),
                    "instruments": len(self._selected),
                    "last_error": self._last_error_text(),
                    "submit_send_p50_us": (send or {}).get("p50_us") if isinstance(send, dict) else None,
                    "submit_edit_p50_us": (edit or {}).get("p50_us") if isinstance(edit, dict) else None,
                    "ws_reconnect_total": health.get("ws_reconnect_total"),
                    "shm_notify_drop": health.get("shm_notify_drop"),
                    "src": "runner",
                }
            )
            self._ch_hb_mono = now_mono
        except Exception:
            log.debug("clickhouse heartbeat skipped", exc_info=True)

    def _emit_quote_ch(
        self,
        *,
        symbol: str,
        intent: Any,
        bid: float | None,
        ask: float | None,
        tick: float,
    ) -> None:
        try:
            from kraken_mm.clickhouse import emit_quotes, quote_book_metrics

            our_bid = float(intent.bids[0].price) if getattr(intent, "bids", None) else None
            our_ask = float(intent.asks[0].price) if getattr(intent, "asks", None) else None
            metrics = quote_book_metrics(
                touch_bid=float(bid) if bid else None,
                touch_ask=float(ask) if ask else None,
                our_bid=our_bid,
                our_ask=our_ask,
                tick=float(tick or 0),
            )
            mid = getattr(intent, "mid", None) or metrics.get("mid")
            emit_quotes(
                [
                    {
                        "ts": time.time(),
                        "instrument": symbol,
                        "mid": mid,
                        "bid_px": our_bid,
                        "ask_px": our_ask,
                        "bid_amt": float(intent.bids[0].size) if getattr(intent, "bids", None) else None,
                        "ask_amt": float(intent.asks[0].size) if getattr(intent, "asks", None) else None,
                        "n_bids": len(getattr(intent, "bids", None) or []),
                        "n_asks": len(getattr(intent, "asks", None) or []),
                        "reason": str(getattr(intent, "reason", "") or ""),
                        "half_bps": getattr(intent, "half_bps", None),
                        "book_spread_bps": getattr(intent, "book_spread_bps", None)
                        or metrics.get("book_spread_bps"),
                        "touch_bid": metrics.get("touch_bid"),
                        "touch_ask": metrics.get("touch_ask"),
                        "bid_dist_bps": metrics.get("bid_dist_bps"),
                        "ask_dist_bps": metrics.get("ask_dist_bps"),
                        "bid_mode": metrics.get("bid_mode"),
                        "ask_mode": metrics.get("ask_mode"),
                        "src": "live" if not self.dry_run else "dry",
                    }
                ]
            )
        except Exception:
            log.debug("clickhouse quote emit skipped", exc_info=True)

    def _poll_and_requote(self, *, reason: str = "idle") -> None:
        if self._stop:
            return
        if kill_switch_active():
            self._cancel_book_once("kill_switch")
            return

        self._apply_live_equity()
        self._ingest_fills()
        if self._liq is not None:
            try:
                self._liq.poll()
            except Exception:
                # Optional overlay: never abort the whole requote cycle.
                log.warning("liq_reversal poll failed", exc_info=True)

        symbols = [s.symbol for s in self._selected]
        tickers = mid_source.resolve_tickers(symbols, rest_tickers=self.gw.tickers)
        if not tickers:
            log.warning("tickers empty (shm+rest)")
            return
        for sym, row in tickers.items():
            if not isinstance(row, dict):
                continue
            mid_v = float(row.get("mid") or 0)
            if mid_v <= 0:
                bid, ask = _bbo(row)
                if bid is not None and ask is not None and float(ask) > float(bid):
                    mid_v = 0.5 * (float(bid) + float(ask))
            if mid_v > 0:
                self._last_mids[str(sym)] = mid_v
        try:
            pos_list = list(self.gw.open_positions() or [])
        except Exception:
            log.warning("open_positions failed", exc_info=True)
            pos_list = []

        sizes = futures_deltas(pos_list, names=symbols)
        spots = _spots_from_tickers(tickers, self._selected)
        soft, hard = self.cfg.soft_hard()

        try:
            all_oo = [o for o in (self.gw.open_orders() or []) if isinstance(o, dict)]
        except Exception:
            all_oo = []
        oo_by_sym: dict[str, list[dict[str, Any]]] = {}
        for o in all_oo:
            sym = str(o.get("symbol") or o.get("instrument") or "")
            if sym:
                oo_by_sym.setdefault(sym, []).append(o)

        self._shared_risk_pos = list(pos_list)
        self._shared_risk_oo = list(all_oo)
        self._shared_risk_tickers = dict(tickers) if isinstance(tickers, dict) else {}
        if self._shared_risk is not None:
            # Account-level risk needs BOTH underlyings' marks even when this
            # runner only quotes one sleeve — otherwise stale_mark latches.
            need = [s for s in ("PF_XBTUSD", "PF_ETHUSD") if s not in self._shared_risk_tickers]
            if need:
                try:
                    extra = self.gw.tickers(need) or {}
                    if isinstance(extra, dict):
                        self._shared_risk_tickers.update(extra)
                        for sym, row in extra.items():
                            if not isinstance(row, dict):
                                continue
                            mid_v = float(row.get("mid") or 0.0)
                            if mid_v <= 0.0:
                                bid = float(row.get("bid") or 0.0)
                                ask = float(row.get("ask") or 0.0)
                                if bid > 0.0 and ask > 0.0:
                                    mid_v = 0.5 * (bid + ask)
                            if mid_v > 0.0:
                                self._last_mids[str(sym)] = mid_v
                except Exception:
                    log.debug("shared_risk cross marks fetch failed", exc_info=True)
            try:
                margin = self.gw.flex_margin()
                self._shared_risk_margin = dict(margin) if isinstance(margin, dict) else None
            except Exception:
                log.debug("shared_risk flex_margin failed", exc_info=True)
            try:
                health = self.gw.health()
                self._shared_risk_connected = bool(
                    isinstance(health, dict) and health.get("ok", True)
                )
            except Exception:
                self._shared_risk_connected = False
            try:
                snap = self._shared_risk.refresh(
                    positions=self._shared_risk_pos,
                    open_orders=self._shared_risk_oo,
                    tickers=self._shared_risk_tickers,
                    margin=self._shared_risk_margin,
                    connected=self._shared_risk_connected,
                    last_mids=self._last_mids,
                )
                if self._apply_shared_risk_book_actions(
                    snap, sizes, soft=soft, hard=hard
                ):
                    return
            except Exception:
                log.exception("shared_risk refresh failed")

        if self._observe_gap_kill(sizes, soft=soft, hard=hard):
            return

        pair_ep = self._refresh_pair_residual_epoch()

        quoted = 0
        skipped = 0
        md_src = "rest"
        # Prefetch one PF wick per underlying; scale only onto that underlying's
        # dated FFs when their OHLC is thin.
        pf_wicks: dict[str, Any] = {}
        pf_ref_bps: dict[str, float] = {}
        pf_symbols = preferred_pf_symbols(self._selected)
        if wick_enabled() and int(getattr(self.cfg, "max_layers", 1) or 1) >= 2:
            for underlying, pf_symbol in pf_symbols.items():
                try:
                    pf_row = tickers.get(pf_symbol) if isinstance(tickers, dict) else None
                    pf_bid, pf_ask = _bbo(pf_row if isinstance(pf_row, dict) else None)
                    pf_mid = 0.0
                    if pf_bid and pf_ask:
                        pf_mid = 0.5 * (float(pf_bid) + float(pf_ask))
                    pf_candles = fetch_candles(pf_symbol)
                    pf_wick = compute_wick_levels(
                        pf_symbol, mid=pf_mid or 1.0, candles=pf_candles
                    )
                    if pf_wick is None:
                        continue
                    pf_wicks[underlying] = pf_wick
                    pf_ref_bps[underlying] = max(
                        float(pf_wick.upper_bps), float(pf_wick.lower_bps)
                    )
                    sig = (
                        pf_symbol,
                        round(pf_wick.high),
                        round(pf_wick.low),
                        round(pf_wick.upper_bps, 1),
                        round(pf_wick.lower_bps, 1),
                    )
                    last_logs = getattr(self, "_last_wick_logs", {})
                    if sig != last_logs.get(underlying):
                        last_logs[underlying] = sig
                        self._last_wick_logs = last_logs
                        log.info(
                            "wick_pf symbol=%s high=%.1f low=%.1f upper_bps=%.1f "
                            "lower_bps=%.1f range_bps=%.1f n=%d src=%s",
                            pf_symbol,
                            pf_wick.high,
                            pf_wick.low,
                            pf_wick.upper_bps,
                            pf_wick.lower_bps,
                            pf_wick.range_bps,
                            pf_wick.n_candles,
                            pf_wick.source,
                        )
                except Exception:
                    log.debug(
                        "wick prefetch failed symbol=%s", pf_symbol, exc_info=True
                    )

        for und, insts in group_by_underlying(self._selected).items():
            if self._stop:
                return
            names = [i.symbol for i in insts]
            net = float(sum(sizes.get(n, 0.0) for n in names))
            flip_block_side = None
            if self._flip_cooldown_s > 0.0:
                from kraken_mm.strategy.inventory_churn import (
                    FlipCooldownState,
                    active_flip_block_side,
                    update_flip_cooldown,
                )

                st = self._flip_state.get(und) or FlipCooldownState()
                st = update_flip_cooldown(
                    st,
                    net=net,
                    now=time.monotonic(),
                    cooldown_s=self._flip_cooldown_s,
                )
                self._flip_state[und] = st
                flip_block_side = active_flip_block_side(
                    st, now=time.monotonic()
                )
            degraded = False
            if hard > 0 and abs(net) >= hard:
                self._auto_flatten(
                    names,
                    {n: sizes.get(n, 0.0) for n in names},
                    reason="max_net_delta",
                    soft=soft if soft > 0 else soft_band_coin(hard),
                    hard=hard,
                    underlying=und,
                )
                block = self._flatten_blocked.get(und)
                if block is None:
                    continue
                # Flatten cannot make progress (untradeable dust or the reject
                # breaker). Keep working the position off with a reduce-only
                # correcting clip rather than holding over-band risk dark.
                degraded = True
                self._log_flatten_block(und, block)
            elif und in self._flatten_blocked:
                self._clear_flatten_block(und, f"net {net:.6g} back under hard {hard:.6g}")
                self._flatten_rejects.clear()

            spot = float(spots.get(und, 0.0))
            equity_coin = (self.cfg.equity_usd / spot) if spot > 0 else None
            n_inst = len(insts)
            liq_decision = None
            if self._liq is not None:
                mid_und: float | None = None
                pf = pf_symbols.get(und)
                if pf and pf in self._last_mids and self._last_mids[pf] > 0:
                    mid_und = float(self._last_mids[pf])
                elif spot > 0:
                    mid_und = float(spot)
                try:
                    liq_decision = self._liq.evaluate(
                        und, now=time.time(), mid=mid_und
                    )
                    self._liq.maybe_log(und, liq_decision)
                except Exception:
                    log.warning(
                        "liq_reversal evaluate failed und=%s", und, exc_info=True
                    )
                    liq_decision = None

            for inst in insts:
                if self._stop:
                    return
                meta = self._meta.get(inst.symbol, inst)
                raw_row = tickers.get(inst.symbol)
                bid, ask = _bbo(raw_row if isinstance(raw_row, dict) else None)
                mid_gate = 0.0
                if isinstance(raw_row, dict):
                    mid_gate = float(raw_row.get("mid") or 0.0)
                    if mid_gate <= 0 and bid and ask:
                        mid_gate = 0.5 * (float(bid) + float(ask))
                    src = str(raw_row.get("source") or "")
                    if src.startswith("gateway"):
                        md_src = "shm"
                    elif src.startswith("rest"):
                        md_src = "rest"
                # LIVE: never place/edit on stale or cross-check-failed SHM mids.
                if not self.dry_run:
                    mid_ok, mid_reason = mid_source.mid_usable_for_live(
                        raw_row if isinstance(raw_row, dict) else None
                    )
                    if not mid_ok:
                        skipped += 1
                        log.warning(
                            "skip %s mid_freshness=%s mid=%s wake=%s live=%s",
                            inst.symbol,
                            mid_reason,
                            mid_gate or None,
                            reason,
                            True,
                        )
                        continue
                if not self._events.should_requote(inst.symbol, mid_gate, reason):
                    skipped += 1
                    continue
                self._events.set_inflight(inst.symbol, True)
                try:
                    # Join *external* touch: ticker BBO includes our clips, so
                    # once alone at best we would otherwise stay inside forever.
                    ticker_bid, ticker_ask = bid, ask
                    bid, ask, bbo_note = join_touch_bbo(
                        inst.symbol,
                        bid=bid,
                        ask=ask,
                        resting=oo_by_sym.get(inst.symbol, []),
                        tick=float(meta.tick_size),
                    )
                    if bbo_note.startswith("external") and (
                        (ticker_ask is not None and ask is not None and abs(float(ask) - float(ticker_ask)) > 0.5)
                        or (ticker_bid is not None and bid is not None and abs(float(bid) - float(ticker_bid)) > 0.5)
                    ):
                        log.info(
                            "join_touch_external symbol=%s ticker=%s/%s join=%s/%s note=%s",
                            inst.symbol,
                            ticker_bid,
                            ticker_ask,
                            bid,
                            ask,
                            bbo_note,
                        )
                    stink_bid = stink_ask = None
                    if (
                        wick_enabled()
                        and int(getattr(self.cfg, "max_layers", 1) or 1) >= 2
                        and mid_gate > 0
                    ):
                        try:
                            local = compute_wick_levels(
                                inst.symbol,
                                mid=float(mid_gate),
                                candles=fetch_candles(inst.symbol),
                                ref_bps_mid=pf_ref_bps.get(und),
                            )
                            # Prefer PF absolute high/low on PF itself.
                            if (
                                inst.symbol == pf_symbols.get(und)
                                and und in pf_wicks
                            ):
                                local = pf_wicks[und]
                            sb, sa = attach_stink_prices(
                                mid=float(mid_gate),
                                l0_bid=float(bid) if bid else None,
                                l0_ask=float(ask) if ask else None,
                                wick=local,
                                tick=float(meta.tick_size),
                            )
                            stink_bid, stink_ask = sb, sa
                        except Exception:
                            log.debug(
                                "wick levels failed symbol=%s",
                                inst.symbol,
                                exc_info=True,
                            )
                    if self._toxic_inv.config.enabled and mid_gate > 0:
                        prev_mid = self._toxic_last_mid.get(inst.symbol)
                        soft_abs = getattr(self.cfg, "soft_net_delta_coin", None)
                        if soft_abs is not None:
                            soft_coin = max(0.0, float(soft_abs))
                        else:
                            soft_coin = soft_band_coin(
                                float(self.cfg.max_net_delta_coin),
                                frac=float(self.cfg.soft_net_delta_frac),
                            )
                        ret_bps = 0.0
                        if prev_mid and prev_mid > 0:
                            ret_bps = (float(mid_gate) - prev_mid) / prev_mid * 1e4
                        self._toxic_inv.on_bar(
                            ret_bps=ret_bps,
                            inv_prog=inventory_soft_progress(net, soft_coin),
                        )
                        # Adverse markout vs last fill when mid moved against it.
                        lf = self._last_fill.get(inst.symbol)
                        if lf is not None and lf.price > 0:
                            if lf.side == "buy":
                                mo = (float(mid_gate) - lf.price) / lf.price * 1e4
                            else:
                                mo = (lf.price - float(mid_gate)) / lf.price * 1e4
                            if mo < -abs(self._toxic_inv.config.adverse_markout_bps):
                                self._toxic_inv.on_fill(
                                    side=lf.side,
                                    notional=lf.price,
                                    markout_bps=mo,
                                )
                        self._toxic_last_mid[inst.symbol] = float(mid_gate)
                    cfg0 = self.engine.config
                    boost = (
                        consumer_early_soft_boost(pair_ep, und)
                        if pair_ep is not None
                        else 0.0
                    )
                    if boost > 0.0:
                        self.engine.config = with_early_soft_boost(cfg0, boost)
                    try:
                        intent = self.engine.compute_quotes(
                            meta,
                            bid=bid,
                            ask=ask,
                            spot=spot,
                            position_size=sizes.get(inst.symbol, 0.0),
                            n_instruments=n_inst,
                            portfolio_net_delta=net,
                            equity_coin=equity_coin,
                            stink_bid_px=stink_bid,
                            stink_ask_px=stink_ask,
                            degrade_hard_band=degraded,
                            toxic_active=self._toxic_inv.active,
                        )
                    finally:
                        if boost > 0.0:
                            self.engine.config = cfg0
                    if pair_ep is not None:
                        intent = self._apply_pair_residual_overlay(
                            intent, underlying=und, ep=pair_ep
                        )
                    if liq_decision is not None and self._liq is not None:
                        try:
                            intent, liq_note = self._liq.apply_intent(
                                intent, liq_decision
                            )
                            if liq_note:
                                log.info(
                                    "liq_reversal apply symbol=%s und=%s "
                                    "regime=%s note=%s",
                                    inst.symbol,
                                    und,
                                    liq_decision.regime,
                                    liq_note,
                                )
                        except Exception:
                            log.warning(
                                "liq_reversal apply failed symbol=%s und=%s",
                                inst.symbol,
                                und,
                                exc_info=True,
                            )
                    if self._vol_regime and mid_gate and float(mid_gate) > 0:
                        try:
                            trk = self._vol_trk.get(inst.symbol)
                            if trk is None:
                                trk = TrailingVol()
                                self._vol_trk[inst.symbol] = trk
                            now_vol = time.time()
                            trk.push(now_vol, float(mid_gate))
                            sigma = trk.sigma_bps_per_sqrt_min()
                            intent, vmeta = apply_vol_regime_width(
                                intent,
                                sigma=sigma,
                                mid=float(mid_gate),
                                tick=float(meta.tick_size),
                            )
                            widened = int(vmeta.get("vol_widen", 0) or 0) > 0
                            if widened:
                                log.info(
                                    "vol_regime widen symbol=%s sigma=%.3f "
                                    "ratio=%.3f ref=%.2f hi=%.2f lo=%.2f "
                                    "widen_n=%s reason=%s",
                                    inst.symbol,
                                    float(vmeta.get("sigma_bps", 0.0) or 0.0),
                                    float(vmeta.get("vol_ratio", 0.0) or 0.0),
                                    vol_ref_bps(),
                                    vol_regime_hi(),
                                    vol_regime_lo(),
                                    int(vmeta.get("vol_widen", 0) or 0),
                                    intent.reason,
                                )
                            elif (
                                now_vol - self._vol_log_mono >= self._vol_quiet_s
                            ):
                                self._vol_log_mono = now_vol
                                log.info(
                                    "vol_regime status symbol=%s sigma=%s "
                                    "ratio=%s ref=%.2f hi=%.2f lo=%.2f",
                                    inst.symbol,
                                    (
                                        f"{float(vmeta['sigma_bps']):.3f}"
                                        if "sigma_bps" in vmeta
                                        else "warmup"
                                    ),
                                    (
                                        f"{float(vmeta['vol_ratio']):.3f}"
                                        if "vol_ratio" in vmeta
                                        else "n/a"
                                    ),
                                    vol_ref_bps(),
                                    vol_regime_hi(),
                                    vol_regime_lo(),
                                )
                        except Exception:
                            log.warning(
                                "vol_regime apply failed symbol=%s",
                                inst.symbol,
                                exc_info=True,
                            )
                    if flip_block_side:
                        from kraken_mm.strategy.inventory_churn import apply_flip_block

                        intent = apply_flip_block(intent, flip_block_side)
                    if self._clip_pace_cfg.enabled and mid_gate and float(mid_gate) > 0:
                        intent, pace_note = apply_clip_pace(
                            intent,
                            self._clip_pace_state,
                            cfg=self._clip_pace_cfg,
                            mid=float(mid_gate),
                            tick=float(meta.tick_size),
                            clip_coin=float(self.cfg.clip_coin),
                            now=time.time(),
                        )
                        if pace_note:
                            log.info(
                                "clip_pace symbol=%s mid=%.4f %s reason=%s",
                                inst.symbol,
                                float(mid_gate),
                                pace_note,
                                intent.reason,
                            )
                    if degraded:
                        # Over the hard band the only admissible order is one
                        # that provably reduces exposure.
                        intent.bids = [ly for ly in intent.bids if ly.reduce_only]
                        intent.asks = [ly for ly in intent.asks if ly.reduce_only]
                        if not intent.bids and not intent.asks:
                            intent.no_trade = True
                            intent.cancel_instrument = True
                    if intent.flatten_required or intent.cancel_all:
                        self._cancel_book_once(intent.reason or "flatten_required")
                        continue
                    if intent.cancel_instrument or intent.no_trade:
                        if intent.cancel_instrument:
                            self._cancel_instrument(inst.symbol)
                        log.info(
                            "requote %s bids=0 asks=0 mid=%s reason=%s wake=%s live=%s",
                            inst.symbol,
                            intent.mid,
                            intent.reason,
                            reason,
                            not self.dry_run,
                        )
                        self._emit_quote_ch(
                            symbol=inst.symbol,
                            intent=intent,
                            bid=bid,
                            ask=ask,
                            tick=float(meta.tick_size),
                        )
                        if intent.mid and float(intent.mid) > 0:
                            self._events.mark_quoted(inst.symbol, float(intent.mid))
                        continue

                    resting = oo_by_sym.get(inst.symbol, [])
                    buys = [o for o in resting if _order_side(o) == "buy"]
                    sells = [o for o in resting if _order_side(o) == "sell"]
                    buys.sort(key=_order_price, reverse=True)
                    sells.sort(key=_order_price)

                    self._reconcile_side(
                        name=inst.symbol,
                        side="buy",
                        desired=list(intent.bids),
                        resting=buys,
                        tick=meta.tick_size,
                        size_decimals=meta.size_decimals,
                        bid=bid,
                        ask=ask,
                        source=intent.reason or "quote",
                    )
                    self._reconcile_side(
                        name=inst.symbol,
                        side="sell",
                        desired=list(intent.asks),
                        resting=sells,
                        tick=meta.tick_size,
                        size_decimals=meta.size_decimals,
                        bid=bid,
                        ask=ask,
                        source=intent.reason or "quote",
                    )
                    quoted += 1
                    if intent.mid and float(intent.mid) > 0:
                        self._events.mark_quoted(inst.symbol, float(intent.mid))
                    row_src = (
                        (raw_row or {}).get("source", md_src)
                        if isinstance(raw_row, dict)
                        else md_src
                    )
                    log.info(
                        "requote %s bids=%d asks=%d mid=%s reason=%s band=%s "
                        "model=%s half_bps=%s skew_bps=%s book_bps=%s "
                        "bid_bps=[%s] ask_bps=[%s] bid_ro=%s ask_ro=%s "
                        "wake=%s md=%s live=%s",
                        inst.symbol,
                        len(intent.bids),
                        len(intent.asks),
                        intent.mid,
                        intent.reason,
                        intent.band,
                        intent.quote_model or getattr(self.cfg, "quote_model", "join_as"),
                        f"{intent.half_bps:.2f}" if intent.half_bps is not None else "n/a",
                        f"{intent.skew_bps:.2f}" if intent.skew_bps is not None else "n/a",
                        f"{intent.book_spread_bps:.2f}"
                        if intent.book_spread_bps is not None
                        else "n/a",
                        _layer_dist_bps(list(intent.bids), intent.mid),
                        _layer_dist_bps(list(intent.asks), intent.mid),
                        any(bool(getattr(x, "reduce_only", False)) for x in intent.bids),
                        any(bool(getattr(x, "reduce_only", False)) for x in intent.asks),
                        reason,
                        row_src,
                        not self.dry_run,
                    )
                    self._emit_quote_ch(
                        symbol=inst.symbol,
                        intent=intent,
                        bid=bid,
                        ask=ask,
                        tick=float(meta.tick_size),
                    )
                finally:
                    if self._events.reconcile_inflight.get(inst.symbol):
                        self._events.reconcile_inflight[inst.symbol] = False

        nets = {
            und: round(sum(sizes.get(i.symbol, 0.0) for i in insts), 8)
            for und, insts in group_by_underlying(self._selected).items()
        }
        log.info(
            "book nets=%s quoted=%d/%d skip=%d wake=%s md=%s dry=%s",
            nets,
            quoted,
            len(self._selected),
            skipped,
            reason,
            md_src,
            self.dry_run,
        )
        now_m = time.monotonic()
        self._maybe_emit_account_ch(
            sizes=sizes,
            pos_list=pos_list,
            open_orders_count=len(all_oo),
            now_mono=now_m,
        )
        self._maybe_emit_heartbeat_ch(now_m)

    def run(self) -> None:
        t0 = time.monotonic()
        self._selected = self._select_portfolio()
        self._meta = {s.symbol: s for s in self._selected}
        symbols = [s.symbol for s in self._selected]
        self._apply_live_equity(force=True)

        shm_notify = False
        shm_md = False
        try:
            from kraken_mm import shm_binder

            shm_notify = bool(shm_binder.open_notify_client())
            shm_md = bool(shm_binder.open_md_client()) if mid_source.md_via_gateway() else False
        except Exception:
            log.debug("shm attach skipped", exc_info=True)

        if self._liq is not None:
            self._liq.start()

        # Skip historical fills_since catchup on attach. Replaying the full
        # private_ws buffer arms antifarm + ClickHouse/markout per fill and can
        # block the first requote for many minutes (0 resting quotes).
        try:
            health = self.gw.health()
            pw = health.get("private_ws") if isinstance(health, dict) else None
            fc = (pw or {}).get("fill_cursor") if isinstance(pw, dict) else None
            if fc is not None:
                self._fill_cursor = int(fc)
                log.info(
                    "fill_cursor seeded from gateway health cursor=%d "
                    "(skip historical catchup)",
                    self._fill_cursor,
                )
        except Exception:
            log.debug("fill_cursor seed skipped", exc_info=True)

        eq_sz = self._live_equity.current() if self._live_equity is not None else None
        log.info(
            "kraken-mm starting live_orders=%s dry_run=%s gateway=%s symbols=%s "
            "quote_model=%s fee_floor_bps=%.2f antifarm=%s cooldown_s=%.1f "
            "min_edge_bps=%.2f ban_ticks=%d max_layers=%d layer_offset_bps=%s "
            "min_layer_sep_bps=%.1f l0_inv_widen_bps=%.1f early_soft_frac=%.2f "
            "max_same_side_non_ro=%d equity_usd=%.2f max_net=%.6g clip=%.6g "
            "equity_mode=%s sleeve_usd=%.2f clip_usd=%.2f hard_usd=%.2f mid=%.2f "
            "poll_s=%.3f shm_notify=%s shm_md=%s requote_min_ms=%.0f max_idle_s=%.2f "
            "liq_reversal=%s liq_src=%s vol_regime=%s "
            "vol_ref=%.2f vol_hi=%.2f vol_lo=%.2f pair_residual=%s clip_pace=%s",
            live_orders_enabled(),
            self.dry_run,
            self.gw.url,
            symbols,
            getattr(self.cfg, "quote_model", "join_as"),
            float(self.cfg.fee_floor_bps()),
            self._antifarm.enabled,
            self._antifarm.cooldown_s,
            self._antifarm.min_edge_bps,
            self._antifarm.ban_ticks,
            int(getattr(self.cfg, "max_layers", 1)),
            list(getattr(self.cfg, "layer_offset_bps", ()) or ()),
            float(getattr(self.cfg, "min_layer_sep_bps", 0.0) or 0.0),
            float(getattr(self.cfg, "l0_inv_widen_bps", 0.0) or 0.0),
            float(getattr(self.cfg, "early_soft_frac", 0.0) or 0.0),
            int(getattr(self.cfg, "max_same_side_non_ro", 0) or 0),
            float(self.cfg.equity_usd),
            float(self.cfg.max_net_delta_coin),
            float(self.cfg.clip_coin),
            getattr(eq_sz, "mode", "off") if eq_sz is not None else "off",
            float(getattr(eq_sz, "sleeve_usd", 0.0) or 0.0) if eq_sz else 0.0,
            float(getattr(eq_sz, "clip_usd", 0.0) or 0.0) if eq_sz else 0.0,
            float(getattr(eq_sz, "hard_net_usd", 0.0) or 0.0) if eq_sz else 0.0,
            float(getattr(eq_sz, "mid", 0.0) or 0.0) if eq_sz else 0.0,
            float(self._poll_s),
            shm_notify,
            shm_md,
            float(self._events.config.requote_min_ms),
            float(self._events.config.max_idle_s),
            int(self._liq is not None),
            getattr(self._liq, "source", "off") if self._liq else "off",
            int(self._vol_regime),
            vol_ref_bps() if self._vol_regime else 0.0,
            vol_regime_hi() if self._vol_regime else 0.0,
            vol_regime_lo() if self._vol_regime else 0.0,
            int(self._pair_residual),
            int(self._clip_pace_cfg.enabled),
        )
        if not self.dry_run:
            log.warning("KRAKEN_MM_LIVE_ORDERS=1 — real futures OE enabled")

        health = self.gw.wait_healthy(
            require_deadman=False,
            require_fut_ws=not self.dry_run,
        )
        if not self.dry_run and not (health.get("ok") or health.get("connected")):
            raise RuntimeError("refusing LIVE_ORDERS=1: gateway health not ok")

        if not self.dry_run:
            mid_source.assert_mids_fresh_for_live(
                symbols, rest_tickers=self.gw.tickers
            )

        if self._arm_deadman and self._deadman_s > 0:
            try:
                arm = self.gw.arm_deadman(self._deadman_s)
                log.info("deadman arm timeout_s=%d result=%s", self._deadman_s, arm)
            except Exception:
                if not self.dry_run:
                    raise
                log.warning("deadman arm failed (dry continues)", exc_info=True)

        self._refresh_meta(symbols)

        if markout_log_enabled():
            try:
                self._markout = MarkoutLogger(mid_provider=self._mid_for_markout)
                self._markout.start()
                log.info(
                    "markout logger on live_orders=%s horizons default 1/5/30s",
                    int(live_orders_enabled()),
                )
            except Exception as exc:
                log.warning("markout logger start failed: %s", exc)
                self._markout = None

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)

        def _on_signal(signum: int, _frame: Any) -> None:
            self.stop()
            log.info("stop requested signal=%s mutations_disabled=1", signum)

        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
        try:
            while not self._stop:
                if self.run_seconds is not None and (time.monotonic() - t0) >= self.run_seconds:
                    log.info("run_seconds=%.1f elapsed — stopping", self.run_seconds)
                    break
                try:
                    wake = self._events.wait_events()
                    if self._stop:
                        break
                    self._wake_reason = wake
                    self._poll_and_requote(reason=wake)
                except Exception:
                    log.exception("poll/requote cycle failed")
                # Idle sleep only when SHM wake path is unhealthy (REST fallback pace).
                if not self._events.shm_healthy and self._poll_s > 0:
                    end = time.monotonic() + self._poll_s
                    while not self._stop and time.monotonic() < end:
                        time.sleep(min(0.1, max(0.0, end - time.monotonic())))
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)
            self.stop()
            log.info("mutation path quiesced; starting final cancel_all")
            self._cancel_on_stop()
            try:
                from kraken_mm import shm_binder

                shm_binder.close_notify_client()
                shm_binder.close_md_client()
            except Exception:
                pass
            if self._liq is not None:
                try:
                    self._liq.stop()
                except Exception:
                    pass
            try:
                self.gw.close()
            except Exception:
                pass
            log.info("kraken-mm stopped dry=%s", self.dry_run)


def run_live(
    cfg: MmConfig | None = None,
    *,
    gateway: GatewayClient | None = None,
    run_seconds: float | None = None,
    dry_run: bool | None = None,
) -> None:
    """Entry used by ``python -m kraken_mm --live`` (and default non-sim path)."""
    MarketMakerRunner(
        gateway=gateway,
        cfg=cfg,
        run_seconds=run_seconds,
        dry_run=dry_run,
    ).run()


__all__ = [
    "MarketMakerRunner",
    "layer_within_tick",
    "live_orders_enabled",
    "preferred_pf_symbols",
    "run_live",
    "_post_only_safe",
    "_edit_status",
]
