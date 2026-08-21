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
from typing import Any

from kraken_mm.config import MmConfig
from kraken_mm.event_loop import MmEventLoop, MmEventLoopConfig
from kraken_mm.gateway.client import GatewayClient, live_orders_enabled
from kraken_mm import mid_source
from kraken_mm.live_equity import (
    LiveEquityTracker,
    live_equity_enabled,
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
from kraken_mm.strategy.instruments import InstrumentSpec, group_by_underlying
from kraken_mm.strategy.portfolio import (
    futures_deltas,
    hedge_side,
    select_portfolio,
    soft_band_coin,
    target_flatten_sizes,
)
from kraken_mm.strategy.risk import FlattenConfig, kill_switch_active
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

    def stop(self) -> None:
        self._stop = True
        self._events.request_stop()
        if self._markout is not None:
            try:
                self._markout.stop()
            except Exception:
                pass

    def _apply_live_equity(self, *, force: bool = False) -> None:
        """Refresh clip/net/pos/equity from flex portfolio_value when enabled."""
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
        margin = None
        try:
            margin = self.gw.flex_margin()
        except Exception:
            log.warning("live_equity flex_margin failed", exc_info=True)
        sizing = tracker.refresh(margin, now_mono=now_mono, force=force)
        if (
            abs(float(self.cfg.equity_usd) - sizing.equity_usd) < 1e-9
            and abs(float(self.cfg.clip_coin) - sizing.clip_coin) < 1e-15
            and abs(float(self.cfg.max_net_delta_coin) - sizing.max_net_delta_coin) < 1e-15
            and abs(float(self.cfg.max_position_coin) - sizing.max_position_coin) < 1e-15
        ):
            return
        self.cfg = replace(
            self.cfg,
            equity_usd=float(sizing.equity_usd),
            clip_coin=float(sizing.clip_coin),
            max_net_delta_coin=float(sizing.max_net_delta_coin),
            max_position_coin=float(sizing.max_position_coin),
        )
        self.engine.config = _engine_cfg(self.cfg)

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
            if self.dry_run:
                log.info("cancel_all on stop skipped dry_run=1")
            else:
                result = self.gw.cancel_all_orders()
                log.info("cancel_all on stop: %s", result)
            if self._arm_deadman:
                try:
                    self.gw.disarm_deadman()
                except Exception:
                    log.debug("disarm_deadman on stop failed", exc_info=True)
        except Exception:
            log.warning("cancel_all on stop failed", exc_info=True)

    def _cancel_book_once(self, reason: str) -> None:
        now = time.monotonic()
        if (
            reason == self._book_cancel_reason
            and (now - self._book_cancel_mono) < self._book_cancel_cooldown_s
        ):
            return
        self._book_cancel_mono = now
        self._book_cancel_reason = reason
        if self.dry_run:
            log.warning("cancel_all once reason=%s dry_run=1", reason)
            return
        try:
            result = self.gw.cancel_all_orders()
            log.warning("cancel_all once reason=%s result=%s", reason, result)
        except Exception:
            log.warning("cancel_all failed reason=%s", reason, exc_info=True)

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
        targets = target_flatten_sizes(
            names,
            sizes,
            target_abs_net=soft * 0.5,
            min_clip=self.cfg.clip_coin,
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
            try:
                res = self._send(
                    symbol=name,
                    side=side,
                    size=size,
                    price=None,
                    order_type="mkt",
                    reduce_only=True,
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
    ) -> bool:
        """Record a maker/taker fill for antifarm (our kmm clips only)."""
        if not self._antifarm.enabled:
            return False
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
        if not self._antifarm.enabled:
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

        log.info(
            "kraken-mm starting live_orders=%s dry_run=%s gateway=%s symbols=%s "
            "quote_model=%s fee_floor_bps=%.2f antifarm=%s cooldown_s=%.1f "
            "min_edge_bps=%.2f ban_ticks=%d max_layers=%d layer_offset_bps=%s "
            "min_layer_sep_bps=%.1f l0_inv_widen_bps=%.1f early_soft_frac=%.2f "
            "max_same_side_non_ro=%d equity_usd=%.2f max_net=%.6g clip=%.6g "
            "poll_s=%.3f shm_notify=%s shm_md=%s requote_min_ms=%.0f max_idle_s=%.2f",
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
            float(self._poll_s),
            shm_notify,
            shm_md,
            float(self._events.config.requote_min_ms),
            float(self._events.config.max_idle_s),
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
