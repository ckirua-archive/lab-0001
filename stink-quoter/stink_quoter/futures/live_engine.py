"""Live PF_ stink engine: long / short / both (max 1 global).

Flow/LVN uses the same spot-trade proxy as research (documented). Exits:
trail +8/−4 bps else 30m (long via exit_logic; short via exit_short).

Entry pack (2026-08-13 live): sell_flow_arm off, profile_min_depth=0.012,
profile_max_depth=0.03. Optional fee-hurdle cleaner via entry_size_mult.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Literal

import numpy as np

from stink_quoter.data import Trades
from stink_quoter.live.engine import vol5_lb48_lvn_params
from stink_quoter.live.market import RollingMarket, TickerSnap, live_exit_ohlc
from stink_quoter.strategy.bars import build_info_bars
from stink_quoter.strategy.exit_logic import (
    ExitBook,
    evaluate_exit_with_fill,
    exit_gross_meets_min,
    init_exit_book,
)
from stink_quoter.strategy.multipair import scaled_profile_bin_size, scaled_volume_v
from stink_quoter.strategy.profile import compute_profile_limits
from stink_quoter.strategy.sizing import compute_size, open_book_risk_usd
from stink_quoter.strategy.sim import (
    DenseBars,
    _compute_features,
    _minutes_to_bars,
    _placement_is_profile,
    dd_ok,
    sell_flow_ok,
    vol_ok,
)
from stink_quoter.strategy.stink import StinkParams

from .exit_short import evaluate_short_exit, init_short_exit_book
from .stop_loss import StopLossPolicy, current_rv_ratio
from .profile_short import compute_short_profile_limits
from .rest import FutInstrumentMeta, round_fut_price, round_fut_size
from .sim import _compute_short_features, completed_arm_context_features, short_armed

log = logging.getLogger("stink_quoter.futures.live_engine")

SideMode = Literal["long_only", "short_only", "both"]

DEFAULT_LIVE_PF: tuple[str, ...] = (
    "PF_XBTUSD",
    "PF_ETHUSD",
    "PF_SOLUSD",
    "PF_XRPUSD",
    "PF_ADAUSD",
    "PF_LINKUSD",
    # Graduated from expanded research LOO (2026-08-08)
    "PF_ZECUSD",
    "PF_TAOUSD",
    "PF_SUIUSD",
    "PF_HYPEUSD",
)


@dataclass(slots=True)
class FuturesExecPolicy:
    """Paper/live-capable execution knobs (defaults preserve current live).

    Wired into ``FuturesLiveEngine.decide`` / close hooks. All zeros = no-op
    (live deploy unchanged). Research defaults for paper soak live in sim;
    promote only after dual-clear gate.

    ``rearm_cooldown_s_after_trail`` blocks re-arm on a pair after *any* exit
    (trail / sl / timeout) via ``last_exit_ts`` — name kept for env compat.
    ``min_hold_s`` suppresses trail/SL/timeout evaluation until fill age exceeds
    the hold (prevents same-poll trail arm on stale bid/ask extremes).
    """

    rearm_cooldown_s_after_trail: float = 0.0
    min_rearm_gap_s: float = 0.0
    min_hold_s: float = 0.0
    exit_trail_arm_delay_s: float = 60.0
    arm_cancel_mid_walk_bps: float = 0.0
    arm_cancel_adverse_bps: float = 0.0


@dataclass(slots=True)
class FutDesiredOrder:
    pair: str
    side: str  # buy | sell (entry)
    depth: float
    limit: float
    size: float
    ref: float
    risk_usd: float
    sizing: str
    mid: float = float("nan")


@dataclass(slots=True)
class FutLivePosition:
    pair: str
    side: str  # long | short
    fill_ts: float
    fill_px: float
    size: float
    depth: float
    exit_ts: float
    exit_ts_orig: float = 0.0
    trail_arm_eligible_ts: float = 0.0
    exit_px: float = float("nan")
    exit_reason: str = ""
    pnl_usd: float = 0.0
    open: bool = True
    entry_order_id: str = ""
    exit_order_id: str = ""
    exit_book: ExitBook | None = None
    orig_size: float = 0.0
    pending_exit_reason: str = ""
    entry_fee: float | None = None
    exit_fee: float | None = None
    entry_fill_type: str = ""
    exit_fill_type: str = ""
    entry_cli_ord_id: str = ""
    exit_cli_ord_id: str = ""
    funding_usd: float = 0.0
    # Exit fee resolve: keep open while waiting for exchange fee_paid.
    pending_exit_px: float = float("nan")
    exit_resolve_cycles: int = 0
    # Entry arm → fill telemetry (persisted across restart).
    arm_ts: float = 0.0
    limit_px: float = float("nan")
    mid_at_arm: float = float("nan")
    depth_at_arm: float = float("nan")
    # Exit arm → fill (set when reduce-only exit is sent).
    exit_arm_ts: float = 0.0
    exit_mid_at_arm: float = float("nan")
    # Maker-first exit state machine (live_broker).
    exit_maker_oid: str = ""
    exit_maker_cli: str = ""
    exit_maker_deadline: float = 0.0
    exit_maker_limit_px: float = float("nan")
    exit_maker_mid_at_place: float = float("nan")
    exit_force_market: bool = False
    # Hard stop frozen at fill (None = use global params.stop_loss or off).
    stop_loss_frac: float | None = None


def _opt_finite(x: float | None) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return v


def _time_to_fill_s(arm_ts: float, fill_ts: float) -> float | None:
    if arm_ts <= 0 or fill_ts < arm_ts:
        return None
    if not np.isfinite(arm_ts) or not np.isfinite(fill_ts):
        return None
    return float(fill_ts - arm_ts)


def approx_roundtrip_fees(entry_px: float, exit_px: float, qty: float) -> float:
    """Maker entry + taker exit fee approx (~2+5 bps on both notionals)."""
    return (0.0002 + 0.0005) * (float(entry_px) * qty + float(exit_px) * qty) / 2.0 * 2


def net_pnl_usd(
    *,
    side: str,
    entry_px: float,
    exit_px: float,
    qty: float,
    entry_fee: float | None = None,
    exit_fee: float | None = None,
    funding_usd: float = 0.0,
    fee_source: str | None = None,
) -> tuple[float, float, str]:
    """Return (net_pnl, gross_pnl, fee_source).

    When both exchange fees are known → ``exchange_fees`` (or ``fee_source`` override).
    Otherwise maker+taker approx; pass ``fee_source="approx_timeout"`` after a
    resolve wait that never saw exchange fees.
    """
    if side == "long":
        gross = (float(exit_px) - float(entry_px)) * float(qty)
    else:
        gross = (float(entry_px) - float(exit_px)) * float(qty)
    if entry_fee is not None and exit_fee is not None:
        net = gross - abs(float(entry_fee)) - abs(float(exit_fee)) - abs(float(funding_usd))
        return float(net), float(gross), str(fee_source or "exchange_fees")
    fees = approx_roundtrip_fees(entry_px, exit_px, qty)
    net = gross - fees - abs(float(funding_usd))
    return float(net), float(gross), str(fee_source or "approx_maker_taker")


@dataclass
class FutEngineState:
    params: StinkParams
    mode: str
    positions: list[FutLivePosition] = field(default_factory=list)
    realized_pnl: float = 0.0
    day_pnl: float = 0.0
    day_key: str = ""
    n_cycles: int = 0
    last_decisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Per-pair exit clocks for exec policy (unix seconds).
    last_exit_ts: dict[str, float] = field(default_factory=dict)
    last_trail_exit_ts: dict[str, float] = field(default_factory=dict)
    # Last closed pair (blocks same winner re-arm until cooldown elapses).
    last_exit_pair: str = ""

    @property
    def open_positions(self) -> list[FutLivePosition]:
        return [p for p in self.positions if p.open]

    def summary(self) -> dict[str, Any]:
        return {
            "cycles": self.n_cycles,
            "mode": self.mode,
            "open_pos": len(self.open_positions),
            "realized_pnl": self.realized_pnl,
            "day_pnl": self.day_pnl,
        }


def futures_live_params(*, equity_usd: float = 100.0) -> StinkParams:
    """Risk-capped params for ~$100 flex collateral (research vol5_lb48_lvn).

    Hard stop: ``stop_loss=None`` (trail +30m timeout only). Sizing still uses
    ``risk_stop_frac`` (1%) for position budget math. Enable vol-scaled hard
    stops via ``STINK_FUTURES_STOP_LOSS=vol`` in live_runner — never a uniform
    fixed 1% on all PF_ names (HYPE-style alts need wider or no hard stop).
    """
    eq = float(equity_usd)
    p = vol5_lb48_lvn_params(equity_usd=eq)
    return p.with_updates(
        equity_usd=eq,
        # ~0.4x vs equity; hard cap $40 for calm quoting on the 10-name book
        max_notional=min(40.0, eq * 0.4),
        max_loss_usd=1.0,
        max_open_risk=eq,
        max_positions=1,
        # Drop BTC-ish base qty cap; PF sizes are coin units across majors.
        max_base_qty=None,
        # Live promote 2026-08-10: exit timeout 15m → 30m (trail +8/−4 unchanged).
        exit_horizon_m=30,
        # Trail gross floor: block fee-eating mkt exits (wired in exit_short / exit_logic).
        exit_min_gross_bps=8.0,
        # Live promote 2026-08-13: entry pack (flow_off + min_depth=0.012).
        sell_flow_arm=False,
        profile_min_depth=0.012,
        profile_max_depth=0.03,
    )


class FuturesLiveEngine:
    def __init__(
        self,
        params: StinkParams,
        pairs: list[str],
        *,
        mode: SideMode = "both",
        meta: dict[str, FutInstrumentMeta] | None = None,
        btc_ref: str = "PF_XBTUSD",
        exec_policy: FuturesExecPolicy | None = None,
        entry_size_mult: Callable[[dict[str, Any]], float] | None = None,
        stop_loss_policy: StopLossPolicy | None = None,
    ) -> None:
        params.validate()
        self.params = params
        self.pairs = list(pairs)
        self.mode = mode
        self.meta = meta or {}
        self.btc_ref = btc_ref if btc_ref in pairs else pairs[0]
        self.exec_policy = exec_policy or FuturesExecPolicy()
        self.entry_size_mult = entry_size_mult
        self.stop_loss_policy = stop_loss_policy or StopLossPolicy()
        self.markets: dict[str, RollingMarket] = {p: RollingMarket(pair=p) for p in pairs}
        self.state = FutEngineState(params=params, mode=mode)
        self._long_cache: dict[str, float] = {}
        self._short_cache: dict[str, float] = {}
        self._cache_ts: dict[str, int] = {}
        self._hurdle_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    def _entry_multiplier(self, **context: Any) -> float:
        """Apply the same causal entry callback accepted by the simulator.

        Pass through the full ``completed_arm_context_features`` dict (flow /
        us_hour / dd / rv_ratio / …). Stripping to a subset silently defaults
        fee-hurdle features and diverges from shadow / research scores.
        """
        if self.entry_size_mult is None:
            return 1.0
        try:
            mult = float(self.entry_size_mult(dict(context)))
        except Exception:
            log.exception(
                "entry size filter failed pair=%s side=%s",
                context.get("pair"),
                context.get("side"),
            )
            return 0.0
        if not np.isfinite(mult) or mult < 0.0:
            return 0.0
        return mult

    def pair_rearm_blocked(self, pair: str, *, now: float) -> bool:
        """True if cooldown / don't-chase blocks a new arm on ``pair``."""
        pol = self.exec_policy
        t0 = self.state.last_exit_ts.get(pair)
        if t0 is None:
            return False
        elapsed = float(now) - float(t0)
        block_s = max(float(pol.min_rearm_gap_s), float(pol.rearm_cooldown_s_after_trail))
        if block_s > 0.0 and elapsed < block_s:
            return True
        return False

    def same_winner_rearm_blocked(self, pair: str, *, now: float) -> bool:
        """True when ``pair`` was just exited and is still the signal winner."""
        if not pair or pair != self.state.last_exit_pair:
            return False
        return self.pair_rearm_blocked(pair, now=now)

    def mid_walk_cancel_resting(
        self,
        *,
        side: str,
        mid_at_arm: float,
        mid_now: float,
    ) -> bool:
        """True if resting entry should cancel (mid walked into quote)."""
        thr = float(self.exec_policy.arm_cancel_mid_walk_bps)
        if thr <= 0.0 or not (np.isfinite(mid_at_arm) and mid_at_arm > 0 and np.isfinite(mid_now)):
            return False
        from .sim import mid_walk_into_quote_bps

        side_l = "long" if side in ("long", "buy") else "short"
        return mid_walk_into_quote_bps(side_l, float(mid_at_arm), float(mid_now)) >= thr

    def market(self, pair: str) -> RollingMarket:
        return self.markets[pair]

    def open_position_for(self, pair: str) -> FutLivePosition | None:
        for pos in self.state.open_positions:
            if pos.pair == pair:
                return pos
        return None

    def register_fill(
        self,
        pair: str,
        *,
        side: str,
        fill_px: float,
        size: float,
        depth: float,
        now: float | None = None,
        entry_order_id: str = "",
        ref: float | None = None,
        entry_fee: float | None = None,
        entry_fill_type: str = "",
        entry_cli_ord_id: str = "",
        arm_ts: float | None = None,
        limit_px: float | None = None,
        mid_at_arm: float | None = None,
        depth_at_arm: float | None = None,
        rv_ratio: float | None = None,
    ) -> FutLivePosition:
        now = float(now if now is not None else time.time())
        side_l = "long" if side in ("long", "buy") else "short"
        ref_v = float(ref) if ref is not None and np.isfinite(ref) else float("nan")
        if rv_ratio is None or not np.isfinite(rv_ratio):
            rv_ratio = current_rv_ratio(self, pair)
        stop_frac = self.stop_loss_policy.resolve_at_fill(
            pair,
            rv_ratio=float(rv_ratio),
            params=self.params,
        )
        if side_l == "long":
            book = init_exit_book(self.params, fill_px=float(fill_px), ref_high=ref_v)
        else:
            book = init_short_exit_book(self.params, fill_px=float(fill_px), ref_low=ref_v)
        depth_v = float(depth)
        arm_depth = (
            float(depth_at_arm)
            if depth_at_arm is not None and np.isfinite(float(depth_at_arm))
            else depth_v
        )
        pos = FutLivePosition(
            pair=pair,
            side=side_l,
            fill_ts=now,
            fill_px=float(fill_px),
            size=float(size),
            depth=depth_v,
            exit_ts=now + self.params.exit_horizon_m * 60.0,
            exit_ts_orig=now + self.params.exit_horizon_m * 60.0,
            entry_order_id=entry_order_id,
            exit_book=book,
            orig_size=float(size),
            entry_fee=float(entry_fee) if entry_fee is not None else None,
            entry_fill_type=str(entry_fill_type or ""),
            entry_cli_ord_id=str(entry_cli_ord_id or ""),
            arm_ts=float(arm_ts) if arm_ts is not None and float(arm_ts) > 0 else 0.0,
            limit_px=(
                float(limit_px)
                if limit_px is not None and np.isfinite(float(limit_px))
                else float("nan")
            ),
            mid_at_arm=(
                float(mid_at_arm)
                if mid_at_arm is not None and np.isfinite(float(mid_at_arm))
                else float("nan")
            ),
            depth_at_arm=arm_depth,
            stop_loss_frac=stop_frac,
        )
        delay = float(self.exec_policy.exit_trail_arm_delay_s)
        pos.trail_arm_eligible_ts = now if delay <= 0.0 else now + delay
        self.state.positions.append(pos)
        ttf = _time_to_fill_s(pos.arm_ts, pos.fill_ts)
        log.info(
            "FILL side=%s pair=%s px=%.6g size=%.8g depth=%.4f oid=%s fee=%s type=%s "
            "ttf=%s stop_loss=%s rv_ratio=%.3f",
            side_l,
            pair,
            fill_px,
            size,
            depth,
            entry_order_id or "-",
            f"{entry_fee:.8g}" if entry_fee is not None else "-",
            entry_fill_type or "-",
            f"{ttf:.3f}" if ttf is not None else "-",
            f"{stop_frac:.4f}" if stop_frac is not None else "off",
            float(rv_ratio),
        )
        return pos

    def close_position(
        self,
        pos: FutLivePosition,
        px: float,
        reason: str,
        *,
        now: float | None = None,
        exit_order_id: str = "",
        exit_fee: float | None = None,
        exit_fill_type: str = "",
        exit_cli_ord_id: str = "",
        fee_source: str | None = None,
    ) -> dict[str, Any]:
        now = float(now if now is not None else time.time())
        qty = float(pos.size)
        if qty <= 0:
            return {}
        if exit_fee is not None:
            pos.exit_fee = float(exit_fee)
        if exit_fill_type:
            pos.exit_fill_type = str(exit_fill_type)
        if exit_cli_ord_id:
            pos.exit_cli_ord_id = str(exit_cli_ord_id)
        pnl, gross, fee_src = net_pnl_usd(
            side=pos.side,
            entry_px=pos.fill_px,
            exit_px=float(px),
            qty=qty,
            entry_fee=pos.entry_fee,
            exit_fee=pos.exit_fee,
            funding_usd=pos.funding_usd,
            fee_source=fee_source,
        )
        pos.size = 0.0
        pos.open = False
        pos.exit_px = float(px)
        pos.exit_reason = reason
        pos.pnl_usd = float(pnl)
        pos.exit_order_id = exit_order_id or pos.exit_order_id
        self.state.realized_pnl += float(pnl)
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if self.state.day_key != day:
            self.state.day_key = day
            self.state.day_pnl = 0.0
        self.state.day_pnl += float(pnl)
        self.state.last_exit_ts[pos.pair] = float(now)
        self.state.last_exit_pair = str(pos.pair)
        if "trail" in str(reason).lower():
            self.state.last_trail_exit_ts[pos.pair] = float(now)
        entry_ttf = _time_to_fill_s(pos.arm_ts, pos.fill_ts)
        exit_ttf = _time_to_fill_s(pos.exit_arm_ts, now)
        log.info(
            "EXIT side=%s pair=%s reason=%s fill=%.6g exit=%.6g gross=%.4f pnl=%.4f "
            "fees=%s/%s src=%s ttf=%s exit_ttf=%s",
            pos.side,
            pos.pair,
            reason,
            pos.fill_px,
            px,
            gross,
            pnl,
            f"{pos.entry_fee:.8g}" if pos.entry_fee is not None else "-",
            f"{pos.exit_fee:.8g}" if pos.exit_fee is not None else "-",
            fee_src,
            f"{entry_ttf:.3f}" if entry_ttf is not None else "-",
            f"{exit_ttf:.3f}" if exit_ttf is not None else "-",
        )
        return {
            "pair": pos.pair,
            "side": pos.side,
            "entry_px": pos.fill_px,
            "exit_px": float(px),
            "size": qty,
            "entry_fee": pos.entry_fee,
            "exit_fee": pos.exit_fee,
            "funding_usd": float(pos.funding_usd),
            "entry_fill_type": pos.entry_fill_type,
            "exit_fill_type": pos.exit_fill_type,
            "gross_pnl": gross,
            "net_pnl": pnl,
            "fee_source": fee_src,
            "entry_order_id": pos.entry_order_id,
            "exit_order_id": pos.exit_order_id,
            "entry_cli_ord_id": pos.entry_cli_ord_id,
            "exit_cli_ord_id": pos.exit_cli_ord_id,
            "entry_ts": pos.fill_ts,
            "exit_ts": now,
            "reason": reason,
            "arm_ts": _opt_finite(pos.arm_ts) if pos.arm_ts > 0 else None,
            "limit_px": _opt_finite(pos.limit_px),
            "mid_at_arm": _opt_finite(pos.mid_at_arm),
            "depth_at_arm": _opt_finite(pos.depth_at_arm),
            "time_to_fill_s": entry_ttf,
            "exit_arm_ts": _opt_finite(pos.exit_arm_ts) if pos.exit_arm_ts > 0 else None,
            "exit_mid_at_arm": _opt_finite(pos.exit_mid_at_arm),
            "exit_time_to_fill_s": exit_ttf,
        }

    def check_exits(
        self, tickers: dict[str, TickerSnap], *, now: float
    ) -> list[FutLivePosition]:
        due: list[FutLivePosition] = []
        p = self.params
        min_hold = float(self.exec_policy.min_hold_s)
        horizon_s = float(p.exit_horizon_m) * 60.0
        defer_cap_s = horizon_s + 1800.0  # +30m beyond nominal horizon
        for pos in list(self.state.open_positions):
            # Already sent reduce-only exit; wait for fee resolve / fill drain.
            if pos.exit_order_id or pos.exit_cli_ord_id or pos.exit_maker_oid:
                continue
            if min_hold > 0.0 and (float(now) - float(pos.fill_ts)) < min_hold:
                continue
            ticker = tickers.get(pos.pair)
            if ticker is None:
                continue
            hi, lo, cl = live_exit_ohlc(ticker)
            if not (np.isfinite(hi) and np.isfinite(lo) and np.isfinite(cl)):
                continue
            book = pos.exit_book or ExitBook(peak_px=pos.fill_px)
            timed_out = now >= pos.exit_ts
            trail_arm_eligible = float(now) >= float(pos.trail_arm_eligible_ts)
            sl_frac = pos.stop_loss_frac
            kw = dict(
                trail_arm_eligible=trail_arm_eligible,
                block_trail_fire_same_eval=True,
            )
            if pos.side == "long":
                slices = evaluate_exit_with_fill(
                    p,
                    book,
                    fill_px=pos.fill_px,
                    high=hi,
                    low=lo,
                    close=cl,
                    timed_out=timed_out,
                    stop_loss_frac=sl_frac,
                    **kw,
                )
            else:
                slices = evaluate_short_exit(
                    p,
                    book,
                    fill_px=pos.fill_px,
                    high=hi,
                    low=lo,
                    close=cl,
                    timed_out=timed_out,
                    stop_loss_frac=sl_frac,
                    **kw,
                )
            pos.exit_book = book
            if timed_out and not slices:
                max_exit = float(pos.fill_ts) + defer_cap_s
                bump = 60.0
                if float(pos.exit_ts) + bump <= max_exit:
                    pos.exit_ts = float(pos.exit_ts) + bump
                    log.info(
                        "exit_deferred fee_hurdle pair=%s side=%s exit_ts=%.0f gross_at_close=%.2fbps",
                        pos.pair,
                        pos.side,
                        pos.exit_ts,
                        (cl - pos.fill_px) / pos.fill_px * 1e4
                        if pos.side == "long"
                        else (pos.fill_px - cl) / pos.fill_px * 1e4,
                    )
                continue
            if slices:
                pos.pending_exit_reason = slices[0].reason
                due.append(pos)
        return due

    def _trades(self, market: RollingMarket) -> Trades:
        ticks = market.trades
        if not ticks:
            return Trades(
                pair=market.pair,
                ts=np.empty(0, dtype=np.float64),
                price=np.empty(0, dtype=np.float64),
                volume=np.empty(0, dtype=np.float64),
                side=np.empty(0, dtype=object),
            )
        return Trades(
            pair=market.pair,
            ts=np.asarray([t.ts for t in ticks], dtype=np.float64),
            price=np.asarray([t.price for t in ticks], dtype=np.float64),
            volume=np.asarray([t.volume for t in ticks], dtype=np.float64),
            side=np.asarray([t.side for t in ticks], dtype=object),
        )

    def _profile_limits(
        self, pair: str, market: RollingMarket, bars: DenseBars, feat_long: Any, feat_short: Any
    ) -> tuple[float, float]:
        p = self.params
        last_ts = int(bars.ts[-1])
        if self._cache_ts.get(pair) == last_ts:
            return float(self._long_cache.get(pair, float("nan"))), float(
                self._short_cache.get(pair, float("nan"))
            )
        btc_m = self.markets.get(self.btc_ref)
        btc_mid = float(btc_m.bars[-1].close) if btc_m and btc_m.bars else float(bars.close[-1])
        pair_mid = float(bars.close[-1])
        bin_sz = scaled_profile_bin_size(pair_mid=pair_mid, btc_mid=btc_mid)
        vol_v = scaled_volume_v(pair_mid=pair_mid, btc_mid=btc_mid, base_v=float(p.volume_v))
        tr = self._trades(market)
        long_lim = short_lim = float("nan")
        if len(tr) >= 50 and _placement_is_profile(p):
            info = build_info_bars(tr, kind=p.info_bar_kind, tick_n=p.tick_n, volume_v=vol_v)
            longs = compute_profile_limits(
                info,
                bars.ts,
                bars.close,
                feat_long.ref_high,
                mode=p.placement_mode,
                lookback_bars=p.profile_lookback_bars,
                bin_size=bin_sz,
                bin_mode=p.profile_bin_mode,
                min_depth=p.profile_min_depth,
                max_depth=p.profile_max_depth,
            )
            shorts = compute_short_profile_limits(
                info,
                bars.ts,
                bars.close,
                feat_short.ref_low,
                mode=p.placement_mode,
                lookback_bars=p.profile_lookback_bars,
                bin_size=bin_sz,
                bin_mode=p.profile_bin_mode,
                min_depth=p.profile_min_depth,
                max_depth=p.profile_max_depth,
            )
            if len(longs):
                long_lim = float(longs[-1])
            if len(shorts):
                short_lim = float(shorts[-1])
        self._long_cache[pair] = long_lim
        self._short_cache[pair] = short_lim
        self._cache_ts[pair] = last_ts
        return long_lim, short_lim

    def decide(self, tickers: dict[str, TickerSnap], *, now: float | None = None) -> list[FutDesiredOrder]:
        now = float(now if now is not None else time.time())
        self.state.n_cycles += 1
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if self.state.day_key != day:
            self.state.day_key = day
            self.state.day_pnl = 0.0

        desired: list[FutDesiredOrder] = []
        p = self.params
        self._hurdle_by_key.clear()
        if len(self.state.open_positions) >= p.max_positions:
            return desired

        open_risk = open_book_risk_usd(
            [(pos.size, pos.fill_px) for pos in self.state.open_positions], p
        )
        n_open = len(self.state.open_positions)
        mode = self.mode
        candidates: list[tuple[float, FutDesiredOrder]] = []

        for pair in self.pairs:
            market = self.markets[pair]
            ticker = tickers.get(pair)
            decision: dict[str, Any] = {"pair": pair, "armed": False, "gates": {}, "orders": []}
            if ticker is None:
                self.state.last_decisions[pair] = decision
                continue
            if self.pair_rearm_blocked(pair, now=now):
                decision["gates"]["rearm_cooldown"] = False
                self.state.last_decisions[pair] = decision
                continue
            arr = market.to_arrays()
            n = len(arr["ts"])
            if n < _minutes_to_bars(p.warmup_m, 1):
                decision["gates"]["warmup"] = False
                self.state.last_decisions[pair] = decision
                continue
            bars = DenseBars(
                pair=pair,
                ts=arr["ts"],
                open=arr["open"],
                high=arr["high"],
                low=arr["low"],
                close=arr["close"],
                volume=arr["volume"],
                sell_vol=arr["sell_vol"],
                buy_vol=arr["buy_vol"],
                bar_minutes=1,
            )
            feat_long = _compute_features(bars, p)
            feat_short = _compute_short_features(bars, p)
            cleaner_state = SimpleNamespace(
                pair=pair,
                bars=bars,
                feat_long=feat_long,
                feat_short=feat_short,
            )
            i = n - 1
            mid = float(ticker.mid) if ticker.mid > 0 else float(bars.close[i])
            hour = int(feat_long.hours[i])
            rv_i = float(feat_long.rv[i]) if np.isfinite(feat_long.rv[i]) else float("nan")
            meta = self.meta.get(pair)

            long_lim, short_lim = self._profile_limits(pair, market, bars, feat_long, feat_short)

            if mode in ("long_only", "both"):
                g_vol = vol_ok(i, feat_long, p)
                g_dd = dd_ok(i, float(bars.close[i]), feat_long, p)
                g_sell = sell_flow_ok(i, feat_long, p) if p.sell_flow_arm else True
                decision["gates"]["long"] = {"vol": g_vol, "dd": g_dd, "sell_flow": g_sell}
                if g_vol and g_dd and g_sell:
                    ref = float(feat_long.ref_high[i])
                    limit = long_lim if np.isfinite(long_lim) else (
                        ref * (1.0 - float(p.depths[0])) if np.isfinite(ref) else float("nan")
                    )
                    if np.isfinite(limit) and np.isfinite(ref) and ref > 0 and limit < mid:
                        if meta:
                            limit = round_fut_price(limit, meta.tick_size)
                        depth = (ref - limit) / ref
                        dec = compute_size(
                            p,
                            limit_px=limit,
                            mid_px=mid,
                            depth=depth,
                            size_fraction=1.0,
                            hour=hour,
                            rv=rv_i,
                            rv_thr=float(feat_long.rv_thr),
                            n_open=n_open,
                            open_risk_usd=open_risk,
                        )
                        cleaner_ctx = completed_arm_context_features(
                            cleaner_state,
                            side="long",
                            j=i,
                            depth=depth,
                        )
                        mult = self._entry_multiplier(**cleaner_ctx)
                        size = dec.size * mult
                        if meta and size > 0:
                            size = round_fut_size(size, meta.size_decimals)
                        hurdle_meta = self._hurdle_meta()
                        self._hurdle_by_key[(pair, "buy")] = {
                            "size_mult": mult,
                            **hurdle_meta,
                        }
                        if size > 0 and (p.max_notional is None or size * limit <= p.max_notional + 1e-9):
                            od = FutDesiredOrder(
                                pair=pair,
                                side="buy",
                                depth=float(depth),
                                limit=float(limit),
                                size=float(size),
                                ref=ref,
                                risk_usd=float(dec.risk_usd),
                                sizing=dec.mode,
                                mid=float(mid),
                            )
                            candidates.append((depth, od))
                            decision["orders"].append(
                                {
                                    "side": "buy",
                                    "limit": limit,
                                    "size": size,
                                    "size_mult": mult,
                                    **hurdle_meta,
                                }
                            )
                            decision["armed"] = True
                        elif mult <= 0.0:
                            decision["fee_hurdle"] = {"size_mult": mult, **hurdle_meta}

            if mode in ("short_only", "both"):
                ok_short = short_armed(i, feat_short, p, close=float(bars.close[i]))
                decision["gates"]["short"] = {"armed": ok_short}
                if ok_short:
                    ref_l = float(feat_short.ref_low[i])
                    limit = short_lim if np.isfinite(short_lim) else (
                        ref_l * (1.0 + float(p.depths[0])) if np.isfinite(ref_l) else float("nan")
                    )
                    if np.isfinite(limit) and np.isfinite(ref_l) and ref_l > 0 and limit > mid:
                        if meta:
                            limit = round_fut_price(limit, meta.tick_size)
                        depth = (limit - ref_l) / ref_l
                        dec = compute_size(
                            p,
                            limit_px=limit,
                            mid_px=mid,
                            depth=depth,
                            size_fraction=1.0,
                            hour=hour,
                            rv=rv_i,
                            rv_thr=float(feat_long.rv_thr),
                            n_open=n_open,
                            open_risk_usd=open_risk,
                        )
                        cleaner_ctx = completed_arm_context_features(
                            cleaner_state,
                            side="short",
                            j=i,
                            depth=depth,
                        )
                        mult = self._entry_multiplier(**cleaner_ctx)
                        size = dec.size * mult
                        if meta and size > 0:
                            size = round_fut_size(size, meta.size_decimals)
                        hurdle_meta = self._hurdle_meta()
                        self._hurdle_by_key[(pair, "sell")] = {
                            "size_mult": mult,
                            **hurdle_meta,
                        }
                        if size > 0 and (p.max_notional is None or size * limit <= p.max_notional + 1e-9):
                            od = FutDesiredOrder(
                                pair=pair,
                                side="sell",
                                depth=float(depth),
                                limit=float(limit),
                                size=float(size),
                                ref=ref_l,
                                risk_usd=float(dec.risk_usd),
                                sizing=dec.mode,
                                mid=float(mid),
                            )
                            candidates.append((depth, od))
                            decision["orders"].append(
                                {
                                    "side": "sell",
                                    "limit": limit,
                                    "size": size,
                                    "size_mult": mult,
                                    **hurdle_meta,
                                }
                            )
                            decision["armed"] = True
                        elif mult <= 0.0:
                            decision["fee_hurdle"] = {"size_mult": mult, **hurdle_meta}

            self.state.last_decisions[pair] = decision

        # Deepest dislocation first; one resting entry (max_positions=1 → at most one order)
        candidates.sort(key=lambda x: (-x[0], 0 if x[1].side == "buy" else 1, x[1].pair))
        if candidates:
            winner = candidates[0][1]
            if self.same_winner_rearm_blocked(winner.pair, now=now):
                log.info(
                    "skip arm pair=%s — same winner re-arm blocked (last_exit %.0fs ago)",
                    winner.pair,
                    float(now) - float(self.state.last_exit_ts.get(winner.pair, now)),
                )
            else:
                desired.append(winner)
        if desired:
            od = desired[0]
            hm = self._hurdle_by_key.get((od.pair, od.side), {})
            if hm.get("fee_action") is not None:
                log.info(
                    "ARM side=%s pair=%s limit=%.6g size=%.8g depth=%.4f "
                    "fee_score=%s fee_action=%s size_mult=%s reason=%s",
                    od.side,
                    od.pair,
                    od.limit,
                    od.size,
                    od.depth,
                    hm.get("fee_score"),
                    hm.get("fee_action"),
                    hm.get("fee_size_mult", hm.get("size_mult")),
                    hm.get("fee_reason"),
                )
            else:
                log.info(
                    "ARM side=%s pair=%s limit=%.6g size=%.8g depth=%.4f",
                    od.side,
                    od.pair,
                    od.limit,
                    od.size,
                    od.depth,
                )
        return desired

    def _hurdle_meta(self) -> dict[str, Any]:
        gate = self.entry_size_mult
        last = getattr(gate, "last", None) if gate is not None else None
        if last is None:
            return {}
        score = getattr(last, "predicted_edge_bps", None)
        return {
            "fee_score": (
                f"{float(score):.3f}" if score is not None and np.isfinite(float(score)) else None
            ),
            "fee_action": getattr(last, "action", None),
            "fee_size_mult": getattr(last, "size_mult", None),
            "fee_reason": getattr(last, "reason", None),
        }


__all__ = [
    "DEFAULT_LIVE_PF",
    "FutDesiredOrder",
    "FutLivePosition",
    "FuturesExecPolicy",
    "FuturesLiveEngine",
    "approx_roundtrip_fees",
    "futures_live_params",
    "net_pnl_usd",
]
