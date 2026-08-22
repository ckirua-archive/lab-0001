"""Multipair paper/live decision engine with shared inventory + profile placement."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stink_quoter.data import Trades
from stink_quoter.strategy.bars import build_info_bars
from stink_quoter.strategy.multipair import (
    DEFAULT_PAIRS,
    multipair_paper_params,
    scaled_profile_bin_size,
    scaled_volume_v,
)
from stink_quoter.strategy.exit_logic import (
    ExitBook,
    evaluate_exit_with_fill,
    init_exit_book,
    needs_hvn_levels,
)
from stink_quoter.strategy.profile import compute_hvn_levels, compute_profile_limits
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

from .exchange import PairMeta, clamp_to_exchange_mins, round_price
from .market import RollingMarket, TickerSnap, TradeTick, live_exit_ohlc

log = logging.getLogger("stink_quoter.live.engine")


def vol5_lb48_lvn_params(*, equity_usd: float | None = None) -> StinkParams:
    """Research promote candidate: volume bars V=5 (USD-scaled), lb=48, lvn.

    Exit: trail after +20 bps by 10 bps (else timeout) with min 18 bps gross
    at trail stop so mkt exits clear round-trip fees. Was +12/−6 / min 8
    (fee-killed trails) and earlier +8/−4 (too tight live).
    """
    p = multipair_paper_params(equity_usd=equity_usd)
    return p.with_updates(
        placement_mode="lvn",
        info_bar_kind="volume",
        tick_n=200,
        volume_v=5.0,
        profile_lookback_bars=48,
        profile_bin_mode="fixed",
        profile_bin_size=50.0,
        profile_min_depth=0.01,
        profile_max_depth=0.03,
        max_positions=1,
        exit_mode="trail",
        exit_horizon_m=15,
        exit_trail_activate_bps=20.0,
        exit_trail_bps=10.0,
        exit_min_gross_bps=18.0,
        take_profit=None,
        stop_loss=None,
    )


@dataclass(slots=True)
class LiveExecPolicy:
    """Spot live execution knobs (mirrors futures ``FuturesExecPolicy`` subset)."""

    min_hold_s: float = 0.0
    exit_trail_arm_delay_s: float = 60.0


@dataclass(slots=True)
class DesiredOrder:
    pair: str
    depth: float
    limit: float
    size: float
    ref_high: float
    risk_usd: float
    sizing: str
    bumped_min: bool = False


@dataclass(slots=True)
class LivePosition:
    pair: str
    fill_ts: float
    fill_px: float
    size: float
    depth: float
    exit_ts: float
    exit_px: float = float("nan")
    exit_reason: str = ""
    pnl_usd: float = 0.0
    pnl_bps: float = 0.0
    open: bool = True
    entry_txid: str = ""
    exit_txid: str = ""
    exit_book: ExitBook | None = None
    orig_size: float = 0.0
    ref_high_at_fill: float = float("nan")
    pending_exit_frac: float = 1.0  # size fraction requested on last due signal
    pending_exit_reason: str = ""
    trail_arm_eligible_ts: float = 0.0
    # Maker-first exit (live broker).
    exit_maker_txid: str = ""
    exit_maker_deadline: float = 0.0
    exit_maker_limit_px: float = float("nan")
    exit_maker_mid_at_place: float = float("nan")
    exit_arm_ts: float = 0.0


@dataclass
class MultipairState:
    params: StinkParams
    positions: list[LivePosition] = field(default_factory=list)
    realized_pnl: float = 0.0
    day_pnl: float = 0.0
    day_key: str = ""
    n_cycles: int = 0
    last_decisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    skip_pairs: dict[str, str] = field(default_factory=dict)

    @property
    def open_positions(self) -> list[LivePosition]:
        return [p for p in self.positions if p.open]

    def summary(self) -> dict[str, Any]:
        closed = [p for p in self.positions if not p.open]
        wins = sum(1 for p in closed if p.pnl_usd > 0)
        return {
            "cycles": self.n_cycles,
            "open_pos": len(self.open_positions),
            "fills": len(closed) + len(self.open_positions),
            "closed": len(closed),
            "wins": wins,
            "realized_pnl": self.realized_pnl,
            "day_pnl": self.day_pnl,
            "pairs": list(self.last_decisions.keys()),
            "placement": self.params.placement_mode,
        }


class MultipairEngine:
    """Shared-inventory multipair stink engine (paper fills or live desired book)."""

    def __init__(
        self,
        params: StinkParams,
        pairs: list[str],
        *,
        pair_meta: dict[str, PairMeta] | None = None,
        fee_bps: float | None = None,
        btc_ref_pair: str = "XBTUSDC",
        exec_policy: LiveExecPolicy | None = None,
    ) -> None:
        params.validate()
        self.params = params
        self.pairs = list(pairs)
        self.pair_meta = pair_meta or {}
        self.fee = (fee_bps if fee_bps is not None else params.fee_bps) * 1e-4
        self.btc_ref_pair = btc_ref_pair if btc_ref_pair in pairs else pairs[0]
        self.exec_policy = exec_policy or LiveExecPolicy()
        self.markets: dict[str, RollingMarket] = {p: RollingMarket(pair=p) for p in pairs}
        self.state = MultipairState(params=params)
        self._profile_cache: dict[str, float] = {}  # pair → last limit
        self._profile_cache_ts: dict[str, int] = {}

    def market(self, pair: str) -> RollingMarket:
        return self.markets[pair]

    def open_position_for(self, pair: str) -> LivePosition | None:
        for pos in self.state.open_positions:
            if pos.pair == pair:
                return pos
        return None

    def register_fill(
        self,
        pair: str,
        *,
        fill_px: float,
        size: float,
        depth: float,
        now: float | None = None,
        entry_txid: str = "",
        ref_high: float | None = None,
        exit_ts: float | None = None,
        exit_book: ExitBook | None = None,
    ) -> LivePosition:
        """Register inventory from **actual filled** base qty (not desired size)."""
        now = float(now if now is not None else time.time())
        size = float(size)
        if size <= 0:
            raise ValueError("register_fill requires positive filled size")
        existing = self.open_position_for(pair)
        if existing is not None and (
            not entry_txid or existing.entry_txid == entry_txid or not existing.entry_txid
        ):
            return self.resize_inventory(
                existing, filled_qty=size, avg_px=float(fill_px), entry_txid=entry_txid
            )
        ref = float(ref_high) if ref_high is not None and np.isfinite(ref_high) else float("nan")
        hvn_row = self._hvn_levels_row(pair) if needs_hvn_levels(self.params) else None
        book = exit_book or init_exit_book(
            self.params,
            fill_px=float(fill_px),
            ref_high=ref,
            hvn_levels_row=hvn_row,
        )
        pos = LivePosition(
            pair=pair,
            fill_ts=now,
            fill_px=float(fill_px),
            size=size,
            depth=float(depth),
            exit_ts=float(exit_ts) if exit_ts is not None else now + self.params.exit_horizon_m * 60.0,
            entry_txid=entry_txid,
            exit_book=book,
            orig_size=size,
            ref_high_at_fill=ref,
        )
        delay = float(self.exec_policy.exit_trail_arm_delay_s)
        pos.trail_arm_eligible_ts = now if delay <= 0.0 else now + delay
        self.state.positions.append(pos)
        log.info(
            "FILL pair=%s px=%.6g size=%.8g depth=%.4f tp=%.6g mode=%s txid=%s",
            pair,
            fill_px,
            size,
            depth,
            book.tp_px if np.isfinite(book.tp_px) else float("nan"),
            self.params.exit_mode,
            entry_txid or "-",
        )
        return pos

    def resize_inventory(
        self,
        pos: LivePosition,
        *,
        filled_qty: float,
        avg_px: float,
        entry_txid: str = "",
    ) -> LivePosition:
        """Set open size / avg from exchange cumulative ``vol_exec`` / ``avg_price``."""
        prev = float(pos.size)
        pos.size = float(filled_qty)
        if float(avg_px) > 0:
            pos.fill_px = float(avg_px)
        if entry_txid:
            pos.entry_txid = entry_txid
        if pos.size > float(pos.orig_size):
            pos.orig_size = float(pos.size)
        log.info(
            "RESIZE pair=%s filled=%.8g→%.8g avg=%.6g txid=%s",
            pos.pair,
            prev,
            pos.size,
            pos.fill_px,
            pos.entry_txid or "-",
        )
        return pos

    def close_position(
        self,
        pos: LivePosition,
        px: float,
        reason: str,
        *,
        now: float | None = None,
        exit_txid: str = "",
        size: float | None = None,
    ) -> None:
        """Fully or partially close ``pos``. Partial keeps the remainder open."""
        now = float(now if now is not None else time.time())
        qty = float(size) if size is not None else float(pos.size)
        qty = min(qty, float(pos.size))
        if qty <= 0:
            return
        notional_in = pos.fill_px * qty
        notional_out = px * qty
        pnl = (px - pos.fill_px) * qty - self.fee * (notional_in + notional_out)
        pos.size = float(pos.size) - qty
        self.state.realized_pnl += float(pnl)
        self._bump_day(float(pnl), now)
        log.info(
            "EXIT pair=%s reason=%s fill=%.6g exit=%.6g qty=%.8g rem=%.8g pnl_usd=%.4f",
            pos.pair,
            reason,
            pos.fill_px,
            px,
            qty,
            pos.size,
            pnl,
        )
        if pos.size <= 1e-16:
            pos.size = 0.0
            pos.exit_px = float(px)
            pos.exit_reason = reason
            pos.pnl_usd = float(pnl)  # last slice; cumulative is in realized
            pos.pnl_bps = float(pnl / max(notional_in, 1e-12) * 1e4)
            pos.open = False
            pos.exit_txid = exit_txid
        else:
            # Keep open; annotate last partial reason for ops.
            pos.pending_exit_reason = reason
            if exit_txid:
                pos.exit_txid = exit_txid

    def _bump_day(self, pnl: float, now: float) -> None:
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if self.state.day_key != day:
            self.state.day_key = day
            self.state.day_pnl = 0.0
        self.state.day_pnl += float(pnl)

    def paper_fill_orders(
        self,
        desired: list[DesiredOrder],
        tickers: dict[str, TickerSnap],
        new_trades: dict[str, list[TradeTick]],
        *,
        now: float,
    ) -> None:
        """Virtual fills via trade-touch / last (paper mode only)."""
        if len(self.state.open_positions) >= self.params.max_positions:
            return
        for od in desired:
            if len(self.state.open_positions) >= self.params.max_positions:
                break
            ticks = new_trades.get(od.pair) or []
            ticker = tickers.get(od.pair)
            filled = False
            for t in ticks:
                if t.price <= od.limit:
                    filled = True
                    break
            if not filled and ticker is not None and ticker.last <= od.limit:
                filled = True
            if filled:
                self.register_fill(
                    od.pair,
                    fill_px=od.limit,
                    size=od.size,
                    depth=od.depth,
                    now=now,
                    ref_high=od.ref_high,
                )

    def check_timeouts_and_stops(
        self,
        tickers: dict[str, TickerSnap],
        *,
        now: float,
        live: bool = False,
    ) -> list[LivePosition]:
        """Return positions that need exit (caller places live sells if live).

        Uses structured ``exit_mode`` (HVN TP / reclaim / trail / scale / timeout).
        For live, sets ``pending_exit_frac`` / ``pending_exit_reason`` on each due pos.
        """
        due: list[LivePosition] = []
        p = self.params
        min_hold = float(self.exec_policy.min_hold_s)
        horizon_s = float(p.exit_horizon_m) * 60.0
        defer_cap_s = horizon_s + 1800.0
        for pos in list(self.state.open_positions):
            if pos.exit_maker_txid or pos.exit_txid:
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
            slices = evaluate_exit_with_fill(
                p,
                book,
                fill_px=pos.fill_px,
                high=hi,
                low=lo,
                close=cl,
                timed_out=timed_out,
                trail_arm_eligible=trail_arm_eligible,
                block_trail_fire_same_eval=True,
            )
            pos.exit_book = book
            if timed_out and not slices:
                max_exit = float(pos.fill_ts) + defer_cap_s
                bump = 60.0
                if float(pos.exit_ts) + bump <= max_exit:
                    pos.exit_ts = float(pos.exit_ts) + bump
                    log.info(
                        "exit_deferred fee_hurdle pair=%s exit_ts=%.0f",
                        pos.pair,
                        pos.exit_ts,
                    )
                continue
            if not slices:
                continue
            # Live: one market sell per cycle (first slice); scale remainder next cycle.
            slc = slices[0]
            pos.pending_exit_frac = float(slc.size_frac)
            pos.pending_exit_reason = slc.reason
            if live:
                due.append(pos)
            else:
                qty = float(pos.size) * float(slc.size_frac)
                self.close_position(pos, float(slc.px), slc.reason, now=now, size=qty)
                # If same-bar timeout after scale, process remaining immediately in paper.
                if pos.open and len(slices) > 1:
                    slc2 = slices[1]
                    self.close_position(
                        pos, float(slc2.px), slc2.reason, now=now, size=float(pos.size)
                    )
        return due

    def _trades_for_profile(self, market: RollingMarket) -> Trades:
        ticks = market.trades
        n = len(ticks)
        if n == 0:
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

    def _hvn_levels_row(self, pair: str) -> np.ndarray | None:
        """Latest HVN levels row for ``pair`` (for exit TP at fill)."""
        market = self.markets.get(pair)
        if market is None or not market.bars:
            return None
        arr = market.to_arrays()
        n = len(arr["ts"])
        if n < 2:
            return None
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
        p = self.params
        btc_m = self.markets.get(self.btc_ref_pair)
        btc_mid = float(btc_m.bars[-1].close) if btc_m and btc_m.bars else float(bars.close[-1])
        pair_mid = float(bars.close[-1])
        bin_sz = scaled_profile_bin_size(pair_mid=pair_mid, btc_mid=btc_mid)
        vol_v = scaled_volume_v(pair_mid=pair_mid, btc_mid=btc_mid, base_v=float(p.volume_v))
        tr = self._trades_for_profile(market)
        if len(tr) < 50:
            return None
        info = build_info_bars(tr, kind=p.info_bar_kind, tick_n=p.tick_n, volume_v=vol_v)
        levels = compute_hvn_levels(
            info,
            bars.ts,
            lookback_bars=p.profile_lookback_bars,
            bin_size=bin_sz,
            bin_mode=p.profile_bin_mode,
            atr_mult=p.profile_atr_mult,
            top_hvn=p.profile_top_hvn,
        )
        if levels.size == 0:
            return None
        return levels[-1]

    def _profile_limit(self, pair: str, market: RollingMarket, feat: Any, bars: DenseBars) -> float:
        p = self.params
        if not _placement_is_profile(p):
            return float("nan")
        # Recompute when last bar advances
        last_ts = int(bars.ts[-1]) if len(bars.ts) else 0
        if self._profile_cache_ts.get(pair) == last_ts and pair in self._profile_cache:
            return float(self._profile_cache[pair])

        btc_m = self.markets.get(self.btc_ref_pair)
        btc_mid = float(btc_m.bars[-1].close) if btc_m and btc_m.bars else float(bars.close[-1])
        pair_mid = float(bars.close[-1])
        bin_sz = scaled_profile_bin_size(pair_mid=pair_mid, btc_mid=btc_mid) * 1.0
        vol_v = scaled_volume_v(pair_mid=pair_mid, btc_mid=btc_mid, base_v=float(p.volume_v))
        tr = self._trades_for_profile(market)
        if len(tr) < 50:
            self._profile_cache[pair] = float("nan")
            self._profile_cache_ts[pair] = last_ts
            return float("nan")
        info = build_info_bars(tr, kind=p.info_bar_kind, tick_n=p.tick_n, volume_v=vol_v)
        limits = compute_profile_limits(
            info,
            bars.ts,
            bars.close,
            feat.ref_high,
            mode=p.placement_mode,
            lookback_bars=p.profile_lookback_bars,
            bin_size=bin_sz,
            bin_mode=p.profile_bin_mode,
            atr_mult=p.profile_atr_mult,
            top_hvn=p.profile_top_hvn,
            min_depth=p.profile_min_depth,
            max_depth=p.profile_max_depth,
            below_hvn_offset_bps=p.below_hvn_offset_bps,
            ref_lookback_bars=p.lookback_w,
        )
        lim = float(limits[-1]) if len(limits) else float("nan")
        self._profile_cache[pair] = lim
        self._profile_cache_ts[pair] = last_ts
        return lim

    def decide(
        self,
        tickers: dict[str, TickerSnap],
        *,
        now: float | None = None,
    ) -> list[DesiredOrder]:
        """Compute desired resting buys for all pairs (shared max_positions)."""
        now = float(now if now is not None else time.time())
        self.state.n_cycles += 1
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if self.state.day_key != day:
            self.state.day_key = day
            self.state.day_pnl = 0.0

        desired: list[DesiredOrder] = []
        p = self.params
        if len(self.state.open_positions) >= p.max_positions:
            for pair in self.pairs:
                self.state.last_decisions[pair] = {
                    "armed": False,
                    "gates": {"inventory_full": True},
                    "orders": [],
                }
            return desired

        open_risk = open_book_risk_usd(
            [(pos.size, pos.fill_px) for pos in self.state.open_positions], p
        )
        n_open = len(self.state.open_positions)

        for pair in self.pairs:
            market = self.markets[pair]
            ticker = tickers.get(pair)
            decision: dict[str, Any] = {
                "ts": now,
                "pair": pair,
                "armed": False,
                "gates": {},
                "orders": [],
            }
            if ticker is None:
                decision["gates"]["ticker"] = False
                self.state.last_decisions[pair] = decision
                continue

            arr = market.to_arrays()
            n = len(arr["ts"])
            decision["n_bars"] = n
            decision["mid"] = ticker.mid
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
            feat = _compute_features(bars, p)
            i = n - 1
            hour = int(feat.hours[i])
            close = float(bars.close[i])
            ref = float(feat.ref_high[i]) if np.isfinite(feat.ref_high[i]) else float("nan")
            g_vol = vol_ok(i, feat, p)
            g_dd = dd_ok(i, close, feat, p)
            g_sell = sell_flow_ok(i, feat, p) if p.sell_flow_arm else True
            decision["gates"] = {
                "warmup": True,
                "vol": g_vol,
                "dd": g_dd,
                "sell_flow": g_sell,
                "rv": float(feat.rv[i]) if np.isfinite(feat.rv[i]) else None,
                "ref_high": ref,
                "hour": hour,
            }

            if not (np.isfinite(ref) and ref > 0):
                self.state.last_decisions[pair] = decision
                continue
            if not g_vol or not g_dd:
                self.state.last_decisions[pair] = decision
                continue
            if p.sell_flow_arm and not g_sell:
                self.state.last_decisions[pair] = decision
                continue

            use_profile = _placement_is_profile(p)
            mid = float(ticker.mid) if ticker.mid > 0 else close
            rv_i = float(feat.rv[i]) if np.isfinite(feat.rv[i]) else float("nan")

            if use_profile:
                limit = self._profile_limit(pair, market, feat, bars)
                if not np.isfinite(limit) or limit <= 0:
                    decision["gates"]["profile"] = False
                    self.state.last_decisions[pair] = decision
                    continue
                depth = (ref - limit) / ref if ref > 0 else 0.02
                size_frac = 1.0
                limits_depths = [(limit, depth, size_frac)]
            else:
                limits_depths = [
                    (ref * (1.0 - d), float(d), float(sf))
                    for d, sf in zip(p.depths, p.size_fractions)
                ]

            meta = self.pair_meta.get(pair)
            for limit, depth, size_frac in limits_depths:
                if meta is not None:
                    limit = round_price(float(limit), meta)
                dec = compute_size(
                    p,
                    limit_px=float(limit),
                    mid_px=mid,
                    depth=float(depth),
                    size_fraction=float(size_frac),
                    hour=hour,
                    rv=rv_i,
                    rv_thr=float(feat.rv_thr),
                    n_open=n_open,
                    open_risk_usd=open_risk,
                )
                size = dec.size
                bumped = False
                if size > 0 and meta is not None:
                    clamp = clamp_to_exchange_mins(
                        size,
                        float(limit),
                        meta,
                        max_notional=p.max_notional,
                        equity_usd=p.equity_usd,
                    )
                    if clamp.skip_reason:
                        self.state.skip_pairs[pair] = clamp.skip_reason
                        decision["gates"]["exchange_min"] = clamp.skip_reason
                        continue
                    size = clamp.size
                    bumped = clamp.bumped
                if size <= 0:
                    continue
                od = DesiredOrder(
                    pair=pair,
                    depth=float(depth),
                    limit=float(limit),
                    size=float(size),
                    ref_high=ref,
                    risk_usd=float(dec.risk_usd),
                    sizing=dec.mode,
                    bumped_min=bumped,
                )
                desired.append(od)
                decision["orders"].append(
                    {
                        "depth": depth,
                        "limit": limit,
                        "size": size,
                        "bumped_min": bumped,
                        "risk_usd": dec.risk_usd,
                    }
                )
                decision["armed"] = True
                log.info(
                    "ARM pair=%s mid=%.6g limit=%.6g size=%.8g depth=%.4f bumped=%s",
                    pair,
                    mid,
                    limit,
                    size,
                    depth,
                    bumped,
                )
            self.state.last_decisions[pair] = decision

        return desired


__all__ = [
    "DEFAULT_PAIRS",
    "DesiredOrder",
    "LivePosition",
    "MultipairEngine",
    "MultipairState",
    "vol5_lb48_lvn_params",
]
