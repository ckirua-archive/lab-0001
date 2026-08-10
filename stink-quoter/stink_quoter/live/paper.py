"""Virtual stink book: decisions, trade-touch fills, timed exits, PnL."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stink_quoter.strategy.sizing import compute_size, open_book_risk_usd
from stink_quoter.strategy.sim import (
    DenseBars,
    _compute_features,
    _minutes_to_bars,
    dd_ok,
    sell_flow_ok,
    vol_ok,
)
from stink_quoter.strategy.stink import StinkParams

from .market import RollingMarket, TickerSnap, TradeTick

log = logging.getLogger("stink_quoter.live.paper")


@dataclass(slots=True)
class VirtualOrder:
    depth: float
    limit: float
    size: float
    armed_ts: float
    ref_high: float


@dataclass(slots=True)
class VirtualPosition:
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


@dataclass
class PaperState:
    params: StinkParams
    orders: list[VirtualOrder] = field(default_factory=list)
    positions: list[VirtualPosition] = field(default_factory=list)
    realized_pnl: float = 0.0
    decisions: list[dict[str, Any]] = field(default_factory=list)
    n_cycles: int = 0

    @property
    def open_positions(self) -> list[VirtualPosition]:
        return [p for p in self.positions if p.open]

    def summary(self) -> dict[str, Any]:
        closed = [p for p in self.positions if not p.open]
        wins = sum(1 for p in closed if p.pnl_usd > 0)
        return {
            "cycles": self.n_cycles,
            "open_orders": len(self.orders),
            "open_pos": len(self.open_positions),
            "fills": len(closed) + len(self.open_positions),
            "closed": len(closed),
            "wins": wins,
            "realized_pnl": self.realized_pnl,
            "depths": self.params.depths,
        }


class PaperEngine:
    """One decision cycle from rolling market → virtual orders / fills / exits."""

    def __init__(self, params: StinkParams, *, fee_bps: float | None = None) -> None:
        params.validate()
        self.params = params
        self.fee = (fee_bps if fee_bps is not None else params.fee_bps) * 1e-4
        self.state = PaperState(params=params)

    def on_cycle(
        self,
        market: RollingMarket,
        ticker: TickerSnap,
        new_trades: list[TradeTick],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        now = float(now if now is not None else time.time())
        self.state.n_cycles += 1
        p = self.params

        # --- exits on open inventory ---
        for pos in self.state.open_positions:
            if now >= pos.exit_ts:
                self._close(pos, ticker.last, "timeout", now)
            elif p.stop_loss is not None and ticker.last <= pos.fill_px * (1.0 - p.stop_loss):
                self._close(pos, pos.fill_px * (1.0 - p.stop_loss), "sl", now)
            elif p.take_profit is not None and ticker.last >= pos.fill_px * (1.0 + p.take_profit):
                self._close(pos, pos.fill_px * (1.0 + p.take_profit), "tp", now)

        # --- fill resting orders via trade prints / last touch ---
        still: list[VirtualOrder] = []
        for od in self.state.orders:
            filled = False
            touch_px = None
            for t in new_trades:
                if t.price <= od.limit:
                    touch_px = od.limit  # maker fill at limit
                    filled = True
                    break
            if not filled and ticker.last <= od.limit:
                touch_px = od.limit
                filled = True
            if filled and len(self.state.open_positions) < p.max_positions:
                assert touch_px is not None
                pos = VirtualPosition(
                    fill_ts=now,
                    fill_px=float(touch_px),
                    size=od.size,
                    depth=od.depth,
                    exit_ts=now + p.exit_horizon_m * 60.0,
                )
                self.state.positions.append(pos)
                log.info(
                    "FILL depth=%.3f%% limit=%.2f size=%.4f last=%.2f",
                    od.depth * 100,
                    od.limit,
                    od.size,
                    ticker.last,
                )
            elif not filled:
                still.append(od)
        self.state.orders = still

        # --- recompute gates / rest orders ---
        decision = self._decide(market, ticker, now)
        self.state.decisions.append(decision)
        return decision

    def _close(self, pos: VirtualPosition, px: float, reason: str, now: float) -> None:
        notional_in = pos.fill_px * pos.size
        notional_out = px * pos.size
        pnl = (px - pos.fill_px) * pos.size - self.fee * (notional_in + notional_out)
        pos.exit_px = float(px)
        pos.exit_reason = reason
        pos.pnl_usd = float(pnl)
        pos.pnl_bps = float(pnl / max(notional_in, 1e-12) * 1e4)
        pos.open = False
        self.state.realized_pnl += pos.pnl_usd
        log.info(
            "EXIT reason=%s fill=%.2f exit=%.2f pnl_usd=%.2f pnl_bps=%.1f",
            reason,
            pos.fill_px,
            px,
            pos.pnl_usd,
            pos.pnl_bps,
        )

    def _decide(self, market: RollingMarket, ticker: TickerSnap, now: float) -> dict[str, Any]:
        p = self.params
        arr = market.to_arrays()
        n = len(arr["ts"])
        decision: dict[str, Any] = {
            "ts": now,
            "mid": ticker.mid,
            "last": ticker.last,
            "n_bars": n,
            "armed": False,
            "gates": {},
            "orders": [],
        }
        if n < _minutes_to_bars(p.warmup_m, 1):
            decision["gates"]["warmup"] = False
            self.state.orders = []
            return decision

        bars = DenseBars(
            pair=market.pair,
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
            "rv_thr": feat.rv_thr,
            "sell_share5": float(feat.sell_share5[i]),
            "sell_ratio": float(feat.sell_ratio[i]),
            "ref_high": ref,
            "hour": hour,
        }

        self.state.orders = []
        if len(self.state.open_positions) >= p.max_positions:
            return decision
        if not (np.isfinite(ref) and ref > 0):
            return decision

        depths = list(p.depths)
        size_frac = list(p.size_fractions)
        n_rungs = len(depths)
        mid = float(ticker.mid) if ticker.mid > 0 else close
        rv_i = float(feat.rv[i]) if np.isfinite(feat.rv[i]) else float("nan")
        open_risk = open_book_risk_usd(
            [(pos.size, pos.fill_px) for pos in self.state.open_positions], p
        )
        armed_any = False
        for rung, depth in enumerate(depths):
            deepest = rung == n_rungs - 1
            if not g_vol or not g_dd:
                continue
            if p.sell_flow_arm and (deepest or not p.sell_flow_deepest_only) and not g_sell:
                continue
            limit = ref * (1.0 - depth)
            dec = compute_size(
                p,
                limit_px=float(limit),
                mid_px=mid,
                depth=float(depth),
                size_fraction=float(size_frac[rung]),
                hour=hour,
                rv=rv_i,
                rv_thr=float(feat.rv_thr),
                n_open=len(self.state.open_positions),
                open_risk_usd=open_risk,
            )
            if dec.size <= 0:
                continue
            od = VirtualOrder(
                depth=float(depth),
                limit=float(limit),
                size=dec.size,
                armed_ts=now,
                ref_high=ref,
            )
            self.state.orders.append(od)
            armed_any = True
            decision["orders"].append(
                {
                    "depth": depth,
                    "limit": limit,
                    "size": dec.size,
                    "ref_high": ref,
                    "risk_usd": dec.risk_usd,
                    "sizing": dec.mode,
                }
            )
        decision["armed"] = armed_any
        if armed_any:
            log.info(
                "ARM mid=%.2f ref=%.2f orders=%s gates=%s",
                ticker.mid,
                ref,
                decision["orders"],
                {k: decision["gates"][k] for k in ("vol", "dd", "sell_flow", "hour")},
            )
        return decision
