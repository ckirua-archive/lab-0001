"""Kraken PF bar-level inventory rebalance simulator (conservative fills).

Unlike tv_research instant bar-open fill, quotes become eligible after
``arm_delay_bars`` and fill only on strict trade-through with queue haircut.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from stink_quoter.futures.discrete_mm import _hash01
from stink_quoter.futures.fees import FuturesCostModel, default_cost_model
from stink_quoter.strategy.sim import DenseBars


EXIT_MODES = frozenset({"maker_only", "hard_band_limit", "hard_band_market"})


@dataclass(frozen=True, slots=True)
class InventorySimConfig:
    pair_cap_usd: float = 10.0
    maker_touch_p: float = 0.55
    arm_delay_bars: int = 1
    strict_trade_through: bool = True
    quote_bps: float = 8.0
    seed: int = 17
    max_inventory_frac: float = 1.0  # scale fractional target → coin cap
    # Exit policy at hard inventory band (mirrors live broker/engine when not maker_only).
    exit_mode: str = "maker_only"
    hard_band_frac: float = 1.0
    flatten_slippage_bps: float = 2.0

    def __post_init__(self) -> None:
        mode = self.exit_mode.lower().strip()
        if mode not in EXIT_MODES:
            raise ValueError(f"unknown exit_mode: {self.exit_mode!r}")
        object.__setattr__(self, "exit_mode", mode)
        if not 0.0 < float(self.hard_band_frac) <= 1.0:
            raise ValueError("hard_band_frac must be in (0, 1]")


@dataclass(slots=True)
class InventorySimResult:
    pair: str
    net_pnl_usd: float
    gross_pnl_usd: float
    fees_usd: float
    funding_usd: float
    fills: int
    maker_fills: int
    taker_fills: int
    turnover_usd: float
    max_dd_usd: float
    avg_abs_inventory_usd: float
    equity_usd: np.ndarray
    equity_ts: np.ndarray

    def summary(self) -> dict[str, Any]:
        return {
            "net_pnl_usd": self.net_pnl_usd,
            "gross_pnl_usd": self.gross_pnl_usd,
            "fees_usd": self.fees_usd,
            "funding_usd": self.funding_usd,
            "fills": self.fills,
            "maker_fills": self.maker_fills,
            "taker_fills": self.taker_fills,
            "turnover_usd": self.turnover_usd,
            "max_dd_usd": self.max_dd_usd,
            "avg_abs_inventory_usd": self.avg_abs_inventory_usd,
        }


def _max_drawdown(equity: np.ndarray) -> float:
    if equity.size == 0:
        return 0.0
    peak = equity[0]
    dd = 0.0
    for v in equity:
        peak = max(peak, v)
        dd = max(dd, peak - v)
    return float(dd)


def run_inventory_rebalance_sim(
    bars: DenseBars,
    targets: np.ndarray,
    *,
    config: InventorySimConfig | None = None,
    cost: FuturesCostModel | None = None,
    funding_ts: np.ndarray | None = None,
    funding_rates: np.ndarray | None = None,
    profile: str = "calibrated",
) -> InventorySimResult:
    """Rebalance toward fractional targets on Kraken PF 1m bars."""
    cfg = config or InventorySimConfig()
    cost = cost or default_cost_model()
    n = len(bars)
    if n == 0:
        z = np.empty(0, dtype=np.float64)
        return InventorySimResult(
            pair=bars.pair,
            net_pnl_usd=0.0,
            gross_pnl_usd=0.0,
            fees_usd=0.0,
            funding_usd=0.0,
            fills=0,
            maker_fills=0,
            taker_fills=0,
            turnover_usd=0.0,
            max_dd_usd=0.0,
            avg_abs_inventory_usd=0.0,
            equity_usd=z,
            equity_ts=z,
        )

    maker_p = float(cfg.maker_touch_p)
    if profile == "live_like":
        maker_p *= 0.85
    elif profile == "optimistic":
        maker_p = min(0.95, maker_p * 1.1)

    cap = float(cfg.pair_cap_usd)
    max_frac = float(cfg.max_inventory_frac)
    delay = max(0, int(cfg.arm_delay_bars))
    maker_fee = cost.maker_bps
    taker_fee = cost.taker_bps
    exit_mode = cfg.exit_mode
    hard_band = float(cfg.hard_band_frac)
    flatten_slip = float(cfg.flatten_slippage_bps) * 1e-4

    open_ = bars.open
    high = bars.high
    low = bars.low
    close = bars.close
    ts = bars.ts.astype(np.float64)

    cash = 0.0
    q = 0.0
    fees = 0.0
    funding = 0.0
    turnover = 0.0
    fills = maker_fills = taker_fills = 0
    equity = np.zeros(n, dtype=np.float64)
    inv_abs_sum = 0.0

    pending_side = 0  # +1 buy, -1 sell
    pending_px = np.nan
    pending_qty = 0.0
    active_at = n + 1
    last_funding_idx = 0

    tgt = np.asarray(targets[:n], dtype=np.float64)
    if tgt.size < n:
        tgt = np.pad(tgt, (0, n - tgt.size))

    def _taker_flatten(px_i: float) -> None:
        nonlocal cash, q, fees, turnover, fills, taker_fills
        nonlocal pending_side, pending_px, pending_qty
        if abs(q) <= 1e-14:
            return
        side = -1 if q > 0 else 1
        fp = px_i * (1.0 - side * flatten_slip)
        ntl = abs(q) * fp
        cash -= side * abs(q) * fp
        q = 0.0
        fee = ntl * taker_fee * 1e-4
        fees += fee
        turnover += ntl
        fills += 1
        taker_fills += 1
        pending_side = 0
        pending_px = np.nan
        pending_qty = 0.0

    for i in range(n):
        px = float(close[i])
        inv_usd = q * px
        inv_frac = inv_usd / cap if cap > 0 else 0.0
        inv_abs_sum += abs(inv_usd)
        at_hard = abs(inv_frac) >= hard_band - 1e-9

        # Hard-band market flatten (discrete_mm-style urgent exit).
        if exit_mode == "hard_band_market" and at_hard and abs(q) > 1e-14:
            _taker_flatten(px)
            inv_usd = q * px
            inv_frac = inv_usd / cap if cap > 0 else 0.0
            at_hard = abs(inv_frac) >= hard_band - 1e-9

        # Accrue funding hourly
        if funding_ts is not None and funding_rates is not None and q != 0.0:
            while last_funding_idx < len(funding_ts) and funding_ts[last_funding_idx] <= ts[i]:
                if ts[i - 1] if i > 0 else 0 < funding_ts[last_funding_idx] <= ts[i]:
                    rate = float(funding_rates[last_funding_idx])
                    sign = -1.0 if q > 0 else 1.0
                    funding += sign * abs(q) * px * rate
                last_funding_idx += 1

        # Execute pending maker quote if eligible
        if i >= active_at and pending_side != 0 and np.isfinite(pending_px):
            hit = False
            if pending_side > 0:
                hit = low[i] < pending_px if cfg.strict_trade_through else low[i] <= pending_px
            else:
                hit = high[i] > pending_px if cfg.strict_trade_through else high[i] >= pending_px
            if hit and _hash01(i, 0, pending_side, cfg.seed) < maker_p:
                ntl = pending_qty * pending_px
                cash -= pending_side * pending_qty * pending_px
                q += pending_side * pending_qty
                fee = ntl * maker_fee * 1e-4
                fees += fee
                turnover += ntl
                fills += 1
                maker_fills += 1
                pending_side = 0
                pending_px = np.nan
                pending_qty = 0.0

        # Plan rebalance (post bar close → next bar quote).
        width = cfg.quote_bps * 1e-4
        if exit_mode == "hard_band_limit" and at_hard and abs(q) > 1e-14 and i + delay < n:
            # Post-only reduce-only at band (live engine one-sided unwind).
            side = -1 if q > 0 else 1
            quote_px = px * (1.0 + width) if side < 0 else px * (1.0 - width)
            qty = min(abs(q), cap / px)
            if qty * px >= 0.25:
                pending_side = side
                pending_px = quote_px
                pending_qty = qty
                active_at = i + delay
        elif exit_mode != "hard_band_market" or not (at_hard and abs(q) > 1e-14):
            desired_frac = float(np.clip(tgt[i], -max_frac, max_frac))
            desired_usd = desired_frac * cap
            delta_usd = desired_usd - q * px
            if abs(delta_usd) >= 0.25 and i + delay < n:
                side = 1 if delta_usd > 0 else -1
                qty = min(abs(delta_usd) / px, cap / px)
                quote_px = px * (1.0 - width) if side > 0 else px * (1.0 + width)
                pending_side = side
                pending_px = quote_px
                pending_qty = qty
                active_at = i + delay

        equity[i] = cash + q * px - fees + funding

    if exit_mode == "hard_band_market" and abs(q) > 1e-14 and n:
        px_end = float(close[-1])
        _taker_flatten(px_end)
        equity[-1] = cash + q * px_end - fees + funding

    net = float(equity[-1]) if n else 0.0
    gross = net + fees - funding
    return InventorySimResult(
        pair=bars.pair,
        net_pnl_usd=net,
        gross_pnl_usd=gross,
        fees_usd=float(fees),
        funding_usd=float(funding),
        fills=fills,
        maker_fills=maker_fills,
        taker_fills=taker_fills,
        turnover_usd=float(turnover),
        max_dd_usd=_max_drawdown(equity),
        avg_abs_inventory_usd=float(inv_abs_sum / max(n, 1)),
        equity_usd=equity,
        equity_ts=ts,
    )
