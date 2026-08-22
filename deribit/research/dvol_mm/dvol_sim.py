"""DVOL market-making simulator.

There is no historical DVOL *instrument* book or trade data (the tradable future
has 8 lifetime prints), so any fill-level MM result here is HYPOTHETICAL: the
book is synthesised from the measured live spread/depth and order flow is a
Poisson process calibrated to the real observed tape.

The one non-hypothetical result is `flow_capacity_ceiling`, which bounds MM gross
PnL by the total volume that actually traded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

import numpy as np

from dvol_data import MAKER_FEE, TAKER_FEE, TICK, MIN_TRADE_AMOUNT


# --------------------------------------------------------------------------
# Non-hypothetical: what real flow can possibly pay
# --------------------------------------------------------------------------
@dataclass
class CapacityCeiling:
    label: str
    total_volume_contracts: float
    total_notional_usd: float
    days_listed: float
    n_trades: int
    half_spread_pts: float
    avg_price: float
    capture_frac: float
    gross_usd: float
    maker_fees_usd: float
    net_usd: float
    net_usd_per_day: float
    pct_of_equity_per_day: float

    def to_dict(self) -> dict:
        return asdict(self)


def flow_capacity_ceiling(
    total_volume_contracts: float,
    avg_price: float,
    days_listed: float,
    n_trades: int,
    half_spread_pts: float,
    capture_frac: float,
    equity_usd: float,
) -> CapacityCeiling:
    """Hard upper bound: capture `capture_frac` of every print at half-spread.

    Assumes zero adverse selection, which is why it is a *ceiling* and not a
    forecast. Notional per contract on this linear future is amount * price.
    """
    captured = total_volume_contracts * capture_frac
    notional = captured * avg_price
    gross = captured * half_spread_pts            # PnL in USDC = contracts * price points
    fees = notional * MAKER_FEE
    net = gross - fees
    return CapacityCeiling(
        label=f"capture={capture_frac:.0%} half_spread={half_spread_pts}pts",
        total_volume_contracts=total_volume_contracts,
        total_notional_usd=total_volume_contracts * avg_price,
        days_listed=days_listed,
        n_trades=n_trades,
        half_spread_pts=half_spread_pts,
        avg_price=avg_price,
        capture_frac=capture_frac,
        gross_usd=gross,
        maker_fees_usd=fees,
        net_usd=net,
        net_usd_per_day=net / days_listed if days_listed > 0 else float("nan"),
        pct_of_equity_per_day=(net / days_listed) / equity_usd * 100.0
        if days_listed > 0 and equity_usd > 0
        else float("nan"),
    )


# --------------------------------------------------------------------------
# Hypothetical fill-level MM sim
# --------------------------------------------------------------------------
@dataclass
class SimConfig:
    name: str
    # quoting
    half_width_pts: float = 0.5          # each side, from our anchor
    quote_size: float = MIN_TRADE_AMOUNT
    use_forecast_anchor: bool = True     # anchor on OU forecast of settlement
    anchor_blend: float = 1.0            # 1=pure forecast, 0=pure spot index
    # inventory
    max_abs_inventory: float = 1.0
    inv_skew_pts_per_unit: float = 0.5   # skew anchor against inventory
    band_soft: float = 0.5               # |inv| fraction of max to start skewing
    # flow
    arrivals_per_day: float = 8.0        # calibrated from real tape
    aggressor_buy_frac: float = 0.96     # real tape: 99.3/103.4 volume was buys
    trade_size_mean: float = 12.9        # real tape mean size
    # frictions
    maker_fee: float = MAKER_FEE
    taker_fee: float = TAKER_FEE
    queue_participation: float = 0.5     # fraction of crossing volume we win
    require_inside_touch: bool = True    # must improve the resting book to be hit
    ro_close_only_when_over_band: bool = True
    seed: int = 7

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimResult:
    name: str
    n_fills: int
    volume_contracts: float
    gross_pnl_usd: float
    fees_usd: float
    net_pnl_usd: float
    settle_pnl_usd: float
    equity_usd: float
    markout_1h_usd: float
    markout_24h_usd: float
    max_abs_inventory: float
    time_in_band: float
    end_inventory: float
    notional_traded_usd: float
    hypothetical: bool = True
    notes: str = ""
    fills: list = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("fills", None)
        return d


def simulate_mm(
    index_path: np.ndarray,
    ts_hours: np.ndarray,
    cfg: SimConfig,
    forecast_path: np.ndarray | None = None,
    resting_bid: float | None = None,
    resting_ask: float | None = None,
    settle_value: float | None = None,
) -> SimResult:
    """Event-driven MM sim over a DVOL index path.

    index_path : DVOL index level per bar (the settlement reference)
    ts_hours   : hours elapsed per bar
    forecast_path : causal E[DVOL at expiry] per bar (fair value anchor)
    resting_bid/ask : the measured competing book; with `require_inside_touch`
                      we must quote inside it to receive any flow.
    """
    rng = np.random.default_rng(cfg.seed)
    n = index_path.size
    if n < 2:
        raise ValueError("index_path too short")
    total_hours = float(ts_hours[-1] - ts_hours[0])
    total_days = max(total_hours / 24.0, 1e-9)
    expected_arrivals = cfg.arrivals_per_day * total_days

    # Poisson arrival times over the window
    n_arr = rng.poisson(expected_arrivals)
    if n_arr <= 0:
        arr_idx = np.array([], dtype=int)
    else:
        arr_t = np.sort(rng.uniform(ts_hours[0], ts_hours[-1], size=n_arr))
        arr_idx = np.searchsorted(ts_hours, arr_t)
        arr_idx = np.clip(arr_idx, 0, n - 1)

    inventory = 0.0
    cash = 0.0
    fees = 0.0
    fills: list[dict] = []
    in_band = 0
    max_abs_inv = 0.0

    arr_set: dict[int, int] = {}
    for i in arr_idx:
        arr_set[int(i)] = arr_set.get(int(i), 0) + 1

    for t in range(n):
        spot = float(index_path[t])
        fair = spot
        if cfg.use_forecast_anchor and forecast_path is not None and np.isfinite(forecast_path[t]):
            fair = cfg.anchor_blend * float(forecast_path[t]) + (1.0 - cfg.anchor_blend) * spot

        # inventory skew: push anchor away from adding more of what we hold
        band_edge = cfg.band_soft * cfg.max_abs_inventory
        excess = 0.0
        if abs(inventory) > band_edge:
            excess = math.copysign(abs(inventory) - band_edge, inventory)
        anchor = fair - cfg.inv_skew_pts_per_unit * excess

        bid = anchor - cfg.half_width_pts
        ask = anchor + cfg.half_width_pts
        # snap to tick grid
        bid = math.floor(bid / TICK) * TICK
        ask = math.ceil(ask / TICK) * TICK

        if abs(inventory) <= cfg.max_abs_inventory:
            in_band += 1
        max_abs_inv = max(max_abs_inv, abs(inventory))

        k = arr_set.get(t, 0)
        for _ in range(k):
            is_buy = rng.random() < cfg.aggressor_buy_frac
            size = max(MIN_TRADE_AMOUNT, rng.exponential(cfg.trade_size_mean))
            # we only get filled on the side the aggressor hits
            if is_buy:
                # aggressor buys -> lifts our ask
                if cfg.require_inside_touch and resting_ask is not None and ask >= resting_ask:
                    continue  # resting book is better; flow goes there
                if cfg.ro_close_only_when_over_band and inventory <= -cfg.max_abs_inventory:
                    continue  # would breach short cap
                fill_sz = min(size * cfg.queue_participation, cfg.quote_size)
                if inventory - fill_sz < -cfg.max_abs_inventory:
                    fill_sz = max(0.0, inventory + cfg.max_abs_inventory)
                if fill_sz <= 0:
                    continue
                px = ask
                inventory -= fill_sz
                cash += fill_sz * px
                notional = fill_sz * px
                fees += notional * cfg.maker_fee
                fills.append({"t": t, "side": "sell", "px": px, "sz": fill_sz,
                              "index": spot, "fair": fair, "notional": notional})
            else:
                if cfg.require_inside_touch and resting_bid is not None and bid <= resting_bid:
                    continue
                if cfg.ro_close_only_when_over_band and inventory >= cfg.max_abs_inventory:
                    continue
                fill_sz = min(size * cfg.queue_participation, cfg.quote_size)
                if inventory + fill_sz > cfg.max_abs_inventory:
                    fill_sz = max(0.0, cfg.max_abs_inventory - inventory)
                if fill_sz <= 0:
                    continue
                px = bid
                inventory += fill_sz
                cash -= fill_sz * px
                notional = fill_sz * px
                fees += notional * cfg.maker_fee
                fills.append({"t": t, "side": "buy", "px": px, "sz": fill_sz,
                              "index": spot, "fair": fair, "notional": notional})

    settle = float(settle_value) if settle_value is not None else float(index_path[-1])
    mtm = inventory * settle
    gross = cash + mtm
    net = gross - fees

    # markouts against the index path
    def markout(h_bars: int) -> float:
        tot = 0.0
        for f in fills:
            j = min(n - 1, f["t"] + h_bars)
            fut = float(index_path[j])
            sgn = 1.0 if f["side"] == "buy" else -1.0
            tot += sgn * (fut - f["px"]) * f["sz"]
        return tot

    bars_per_hour = (n - 1) / total_hours if total_hours > 0 else 1.0
    mk1 = markout(max(1, int(round(bars_per_hour))))
    mk24 = markout(max(1, int(round(bars_per_hour * 24))))

    return SimResult(
        name=cfg.name,
        n_fills=len(fills),
        volume_contracts=float(sum(f["sz"] for f in fills)),
        gross_pnl_usd=gross,
        fees_usd=fees,
        net_pnl_usd=net,
        settle_pnl_usd=mtm,
        equity_usd=net,
        markout_1h_usd=mk1 - fees,
        markout_24h_usd=mk24 - fees,
        max_abs_inventory=max_abs_inv,
        time_in_band=in_band / n,
        end_inventory=inventory,
        notional_traded_usd=float(sum(f["notional"] for f in fills)),
        hypothetical=True,
        fills=fills,
    )


# --------------------------------------------------------------------------
# Index-only fallback: replicate vol exposure with options
# --------------------------------------------------------------------------
@dataclass
class StraddleCost:
    label: str
    underlying_px: float
    straddle_premium_btc: float
    premium_usd: float
    fee_bps_underlying: float
    premium_cap_frac: float
    fee_per_leg_usd: float
    n_legs: int
    entry_fees_usd: float
    round_trip_fees_usd: float
    hedge_fees_usd: float
    total_cost_usd: float
    cost_as_pct_premium: float
    vol_pp_needed_to_break_even: float

    def to_dict(self) -> dict:
        return asdict(self)


def straddle_fee_reality(
    underlying_px: float,
    straddle_premium_btc: float,
    n_legs: int = 2,
    fee_bps_underlying: float = 3.0,
    premium_cap_frac: float = 0.125,
    n_hedges: int = 24,
    hedge_notional_frac: float = 0.05,
    fut_taker_bps: float = 3.5,
    vega_per_vol_pp_usd: float = 0.0,
) -> StraddleCost:
    """Cost of a delta-hedged straddle under Deribit option fee reality.

    Option fee = min(3 bps of underlying, 12.5% of premium) per leg. Delta hedges
    pay futures taker fees.
    """
    per_leg_underlying = underlying_px * fee_bps_underlying / 1e4
    per_leg_premium_cap = (straddle_premium_btc / max(1, n_legs)) * underlying_px * premium_cap_frac
    fee_per_leg = min(per_leg_underlying, per_leg_premium_cap)
    entry = fee_per_leg * n_legs
    round_trip = entry * 2.0
    hedge = n_hedges * underlying_px * hedge_notional_frac * fut_taker_bps / 1e4
    total = round_trip + hedge
    premium_usd = straddle_premium_btc * underlying_px
    vol_needed = total / vega_per_vol_pp_usd if vega_per_vol_pp_usd > 0 else float("nan")
    return StraddleCost(
        label="delta-hedged ATM straddle",
        underlying_px=underlying_px,
        straddle_premium_btc=straddle_premium_btc,
        premium_usd=premium_usd,
        fee_bps_underlying=fee_bps_underlying,
        premium_cap_frac=premium_cap_frac,
        fee_per_leg_usd=fee_per_leg,
        n_legs=n_legs,
        entry_fees_usd=entry,
        round_trip_fees_usd=round_trip,
        hedge_fees_usd=hedge,
        total_cost_usd=total,
        cost_as_pct_premium=total / premium_usd * 100.0 if premium_usd > 0 else float("nan"),
        vol_pp_needed_to_break_even=vol_needed,
    )
