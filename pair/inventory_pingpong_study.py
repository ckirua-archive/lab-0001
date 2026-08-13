#!/usr/bin/env python3
"""Fixed inventory-aware passive ping-pong research on 300-aggTrade footprints.

The module deliberately models only an aggressor-touch proxy.  A decision made
from completed footprint ``i`` is live for footprint ``i + 1``; it has no book,
queue, latency, cancellation, or partial-fill model.  The three strategies and
all numerical parameters are fixed constants rather than selected outcomes.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

try:
    from footprint300 import ASSETS, SESSION_NAMES, TICK_SIZES, FootprintSeries, load_footprint_cache
except ImportError:  # pragma: no cover - supports package-style imports
    from .footprint300 import ASSETS, SESSION_NAMES, TICK_SIZES, FootprintSeries, load_footprint_cache

HERE = Path(__file__).resolve().parent
REPORT_MONTHS = ("2026-05", "2026-06", "2026-07")
STRATEGIES = ("symmetric_value", "linear_inventory", "magnet_toxicity_inventory")
STARTING_EQUITY_USD = 100.0
CLIP_EQUITY_FRACTION = 0.10
MAX_INVENTORY_FRACTION = 0.30
INVENTORY_CAP_REL_TOLERANCE = 1e-15
MAKER_FEE_BPS = 1.0
TERMINAL_LIQUIDATION_BPS = 5.0
TOXIC_DELTA_THRESHOLD = 0.35
POC_MIGRATION_BARS = 8
ATR_BARS = 48
REGIME_LOOKBACK_BARS = 300
REGIME_LOW_MULTIPLIER = 0.75
REGIME_HIGH_MULTIPLIER = 1.25
MARKOUT_HORIZONS = (1, 3, 10)
_EPSILON = 1e-10


@dataclass(frozen=True, slots=True)
class ActiveMagnet:
    """One unique, still-untouched POC price tick."""

    tick: int
    price: float
    created_index: int


@dataclass(frozen=True, slots=True)
class InventoryPlan:
    """Dollar quote sizes computed from signed base inventory and cash."""

    equity: float
    inventory_notional: float
    inventory_fraction: float
    bid_notional: float
    ask_notional: float


@dataclass(frozen=True, slots=True)
class QuoteDecision:
    """A causal quote selected after one footprint has completed."""

    index: int
    strategy: str
    mark: float
    bid: float | None
    ask: float | None
    bid_notional: float
    ask_notional: float
    inventory_fraction: float
    reservation_shift: float
    magnet_target: float | None
    toxic_side: str | None
    regime: str
    session: str


@dataclass(frozen=True, slots=True)
class FillProxy:
    """The all-or-none outcome of testing one decision on the next footprint."""

    decision_index: int
    fill_index: int
    side: str | None
    price: float | None
    notional: float
    ambiguous: bool
    bid_touched: bool
    ask_touched: bool


def _finite_positive(value: float) -> bool:
    return math.isfinite(float(value)) and float(value) > 0.0


def _tick(price: float, tick_size: float) -> int:
    if not _finite_positive(price) or not _finite_positive(tick_size):
        raise ValueError("prices and tick sizes must be finite and positive")
    return int(round(float(price) / float(tick_size)))


def _price(tick: int, tick_size: float) -> float:
    return float(tick * tick_size)


def _round_bid(price: float, tick_size: float) -> float:
    return _price(int(math.floor(price / tick_size + 1e-12)), tick_size)


def _round_ask(price: float, tick_size: float) -> float:
    return _price(int(math.ceil(price / tick_size - 1e-12)), tick_size)


def _normalise_magnets(
    active_magnets: Mapping[int, ActiveMagnet] | Iterable[ActiveMagnet],
) -> dict[int, ActiveMagnet]:
    values = active_magnets.values() if isinstance(active_magnets, Mapping) else active_magnets
    result: dict[int, ActiveMagnet] = {}
    for magnet in values:
        if not isinstance(magnet, ActiveMagnet):
            raise TypeError("active magnets must be ActiveMagnet instances")
        result[magnet.tick] = magnet
    return result


def update_active_magnets(
    active_magnets: Mapping[int, ActiveMagnet] | Iterable[ActiveMagnet],
    *,
    poc: float,
    low: float,
    high: float,
    index: int,
    tick_size: float,
) -> dict[int, ActiveMagnet]:
    """Retire levels touched by footprint ``index``, then activate its POC.

    Tick keys make repeated equal POCs unique.  Only magnets created before the
    supplied index can be touched, so a footprint never touches its own POC.
    The input collection is not mutated.
    """

    if index < 0 or not (_finite_positive(low) and _finite_positive(high) and _finite_positive(poc)):
        raise ValueError("index and footprint prices are invalid")
    if low > high:
        raise ValueError("footprint low exceeds high")
    old = _normalise_magnets(active_magnets)
    low_tick = int(math.ceil(low / tick_size - 1e-12))
    high_tick = int(math.floor(high / tick_size + 1e-12))
    surviving = {
        tick: magnet
        for tick, magnet in old.items()
        if magnet.created_index >= index or not (low_tick <= tick <= high_tick)
    }
    poc_tick = _tick(poc, tick_size)
    if poc_tick not in surviving:
        surviving[poc_tick] = ActiveMagnet(poc_tick, _price(poc_tick, tick_size), index)
    return surviving

def _inventory_cap_exceeded(inventory_fraction: float) -> bool:
    absolute_fraction = abs(inventory_fraction)
    return absolute_fraction > MAX_INVENTORY_FRACTION and not math.isclose(
        absolute_fraction,
        MAX_INVENTORY_FRACTION,
        rel_tol=INVENTORY_CAP_REL_TOLERANCE,
        abs_tol=0.0,
    )


def _side_capacity(cash: float, base_inventory: float, quote: float, side: str) -> float:
    """Maximum quote notional that satisfies the 30% post-fill cap at quote."""

    equity_at_quote = cash + base_inventory * quote
    if not _finite_positive(equity_at_quote):
        raise RuntimeError("non-positive marked equity")
    inventory_at_quote = base_inventory * quote
    fee_rate = MAKER_FEE_BPS / 10_000.0
    if side == "buy":
        numerator = MAX_INVENTORY_FRACTION * equity_at_quote - inventory_at_quote
    elif side == "sell":
        numerator = MAX_INVENTORY_FRACTION * equity_at_quote + inventory_at_quote
    else:
        raise ValueError("side must be buy or sell")
    return max(0.0, numerator / (1.0 + MAX_INVENTORY_FRACTION * fee_rate))


def inventory_plan(
    strategy: str,
    *,
    cash: float,
    base_inventory: float,
    mark: float,
    bid: float,
    ask: float,
) -> InventoryPlan:
    """Return fixed dollar clip sizes without mutating account state.

    The two inventory strategies linearly suppress only the side that increases
    absolute signed inventory.  Their reducing quote is clipped at flat, so it
    cannot turn an unwind into a new position.  Every side is additionally
    clamped to the exact post-fee inventory-cap capacity at its own quote.
    """

    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")
    if not all(math.isfinite(float(value)) for value in (cash, base_inventory)):
        raise ValueError("account state must be finite")
    if not (_finite_positive(mark) and _finite_positive(bid) and _finite_positive(ask)):
        raise ValueError("mark and quotes must be finite and positive")
    if bid >= ask:
        raise ValueError("bid must be below ask")
    equity = cash + base_inventory * mark
    if not _finite_positive(equity):
        raise RuntimeError("non-positive marked equity")
    inventory_notional = base_inventory * mark
    inventory_fraction = inventory_notional / equity
    if _inventory_cap_exceeded(inventory_fraction):
        raise RuntimeError("inventory cap already violated before quote planning")

    neutral_clip = CLIP_EQUITY_FRACTION * equity
    bid_notional = neutral_clip
    ask_notional = neutral_clip
    if strategy != "symmetric_value":
        suppression = max(0.0, 1.0 - abs(inventory_fraction) / MAX_INVENTORY_FRACTION)
        if base_inventory > _EPSILON:
            bid_notional *= suppression
            ask_notional = min(ask_notional, base_inventory * ask)
        elif base_inventory < -_EPSILON:
            ask_notional *= suppression
            bid_notional = min(bid_notional, -base_inventory * bid)

    bid_notional = min(bid_notional, _side_capacity(cash, base_inventory, bid, "buy"))
    ask_notional = min(ask_notional, _side_capacity(cash, base_inventory, ask, "sell"))
    if bid_notional < _EPSILON:
        bid_notional = 0.0
    if ask_notional < _EPSILON:
        ask_notional = 0.0
    return InventoryPlan(
        equity=float(equity),
        inventory_notional=float(inventory_notional),
        inventory_fraction=float(inventory_fraction),
        bid_notional=float(bid_notional),
        ask_notional=float(ask_notional),
    )


def _normalized_delta(series: FootprintSeries, index: int) -> float:
    volume = float(series.volume[index])
    return float(series.delta[index] / volume) if volume > 0.0 else 0.0


def _toxic_side(series: FootprintSeries, index: int) -> str | None:
    if index < POC_MIGRATION_BARS:
        return None
    delta = _normalized_delta(series, index)
    migration = float(series.poc[index] - series.poc[index - POC_MIGRATION_BARS])
    if delta > TOXIC_DELTA_THRESHOLD and migration > 0.0:
        return "ask"
    if delta < -TOXIC_DELTA_THRESHOLD and migration < 0.0:
        return "bid"
    return None


def quote_decision(
    series: FootprintSeries,
    index: int,
    strategy: str,
    *,
    cash: float,
    base_inventory: float,
    active_magnets: Mapping[int, ActiveMagnet] | Iterable[ActiveMagnet] = (),
    regime: str = "normal",
    tick_size: float | None = None,
) -> QuoteDecision:
    """Quote completed footprint ``index`` using only state known at its end."""

    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")
    if not 0 <= index < len(series):
        raise IndexError("quote index is outside the series")
    mark = float(series.close[index])
    val = float(series.val[index])
    vah = float(series.vah[index])
    if not (_finite_positive(mark) and _finite_positive(val) and _finite_positive(vah)):
        raise ValueError("value-area and close prices must be finite and positive")
    if val > vah:
        raise ValueError("VAL exceeds VAH")
    if tick_size is None:
        # FootprintSeries deliberately carries no asset label. The fallback is
        # convenient for HYPE-like unit fixtures; replay always supplies the
        # contracted per-asset tick explicitly.
        aligned = [
            tick
            for tick in TICK_SIZES.values()
            if abs(round(val / tick) * tick - val) < tick * 1e-7
        ]
        if not aligned:
            raise ValueError("footprint prices are not aligned to a contracted asset tick")
        tick_size = min(aligned)
    if tick_size not in TICK_SIZES.values():
        raise ValueError("tick_size must be one of the contracted asset ticks")

    equity = cash + base_inventory * mark
    if not _finite_positive(equity):
        raise RuntimeError("non-positive marked equity")
    inventory_fraction = base_inventory * mark / equity
    reservation_shift = 0.0
    if strategy != "symmetric_value" and abs(base_inventory) > _EPSILON:
        half_value_width = max((vah - val) / 2.0, tick_size)
        reservation_shift = -(
            inventory_fraction / MAX_INVENTORY_FRACTION
        ) * half_value_width

    bid = _round_bid(val + reservation_shift, tick_size)
    ask = _round_ask(vah + reservation_shift, tick_size)
    if bid <= 0.0:
        bid = tick_size
    if ask <= bid:
        ask = bid + tick_size

    magnet_target: float | None = None
    if strategy == "magnet_toxicity_inventory" and abs(base_inventory) > _EPSILON:
        magnets = [
            magnet
            for magnet in _normalise_magnets(active_magnets).values()
            if magnet.created_index <= index
        ]
        if base_inventory > 0.0:
            eligible = [magnet.price for magnet in magnets if magnet.price >= mark and magnet.price > bid]
            if eligible:
                magnet_target = min(eligible, key=lambda level: (level - mark, level))
                ask = _round_ask(magnet_target, tick_size)
        else:
            eligible = [magnet.price for magnet in magnets if magnet.price <= mark and magnet.price < ask]
            if eligible:
                magnet_target = max(eligible, key=lambda level: (level, -level))
                bid = _round_bid(magnet_target, tick_size)
        if ask <= bid:
            if base_inventory > 0.0:
                bid = max(tick_size, ask - tick_size)
            else:
                ask = bid + tick_size

    plan = inventory_plan(
        strategy,
        cash=cash,
        base_inventory=base_inventory,
        mark=mark,
        bid=bid,
        ask=ask,
    )
    toxic_side = _toxic_side(series, index) if strategy == "magnet_toxicity_inventory" else None
    bid_notional = 0.0 if toxic_side == "bid" else plan.bid_notional
    ask_notional = 0.0 if toxic_side == "ask" else plan.ask_notional
    session_id = int(series.session_id[index])
    session = SESSION_NAMES[session_id] if 0 <= session_id < len(SESSION_NAMES) else "Unknown"
    return QuoteDecision(
        index=index,
        strategy=strategy,
        mark=mark,
        bid=bid if bid_notional > 0.0 else None,
        ask=ask if ask_notional > 0.0 else None,
        bid_notional=bid_notional,
        ask_notional=ask_notional,
        inventory_fraction=plan.inventory_fraction,
        reservation_shift=float(reservation_shift),
        magnet_target=magnet_target,
        toxic_side=toxic_side,
        regime=regime,
        session=session,
    )


def fill_proxy(
    decision: QuoteDecision,
    sell_low: float,
    buy_high: float,
    fill_index: int | None = None,
) -> FillProxy:
    """Test a posted decision against aggressor extrema in exactly one later bar."""

    index = decision.index + 1 if fill_index is None else int(fill_index)
    if index != decision.index + 1:
        raise ValueError("a quote may be tested only on decision index + 1")
    bid_touched = bool(
        decision.bid is not None
        and decision.bid_notional > 0.0
        and math.isfinite(float(sell_low))
        and float(sell_low) <= decision.bid
    )
    ask_touched = bool(
        decision.ask is not None
        and decision.ask_notional > 0.0
        and math.isfinite(float(buy_high))
        and float(buy_high) >= decision.ask
    )
    ambiguous = bid_touched and ask_touched
    if ambiguous or not (bid_touched or ask_touched):
        side = None
        price = None
        notional = 0.0
    elif bid_touched:
        side = "buy"
        price = decision.bid
        notional = decision.bid_notional
    else:
        side = "sell"
        price = decision.ask
        notional = decision.ask_notional
    return FillProxy(
        decision_index=decision.index,
        fill_index=index,
        side=side,
        price=price,
        notional=float(notional),
        ambiguous=ambiguous,
        bid_touched=bid_touched,
        ask_touched=ask_touched,
    )


def _month_bounds(end_ts: np.ndarray, month: str) -> tuple[int, int]:
    try:
        start_dt = datetime.strptime(month, "%Y-%m").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise ValueError(f"invalid UTC month: {month!r}") from exc
    if start_dt.month == 12:
        next_dt = start_dt.replace(year=start_dt.year + 1, month=1)
    else:
        next_dt = start_dt.replace(month=start_dt.month + 1)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(next_dt.timestamp() * 1000)
    start = int(np.searchsorted(end_ts, start_ms, side="left"))
    end = int(np.searchsorted(end_ts, end_ms, side="left"))
    if end - start < 2:
        raise ValueError(f"month {month} has fewer than two footprints")
    return start, end


def _range_regimes(series: FootprintSeries) -> list[str]:
    """Causal 48-bar mean range versus the prior 300 such ATR observations."""

    count = len(series)
    ranges = np.asarray(series.high - series.low, dtype=float)
    closes = np.asarray(series.close, dtype=float)
    cumulative = np.concatenate(([0.0], np.cumsum(ranges)))
    atr_bps = np.full(count, np.nan, dtype=float)
    regimes = ["normal"] * count
    for index in range(ATR_BARS - 1, count):
        atr = (cumulative[index + 1] - cumulative[index + 1 - ATR_BARS]) / ATR_BARS
        if closes[index] > 0.0:
            atr_bps[index] = atr / closes[index] * 10_000.0
        history_start = max(ATR_BARS - 1, index - REGIME_LOOKBACK_BARS)
        history = atr_bps[history_start:index]
        history = history[np.isfinite(history)]
        if history.size:
            benchmark = float(np.median(history))
            if atr_bps[index] < REGIME_LOW_MULTIPLIER * benchmark:
                regimes[index] = "low"
            elif atr_bps[index] > REGIME_HIGH_MULTIPLIER * benchmark:
                regimes[index] = "high"
    return regimes


def _empty_breakdown() -> dict[str, Any]:
    return {
        "bars": 0,
        "fills": 0,
        "buy_fills": 0,
        "sell_fills": 0,
        "ambiguous_bars": 0,
        "turnover_usd": 0.0,
        "maker_fees_usd": 0.0,
        "marked_pnl_usd": 0.0,
        "return_on_starting_equity": 0.0,
        "quote_edge_after_fee_usd": 0.0,
        "markout_observations": {str(h): 0 for h in MARKOUT_HORIZONS},
        "mean_markout_bps": {str(h): None for h in MARKOUT_HORIZONS},
        "_markout_sums": {str(h): 0.0 for h in MARKOUT_HORIZONS},
    }


def _finish_breakdown(values: dict[str, Any]) -> dict[str, Any]:
    sums = values.pop("_markout_sums")
    for horizon in MARKOUT_HORIZONS:
        key = str(horizon)
        count = values["markout_observations"][key]
        values["mean_markout_bps"][key] = sums[key] / count if count else None
    for key in (
        "turnover_usd",
        "maker_fees_usd",
        "quote_edge_after_fee_usd",
        "marked_pnl_usd",
    ):
        values[key] = float(values[key])
    values["return_on_starting_equity"] = (
        values["marked_pnl_usd"] / STARTING_EQUITY_USD
    )
    return values


def _drawdown(equity_path: Sequence[float]) -> float:
    peak = float(equity_path[0])
    maximum = 0.0
    for equity in equity_path:
        peak = max(peak, float(equity))
        if peak > 0.0:
            maximum = max(maximum, (peak - float(equity)) / peak)
    return maximum


def replay_month(
    asset: str,
    series: FootprintSeries,
    strategy: str,
    month: str,
    *,
    _regimes: Sequence[str] | None = None,
    _decision_transform: Callable[[QuoteDecision], QuoteDecision] | None = None,
) -> dict[str, Any]:
    """Replay one independently reset asset/strategy UTC month.

    April and all other earlier observations can warm causal range and naked-POC
    state, but cash and inventory always reset to $100 and zero at the reporting
    month boundary.  Decisions ``i`` span ``i+1`` only.  A first inventory-cap
    breach terminates only this fold and is returned as an explicit result.

    The private transform hook is invoked exactly once on the completed
    baseline decision, before that decision is tested against ``i+1``.
    """

    if asset not in ASSETS:
        raise ValueError(f"unknown asset: {asset}")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")
    start, end = _month_bounds(series.end_ts, month)
    tick_size = TICK_SIZES[asset]
    regimes = list(_regimes) if _regimes is not None else _range_regimes(series)
    if len(regimes) != len(series):
        raise ValueError("range-regime state length does not match the footprint series")
    active: dict[int, ActiveMagnet] = {}
    for index in range(start):
        active = update_active_magnets(
            active,
            poc=float(series.poc[index]),
            low=float(series.low[index]),
            high=float(series.high[index]),
            index=index,
            tick_size=tick_size,
        )

    cash = STARTING_EQUITY_USD
    base_inventory = 0.0
    fee_rate = MAKER_FEE_BPS / 10_000.0
    fills_detail: list[dict[str, Any]] = []
    ambiguous_detail: list[dict[str, int]] = []
    inventory_values: list[float] = []
    base_inventory_values: list[float] = []
    equity_path: list[float] = [STARTING_EQUITY_USD]
    fees = 0.0
    turnover = 0.0
    completed_cycles = 0
    processed_decisions = 0
    cap_violation: dict[str, Any] | None = None
    session_breakdown = {name: _empty_breakdown() for name in SESSION_NAMES}
    regime_breakdown = {name: _empty_breakdown() for name in ("low", "normal", "high")}
    previous_equity = STARTING_EQUITY_USD

    for decision_index in range(start, end - 1):
        active = update_active_magnets(
            active,
            poc=float(series.poc[decision_index]),
            low=float(series.low[decision_index]),
            high=float(series.high[decision_index]),
            index=decision_index,
            tick_size=tick_size,
        )
        decision = quote_decision(
            series,
            decision_index,
            strategy,
            cash=cash,
            base_inventory=base_inventory,
            active_magnets=active,
            regime=regimes[decision_index],
            tick_size=tick_size,
        )
        if _decision_transform is not None:
            decision = _decision_transform(decision)
        processed_decisions += 1
        fill_index = decision_index + 1
        outcome = fill_proxy(
            decision,
            float(series.sell_low[fill_index]),
            float(series.buy_high[fill_index]),
            fill_index,
        )
        session_id = int(series.session_id[fill_index])
        session = SESSION_NAMES[session_id]
        regime = regimes[fill_index]
        session_breakdown[session]["bars"] += 1
        regime_breakdown[regime]["bars"] += 1
        if outcome.ambiguous:
            ambiguous_detail.append({"decision_index": decision_index, "fill_index": fill_index})
            session_breakdown[session]["ambiguous_bars"] += 1
            regime_breakdown[regime]["ambiguous_bars"] += 1

        post_fill_breach = False
        post_fill_equity = 0.0
        post_fill_fraction = 0.0
        if outcome.side is not None:
            assert outcome.price is not None
            side_sign = 1.0 if outcome.side == "buy" else -1.0
            quantity = outcome.notional / outcome.price
            prior_inventory = base_inventory
            fee = outcome.notional * fee_rate
            base_inventory += side_sign * quantity
            cash -= side_sign * outcome.notional + fee
            fees += fee
            turnover += outcome.notional
            if prior_inventory * side_sign < -_EPSILON:
                completed_cycles += 1
            post_fill_equity = cash + base_inventory * outcome.price
            post_fill_fraction = base_inventory * outcome.price / post_fill_equity
            post_fill_breach = _inventory_cap_exceeded(post_fill_fraction)
            edge = side_sign * (decision.mark - outcome.price) * quantity - fee
            detail = {
                "decision_index": decision_index,
                "fill_index": fill_index,
                "decision_timestamp_ms": int(series.end_ts[decision_index]),
                "fill_timestamp_ms": int(series.end_ts[fill_index]),
                "side": outcome.side,
                "price": outcome.price,
                "notional_usd": outcome.notional,
                "base_quantity": quantity,
                "maker_fee_usd": fee,
                "cash_after": cash,
                "base_inventory_after": base_inventory,
                "inventory_notional_at_fill": base_inventory * outcome.price,
                "equity_at_fill": post_fill_equity,
                "inventory_fraction_at_fill": post_fill_fraction,
                "decision_mark": decision.mark,
                "reservation_shift": decision.reservation_shift,
                "magnet_target": decision.magnet_target,
                "toxic_side": decision.toxic_side,
                "session": session,
                "regime": regime,
                "markout_bps": {str(horizon): None for horizon in MARKOUT_HORIZONS},
            }
            fills_detail.append(detail)
            for breakdown in (session_breakdown[session], regime_breakdown[regime]):
                breakdown["fills"] += 1
                breakdown[f"{outcome.side}_fills"] += 1
                breakdown["turnover_usd"] += outcome.notional
                breakdown["maker_fees_usd"] += fee
                breakdown["quote_edge_after_fee_usd"] += edge

        if post_fill_breach:
            breach_inventory_notional = base_inventory * outcome.price
            breach_magnitude = abs(post_fill_fraction) - MAX_INVENTORY_FRACTION
            cap_violation = {
                "phase": "post_fill",
                "index": fill_index,
                "timestamp_ms": int(series.end_ts[fill_index]),
                "mark_price": float(outcome.price),
                "inventory_notional_usd": float(breach_inventory_notional),
                "equity_usd": float(post_fill_equity),
                "inventory_fraction": float(post_fill_fraction),
                "absolute_inventory_fraction": float(abs(post_fill_fraction)),
                "limit_fraction": MAX_INVENTORY_FRACTION,
                "magnitude_fraction": float(breach_magnitude),
            }
            inventory_values.append(float(breach_inventory_notional))
            base_inventory_values.append(float(base_inventory))
            equity_path.append(float(post_fill_equity))
            bar_pnl = post_fill_equity - previous_equity
            session_breakdown[session]["marked_pnl_usd"] += bar_pnl
            regime_breakdown[regime]["marked_pnl_usd"] += bar_pnl
            previous_equity = post_fill_equity
            break

        close = float(series.close[fill_index])
        marked_equity = cash + base_inventory * close
        if not _finite_positive(marked_equity):
            raise RuntimeError(f"non-positive equity at {asset} {month} footprint {fill_index}")
        inventory_notional = base_inventory * close
        inventory_fraction = inventory_notional / marked_equity
        inventory_values.append(float(inventory_notional))
        bar_pnl = marked_equity - previous_equity
        session_breakdown[session]["marked_pnl_usd"] += bar_pnl
        regime_breakdown[regime]["marked_pnl_usd"] += bar_pnl
        previous_equity = marked_equity
        base_inventory_values.append(float(base_inventory))
        equity_path.append(float(marked_equity))
        if _inventory_cap_exceeded(inventory_fraction):
            cap_violation = {
                "phase": "marked",
                "index": fill_index,
                "timestamp_ms": int(series.end_ts[fill_index]),
                "mark_price": close,
                "inventory_notional_usd": float(inventory_notional),
                "equity_usd": float(marked_equity),
                "inventory_fraction": float(inventory_fraction),
                "absolute_inventory_fraction": float(abs(inventory_fraction)),
                "limit_fraction": MAX_INVENTORY_FRACTION,
                "magnitude_fraction": float(
                    abs(inventory_fraction) - MAX_INVENTORY_FRACTION
                ),
            }
            break

    if cap_violation is None:
        status = "completed"
        observation_end_exclusive = end
        terminal_base_inventory: float | None = base_inventory
        terminal_cash_before_close: float | None = cash
        terminal_mark: float | None = float(series.close[end - 1])
        terminal_notional = abs(base_inventory) * terminal_mark
        terminal_cost = terminal_notional * TERMINAL_LIQUIDATION_BPS / 10_000.0
        if terminal_notional > 0.0:
            cash += base_inventory * terminal_mark - terminal_cost
            turnover += terminal_notional
            base_inventory = 0.0
        equity_path.append(float(cash))
        ending_equity = cash
        terminal_pnl = cash - previous_equity
        terminal_session = SESSION_NAMES[int(series.session_id[end - 1])]
        terminal_regime = regimes[end - 1]
        session_breakdown[terminal_session]["marked_pnl_usd"] += terminal_pnl
        regime_breakdown[terminal_regime]["marked_pnl_usd"] += terminal_pnl
        terminal_liquidation_side = (
            "sell" if terminal_base_inventory > 0.0
            else "buy" if terminal_base_inventory < 0.0
            else None
        )
        reconciliation_error: float | None = float(
            cash
            - (
                terminal_cash_before_close
                + terminal_base_inventory * terminal_mark
                - terminal_cost
            )
        )
    else:
        status = "cap_violation"
        observation_end_exclusive = int(cap_violation["index"]) + 1
        terminal_base_inventory = None
        terminal_cash_before_close = None
        terminal_mark = None
        terminal_notional = 0.0
        terminal_cost = 0.0
        terminal_liquidation_side = None
        reconciliation_error = None
        ending_equity = previous_equity

    for detail in fills_detail:
        side_sign = 1.0 if detail["side"] == "buy" else -1.0
        for horizon in MARKOUT_HORIZONS:
            key = str(horizon)
            mark_index = int(detail["fill_index"]) + horizon
            if mark_index < observation_end_exclusive:
                markout = side_sign * (
                    float(series.close[mark_index]) / float(detail["price"]) - 1.0
                ) * 10_000.0
                detail["markout_bps"][key] = float(markout)
                for breakdown in (
                    session_breakdown[str(detail["session"])],
                    regime_breakdown[str(detail["regime"])],
                ):
                    breakdown["markout_observations"][key] += 1
                    breakdown["_markout_sums"][key] += markout

    pnl = ending_equity - STARTING_EQUITY_USD
    mean_inventory = float(np.mean(inventory_values)) if inventory_values else 0.0
    variance_inventory = float(np.var(inventory_values)) if inventory_values else 0.0
    max_abs_inventory = max((abs(value) for value in inventory_values), default=0.0)
    mean_base_inventory = (
        float(np.mean(base_inventory_values)) if base_inventory_values else 0.0
    )
    variance_base_inventory = (
        float(np.var(base_inventory_values)) if base_inventory_values else 0.0
    )
    max_abs_base_inventory = max(
        (abs(value) for value in base_inventory_values), default=0.0
    )
    markout_summary: dict[str, dict[str, float | int | None]] = {}
    for horizon in MARKOUT_HORIZONS:
        values = [
            detail["markout_bps"][str(horizon)]
            for detail in fills_detail
            if detail["markout_bps"][str(horizon)] is not None
        ]
        markout_summary[str(horizon)] = {
            "observations": len(values),
            "mean_bps": float(np.mean(values)) if values else None,
            "median_bps": float(np.median(values)) if values else None,
        }

    return {
        "asset": asset,
        "month": month,
        "strategy": strategy,
        "status": status,
        "metrics_scope": "full_fold" if status == "completed" else "through_cap_breach",
        "cap_violation": cap_violation,
        "start_index": start,
        "end_index_exclusive": observation_end_exclusive,
        "planned_end_index_exclusive": end,
        "decision_count": processed_decisions,
        "planned_decision_count": end - start - 1,
        "fills": len(fills_detail),
        "buy_fills": sum(detail["side"] == "buy" for detail in fills_detail),
        "sell_fills": sum(detail["side"] == "sell" for detail in fills_detail),
        "completed_cycles": completed_cycles,
        "starting_equity_usd": STARTING_EQUITY_USD,
        "ending_equity_usd": float(ending_equity) if status == "completed" else None,
        "pnl_usd": float(pnl) if status == "completed" else None,
        "return": float(pnl / STARTING_EQUITY_USD) if status == "completed" else None,
        "maximum_drawdown": (
            float(_drawdown(equity_path)) if status == "completed" else None
        ),
        "prefix_ending_equity_at_termination_usd": (
            float(ending_equity) if status == "cap_violation" else None
        ),
        "prefix_pnl_through_termination_usd": (
            float(pnl) if status == "cap_violation" else None
        ),
        "prefix_return_through_termination": (
            float(pnl / STARTING_EQUITY_USD) if status == "cap_violation" else None
        ),
        "prefix_maximum_drawdown_through_termination": (
            float(_drawdown(equity_path)) if status == "cap_violation" else None
        ),
        "turnover_usd": float(turnover),
        "turnover_multiple": float(turnover / STARTING_EQUITY_USD),
        "maker_fees_usd": float(fees),
        "terminal_liquidation_performed": (
            status == "completed" and terminal_notional > 0.0
        ),
        "terminal_liquidation_notional_usd": float(terminal_notional),
        "terminal_liquidation_cost_usd": float(terminal_cost),
        "terminal_mark": terminal_mark,
        "terminal_base_inventory_before_close": terminal_base_inventory,
        "terminal_cash_before_close": terminal_cash_before_close,
        "terminal_liquidation_side": terminal_liquidation_side,
        "ending_cash_usd": float(cash),
        "ending_base_inventory": float(base_inventory),
        "inventory_mean_usd": mean_inventory,
        "inventory_variance_usd2": variance_inventory,
        "inventory_max_abs_usd": float(max_abs_inventory),
        "base_inventory_mean": mean_base_inventory,
        "base_inventory_variance": variance_base_inventory,
        "base_inventory_max_abs": float(max_abs_base_inventory),
        "cash_inventory_terminal_reconciliation_error_usd": reconciliation_error,
        "ambiguous_bars": len(ambiguous_detail),
        "cap_violations": int(cap_violation is not None),
        "markouts": markout_summary,
        "session_breakdown": {
            key: _finish_breakdown(value) for key, value in session_breakdown.items()
        },
        "regime_breakdown": {
            key: _finish_breakdown(value) for key, value in regime_breakdown.items()
        },
        "fills_detail": fills_detail,
        "ambiguous_detail": ambiguous_detail,
    }


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    completed = [row for row in rows if row["status"] == "completed"]
    rejected = [row for row in rows if row["status"] == "cap_violation"]
    returns = [float(row["return"]) for row in completed]
    return {
        "status": "cap_violation" if rejected else "completed",
        "passes_inventory_cap": not rejected,
        "folds": len(rows),
        "performance_folds": len(completed),
        "completed_folds": len(completed),
        "rejected_folds": len(rejected),
        "fills": sum(int(row["fills"]) for row in completed),
        "completed_cycles": sum(int(row["completed_cycles"]) for row in completed),
        "pnl_usd": (
            float(sum(float(row["pnl_usd"]) for row in completed))
            if completed
            else None
        ),
        "mean_return": float(np.mean(returns)) if completed else None,
        "compounded_return": (
            float(np.prod([1.0 + value for value in returns]) - 1.0)
            if completed
            else None
        ),
        "worst_maximum_drawdown": (
            max(float(row["maximum_drawdown"]) for row in completed)
            if completed
            else None
        ),
        "turnover_usd": float(sum(float(row["turnover_usd"]) for row in completed)),
        "maker_fees_usd": float(
            sum(float(row["maker_fees_usd"]) for row in completed)
        ),
        "terminal_liquidation_cost_usd": float(
            sum(float(row["terminal_liquidation_cost_usd"]) for row in completed)
        ),
        "ambiguous_bars": sum(int(row["ambiguous_bars"]) for row in completed),
        "cap_violations": sum(int(row["cap_violations"]) for row in rejected),
        "rejected_prefix_fills": sum(int(row["fills"]) for row in rejected),
        "rejected_prefix_turnover_usd": float(
            sum(float(row["turnover_usd"]) for row in rejected)
        ),
        "rejected_prefix_maker_fees_usd": float(
            sum(float(row["maker_fees_usd"]) for row in rejected)
        ),
    }


def build_study(footprints: Mapping[str, FootprintSeries]) -> dict[str, Any]:
    """Run exactly the three fixed strategies on May, June, and July 2026."""

    if set(footprints) != set(ASSETS):
        raise ValueError(f"footprints must contain exactly {ASSETS!r}")
    regimes_by_asset = {asset: _range_regimes(footprints[asset]) for asset in ASSETS}
    rows = [
        replay_month(
            asset,
            footprints[asset],
            strategy,
            month,
            _regimes=regimes_by_asset[asset],
        )
        for strategy in STRATEGIES
        for asset in ASSETS
        for month in REPORT_MONTHS
    ]
    strategy_summary = {
        strategy: _aggregate([row for row in rows if row["strategy"] == strategy])
        for strategy in STRATEGIES
    }
    asset_summary = {
        asset: _aggregate([row for row in rows if row["asset"] == asset])
        for asset in ASSETS
    }
    return {
        "study": "inventory-aware passive ping-pong aggressor-touch proxy",
        "status": (
            "cap_violation"
            if any(row["status"] == "cap_violation" for row in rows)
            else "completed"
        ),
        "research_classification": "exploratory_source_already_accessed",
        "protocol": {
            "assets": list(ASSETS),
            "reporting_months_utc": list(REPORT_MONTHS),
            "warmup": "All footprints before each reporting month, including April 2026, warm only causal feature and active-magnet state; each asset/strategy/month account resets independently.",
            "strategies": list(STRATEGIES),
            "strategy_definitions": {
                "symmetric_value": "Quote completed-footprint VAL and VAH with equal 10% marked-equity dollar clips, limited only by the common 30% cap.",
                "linear_inventory": "Start from VAL/VAH, then apply the fixed linear increasing-side suppression, flat-limited unwind sizing, and reservation shift.",
                "magnet_toxicity_inventory": "Apply linear_inventory, use causal nearest active naked-POC levels only as inventory-unwind quote targets, and disable a fixed toxic side.",
            },
            "starting_equity_usd_per_asset_strategy_month": STARTING_EQUITY_USD,
            "quote_clip_fraction_of_marked_equity": CLIP_EQUITY_FRACTION,
            "maximum_absolute_inventory_fraction_of_marked_equity": MAX_INVENTORY_FRACTION,
            "maker_fee_bps_per_fill": MAKER_FEE_BPS,
            "terminal_liquidation_bps": TERMINAL_LIQUIDATION_BPS,
            "toxic_normalized_delta_threshold": TOXIC_DELTA_THRESHOLD,
            "toxic_poc_migration_bars": POC_MIGRATION_BARS,
            "range_atr_bars": ATR_BARS,
            "range_regime_prior_atr_lookback_bars": REGIME_LOOKBACK_BARS,
            "range_regime_low_multiplier": REGIME_LOW_MULTIPLIER,
            "range_regime_high_multiplier": REGIME_HIGH_MULTIPLIER,
            "markout_horizons_footprints": list(MARKOUT_HORIZONS),
            "fill_rule": "Decision after footprint i is live only during i+1. Bid: finite sell_low[i+1] <= bid; ask: finite buy_high[i+1] >= ask. A dual touch is ambiguous and fills neither side; otherwise at most one full quote fills at its posted price.",
            "inventory_accounting": "Signed base inventory and signed dollar inventory (base times mark) plus cash; maker fees debit cash. A completed fold closes remaining base at the last monthly close with the fixed liquidation cost; a rejected fold stops unliquidated at its breach state.",
            "cap_violation_policy": "The first post-fill or marked breach terminates and rejects only that fold. Its exact breach state and all metrics through that event remain reported; no later fill, markout, PnL, or terminal liquidation is claimed.",
            "asset_tick_sizes": dict(TICK_SIZES),
            "quote_rounding": "Bids round down and asks round up to the contracted asset tick; a zero-width value area is widened to one tick.",
            "same_bar_round_trip": False,
            "reservation_shift": "For either inventory strategy, both VAL/VAH quotes shift opposite signed inventory by (inventory fraction / 30%) times half the current value-area width, at least one tick, then round outward.",
            "linear_suppression": "The inventory-increasing side scales by max(0, 1-|inventory fraction|/30%); the reducing side cannot quote through flat. Exact post-fee side capacity enforces the cap.",
            "magnet_rule": "After i, older POCs touched by i retire and i's exact tick POC activates. Long inventory may place its ask at the nearest active level at/above the mark; short inventory may place its bid at the nearest level at/below the mark. No future touch information enters a quote.",
            "toxicity_rule": "Disable ask when delta/volume > 0.35 and 8-bar POC migration is positive; disable bid when delta/volume < -0.35 and migration is negative.",
            "range_regime": "Current 48-bar mean high-low range in close bps versus the median of up to 300 prior causal 48-bar observations: low below 0.75x, high above 1.25x, otherwise normal.",
            "completed_cycle_definition": "A fill opposing a nonzero pre-fill inventory counts one completed inventory-matching cycle event.",
            "inventory_statistics": "Time series of signed base times each fill bar close; variance is population variance and maximum is absolute dollar inventory.",
        },
        "limitations": [
            "This is an aggressor-touch proxy, not L2, L3, queue, latency, cancellation, partial-fill, or deployable execution simulation.",
            "Footprint extrema establish only that aggressor prices reached a posted level; they do not establish queue priority or executable size.",
            "The source has already been accessed, so all conclusions are exploratory. No strategy or parameter is selected from May-July outcomes.",
        ],
        "rejected_folds": sum(row["status"] == "cap_violation" for row in rows),
        "strategy_summary": strategy_summary,
        "asset_summary": asset_summary,
        "folds": rows,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def render_markdown(study: Mapping[str, Any]) -> str:
    """Render a compact, fully parameterized human-readable study report."""

    protocol = study["protocol"]
    lines = [
        "# Inventory-Aware Passive Ping-Pong Study",
        "",
        "## Scope and interpretation",
        "",
        "This is fixed, exploratory BTC/HYPE research on 300-aggTrade footprints. It is an **aggressor-touch proxy, not a queue simulation or deployable strategy**. The source had already been accessed. May, June, and July 2026 are reported independently; prior footprints (including April) only warm causal features and active naked-POC state.",
        f"- Rail status: **{study['status']}**; rejected folds: {study['rejected_folds']}. A rejected fold remains in this report, while its strategy cannot pass the inventory-cap rail.",
        "",
        "## Fixed protocol",
        "",
        f"- Strategies: {', '.join(protocol['strategies'])} (exactly these three; no tuning or sweep).",
        f"- `symmetric_value`: {protocol['strategy_definitions']['symmetric_value']}",
        f"- `linear_inventory`: {protocol['strategy_definitions']['linear_inventory']}",
        f"- `magnet_toxicity_inventory`: {protocol['strategy_definitions']['magnet_toxicity_inventory']}",
        f"- Independent reset: ${protocol['starting_equity_usd_per_asset_strategy_month']:.2f} per asset/strategy/month.",
        f"- Quote clip: {100 * protocol['quote_clip_fraction_of_marked_equity']:.1f}% of marked equity; absolute inventory cap: {100 * protocol['maximum_absolute_inventory_fraction_of_marked_equity']:.1f}%.",
        f"- Maker fee: {protocol['maker_fee_bps_per_fill']:.1f} bp per fill; terminal close cost: {protocol['terminal_liquidation_bps']:.1f} bp.",
        f"- Toxicity: |delta/volume| > {protocol['toxic_normalized_delta_threshold']:.2f} with aligned {protocol['toxic_poc_migration_bars']}-bar POC migration disables the aligned toxic quote side.",
        f"- Range regime: {protocol['range_atr_bars']}-bar mean range compared with up to {protocol['range_regime_prior_atr_lookback_bars']} prior observations; low < {protocol['range_regime_low_multiplier']:.2f}x and high > {protocol['range_regime_high_multiplier']:.2f}x prior median.",
        f"- Markouts: {', '.join(map(str, protocol['markout_horizons_footprints']))} footprint bars after each fill.",
        "- Causality: " + protocol["fill_rule"],
        "- Inventory: " + protocol["linear_suppression"],
        "- Reservation price: " + protocol["reservation_shift"],
        "- Active magnets: " + protocol["magnet_rule"],
        "- Cap breach handling: " + protocol["cap_violation_policy"],
        "",
        "## Strategy aggregate",
        "",
        "| strategy | status | folds | rejected | completed fills | completed cycles | completed PnL $ | completed mean return | completed worst MDD | completed turnover $ | completed fees $ | terminal cost $ | completed ambiguous | cap violations |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy in STRATEGIES:
        row = study["strategy_summary"][strategy]
        lines.append(
            f"| {strategy} | {row['status']} | {row['folds']} | {row['rejected_folds']} | {row['fills']} | {row['completed_cycles']} | {_fmt(row['pnl_usd'])} | {_fmt(None if row['mean_return'] is None else 100 * row['mean_return'])}% | {_fmt(None if row['worst_maximum_drawdown'] is None else 100 * row['worst_maximum_drawdown'])}% | {_fmt(row['turnover_usd'])} | {_fmt(row['maker_fees_usd'])} | {_fmt(row['terminal_liquidation_cost_usd'])} | {row['ambiguous_bars']} | {row['cap_violations']} |"
        )
    lines.extend([
        "",
        "## Independent folds",
        "",
        "| strategy | asset | month | status | fills | decisions | return through stop | PnL through stop $ | MDD | turnover | fees $ | inv max $ | ambiguous | breach phase | breach index | breach excess | m1 bps | m3 bps | m10 bps |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    for row in study["folds"]:
        violation = row["cap_violation"]
        fold_return = (
            row["return"]
            if row["status"] == "completed"
            else row["prefix_return_through_termination"]
        )
        fold_pnl = (
            row["pnl_usd"]
            if row["status"] == "completed"
            else row["prefix_pnl_through_termination_usd"]
        )
        fold_drawdown = (
            row["maximum_drawdown"]
            if row["status"] == "completed"
            else row["prefix_maximum_drawdown_through_termination"]
        )
        lines.append(
            "| {strategy} | {asset} | {month} | {status} | {fills} | {decisions}/{planned} | {ret}% | {pnl} | {mdd}% | {turnover} | {fees} | {imax} | {ambiguous} | {phase} | {index} | {magnitude}% | {m1} | {m3} | {m10} |".format(
                strategy=row["strategy"], asset=row["asset"], month=row["month"],
                status=row["status"], fills=row["fills"], decisions=row["decision_count"],
                planned=row["planned_decision_count"], ret=_fmt(100 * fold_return),
                pnl=_fmt(fold_pnl), mdd=_fmt(100 * fold_drawdown),
                turnover=_fmt(row["turnover_usd"]), fees=_fmt(row["maker_fees_usd"]),
                imax=_fmt(row["inventory_max_abs_usd"]), ambiguous=row["ambiguous_bars"],
                phase=violation["phase"] if violation else "NA",
                index=violation["index"] if violation else "NA",
                magnitude=_fmt(100 * violation["magnitude_fraction"]) if violation else "NA",
                m1=_fmt(row["markouts"]["1"]["mean_bps"]),
                m3=_fmt(row["markouts"]["3"]["mean_bps"]),
                m10=_fmt(row["markouts"]["10"]["mean_bps"]),
            )
        )
    lines.extend([
        "",
        "## Session and range-regime breakdown",
        "",
        "Each fold's JSON record contains session and causal range-regime tables with bar counts, marked PnL/return, fills by side, ambiguous bars, turnover, maker fees, quote-edge-after-fee proxy, and 1/3/10-bar markouts. These are descriptive slices, not parameter-selection results.",
        "",
        "## Limitations",
        "",
    ])
    lines.extend(f"- {item}" for item in study["limitations"])
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-path", type=Path, required=True, help="verified footprint300 .npz or external cache directory")
    parser.add_argument("--manifest-fingerprint", default=None, help="optional expected source manifest fingerprint")
    parser.add_argument("--output-dir", type=Path, default=HERE, help="JSON and Markdown destination")
    args = parser.parse_args(argv)
    footprints = load_footprint_cache(
        args.cache_path,
        manifest_fingerprint=args.manifest_fingerprint,
    )
    study = build_study(footprints)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "inventory_pingpong_study.json"
    markdown_path = args.output_dir / "INVENTORY_PINGPONG_STUDY.md"
    json_path.write_text(
        json.dumps(study, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(study), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(markdown_path), "folds": len(study["folds"])}, sort_keys=True))
    return 0


__all__ = [
    "ActiveMagnet",
    "InventoryPlan",
    "QuoteDecision",
    "FillProxy",
    "STRATEGIES",
    "REPORT_MONTHS",
    "inventory_plan",
    "quote_decision",
    "fill_proxy",
    "update_active_magnets",
    "replay_month",
    "build_study",
    "render_markdown",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
