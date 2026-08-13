#!/usr/bin/env python3
"""Deribit-only 300-print profile passive-quote replay.

A "300 tick" chart is interpreted here as completed, non-overlapping 300-trade
bars. It is not a latency claim and does not reconstruct a chart vendor's bar
settings. Profiles are computed from Deribit spot BTC_USDC prints only. A
profile POC becomes an active naked POC only after the 300th print, and is
retired by the first strictly later print at that tick. HVNs, LVNs and gaps are
profile annotations. Quotes are modeled fills under the existing conservative
queue-consumption rule; this is not realized PnL or an executable deployment.
"""
from __future__ import annotations
import heapq

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

PRINTS_PER_PROFILE = 300
PRICE_TICK_USD = 0.5
DECISION_CADENCE_MS = 1_000
CANCEL_REPRICE_MS = 1_000
MAX_BOOK_AGE_MS = 1_000
ORDER_SIZE_BTC = 0.001
INVENTORY_CAP_BTC = 0.002
QUEUE_AHEAD_FRACTIONS = (0.0, 0.5)
REFERENCE_DISTANCE_BPS = 2.0
HVN_FRACTION_OF_POC = 0.70
LVN_FRACTION_OF_POC = 0.20


@dataclass(frozen=True)
class Profile:
    available_ms: int
    poc: float
    hvn_prices: tuple[float, ...]
    lvn_prices: tuple[float, ...]
    gaps: tuple[tuple[float, float], ...]


def load_mm() -> Any:
    path = Path(__file__).with_name("deribit_mm_replay.py")
    spec = importlib.util.spec_from_file_location("_deribit_mm_replay", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load passive replay from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mm = load_mm()


def tick_price(price: float, tick_usd: float = PRICE_TICK_USD) -> float:
    """Map a print to a deterministic price tick without floating-point drift."""
    if tick_usd <= 0:
        raise ValueError("tick_usd must be positive")
    return round(round(float(price) / tick_usd) * tick_usd, 10)


def completed_profiles(prints: pd.DataFrame, *, prints_per_profile: int = PRINTS_PER_PROFILE,
                       tick_usd: float = PRICE_TICK_USD) -> list[Profile]:
    """Build only profiles whose final print has already occurred."""
    tape = mm.normalize_prints(prints)
    if prints_per_profile <= 0:
        raise ValueError("prints_per_profile must be positive")
    profiles: list[Profile] = []
    for start in range(0, len(tape) - prints_per_profile + 1, prints_per_profile):
        bar = tape.iloc[start:start + prints_per_profile].copy()
        bar["level"] = bar.price.map(lambda price: tick_price(float(price), tick_usd))
        volume = bar.groupby("level", sort=True).size().sort_index()
        poc = float(volume[volume.eq(volume.max())].index.min())
        hvns = tuple(float(price) for price, size in volume.items() if size >= volume.max() * HVN_FRACTION_OF_POC)
        # A LVN is a strictly interior, occupied local minimum, not an unobserved gap.
        levels = list(volume.index.astype(float))
        lvns = tuple(levels[index] for index in range(1, len(levels) - 1)
                     if volume.iloc[index] <= volume.max() * LVN_FRACTION_OF_POC
                     and volume.iloc[index] <= volume.iloc[index - 1]
                     and volume.iloc[index] <= volume.iloc[index + 1])
        gaps = tuple((levels[index] + tick_usd, levels[index + 1] - tick_usd)
                     for index in range(len(levels) - 1) if levels[index + 1] - levels[index] > 2 * tick_usd)
        profiles.append(Profile(int(bar.ts_ms.iloc[-1]), poc, hvns, lvns, gaps))
    return profiles


def active_profile_state(prints: pd.DataFrame, decision_ms: int, *, prints_per_profile: int = PRINTS_PER_PROFILE,
                         tick_usd: float = PRICE_TICK_USD) -> dict[str, Any]:
    """Return only completed POCs untouched by a strictly later print at decision time."""
    tape = mm.normalize_prints(prints)
    completed = completed_profiles(tape, prints_per_profile=prints_per_profile, tick_usd=tick_usd)
    observed = tape[tape.ts_ms <= decision_ms]
    naked: list[float] = []
    annotations: list[Profile] = []
    for profile in completed:
        if profile.available_ms >= decision_ms:
            continue
        annotations.append(profile)
        later = observed[observed.ts_ms > profile.available_ms]
        if not later.price.map(lambda price: tick_price(float(price), tick_usd)).eq(profile.poc).any():
            naked.append(profile.poc)
    latest = annotations[-1] if annotations else None
    return {
        "naked_pocs": tuple(naked),
        "hvn_prices": () if latest is None else latest.hvn_prices,
        "lvn_prices": () if latest is None else latest.lvn_prices,
        "gaps": () if latest is None else latest.gaps,
        "completed_profiles": len(annotations),
    }


def iter_profile_states(prints: pd.DataFrame, decision_times: Iterable[int], *, prints_per_profile: int = PRINTS_PER_PROFILE,
                        tick_usd: float = PRICE_TICK_USD) -> Iterable[tuple[int, dict[str, Any]]]:
    """Yield no-look-ahead profile states in one pass for a replay decision grid."""
    tape = mm.normalize_prints(prints)
    profiles = completed_profiles(tape, prints_per_profile=prints_per_profile, tick_usd=tick_usd)
    timestamps_by_tick: dict[float, np.ndarray] = {
        price: group.ts_ms.to_numpy(dtype=np.int64)
        for price, group in tape.assign(level=tape.price.map(lambda price: tick_price(float(price), tick_usd))).groupby("level", sort=False)
    }
    expiries = [
        int(timestamps_by_tick[profile.poc][np.searchsorted(timestamps_by_tick[profile.poc], profile.available_ms, side="right")])
        if np.searchsorted(timestamps_by_tick[profile.poc], profile.available_ms, side="right") < len(timestamps_by_tick[profile.poc])
        else None
        for profile in profiles
    ]
    next_profile, active, expiry_heap, latest = 0, {}, [], None
    for decision_ms in decision_times:
        while next_profile < len(profiles) and profiles[next_profile].available_ms < decision_ms:
            profile, expiry = profiles[next_profile], expiries[next_profile]
            latest = profile
            if expiry is None or expiry > decision_ms:
                active[next_profile] = profile.poc
                if expiry is not None:
                    heapq.heappush(expiry_heap, (expiry, next_profile))
            next_profile += 1
        while expiry_heap and expiry_heap[0][0] <= decision_ms:
            _, profile_index = heapq.heappop(expiry_heap)
            active.pop(profile_index, None)
        yield decision_ms, {
            "naked_pocs": tuple(active.values()),
            "hvn_prices": () if latest is None else latest.hvn_prices,
            "lvn_prices": () if latest is None else latest.lvn_prices,
            "gaps": () if latest is None else latest.gaps,
            "completed_profiles": next_profile,
        }


def _in_gap(price: float, gaps: Iterable[tuple[float, float]]) -> bool:
    return any(low <= price <= high for low, high in gaps)


def quote_sides(book: pd.Series | dict[str, Any], state: dict[str, Any], *,
                reference_distance_bps: float = REFERENCE_DISTANCE_BPS,
                tick_usd: float = PRICE_TICK_USD) -> tuple[str, ...]:
    """One-sided reversion quote toward nearest naked POC; do not quote into LVN/gaps.

    This is a passive *selection* rule, not a claim that a naked POC is support
    or resistance. A bid needs a higher POC; an ask needs a lower POC. The quote
    is suppressed if its price is in the most recent profile's LVN or gap, where
    the profile records thin/absent traded volume rather than a stable reference.
    """
    bid, ask = float(book["bid"]), float(book["ask"])
    mid = (bid + ask) / 2
    naked = tuple(float(price) for price in state["naked_pocs"])
    if not naked:
        return ()
    reference = min(naked, key=lambda price: abs(price - mid))
    distance_bps = (reference - mid) / mid * 10_000
    blocked_bid = tick_price(bid, tick_usd) in state["lvn_prices"] or _in_gap(bid, state["gaps"])
    blocked_ask = tick_price(ask, tick_usd) in state["lvn_prices"] or _in_gap(ask, state["gaps"])
    if distance_bps >= reference_distance_bps and not blocked_bid:
        return ("bid",)
    if distance_bps <= -reference_distance_bps and not blocked_ask:
        return ("ask",)
    return ()


def replay(snapshots: pd.DataFrame, prints: pd.DataFrame, *, queue_ahead_fraction: float,
           decision_cadence_ms: int = DECISION_CADENCE_MS, cancel_reprice_ms: int = CANCEL_REPRICE_MS,
           max_book_age_ms: int = MAX_BOOK_AGE_MS, order_size_btc: float = ORDER_SIZE_BTC,
           inventory_cap_btc: float = INVENTORY_CAP_BTC) -> dict[str, Any]:
    """Replay selected quotes with the shared, conservative modeled-fill rule."""
    if not 0 <= queue_ahead_fraction <= 1:
        raise ValueError("queue_ahead_fraction must be between zero and one")
    books, tape = mm.normalize_snapshots(snapshots), mm.normalize_prints(prints)
    if books.empty:
        return {"fills": [], "summary": {"modeled_fills": 0, "final_inventory_btc": 0.0}, "diagnostics": {"fresh_decisions": 0, "selected_decisions": 0}}
    active: dict[str, Any] = {"bid": None, "ask": None}
    inventory, fill_index, selected = 0.0, 0, 0
    fills: list[dict[str, Any]] = []
    print_rows = tape.to_dict("records")
    start = int(np.ceil(int(books.ts_ms.iloc[0]) / decision_cadence_ms) * decision_cadence_ms)
    fresh = 0

    def process(event: dict[str, Any]) -> None:
        nonlocal inventory
        for side in ("bid", "ask"):
            quote = active[side]
            if quote is None or not mm.is_fill_eligible(quote, event):
                continue
            quote.consumed_print_volume_btc += float(event["size"])
            if quote.consumed_print_volume_btc + 1e-15 < quote.required_print_volume_btc:
                continue
            before = inventory
            inventory += order_size_btc if side == "bid" else -order_size_btc
            immediate, markouts = mm.fill_markouts(side, quote.price, int(event["ts_ms"]), books,
                                                   order_size_btc=order_size_btc,
                                                   horizons_seconds=mm.MARKOUT_HORIZONS_SECONDS,
                                                   max_book_age_ms=mm.MAX_MARKOUT_BOOK_AGE_MS)
            fills.append({"side": side, "fill_ms": int(event["ts_ms"]), "price": quote.price,
                          "size_btc": order_size_btc, "inventory_before_btc": before,
                          "inventory_after_btc": inventory, "queue_ahead_btc": quote.queue_ahead_btc,
                          "immediate_executable_unwind_bps": immediate, "markouts": markouts})
            active[side] = None

    decision_times = range(start, int(books.ts_ms.iloc[-1]) + 1, decision_cadence_ms)
    for decision_ms, state in iter_profile_states(tape, decision_times):
        while fill_index < len(print_rows) and int(print_rows[fill_index]["ts_ms"]) <= decision_ms:
            process(print_rows[fill_index]); fill_index += 1
        book = mm.executable_book_at(books, decision_ms, max_age_ms=max_book_age_ms)
        if book is None:
            continue
        fresh += 1
        # The timeline is updated from only already-received completed profiles.
        sides = quote_sides(book, state)
        selected += bool(sides)
        for side in ("bid", "ask"):
            if active[side] is not None and active[side].expires_ms <= decision_ms:
                active[side] = None
            if side not in sides or active[side] is not None:
                continue
            next_inventory = inventory + (order_size_btc if side == "bid" else -order_size_btc)
            if -inventory_cap_btc <= next_inventory <= inventory_cap_btc:
                active[side] = mm.quote_for_side(side, book, decision_ms, queue_ahead_fraction=queue_ahead_fraction,
                                                 order_size_btc=order_size_btc, cancel_reprice_ms=cancel_reprice_ms)
    markouts = {
        str(horizon): [
            row["markouts"][str(horizon)]["executable_markout_bps"] for row in fills
            if row["markouts"][str(horizon)]["executable_markout_bps"] is not None
        ]
        for horizon in mm.MARKOUT_HORIZONS_SECONDS
    }
    return {"fills": fills, "summary": {"modeled_fills": len(fills), "final_inventory_btc": inventory,
            "max_abs_inventory_btc": max((abs(float(row["inventory_after_btc"])) for row in fills), default=0.0),
            "mean_executable_markout_bps": {
                horizon: (float(np.mean(values)) if values else None) for horizon, values in markouts.items()
            }},
            "diagnostics": {"fresh_decisions": fresh, "selected_decisions": selected,
            "completed_profiles": len(completed_profiles(tape)), "all_fills_are_modeled": True}}


def build_report(snapshots: pd.DataFrame, prints: pd.DataFrame,
                 queue_ahead_fractions: Iterable[float] = QUEUE_AHEAD_FRACTIONS) -> dict[str, Any]:
    results = [{"queue_ahead_fraction": float(fraction), **replay(snapshots, prints, queue_ahead_fraction=float(fraction))}
               for fraction in queue_ahead_fractions]
    return {"method": {"label": "Deribit-only 300-print profile passive-quote selection replay",
            "profile_rule": "Non-overlapping 300-print profiles; POC/HVN/LVN/gap annotations use configurable 0.5 USD ticks. A POC is naked after bar completion until a strictly later print retouches it.",
            "quote_rule": "Quote one side only toward the nearest active naked POC when at least 2 bps away; suppress the quote if its price is in the latest profile LVN or untraded gap.",
            "modeled_fill_rule": "Same queue-consumption sensitivity rule as deribit_mm_replay: later prints must consume configured displayed queue ahead plus order size.",
            "execution_venue": "Deribit BTC_USDC only; no Binance order, hedge, or BBO is modeled."},
            "coverage": mm.coverage(mm.normalize_snapshots(snapshots), mm.normalize_prints(prints)),
            "summary": {"scenarios": len(results), "all_results_are_modeled_sensitivity_fills": True,
                        "promotion_status": "research_only"},
            "limitations": ["A chart's '300 ticks' setting may use a different bar or tick convention; this replay uses 300 Deribit prints explicitly.", "POC/HVN/LVN/gap classification is descriptive and is not an arbitrage proof.", "Queue position, order acknowledgements, partial fills, fees, latency and realized PnL are not modeled.", "The strategy remains unhedged; its markouts are not a stat-arbitrage PnL claim."],
            "scenarios": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("basis/out/deribit_profile_mm_replay.json"))
    parser.add_argument("--queue-ahead-fractions", type=float, nargs="+", default=list(QUEUE_AHEAD_FRACTIONS))
    args = parser.parse_args()
    snapshots, prints = mm.fetch_replay_inputs()
    report = build_report(snapshots, prints, args.queue_ahead_fractions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
