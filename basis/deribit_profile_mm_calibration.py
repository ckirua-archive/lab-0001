#!/usr/bin/env python3
"""Fail-closed calibration sensitivities for Deribit BTC_USDC profile market making.

This is research infrastructure, not an execution backtest.  It deliberately
reports modeled fills and directional executable markouts as sensitivities and
never as PnL.  Queue position and timing are scenario assumptions: the shared
feed has no own-order lifecycle evidence from which to calibrate them.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CalibrationConfig:
    """Frozen candidate-grid and policy constants for deterministic research."""

    profile_length: int = 300
    tick_usd: float = 0.5
    reference_distance_bps: float = 2.0
    vwap_window_prints: int = 60
    inventory_skew_ticks: float = 2.0
    inventory_cap_btc: float = 0.003
    order_size_btc: float = 0.001
    max_levels: int = 3
    decision_cadence_ms: int = 1_000
    max_book_age_ms: int = 1_000
    max_markout_book_age_ms: int = 2_000
    selection_horizon_seconds: int = 5
    queue_ahead_fractions: tuple[float, ...] = (0.0, 0.5)
    quote_latency_ms: tuple[int, ...] = (0,)
    cancel_latency_ms: tuple[int, ...] = (1_000, 2_000)
    train_fractions: tuple[float, ...] = (0.60,)
    min_train_modeled_fills: int = 1
    min_train_executable_markouts: int = 1

    def __post_init__(self) -> None:
        if self.profile_length != 300:
            raise ValueError("the Deribit profile definition is exactly 300 non-overlapping prints")
        if self.tick_usd != 0.5:
            raise ValueError("the Deribit profile tick definition is exactly 0.5 USD")
        if self.vwap_window_prints != 60:
            raise ValueError("the inventory policy uses exactly a 60-print VWAP")
        if self.inventory_skew_ticks != 2.0:
            raise ValueError("the inventory policy uses exactly a two-tick skew")
        if self.inventory_cap_btc != 0.003:
            raise ValueError("the inventory policy hard cap is exactly 0.003 BTC")
        if self.max_levels != 3:
            raise ValueError("the inventory policy permits at most three L2 intents")
        if self.reference_distance_bps <= 0 or self.order_size_btc <= 0:
            raise ValueError("reference distance and order size must be positive")
        if self.decision_cadence_ms <= 0 or self.max_book_age_ms <= 0 or self.max_markout_book_age_ms <= 0:
            raise ValueError("decision and book-age parameters must be positive")
        if self.selection_horizon_seconds <= 0:
            raise ValueError("selection horizon must be positive")
        if not self.queue_ahead_fractions or any(not 0.0 <= value <= 1.0 for value in self.queue_ahead_fractions):
            raise ValueError("queue ahead fractions must be non-empty values from zero through one")
        if not self.quote_latency_ms or any(value < 0 for value in self.quote_latency_ms):
            raise ValueError("quote latency grid must contain non-negative milliseconds")
        if not self.cancel_latency_ms or any(value <= 0 for value in self.cancel_latency_ms):
            raise ValueError("cancel latency grid must contain positive milliseconds")
        if not self.train_fractions or any(not 0.0 < value < 1.0 for value in self.train_fractions):
            raise ValueError("train fractions must be strictly between zero and one")
        if self.min_train_modeled_fills <= 0 or self.min_train_executable_markouts <= 0:
            raise ValueError("minimum train evidence counts must be positive")


@dataclass(frozen=True)
class ChronologicalSplit:
    """One strict received-time split; OOS begins strictly after ``cutoff_ms``."""

    split_id: str
    cutoff_ms: int
    train_print_rows: int
    oos_print_rows: int
    train_snapshot_rows: int
    oos_snapshot_rows: int


@dataclass(frozen=True)
class FrozenConfiguration:
    """A train-selected scenario that is immutable during OOS evaluation."""

    queue_ahead_fraction: float
    quote_latency_ms: int
    cancel_latency_ms: int
    selection_horizon_seconds: int


@dataclass
class _ActiveQuote:
    quote: Any
    intent: Any
    level: int


def _load_module(name: str, filename: str) -> Any:
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not dynamically load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _modules() -> tuple[Any, Any, Any]:
    """Load existing local modules only when research is actually invoked."""
    return (
        _load_module("_calibration_deribit_mm", "deribit_mm_replay.py"),
        _load_module("_calibration_profile_replay", "deribit_profile_mm_replay.py"),
        _load_module("_calibration_inventory_policy", "deribit_inventory_quote_model.py"),
    )


def _chronological(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize supported received-time labels and stably order observations."""
    if "ts_ms" not in frame.columns:
        if "received_at_ms" not in frame.columns:
            raise ValueError("received-time column ts_ms or received_at_ms is required")
        frame = frame.assign(ts_ms=frame["received_at_ms"])
    result = frame.copy()
    result["ts_ms"] = pd.to_numeric(result["ts_ms"], errors="raise")
    # Stable sorting preserves source order where received timestamps coincide.
    return result.sort_values("ts_ms", kind="stable").reset_index(drop=True)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def make_chronological_splits(
    prints: pd.DataFrame,
    snapshots: pd.DataFrame | None = None,
    *,
    train_fractions: Iterable[float] = (0.60,),
    min_train_prints: int = 1,
    min_oos_prints: int = 1,
) -> list[ChronologicalSplit]:
    """Make strict, deterministic received-time train/OOS boundaries.

    A tie at the candidate boundary is entirely assigned to train, so no OOS
    decision may observe a print that is also present in its train evidence.
    """
    if min_train_prints < 1 or min_oos_prints < 1:
        raise ValueError("minimum split row counts must be positive")
    tape = _chronological(prints)
    books = _chronological(snapshots) if snapshots is not None else pd.DataFrame(columns=["ts_ms"])
    fractions = tuple(sorted(set(float(value) for value in train_fractions)))
    if any(not 0.0 < value < 1.0 for value in fractions):
        raise ValueError("train fractions must be strictly between zero and one")
    result: list[ChronologicalSplit] = []
    for fraction in fractions:
        if tape.empty:
            continue
        candidate = max(0, min(len(tape) - 1, int(math.floor(len(tape) * fraction)) - 1))
        cutoff = int(tape.ts_ms.iloc[candidate])
        train_rows = int(tape.ts_ms.le(cutoff).sum())
        oos_rows = int(tape.ts_ms.gt(cutoff).sum())
        if train_rows < min_train_prints or oos_rows < min_oos_prints:
            continue
        result.append(ChronologicalSplit(
            split_id=f"train_{fraction:.6f}", cutoff_ms=cutoff,
            train_print_rows=train_rows, oos_print_rows=oos_rows,
            train_snapshot_rows=int(books.ts_ms.le(cutoff).sum()) if not books.empty else 0,
            oos_snapshot_rows=int(books.ts_ms.gt(cutoff).sum()) if not books.empty else 0,
        ))
    return result


def chronological_split(frame: pd.DataFrame, *, train_fraction: float = 0.60) -> dict[str, Any]:
    """Return one received-time split and its disjoint train/OOS frames.

    This small convenience wrapper is intentionally data-access free.  Callers
    needing walk-forward splits should use :func:`make_chronological_splits`.
    """
    ordered = _chronological(frame)
    splits = make_chronological_splits(ordered, train_fractions=(train_fraction,))
    if not splits:
        return {"status": "insufficient_input", "train": ordered.iloc[0:0].copy(),
                "oos": ordered.iloc[0:0].copy(), "split": None}
    split = splits[0]
    return {
        "status": "split", "cutoff_ms": split.cutoff_ms, "split": asdict(split),
        "train": ordered.loc[ordered.ts_ms <= split.cutoff_ms].reset_index(drop=True),
        "oos": ordered.loc[ordered.ts_ms > split.cutoff_ms].reset_index(drop=True),
    }


def _scenario_grid(config: CalibrationConfig) -> tuple[FrozenConfiguration, ...]:
    return tuple(
        FrozenConfiguration(float(queue), int(quote_latency), int(cancel_latency), config.selection_horizon_seconds)
        for queue in sorted(set(config.queue_ahead_fractions))
        for quote_latency in sorted(set(config.quote_latency_ms))
        for cancel_latency in sorted(set(config.cancel_latency_ms))
    )


def _book_levels(book: pd.Series, max_levels: int) -> tuple[tuple[int, float, float, float, float], ...]:
    """Return only explicitly observed depth levels; missing levels are not zero."""
    levels: list[tuple[int, float, float, float, float]] = []
    for level in range(max_levels):
        if level == 0 and {"bid", "bid_size", "ask", "ask_size"}.issubset(book.index):
            bid, bid_size = float(book.bid), float(book.bid_size)
            ask, ask_size = float(book.ask), float(book.ask_size)
        else:
            columns = (f"bid_price_{level}", f"bid_size_{level}", f"ask_price_{level}", f"ask_size_{level}")
            if not set(columns).issubset(book.index):
                continue
            bid, bid_size, ask, ask_size = (float(book[column]) for column in columns)
        if bid > 0 and ask > 0 and bid_size > 0 and ask_size > 0 and bid < ask:
            levels.append((level, bid, bid_size, ask, ask_size))
    return tuple(levels)


def _policy_intents(
    book: pd.Series,
    state: dict[str, Any],
    vwap: float | None,
    inventory_btc: float,
    active: list[_ActiveQuote],
    config: CalibrationConfig,
    policy: Any,
) -> list[tuple[Any, int, float]]:
    """Apply the existing profile/VWAP/microprice reservation policy at placement."""
    levels = _book_levels(book, config.max_levels)
    if not levels or not state["naked_pocs"]:
        return []
    _, bid, bid_size, ask, ask_size = levels[0]
    l1_book = {"bid_price_0": bid, "bid_size_0": bid_size, "ask_price_0": ask, "ask_size_0": ask_size}
    if vwap is None:
        return []
    mid = (bid + ask) / 2.0
    poc = min((float(value) for value in state["naked_pocs"]), key=lambda price: abs(price - mid))
    fair = 0.50 * poc + 0.25 * float(vwap) + 0.25 * float(policy.microprice(l1_book))
    reservation = fair - (inventory_btc / config.inventory_cap_btc) * config.inventory_skew_ticks * config.tick_usd
    primary = "bid" if poc > mid else "ask" if poc < mid else None
    allowed = {primary} if primary is not None else set()
    if inventory_btc > 0:
        allowed.add("ask")
    elif inventory_btc < 0:
        allowed.add("bid")
    active_keys = {(item.intent.side, item.level) for item in active}
    candidates: list[tuple[Any, int, float]] = []
    for side, direction, price_index, size_index in (("bid", 1.0, 1, 2), ("ask", -1.0, 3, 4)):
        if side not in allowed:
            continue
        for level_record in levels:
            level, price, displayed_size = (level_record[0], level_record[price_index], level_record[size_index])
            if (side, level) in active_keys:
                continue
            distance_bps = direction * (reservation - price) / price * 10_000.0
            if distance_bps < config.reference_distance_bps:
                continue
            intent = policy.QuoteIntent(side, price, config.order_size_btc, level, reservation, inventory_btc)
            # Reserve every currently resting quote plus every candidate: a modeled
            # fill path is never allowed to cross the hard 0.003 BTC cap.
            try:
                policy.apply_fills(inventory_btc, [item.intent for item in active] + [item[0] for item in candidates] + [intent],
                                   inventory_cap_btc=config.inventory_cap_btc)
            except ValueError:
                continue
            candidates.append((intent, level, displayed_size))
    return candidates


def _input_status(snapshots: pd.DataFrame, evaluation_prints: pd.DataFrame, context_prints: pd.DataFrame,
                  config: CalibrationConfig) -> str | None:
    if snapshots.empty or evaluation_prints.empty:
        return "missing_received_time_bbo_or_prints"
    if len(context_prints) < config.profile_length or len(context_prints) < config.vwap_window_prints:
        return "insufficient_profile_or_vwap_history"
    return None


def _evaluate_scenario(
    snapshots: pd.DataFrame,
    evaluation_prints: pd.DataFrame,
    context_prints: pd.DataFrame,
    frozen: FrozenConfiguration,
    config: CalibrationConfig,
    *,
    require_exact_markout_endpoint: bool = False,
) -> dict[str, Any]:
    """Replay one sensitivity scenario with chronological point-in-time state."""
    mm, profile, policy = _modules()
    books = mm.normalize_snapshots(snapshots)
    events = mm.normalize_prints(evaluation_prints)
    book_timestamps = books.ts_ms.to_numpy(dtype=np.int64) if require_exact_markout_endpoint else None
    context = mm.normalize_prints(context_prints)
    unavailable_reason = _input_status(books, events, context, config)
    scenario = asdict(frozen)
    diagnostics: dict[str, Any] = {
        "fresh_decisions": 0, "decisions_with_profile": 0, "quoted_intents": 0,
        "modeled_fills": 0, "directional_markouts_evaluated": 0,
        "unavailable_markout_endpoints": 0, "max_abs_inventory_btc": 0.0,
        "hard_cap_breaches": 0, "observed_l2_levels": 0, "unavailable_l2_levels": 0,
    }
    if unavailable_reason is not None:
        return {"scenario": scenario, "status": "insufficient_input", "reason": unavailable_reason,
                "diagnostics": diagnostics, "modeled_fills_sensitivity": []}

    start = int(math.ceil(int(books.ts_ms.iloc[0]) / config.decision_cadence_ms) * config.decision_cadence_ms)
    end = int(books.ts_ms.iloc[-1])
    active: list[_ActiveQuote] = []
    fills: list[dict[str, Any]] = []
    inventory = 0.0
    event_index = 0
    event_rows = events.to_dict("records")
    context_timestamps = context.ts_ms.to_numpy(dtype=np.int64)
    context_prices = context.price.to_numpy(dtype=float)
    context_sizes = context["size"].to_numpy(dtype=float)

    def vwap_at(placement_ms: int) -> float | None:
        observed_end = int(np.searchsorted(context_timestamps, placement_ms, side="right"))
        if observed_end == 0:
            return None
        observed_start = max(0, observed_end - config.vwap_window_prints)
        return float(np.average(context_prices[observed_start:observed_end],
                                weights=context_sizes[observed_start:observed_end]))


    def process(event: dict[str, Any]) -> None:
        nonlocal inventory, active
        remaining: list[_ActiveQuote] = []
        for item in active:
            quote = item.quote
            if not mm.is_fill_eligible(quote, event):
                remaining.append(item)
                continue
            quote.consumed_print_volume_btc += float(event["size"])
            if quote.consumed_print_volume_btc + 1e-15 < quote.required_print_volume_btc:
                remaining.append(item)
                continue
            next_inventory = inventory + (config.order_size_btc if quote.side == "bid" else -config.order_size_btc)
            if abs(next_inventory) > config.inventory_cap_btc + 1e-15:
                diagnostics["hard_cap_breaches"] += 1
                continue
            before = inventory
            inventory = next_inventory
            if require_exact_markout_endpoint:
                immediate, _ = mm.fill_markouts(
                    quote.side, quote.price, int(event["ts_ms"]), books,
                    order_size_btc=config.order_size_btc,
                    horizons_seconds=(),
                    max_book_age_ms=config.max_markout_book_age_ms,
                )
                endpoint_ms = int(event["ts_ms"]) + frozen.selection_horizon_seconds * 1_000
                endpoint_index = int(np.searchsorted(book_timestamps, endpoint_ms, side="left"))
                endpoint_book = None
                if endpoint_index < len(books) and int(book_timestamps[endpoint_index]) == endpoint_ms:
                    candidate = books.iloc[endpoint_index]
                    unwind_size_column = "bid_size" if quote.side == "bid" else "ask_size"
                    if float(candidate[unwind_size_column]) + 1e-15 >= config.order_size_btc:
                        endpoint_book = candidate
                if endpoint_book is None:
                    value = None
                else:
                    unwind_price = float(endpoint_book.bid if quote.side == "bid" else endpoint_book.ask)
                    direction = 1.0 if quote.side == "bid" else -1.0
                    value = direction * (unwind_price - quote.price) / quote.price * 10_000.0
            else:
                immediate, raw_markouts = mm.fill_markouts(
                    quote.side, quote.price, int(event["ts_ms"]), books,
                    order_size_btc=config.order_size_btc,
                    horizons_seconds=(frozen.selection_horizon_seconds,),
                    max_book_age_ms=config.max_markout_book_age_ms,
                )
                value = raw_markouts[str(frozen.selection_horizon_seconds)]["executable_markout_bps"]
            if value is None:
                diagnostics["unavailable_markout_endpoints"] += 1
            else:
                diagnostics["directional_markouts_evaluated"] += 1
            fills.append({
                "label": "modeled_fill_sensitivity_not_pnl",
                "side": quote.side,
                "fill_ms": int(event["ts_ms"]), "price": float(quote.price),
                "size_btc": config.order_size_btc, "level": item.level,
                "inventory_before_btc": before, "inventory_after_btc": inventory,
                "queue_ahead_btc_sensitivity": float(quote.queue_ahead_btc),
                "immediate_executable_unwind_bps_sensitivity": immediate,
                "directional_later_executable_markout_bps_sensitivity": value,
                "markout_endpoint_status": "available" if value is not None else "unavailable",
            })
        active = remaining

    # This iterator advances monotonically over placement times.  It publishes a
    # profile only after completion and removes a POC at its strictly later
    # retouch, so the state contains only information received by this placement.
    for placement_ms, state in profile.iter_profile_states(
        context, range(start + frozen.quote_latency_ms, end + 1, config.decision_cadence_ms),
        prints_per_profile=config.profile_length, tick_usd=config.tick_usd,
    ):
        while event_index < len(event_rows) and int(event_rows[event_index]["ts_ms"]) <= placement_ms:
            process(event_rows[event_index])
            event_index += 1
        active = [item for item in active if item.quote.expires_ms > placement_ms]
        book = mm.executable_book_at(books, placement_ms, max_age_ms=config.max_book_age_ms)
        if book is None:
            continue
        diagnostics["fresh_decisions"] += 1
        if not state["naked_pocs"]:
            continue
        diagnostics["decisions_with_profile"] += 1
        level_count = len(_book_levels(book, config.max_levels))
        diagnostics["observed_l2_levels"] = max(diagnostics["observed_l2_levels"], level_count)
        diagnostics["unavailable_l2_levels"] = max(diagnostics["unavailable_l2_levels"], config.max_levels - level_count)
        for intent, level, displayed_size in _policy_intents(book, state, vwap_at(placement_ms), inventory, active, config, policy):
            queue_ahead = frozen.queue_ahead_fraction * displayed_size
            resting = mm.RestingQuote(
                side=intent.side, price=float(intent.price), displayed_size=float(displayed_size), placed_ms=placement_ms,
                expires_ms=placement_ms + frozen.cancel_latency_ms, queue_ahead_btc=queue_ahead,
                required_print_volume_btc=queue_ahead + config.order_size_btc,
            )
            active.append(_ActiveQuote(resting, intent, level))
            diagnostics["quoted_intents"] += 1
        diagnostics["max_abs_inventory_btc"] = max(diagnostics["max_abs_inventory_btc"], abs(inventory))

    diagnostics["modeled_fills"] = len(fills)
    values = [item["directional_later_executable_markout_bps_sensitivity"] for item in fills
              if item["directional_later_executable_markout_bps_sensitivity"] is not None]
    return {
        "scenario": scenario,
        "status": "evaluated" if diagnostics["fresh_decisions"] else "insufficient_input",
        "reason": None if diagnostics["fresh_decisions"] else "no_fresh_received_time_bbo_decisions",
        "diagnostics": diagnostics,
        "summary": {
            "mean_directional_later_executable_markout_bps_sensitivity": None if not values else float(np.mean(values)),
            "all_fills_are_modeled_sensitivities_not_pnl": True,
        },
        "modeled_fills_sensitivity": fills,
    }


def fit_profile_policy_parameters(train_snapshots: pd.DataFrame, train_prints: pd.DataFrame,
                                  config: CalibrationConfig) -> dict[str, Any]:
    """Fit only on train data via later executable directional-markout evidence."""
    scenarios = [_evaluate_scenario(train_snapshots, train_prints, train_prints, candidate, config)
                 for candidate in _scenario_grid(config)]
    eligible = [
        result for result in scenarios
        if result["status"] == "evaluated"
        and result["diagnostics"]["modeled_fills"] >= config.min_train_modeled_fills
        and result["diagnostics"]["directional_markouts_evaluated"] >= config.min_train_executable_markouts
        and result["summary"]["mean_directional_later_executable_markout_bps_sensitivity"] is not None
    ]
    if not eligible:
        return {
            "status": "insufficient_input", "selected": None,
            "candidates": scenarios,
            "evidence": {"selection_metric": "mean directional later executable markout sensitivity, train only",
                         "eligible_scenarios": 0, "required_modeled_fills": config.min_train_modeled_fills,
                         "required_executable_markouts": config.min_train_executable_markouts,
                         "frozen_before_oos": False},
            "promotion_eligible": False,
        }
    selected_result = min(
        eligible,
        key=lambda item: (-float(item["summary"]["mean_directional_later_executable_markout_bps_sensitivity"]),
                          item["scenario"]["queue_ahead_fraction"], item["scenario"]["quote_latency_ms"],
                          item["scenario"]["cancel_latency_ms"]),
    )
    selected = selected_result["scenario"]
    return {
        "status": "fitted", "selected": selected, "candidates": scenarios,
        "evidence": {"selection_metric": "mean directional later executable markout sensitivity, train only",
                     "eligible_scenarios": len(eligible), "selected_train_diagnostics": selected_result["diagnostics"],
                     "selected_train_markout_sensitivity": selected_result["summary"]["mean_directional_later_executable_markout_bps_sensitivity"],
                     "frozen_before_oos": True},
        "promotion_eligible": False,
    }


def freeze_selected_configuration(fit: Mapping[str, Any]) -> FrozenConfiguration | None:
    """Turn only a successful train selection into an immutable OOS configuration."""
    selected = fit.get("selected")
    if fit.get("status") != "fitted" or not isinstance(selected, Mapping):
        return None
    try:
        return FrozenConfiguration(
            queue_ahead_fraction=float(selected["queue_ahead_fraction"]),
            quote_latency_ms=int(selected["quote_latency_ms"]),
            cancel_latency_ms=int(selected["cancel_latency_ms"]),
            selection_horizon_seconds=int(selected["selection_horizon_seconds"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _candidate_markouts(candidate: Mapping[str, Any]) -> list[float]:
    """Extract only explicitly available train markouts from a generic candidate."""
    raw = candidate.get("train_directional_markouts_bps",
                        candidate.get("directional_later_executable_markout_bps_sensitivity", ()))
    if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes, Mapping)):
        return []
    return [float(value) for value in raw if value is not None and np.isfinite(float(value))]


def fit_frozen_parameters(train: pd.DataFrame, candidates: Iterable[Mapping[str, Any]], *,
                          horizon_ms: int = 5_000) -> dict[str, Any]:
    """Purely select a frozen candidate from train-only directional markouts.

    Candidate evidence must be supplied under
    ``train_directional_markouts_bps`` (or the longer sensitivity key). Missing
    observations are excluded, never converted to zero, and no OOS input is
    accepted by this selector.
    """
    if horizon_ms <= 0:
        raise ValueError("horizon_ms must be positive")
    rows = _chronological(train)
    evidence: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            continue
        markouts = _candidate_markouts(candidate)
        evidence.append({
            "candidate_index": index, "configuration": _json_value(dict(candidate)),
            "evaluated_markouts": len(markouts),
            "unavailable_endpoints": 0,
            "mean_directional_later_executable_markout_bps_sensitivity": None if not markouts else float(np.mean(markouts)),
        })
    eligible = [item for item in evidence if item["mean_directional_later_executable_markout_bps_sensitivity"] is not None]
    if rows.empty or not eligible:
        return {"status": "insufficient_input", "frozen": None, "train": {"rows": len(rows), "candidates": evidence},
                "promotion_eligible": False}
    selected = min(eligible, key=lambda item: (-float(item["mean_directional_later_executable_markout_bps_sensitivity"]),
                                                int(item["candidate_index"])))
    return {"status": "fitted", "frozen": selected["configuration"], "selected": selected["configuration"],
            "train": {"rows": len(rows), "candidates": evidence, "selection_horizon_ms": horizon_ms},
            "promotion_eligible": False}


def _fixture_markout_price(row: pd.Series) -> float | None:
    """Return an observed fixture mark only; never infer one from later rows."""
    def finite_positive(value: Any) -> float | None:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if np.isfinite(numeric) and numeric > 0 else None

    if "price" in row.index:
        return finite_positive(row["price"])
    if {"bid", "ask"}.issubset(row.index):
        bid, ask = (finite_positive(row[column]) for column in ("bid", "ask"))
        if bid is None or ask is None:
            return None
        return (bid + ask) / 2.0
    return None


def _evaluate_fixture_oos(oos: pd.DataFrame, frozen: Mapping[str, Any] | FrozenConfiguration | None,
                          horizon_ms: int) -> dict[str, Any]:
    """Evaluate simple fixture rows only at their exact received-time endpoint."""
    if horizon_ms <= 0:
        return {
            "status": "insufficient_input", "reason": "horizon_ms_must_be_positive",
            "frozen_parameters": frozen, "markout_observations": [],
            "unavailable_markout_endpoints": 0, "markout_endpoint_status": "unavailable",
            "markout_bps_sensitivity": None, "pnl_status": "unavailable", "pnl": None,
            "promotion_eligible": False,
        }
    rows = _chronological(oos)
    endpoint_rows = {int(timestamp): row for timestamp, row in rows.set_index("ts_ms", drop=False).iterrows()}
    observations: list[dict[str, Any]] = []
    unavailable = 0
    for _, row in rows.iterrows():
        observation_ms = int(row["ts_ms"])
        endpoint_ms = observation_ms + horizon_ms
        endpoint = endpoint_rows.get(endpoint_ms)
        start_price = _fixture_markout_price(row)
        end_price = _fixture_markout_price(endpoint) if endpoint is not None else None
        if endpoint is None or start_price is None or end_price is None:
            unavailable += 1
            continue
        observations.append({
            "observation_ms": observation_ms,
            "endpoint_ms": endpoint_ms,
            "markout_bps_sensitivity": float((end_price - start_price) / start_price * 10_000.0),
        })
    values = [item["markout_bps_sensitivity"] for item in observations]
    return {
        "status": "evaluated" if observations else "insufficient_input",
        "reason": None if observations else "no_exact_markout_endpoints",
        "frozen_parameters": frozen,
        "markout_observations": observations,
        "unavailable_markout_endpoints": unavailable,
        "markout_endpoint_status": (
            "available" if unavailable == 0 else "unavailable" if not observations else "partially_unavailable"
        ),
        "markout_bps_sensitivity": None if not values else float(np.mean(values)),
        "pnl_status": "unavailable",
        "pnl": None,
        "promotion_eligible": False,
    }


def evaluate_oos_without_lookahead(
    history_prints: pd.DataFrame,
    oos_snapshots: pd.DataFrame,
    oos_prints: pd.DataFrame,
    frozen: FrozenConfiguration | None,
    config: CalibrationConfig,
    *,
    require_exact_markout_endpoint: bool = False,
) -> dict[str, Any]:
    """Evaluate a train-frozen scenario OOS from received history plus OOS prints."""
    if frozen is None:
        return {"status": "insufficient_input", "reason": "no_train_frozen_configuration", "scenarios": [],
                "diagnostics": {"no_lookahead": True}, "promotion_eligible": False}
    # The caller supplies pre-OOS history only.  Combining it with OOS prints is
    # safe because _evaluate_scenario slices this frame at every placement time.
    received_context = pd.concat([history_prints, oos_prints], ignore_index=True)
    result = _evaluate_scenario(
        oos_snapshots, oos_prints, received_context, frozen, config,
        require_exact_markout_endpoint=require_exact_markout_endpoint,
    )
    return {
        "status": result["status"], "reason": result["reason"], "frozen_configuration": asdict(frozen),
        "scenarios": [result], "diagnostics": {"no_lookahead": True, **result["diagnostics"]},
        "promotion_eligible": False,
    }


def evaluate_oos(oos: Mapping[str, Any] | pd.DataFrame,
                 frozen: Mapping[str, Any] | FrozenConfiguration | None, *,
                 horizon_ms: int = 5_000) -> dict[str, Any]:
    """Evaluate frozen OOS data without accepting a later-than-requested endpoint.

    A simple DataFrame is supported for fixture consumers and is evaluated only
    against exact ``ts_ms + horizon_ms`` rows.  The full-engine mapping form
    continues to require explicit history, snapshots, and print frames.
    """
    if isinstance(oos, pd.DataFrame):
        return _evaluate_fixture_oos(oos, frozen, horizon_ms)
    if horizon_ms <= 0 or horizon_ms % 1_000:
        return {"status": "insufficient_input", "reason": "horizon_ms_must_be_positive_whole_seconds",
                "evaluated": [], "promotion_eligible": False}
    if not isinstance(oos, Mapping) or not {"history_prints", "oos_snapshots", "oos_prints"}.issubset(oos):
        return {"status": "insufficient_input", "reason": "history_and_oos_frames_required",
                "evaluated": [], "promotion_eligible": False}
    if isinstance(frozen, FrozenConfiguration):
        scenario = frozen
    elif isinstance(frozen, Mapping):
        try:
            scenario = FrozenConfiguration(
                queue_ahead_fraction=float(frozen["queue_ahead_fraction"]),
                quote_latency_ms=int(frozen["quote_latency_ms"]),
                cancel_latency_ms=int(frozen["cancel_latency_ms"]),
                selection_horizon_seconds=int(horizon_ms // 1_000),
            )
        except (KeyError, TypeError, ValueError):
            scenario = None
    else:
        scenario = None
    config = CalibrationConfig(selection_horizon_seconds=int(horizon_ms // 1_000))
    result = evaluate_oos_without_lookahead(
        oos["history_prints"], oos["oos_snapshots"], oos["oos_prints"], scenario, config,
        require_exact_markout_endpoint=True,
    )
    return {"status": result["status"], "frozen": result.get("frozen_configuration"),
            "evaluated": result["scenarios"], "diagnostics": result["diagnostics"],
            "promotion_eligible": False}


def _evidence_completeness() -> dict[str, bool]:
    """Unavailable own-order evidence is explicit, never imputed as a zero."""
    return {
        "chronological_inputs": True,
        "own_order_lifecycle_complete": False,
        "l2_queue_cancel_calibration": False,
        "partial_fills": False,
        "verified_fees": False,
        "calibrated_latency": False,
        "observed_inventory_liquidation": False,
        "reconciled_ledger": False,
    }


def calibrate_profile_policy(snapshots: pd.DataFrame, prints: pd.DataFrame,
                             config: CalibrationConfig = CalibrationConfig()) -> dict[str, Any]:
    """Build a JSON-serializable chronological train/OOS calibration report."""
    mm, _, _ = _modules()
    try:
        books = mm.normalize_snapshots(snapshots)
        tape = mm.normalize_prints(prints)
    except (TypeError, ValueError) as error:
        return _json_value({
            "method": {"venue": "Deribit BTC_USDC only", "actual_fill_pnl_status": "unavailable"},
            "config": asdict(config), "train_fitting_evidence": [], "oos_diagnostics": [], "scenario_counts": {},
            "evidence_completeness": _evidence_completeness(),
            "promotion_gate": {"promotion_status": "no_promotion", "promotion_eligible": False,
                               "reason": f"invalid_received_time_inputs: {error}"},
        })
    splits = make_chronological_splits(tape, books, train_fractions=config.train_fractions,
                                       min_train_prints=config.profile_length, min_oos_prints=1)
    train_reports: list[dict[str, Any]] = []
    oos_reports: list[dict[str, Any]] = []
    total_candidates = 0
    total_oos_scenarios = 0
    hard_cap_breaches = 0
    for split in splits:
        train_prints = tape.loc[tape.ts_ms <= split.cutoff_ms].reset_index(drop=True)
        train_books = books.loc[books.ts_ms <= split.cutoff_ms].reset_index(drop=True)
        oos_prints = tape.loc[tape.ts_ms > split.cutoff_ms].reset_index(drop=True)
        oos_books = books.loc[books.ts_ms > split.cutoff_ms].reset_index(drop=True)
        fit = fit_profile_policy_parameters(train_books, train_prints, config)
        frozen = freeze_selected_configuration(fit)
        # The evaluator appends OOS prints itself then slices them at each placement
        # timestamp before profile/VWAP construction; it never exposes future data.
        oos = evaluate_oos_without_lookahead(train_prints, oos_books, oos_prints, frozen, config)
        train_reports.append({"split": asdict(split), **fit})
        oos_reports.append({"split": asdict(split), **oos})
        total_candidates += len(fit["candidates"])
        total_oos_scenarios += len(oos["scenarios"])
        hard_cap_breaches += sum(
            int(candidate["diagnostics"].get("hard_cap_breaches", 0)) for candidate in fit["candidates"]
        ) + int(oos["diagnostics"].get("hard_cap_breaches", 0))
    risk_counters = {
        "hard_cap_breaches": hard_cap_breaches,
        "unknown_terminal_order_states": 0,
        "unresolved_eligible_sequence_gaps": 0,
    }
    report = {
        "method": {
            "label": "Deribit BTC_USDC 300-print inventory-aware passive-MM calibration sensitivity",
            "venue_scope": "Deribit BTC_USDC only; no Binance data, hedge, or cross-venue execution",
            "profile_rule": "300 non-overlapping prints at 0.5 USD ticks; POC/HVN/LVN/gap definitions are unchanged; naked POC retires only on a strictly later retouch.",
            "policy_rule": "Up to three observed L2 intents use 60-print VWAP, L1 microprice, naked POC reservation, two-tick inventory skew, and a 0.003 BTC cap.",
            "queue_and_timing": "Queue fractions and quote/cancel latency are sensitivity grids, not calibrated execution parameters.",
            "actual_fill_pnl_status": "unavailable",
            "all_simulated_fills_and_markouts_are_sensitivities_not_pnl": True,
        },
        "config": asdict(config),
        "coverage": mm.coverage(books, tape),
        "train_fitting_evidence": train_reports,
        "oos_diagnostics": oos_reports,
        "scenario_counts": {"chronological_splits": len(splits), "train_candidate_scenarios": total_candidates,
                            "oos_frozen_scenarios": total_oos_scenarios},
        "evidence_completeness": _evidence_completeness(),
        "risk_counters": risk_counters,
        "risk_counter_interpretation": {
            "hard_cap_breaches": "count of modeled sensitivity paths only",
            "unknown_terminal_order_states": "numeric gate input only; actual own-order terminal states are unavailable",
            "unresolved_eligible_sequence_gaps": "numeric gate input only; actual own-order sequence evidence is unavailable",
        },
        "promotion_gate": {
            "promotion_status": "no_promotion", "promotion_eligible": False,
            "reason": "Unconditional research-only gate: own-order lifecycle, queue, timing, partial-fill, fee, and reconciliation evidence is unavailable.",
        },
        "actual_fill_pnl_status": "unavailable",
    }
    return _json_value(report)


def build_report(snapshots: pd.DataFrame, prints: pd.DataFrame | None = None,
                 config: CalibrationConfig = CalibrationConfig(), *,
                 candidates: Iterable[Mapping[str, Any]] | None = None,
                 horizon_ms: int = 5_000) -> dict[str, Any]:
    """Build the full report or a fail-closed single-frame compatibility report."""
    if prints is not None:
        return calibrate_profile_policy(snapshots, prints, config)
    if horizon_ms <= 0:
        return {
            "status": "insufficient_input", "reason": "horizon_ms_must_be_positive",
            "pnl_status": "unavailable", "pnl": None, "promotion_eligible": False,
            "promotion_gate": {"promotion_status": "no_promotion", "promotion_eligible": False},
        }
    try:
        split = chronological_split(snapshots)
    except (TypeError, ValueError) as error:
        return {
            "status": "insufficient_input", "reason": f"invalid_received_time_inputs: {error}",
            "pnl_status": "unavailable", "pnl": None, "promotion_eligible": False,
            "promotion_gate": {"promotion_status": "no_promotion", "promotion_eligible": False},
        }
    fit = fit_frozen_parameters(split["train"], () if candidates is None else candidates, horizon_ms=horizon_ms)
    evaluation: dict[str, Any] | None = None
    if fit["status"] == "fitted":
        evaluation = evaluate_oos(split["oos"], fit["frozen"], horizon_ms=horizon_ms)
    status = "evaluated" if evaluation is not None and evaluation["status"] == "evaluated" else "insufficient_input"
    return {
        "status": status,
        "reason": None if status == "evaluated" else "insufficient_train_or_exact_oos_markout_evidence",
        "split": split,
        "train_fitting_evidence": fit,
        "oos_evaluation": evaluation,
        "pnl_status": "unavailable",
        "pnl": None,
        "promotion_eligible": False,
        "promotion_gate": {"promotion_status": "no_promotion", "promotion_eligible": False},
    }


def main() -> None:
    """Load shared Deribit BBO/prints only when invoked as a CLI and persist JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("out") / "deribit_profile_mm_calibration.json")
    args = parser.parse_args()
    mm, _, _ = _modules()
    snapshots, prints = mm.fetch_replay_inputs()
    report = calibrate_profile_policy(snapshots, prints)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps(report["promotion_gate"], sort_keys=True))


if __name__ == "__main__":
    main()
