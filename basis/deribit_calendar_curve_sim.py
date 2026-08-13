#!/usr/bin/env python3
"""Point-in-time Deribit BTC_USDC dated-future calendar-curve study.

The curve and markouts are diagnostics.  Trade PnL is emitted only when an
instrument specification is proven valid at the historical decision time;
the repository's current snapshot deliberately does not meet that condition.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

BUCKET_MS = 60_000
MAX_QUOTE_AGE_MS = 5_000
MAX_LEG_SKEW_MS = 2_000
MIN_FUTURES = 3
HORIZONS_MS = {"10m": 600_000, "1h": 3_600_000, "6h": 21_600_000, "24h": 86_400_000}
PAIR_Z_THRESHOLD = 2.0
SLIPPAGE_BPS_PER_LEG = 1.0
SPOT_KEY = "spot:BTC_USDC"
YEAR_MS = 365.0 * 86_400_000.0
OUT = Path("basis/out/deribit_calendar_curve_sim.json")
SPECS = Path("basis/out/deribit_instrument_specs.json")
_RESEARCH: Any | None = None


def load_research() -> Any:
    """Load the existing read-only ClickHouse and expiry helpers."""
    global _RESEARCH
    if _RESEARCH is not None:
        return _RESEARCH
    path = Path(__file__).with_name("deribit_btc_basis_research.py")
    spec = importlib.util.spec_from_file_location("calendar_curve_research", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load research helper at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _RESEARCH = module
    return module


def robust_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Theil-Sen line: median pair slope and median implied intercept."""
    if len(x) < 2 or len(x) != len(y):
        raise ValueError("A robust line needs at least two paired observations")
    slopes = [(float(y[j]) - float(y[i])) / (float(x[j]) - float(x[i]))
              for i in range(len(x)) for j in range(i + 1, len(x))
              if float(x[j]) != float(x[i])]
    if not slopes:
        raise ValueError("Time-to-expiry values must not all be equal")
    slope = float(np.median(np.asarray(slopes, dtype=float)))
    intercept = float(np.median(y - slope * x))
    return intercept, slope


def _expiry(key: str, supplied: Any = None) -> int | None:
    if supplied is not None and not pd.isna(supplied):
        return int(supplied)
    return load_research().expiry_ms(key)


def construct_curve_signals(
    quotes: pd.DataFrame, *, min_futures: int = MIN_FUTURES,
    max_quote_age_ms: int = MAX_QUOTE_AGE_MS, max_leg_skew_ms: int = MAX_LEG_SKEW_MS,
    enforce_lifecycle: bool = True,
) -> pd.DataFrame:
    """Construct same-bucket leave-one-maturity-out curve residuals.

    ``decision_ms`` is the bucket close, never its start.  Every input book must
    have been received no later than that close and pass explicit freshness.
    A future is eligible only strictly before expiry.  Already-observed terminal
    lifecycle events exclude it; recurring ``locked``/``settlement`` events do
    not override a fresh executable pre-expiry book.
    """
    output_columns = [
        "decision_ms", "instrument_key", "expiry_ms", "tau_years", "maturity_rank",
        "spot_bid", "spot_ask", "spot_mid", "future_bid", "future_ask", "future_mid",
        "future_bid_size_raw", "future_ask_size_raw", "selected_received_at_ms",
        "term_carry_bid", "term_carry_mid", "term_carry_ask", "loo_predicted_carry",
        "loo_residual", "loo_zscore", "residual_rank", "loo_peer_count",
    ]
    if quotes.empty:
        return pd.DataFrame(columns=output_columns)
    required = {"decision_ms", "instrument_key", "received_at_ms", "bid", "ask"}
    missing = required - set(quotes.columns)
    if missing:
        raise ValueError(f"quotes missing columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    ordered = quotes.sort_values(["decision_ms", "instrument_key", "received_at_ms"], kind="stable")
    for decision, bucket in ordered.groupby("decision_ms", sort=True):
        decision = int(decision)
        bucket = bucket.drop_duplicates("instrument_key", keep="last")
        bucket = bucket[(bucket.received_at_ms <= decision) &
                        ((decision - bucket.received_at_ms) <= max_quote_age_ms)]
        spot_rows = bucket[bucket.instrument_key.eq(SPOT_KEY)]
        if len(spot_rows) != 1:
            continue
        spot = spot_rows.iloc[0]
        sb, sa = float(spot.bid), float(spot.ask)
        if not (0 < sb <= sa and math.isfinite(sb) and math.isfinite(sa)):
            continue
        sm = (sb + sa) / 2.0
        candidates: list[dict[str, Any]] = []
        for future in bucket[bucket.instrument_key.str.startswith("future:BTC_USDC-")].to_dict("records"):
            key = str(future["instrument_key"])
            expiry = _expiry(key, future.get("expiry_ms"))
            if expiry is None or decision >= expiry:
                continue
            lifecycle = str(future.get("lifecycle_state", "")).lower()
            if enforce_lifecycle and lifecycle in {"delivered", "closed", "inactive", "expired"}:
                continue
            received = int(future["received_at_ms"])
            if abs(received - int(spot.received_at_ms)) > max_leg_skew_ms:
                continue
            fb, fa = float(future["bid"]), float(future["ask"])
            if not (0 < fb <= fa and math.isfinite(fb) and math.isfinite(fa)):
                continue
            tau = (expiry - decision) / YEAR_MS
            fm = (fb + fa) / 2.0
            candidates.append({
                "decision_ms": decision, "instrument_key": key, "expiry_ms": expiry,
                "tau_years": tau, "spot_bid": sb, "spot_ask": sa, "spot_mid": sm,
                "future_bid": fb, "future_ask": fa, "future_mid": fm,
                "future_bid_size_raw": float(future.get("bid_size", float("nan"))),
                "future_ask_size_raw": float(future.get("ask_size", float("nan"))),
                "selected_received_at_ms": received,
                "term_carry_bid": math.log(fb / sa) / tau,
                "term_carry_mid": math.log(fm / sm) / tau,
                "term_carry_ask": math.log(fa / sb) / tau,
            })
        if len(candidates) < min_futures:
            continue
        candidates.sort(key=lambda row: (row["tau_years"], row["instrument_key"]))
        x = np.asarray([row["tau_years"] for row in candidates], dtype=float)
        y = np.asarray([row["term_carry_mid"] for row in candidates], dtype=float)
        residuals: list[float] = []
        for index, row in enumerate(candidates):
            keep = np.arange(len(candidates)) != index
            intercept, slope = robust_line(x[keep], y[keep])
            predicted = intercept + slope * x[index]
            residual = y[index] - predicted
            row["loo_predicted_carry"] = float(predicted)
            row["loo_residual"] = float(residual)
            row["loo_peer_count"] = int(keep.sum())
            row["maturity_rank"] = index + 1
            residuals.append(float(residual))
        residual_array = np.asarray(residuals)
        center = float(np.median(residual_array))
        mad_scale = 1.4826 * float(np.median(np.abs(residual_array - center)))
        # A zero cross-sectional scale contains no defensible standardized signal.
        for row in candidates:
            row["loo_zscore"] = 0.0 if mad_scale <= 1e-15 else (row["loo_residual"] - center) / mad_scale
        for rank, row in enumerate(sorted(candidates, key=lambda item: (item["loo_residual"], item["instrument_key"])), 1):
            row["residual_rank"] = rank
        rows.extend(candidates)
    return pd.DataFrame(rows, columns=output_columns).sort_values(
        ["decision_ms", "maturity_rank"], kind="stable"
    ).reset_index(drop=True) if rows else pd.DataFrame(columns=output_columns)


def candidate_pairs(signals: pd.DataFrame, *, z_threshold: float = PAIR_Z_THRESHOLD) -> pd.DataFrame:
    """Pair the cheapest and richest synchronized futures in each signal bucket."""
    columns = [
        "decision_ms", "cheap_future", "rich_future", "cheap_expiry_ms", "rich_expiry_ms",
        "cheap_residual", "rich_residual", "residual_spread", "z_spread", "spot_mid",
        "cheap_entry_ask", "rich_entry_bid", "cheap_entry_ask_size_raw", "rich_entry_bid_size_raw",
        "entry_crossing_cost_bps", "receive_skew_ms",
    ]
    rows: list[dict[str, Any]] = []
    for decision, group in signals.groupby("decision_ms", sort=True):
        if len(group) < 2:
            continue
        cheap = group.sort_values(["loo_residual", "instrument_key"], kind="stable").iloc[0]
        rich = group.sort_values(["loo_residual", "instrument_key"], kind="stable").iloc[-1]
        z_spread = float(rich.loo_zscore - cheap.loo_zscore)
        receive_skew = abs(int(rich.selected_received_at_ms) - int(cheap.selected_received_at_ms))
        if z_spread < z_threshold or receive_skew > MAX_LEG_SKEW_MS:
            continue
        crossing = ((float(cheap.future_ask) - float(cheap.future_mid)) +
                    (float(rich.future_mid) - float(rich.future_bid))) / float(cheap.spot_mid) * 10_000.0
        rows.append({
            "decision_ms": int(decision), "cheap_future": str(cheap.instrument_key),
            "rich_future": str(rich.instrument_key), "cheap_expiry_ms": int(cheap.expiry_ms),
            "rich_expiry_ms": int(rich.expiry_ms), "cheap_residual": float(cheap.loo_residual),
            "rich_residual": float(rich.loo_residual),
            "residual_spread": float(rich.loo_residual - cheap.loo_residual),
            "z_spread": z_spread, "spot_mid": float(cheap.spot_mid),
            "cheap_entry_ask": float(cheap.future_ask), "rich_entry_bid": float(rich.future_bid),
            "cheap_entry_ask_size_raw": float(cheap.future_ask_size_raw),
            "rich_entry_bid_size_raw": float(rich.future_bid_size_raw),
            "entry_crossing_cost_bps": float(crossing), "receive_skew_ms": receive_skew,
        })
    return pd.DataFrame(rows, columns=columns)


def evaluate_markouts(
    signals: pd.DataFrame,
    pairs: pd.DataFrame,
    horizons_ms: dict[str, int] = HORIZONS_MS,
    *,
    endpoint_quotes: pd.DataFrame | None = None,
    max_quote_age_ms: int = MAX_QUOTE_AGE_MS,
    max_leg_skew_ms: int = MAX_LEG_SKEW_MS,
) -> pd.DataFrame:
    """Evaluate pair-owned exact executable endpoints and optional curve convergence.

    Raw endpoint books, when supplied, need only contain the two instruments in
    the candidate pair.  Curve residual convergence remains nullable when the
    complete target cross-section is unavailable.
    """
    columns = [
        "entry_ms", "target_ms", "horizon", "cheap_future", "rich_future",
        "entry_residual_spread", "target_residual_spread", "residual_convergence",
        "entry_crossing_cost_bps", "exit_crossing_cost_bps", "gross_executable_markout_bps",
        "spot_mid", "cheap_entry_ask", "rich_entry_bid", "cheap_exit_bid", "rich_exit_ask",
        "cheap_entry_ask_size_raw", "rich_entry_bid_size_raw",
        "cheap_exit_bid_size_raw", "rich_exit_ask_size_raw", "exit_receive_skew_ms",
    ]
    if pairs.empty:
        return pd.DataFrame(columns=columns)
    residual_index = {
        (int(row.decision_ms), str(row.instrument_key)): row
        for row in signals.itertuples(index=False)
    }
    if endpoint_quotes is None:
        endpoint_records = [{
            "decision_ms": int(row.decision_ms),
            "instrument_key": str(row.instrument_key),
            "received_at_ms": int(row.selected_received_at_ms),
            "bid": float(row.future_bid),
            "ask": float(row.future_ask),
            "bid_size": float(row.future_bid_size_raw),
            "ask_size": float(row.future_ask_size_raw),
            "lifecycle_state": "",
        } for row in signals.itertuples(index=False)]
    else:
        required = {"decision_ms", "instrument_key", "received_at_ms", "bid", "ask"}
        missing = required - set(endpoint_quotes.columns)
        if missing:
            raise ValueError(f"endpoint_quotes missing columns: {sorted(missing)}")
        endpoint_records = endpoint_quotes.to_dict("records")
    required_endpoints = {
        (int(pair["decision_ms"]) + int(horizon), str(pair[leg]))
        for pair in pairs.to_dict("records")
        for horizon in horizons_ms.values()
        for leg in ("cheap_future", "rich_future")
    }
    endpoint_index: dict[tuple[int, str], dict[str, Any]] = {}
    for row in endpoint_records:
        key = (int(row["decision_ms"]), str(row["instrument_key"]))
        if key not in required_endpoints:
            continue
        received = int(row["received_at_ms"])
        if received > key[0]:
            continue
        previous = endpoint_index.get(key)
        if previous is None or received > int(previous["received_at_ms"]):
            endpoint_index[key] = row
    output: list[dict[str, Any]] = []
    terminal_states = {"delivered", "closed", "inactive", "expired"}
    for pair in pairs.to_dict("records"):
        for label, horizon in horizons_ms.items():
            target = int(pair["decision_ms"]) + int(horizon)
            if target >= int(pair["cheap_expiry_ms"]) or target >= int(pair["rich_expiry_ms"]):
                continue
            cheap_key = (target, str(pair["cheap_future"]))
            rich_key = (target, str(pair["rich_future"]))
            cheap_quote = endpoint_index.get(cheap_key)
            rich_quote = endpoint_index.get(rich_key)
            if cheap_quote is None or rich_quote is None:
                continue
            cheap_received = int(cheap_quote["received_at_ms"])
            rich_received = int(rich_quote["received_at_ms"])
            receive_skew = abs(cheap_received - rich_received)
            if (
                target - cheap_received > max_quote_age_ms
                or target - rich_received > max_quote_age_ms
                or receive_skew > max_leg_skew_ms
            ):
                continue
            if (
                str(cheap_quote.get("lifecycle_state", "")).lower() in terminal_states
                or str(rich_quote.get("lifecycle_state", "")).lower() in terminal_states
            ):
                continue
            cheap_bid = float(cheap_quote["bid"])
            cheap_mid = (cheap_bid + float(cheap_quote["ask"])) / 2.0
            rich_ask = float(rich_quote["ask"])
            rich_mid = (float(rich_quote["bid"]) + rich_ask) / 2.0
            cheap_bid_size = float(cheap_quote.get("bid_size", float("nan")))
            rich_ask_size = float(rich_quote.get("ask_size", float("nan")))
            if not (
                0 < cheap_bid <= float(cheap_quote["ask"])
                and 0 < float(rich_quote["bid"]) <= rich_ask
                and all(math.isfinite(value) for value in (
                    cheap_bid, cheap_mid, rich_ask, rich_mid, cheap_bid_size, rich_ask_size,
                ))
                and cheap_bid_size > 0
                and rich_ask_size > 0
            ):
                continue
            cheap_signal = residual_index.get(cheap_key)
            rich_signal = residual_index.get(rich_key)
            target_spread = (
                float(rich_signal.loo_residual - cheap_signal.loo_residual)
                if cheap_signal is not None and rich_signal is not None else None
            )
            residual_convergence = (
                float(pair["residual_spread"]) - target_spread
                if target_spread is not None else None
            )
            exit_cross = (
                (cheap_mid - cheap_bid) + (rich_ask - rich_mid)
            ) / float(pair["spot_mid"]) * 10_000.0
            gross_mark = (
                (cheap_bid - float(pair["cheap_entry_ask"]))
                + (float(pair["rich_entry_bid"]) - rich_ask)
            ) / float(pair["spot_mid"]) * 10_000.0
            output.append({
                "entry_ms": int(pair["decision_ms"]), "target_ms": target, "horizon": label,
                "cheap_future": str(pair["cheap_future"]), "rich_future": str(pair["rich_future"]),
                "entry_residual_spread": float(pair["residual_spread"]),
                "target_residual_spread": target_spread,
                "residual_convergence": residual_convergence,
                "entry_crossing_cost_bps": float(pair["entry_crossing_cost_bps"]),
                "exit_crossing_cost_bps": float(exit_cross),
                "gross_executable_markout_bps": float(gross_mark),
                "spot_mid": float(pair["spot_mid"]),
                "cheap_entry_ask": float(pair["cheap_entry_ask"]),
                "rich_entry_bid": float(pair["rich_entry_bid"]),
                "cheap_exit_bid": cheap_bid,
                "rich_exit_ask": rich_ask,
                "cheap_entry_ask_size_raw": float(pair["cheap_entry_ask_size_raw"]),
                "rich_entry_bid_size_raw": float(pair["rich_entry_bid_size_raw"]),
                "cheap_exit_bid_size_raw": cheap_bid_size,
                "rich_exit_ask_size_raw": rich_ask_size,
                "exit_receive_skew_ms": receive_skew,
            })
    return pd.DataFrame(output, columns=columns)


def verified_linear_metadata(spec: dict[str, Any] | None, decision_ms: int) -> tuple[float, float, str | None]:
    """Return BTC multiplier and taker fee only for decision-valid official metadata."""
    if not spec:
        return 0.0, 0.0, "missing instrument specification"
    provenance = spec.get("provenance") or {}
    validity = str(provenance.get("historical_validity", ""))
    captured = provenance.get("captured_at")
    if validity not in {"asserted_at_decision", "historically_verified"}:
        return 0.0, 0.0, "metadata historical validity is not asserted"
    try:
        captured_ms = int(datetime.fromisoformat(str(captured).replace("Z", "+00:00")).timestamp() * 1000)
    except (TypeError, ValueError):
        return 0.0, 0.0, "metadata capture time is missing or invalid"
    if captured_ms > int(decision_ms):
        return 0.0, 0.0, "metadata was captured after the decision"
    if (spec.get("contract_orientation") != "linear" or spec.get("contract_size_unit") != "BTC"
            or spec.get("quantity_unit") != "BTC" or spec.get("amount_unit") != "BTC"
            or spec.get("amount_unit_source") != "official_order_amount_semantics:linear_future_base_currency"):
        return 0.0, 0.0, "linear BTC book-amount conversion or quantity unit is unverified"
    try:
        contract_increment = float(spec["contract_size"])
        taker_fee = float(spec["fees"]["taker_commission"]) * 10_000.0
    except (KeyError, TypeError, ValueError):
        return 0.0, 0.0, "contract increment or taker fee is missing"
    if not (math.isfinite(contract_increment) and contract_increment > 0
            and math.isfinite(taker_fee) and taker_fee >= 0):
        return 0.0, 0.0, "contract increment or taker fee is invalid"
    # Official order semantics define linear-future book/order amount directly in
    # base BTC; one raw displayed amount unit therefore delta-normalizes to 1 BTC.
    return 1.0, taker_fee, None


def all_taker_scenarios(
    markouts: pd.DataFrame, specs: dict[str, dict[str, Any]], *,
    slippage_bps_per_leg: float = SLIPPAGE_BPS_PER_LEG,
) -> list[dict[str, Any]]:
    """Size and cost paired BBO crosses only when both specifications pass."""
    scenarios: list[dict[str, Any]] = []
    for row in markouts.to_dict("records"):
        cheap_name = str(row["cheap_future"]).split(":", 1)[-1]
        rich_name = str(row["rich_future"]).split(":", 1)[-1]
        cheap_multiplier, cheap_fee_bps, cheap_reason = verified_linear_metadata(
            specs.get(cheap_name), int(row["entry_ms"])
        )
        rich_multiplier, rich_fee_bps, rich_reason = verified_linear_metadata(
            specs.get(rich_name), int(row["entry_ms"])
        )
        if cheap_reason or rich_reason:
            continue
        displayed_capacity_btc = min(
            float(row["cheap_entry_ask_size_raw"]) * cheap_multiplier,
            float(row["rich_entry_bid_size_raw"]) * rich_multiplier,
            float(row["cheap_exit_bid_size_raw"]) * cheap_multiplier,
            float(row["rich_exit_ask_size_raw"]) * rich_multiplier,
        )
        if not math.isfinite(displayed_capacity_btc) or displayed_capacity_btc <= 0:
            continue
        spot_mid = float(row["spot_mid"])
        fee_cost_bps = (
            cheap_fee_bps * (float(row["cheap_entry_ask"]) + float(row["cheap_exit_bid"]))
            + rich_fee_bps * (float(row["rich_entry_bid"]) + float(row["rich_exit_ask"]))
        ) / spot_mid
        slippage_cost_bps = 4.0 * float(slippage_bps_per_leg)
        net = float(row["gross_executable_markout_bps"]) - fee_cost_bps - slippage_cost_bps
        scenarios.append({
            "entry_ms": int(row["entry_ms"]), "target_ms": int(row["target_ms"]),
            "horizon": str(row["horizon"]), "cheap_future": str(row["cheap_future"]),
            "rich_future": str(row["rich_future"]),
            "delta_normalized_displayed_capacity_btc": displayed_capacity_btc,
            "gross_executable_markout_bps": float(row["gross_executable_markout_bps"]),
            "metadata_taker_fee_bps": float(fee_cost_bps),
            "slippage_bps": slippage_cost_bps, "net_return_bps": net,
        })
    return scenarios


def fetch_quotes() -> tuple[pd.DataFrame, int]:
    """Fetch final books only from buckets completed at the captured data horizon."""
    research = load_research()
    horizon_rows = research.ch(
        "SELECT max(received_at_ms) AS horizon_ms FROM deribit_btc.book_snapshots "
        "WHERE instrument_key = 'spot:BTC_USDC' OR instrument_key LIKE 'future:BTC_USDC-%'"
    )
    if not horizon_rows or horizon_rows[0].get("horizon_ms") is None:
        raise RuntimeError("No BTC_USDC spot/future books found")
    horizon = int(horizon_rows[0]["horizon_ms"])
    completed_through = (horizon // BUCKET_MS) * BUCKET_MS
    sql = f"""
    WITH {BUCKET_MS} AS bucket_ms
    SELECT intDiv(received_at_ms, bucket_ms) * bucket_ms + bucket_ms AS decision_ms,
           instrument_key,
           argMax(received_at_ms, received_at_ms) AS selected_received_at_ms,
           argMax(toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(bids_json)[1], 'price')), received_at_ms) AS bid,
           argMax(toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(asks_json)[1], 'price')), received_at_ms) AS ask,
           argMax(toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(bids_json)[1], 'size')), received_at_ms) AS bid_size,
           argMax(toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(asks_json)[1], 'size')), received_at_ms) AS ask_size
    FROM deribit_btc.book_snapshots
    WHERE (instrument_key = '{SPOT_KEY}' OR instrument_key LIKE 'future:BTC_USDC-%')
      AND received_at_ms < {completed_through}
    GROUP BY decision_ms, instrument_key
    HAVING bid > 0 AND ask > 0 AND bid_size > 0 AND ask_size > 0
    ORDER BY decision_ms, instrument_key
    """
    frame = pd.DataFrame(research.ch(sql))
    frame = frame.rename(columns={"selected_received_at_ms": "received_at_ms"})
    if frame.empty:
        raise RuntimeError("No completed executable BTC_USDC quote buckets found")
    for field in ("decision_ms", "received_at_ms", "bid", "ask", "bid_size", "ask_size"):
        frame[field] = pd.to_numeric(frame[field])
    frame["expiry_ms"] = frame.instrument_key.map(lambda key: research.expiry_ms(str(key)))
    return frame, completed_through


def attach_lifecycle(quotes: pd.DataFrame, completed_through: int) -> pd.DataFrame:
    """Attach only the last lifecycle state already received by each decision."""
    research = load_research()
    states = pd.DataFrame(research.ch(f"""
        SELECT instrument_name, received_at_ms, state
        FROM deribit_btc.instrument_states
        WHERE currency = 'BTC' AND instrument_name LIKE 'BTC_USDC-%'
          AND received_at_ms < {int(completed_through)}
        ORDER BY instrument_name, received_at_ms
    """))
    result = quotes.copy()
    result["lifecycle_state"] = ""
    if states.empty:
        return result
    states["received_at_ms"] = pd.to_numeric(states.received_at_ms)
    for key in sorted(result[result.instrument_key.str.startswith("future:")].instrument_key.unique()):
        name = str(key).split(":", 1)[1]
        indexes = result.index[result.instrument_key.eq(key)]
        left = (result.loc[indexes, ["decision_ms"]]
                .rename(columns={"decision_ms": "received_at_ms"})
                .assign(_row_index=indexes).sort_values("received_at_ms"))
        right = states[states.instrument_name.eq(name)][["received_at_ms", "state"]].sort_values("received_at_ms")
        if right.empty:
            continue
        joined = pd.merge_asof(left, right, on="received_at_ms", direction="backward", allow_exact_matches=True)
        result.loc[joined["_row_index"].astype(int), "lifecycle_state"] = joined["state"].fillna("").to_numpy()
    return result


def _stats(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"count": 0, "mean": None, "median": None, "positive_rate": None}
    return {"count": int(len(array)), "mean": float(array.mean()), "median": float(np.median(array)),
            "positive_rate": float((array > 0).mean())}


def chronological_performance(markouts: pd.DataFrame, pairs: pd.DataFrame) -> dict[str, Any]:
    """Report fixed 70/30 chronological discovery/holdout diagnostics."""
    if pairs.empty:
        return {label: {"discovery_70pct": _stats([]), "holdout_30pct": _stats([])} for label in HORIZONS_MS}
    decisions = sorted(int(value) for value in pairs.decision_ms.unique())
    split = decisions[min(len(decisions) - 1, max(1, math.ceil(0.7 * len(decisions)))) - 1]
    output: dict[str, Any] = {}
    for label in HORIZONS_MS:
        group = markouts[markouts.horizon.eq(label)]
        early = group[group.entry_ms <= split]
        holdout = group[group.entry_ms > split]
        output[label] = {
            "split_entry_ms": split,
            "discovery_70pct": {
                "residual_convergence": _stats(early.residual_convergence),
                "gross_executable_markout_bps": _stats(early.gross_executable_markout_bps),
            },
            "holdout_30pct": {
                "residual_convergence": _stats(holdout.residual_convergence),
                "gross_executable_markout_bps": _stats(holdout.gross_executable_markout_bps),
            },
        }
    return output


def build_report(quotes: pd.DataFrame, completed_through: int, specs_path: Path = SPECS) -> dict[str, Any]:
    signals = construct_curve_signals(quotes)
    pairs = candidate_pairs(signals)
    markouts = evaluate_markouts(signals, pairs, endpoint_quotes=quotes)
    specs_payload = json.loads(specs_path.read_text()) if specs_path.exists() else {}
    specs = {row.get("instrument_name"): row for row in specs_payload.get("normalized_instruments", [])}
    gate_reasons: dict[str, str] = {}
    pnl_eligible = 0
    for pair in pairs.to_dict("records"):
        reasons = []
        for key in (pair["cheap_future"], pair["rich_future"]):
            _, _, reason = verified_linear_metadata(specs.get(str(key).split(":", 1)[-1]), int(pair["decision_ms"]))
            if reason:
                reasons.append(f"{key}: {reason}")
        if reasons:
            gate_reasons[str(pair["decision_ms"])] = "; ".join(reasons)
        else:
            pnl_eligible += 1
    scenario_rows = all_taker_scenarios(markouts, specs)
    scenario_frame = pd.DataFrame(scenario_rows)
    net_scenario_summary: dict[str, Any] = {}
    conservative_qualifies = False
    if not scenario_frame.empty:
        scenario_decisions = sorted(int(value) for value in scenario_frame.entry_ms.unique())
        scenario_split = scenario_decisions[
            min(len(scenario_decisions) - 1, max(1, math.ceil(0.7 * len(scenario_decisions)))) - 1
        ]
        qualification_checks = []
        for label in HORIZONS_MS:
            horizon_scenarios = scenario_frame[scenario_frame.horizon.eq(label)]
            holdout_scenarios = horizon_scenarios[horizon_scenarios.entry_ms > scenario_split]
            net_scenario_summary[label] = {
                "all": _stats(horizon_scenarios.net_return_bps),
                "holdout_30pct": _stats(holdout_scenarios.net_return_bps),
            }
            qualification_checks.append(
                len(holdout_scenarios) >= 30 and float(holdout_scenarios.net_return_bps.median()) > 0
            )
        conservative_qualifies = all(qualification_checks)
    latest_rankings = []
    if not signals.empty:
        latest = signals[signals.decision_ms.eq(signals.decision_ms.max())]
        latest_rankings = [{
            "instrument": str(row.instrument_key), "maturity_rank": int(row.maturity_rank),
            "residual_rank": int(row.residual_rank), "tau_years": float(row.tau_years),
            "term_carry_mid": float(row.term_carry_mid), "loo_residual": float(row.loo_residual),
            "loo_zscore": float(row.loo_zscore),
        } for row in latest.itertuples(index=False)]
    per_maturity = []
    for key, group in signals.groupby("instrument_key", sort=True):
        per_maturity.append({
            "instrument": str(key), "observations": int(len(group)),
            "median_maturity_rank": float(group.maturity_rank.median()),
            "median_residual_rank": float(group.residual_rank.median()),
            "residual": _stats(group.loo_residual), "zscore": _stats(group.loo_zscore),
        })
    horizon_results = {}
    for label in HORIZONS_MS:
        group = markouts[markouts.horizon.eq(label)]
        horizon_results[label] = {
            "strict_endpoint_pairs": int(len(group)),
            "residual_convergence": _stats(group.residual_convergence),
            "entry_crossing_cost_bps": _stats(group.entry_crossing_cost_bps),
            "exit_crossing_cost_bps": _stats(group.exit_crossing_cost_bps),
            "gross_executable_markout_bps": _stats(group.gross_executable_markout_bps),
        }
    bucket_count = int(signals.decision_ms.nunique()) if not signals.empty else 0
    possible_pair_combinations = int(sum(
        len(group) * (len(group) - 1) // 2
        for _, group in signals.groupby("decision_ms")
    ))
    evaluated_pair_count = int(sum(
        len(group) >= 2 for _, group in signals.groupby("decision_ms")
    ))
    no_pnl_reason = (
        "The official specification artifact is a current snapshot whose per-instrument historical_validity is not_asserted. "
        "It cannot verify multipliers or fees at these earlier decisions, so delta-normalized contracts and net PnL fail closed."
    )
    return {
        "method": {
            "venue": "Deribit only. Binance Vision is not used as a signal, mark, execution, or hedge venue.",
            "decision_bucket_ms": BUCKET_MS,
            "completed_bucket_rule": "decision_ms is bucket close; only books received by that close are used, and the final incomplete data-horizon bucket is excluded.",
            "freshness": {"max_quote_age_ms": MAX_QUOTE_AGE_MS, "max_leg_receive_skew_ms": MAX_LEG_SKEW_MS},
            "curve": "For each current bucket with >=3 executable pre-expiry futures and no already-observed terminal lifecycle event, fit Theil-Sen term_carry_mid versus time-to-expiry. Every maturity is predicted by a fit excluding itself; z-scores use same-bucket median/MAD only.",
            "term_carry": {"bid": "log(future_bid/spot_ask)/tau_years", "mid": "log(future_mid/spot_mid)/tau_years", "ask": "log(future_ask/spot_bid)/tau_years"},
            "pair": {"rule": "evaluate only the long-minimum/short-maximum residual pair in each eligible bucket", "pairs_evaluated_per_bucket": 1, "minimum_z_spread": PAIR_Z_THRESHOLD},
            "targets": "Executable exit marks use the pair's own two exact decision_ms + horizon books, independent of spot or other maturities; no nearest/as-of endpoint and no endpoint at or after either expiry. Residual convergence is reported only when the full target curve signal also exists.",
            "cost_sensitivity": {"taker_fee": "official per-instrument metadata when decision-valid", "slippage_bps_per_leg": SLIPPAGE_BPS_PER_LEG},
        },
        "coverage": {
            "completed_through_ms": int(completed_through), "quote_rows": int(len(quotes)),
            "first_decision_ms": None if quotes.empty else int(quotes.decision_ms.min()),
            "last_decision_ms": None if quotes.empty else int(quotes.decision_ms.max()),
            "curve_buckets": bucket_count, "signal_rows": int(len(signals)),
            "instruments": sorted(str(value) for value in quotes.instrument_key.unique()),
        },
        "summary": {
            "curve_buckets": bucket_count, "maturity_signals": int(len(signals)),
            "cross_sectional_pair_combinations_possible": possible_pair_combinations,
            "cross_sectional_pairs_evaluated": evaluated_pair_count,
            "candidate_pairs_evaluated": evaluated_pair_count,
            "candidate_pairs": int(len(pairs)), "pnl_eligible_candidate_pairs": pnl_eligible,
            "trade_pnl_status": "available" if scenario_rows else "unavailable",
            "conservative_net_scenario_qualifies": conservative_qualifies,
            "no_pnl_reason": None if scenario_rows else no_pnl_reason,
        },
        "results": {
            "diagnostic_signal_evidence": {
                "latest_bucket_maturity_and_residual_ranks": latest_rankings,
                "per_maturity": per_maturity, "horizon_markouts": horizon_results,
                "chronological_fixed_70_30": chronological_performance(markouts, pairs),
                "candidate_pair_sample": pairs.head(100).to_dict("records"),
            },
            "trade_pnl_evidence": {
                "status": "available" if scenario_rows else "unavailable",
                "eligible_candidate_pairs": pnl_eligible,
                "metadata_gate_reason_counts": {str(key): int(value) for key, value in pd.Series(list(gate_reasons.values()), dtype=str).value_counts().items()},
                "all_taker_two_future_sensitivity": {
                    "status": "available" if scenario_rows else "unavailable",
                    "entry_and_exit_crosses": 4,
                    "configured_slippage_bps_per_cross": SLIPPAGE_BPS_PER_LEG,
                    "configured_round_trip_slippage_bps": 4.0 * SLIPPAGE_BPS_PER_LEG,
                    "metadata_round_trip_taker_fee_bps": None if not scenario_rows else "charged on each leg's observed entry and exit price",
                    "delta_normalized_contract_sizes": None if not scenario_rows else "minimum displayed BTC-equivalent size across all four BBO crosses",
                    "net_return_bps": net_scenario_summary,
                    "reason": no_pnl_reason if not scenario_rows else None,
                },
                "net_scenario_observations": int(len(scenario_rows)),
                "conservative_qualification_rule": "Every 10m/1h/6h/24h chronological holdout must have >=30 sized observations and positive median net return.",
                "conservative_net_scenario_qualifies": conservative_qualifies,
            },
        },
        "limitations": [
            "Current-bucket cross-sectional residuals are diagnostic signals, not profitability evidence; no future data enters their construction.",
            "Displayed BBO sizes are raw venue amounts. They are required positive but are not converted to BTC until decision-valid multiplier and quantity semantics are verified.",
            "Executable markouts cross the observed cheap ask/rich bid at entry and cheap bid/rich ask at an exact endpoint, but remain unsized diagnostics rather than claimed trades.",
            "Pair executable endpoints require only the two target futures; target residual convergence is unavailable when the full curve cross-section is absent.",
            no_pnl_reason,
            "Same-bucket freshness and receive-time skew controls do not model exchange-to-receiver latency, queueing, simultaneous-leg risk, hidden liquidity, liquidation, borrow, collateral, or delivery cash flows.",
            "The fixed 70/30 chronological split is descriptive and untuned; sparse exact endpoints can create materially different coverage across horizons.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--specs", type=Path, default=SPECS)
    args = parser.parse_args()
    quotes, completed = fetch_quotes()
    quotes = attach_lifecycle(quotes, completed)
    report = build_report(quotes, completed, args.specs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
