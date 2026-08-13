#!/usr/bin/env python3
"""Point-in-time Deribit BTC_USDC perpetual basis and funding diagnostics.

The stored funding field is deliberately treated as an uninterpreted numeric
feature.  Cash accrual appears only in explicitly hypothetical sensitivities.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from basis.deribit_btc_basis_research import ch
except ModuleNotFoundError:  # Direct execution from basis/.
    from deribit_btc_basis_research import ch

DATABASE = "deribit_btc"
PERPETUAL = "future:BTC_USDC-PERPETUAL"
SPOT = "spot:BTC_USDC"
BUCKET_MS = 60_000
CONTEXT_MAX_AGE_MS = 5 * 60_000
HORIZONS_MINUTES = (5, 30, 60)
HOLDOUT_FRACTION = 0.30
AUDIT_PATH = Path("basis/out/deribit_feed_funding_audit.json")
SPECS_PATH = Path("basis/out/deribit_instrument_specs.json")
DEFAULT_OUTPUT = Path("basis/out/deribit_perpetual_basis_sim.json")
RATE_UNITS = {"decimal_per_cadence": 1.0, "basis_points_per_cadence": 10_000.0}


def executable_basis_sides(
    perpetual_bid: float,
    perpetual_ask: float,
    hedge_bid: float,
    hedge_ask: float,
) -> dict[str, float]:
    """Return executable entry price ratios; these are signals, not trade PnL."""
    values = (perpetual_bid, perpetual_ask, hedge_bid, hedge_ask)
    if any(not math.isfinite(float(value)) or float(value) <= 0 for value in values):
        raise ValueError("Executable quotes must be finite and positive")
    if perpetual_bid > perpetual_ask or hedge_bid > hedge_ask:
        raise ValueError("Crossed BBO is not an executable two-sided mark")
    return {
        "short_perpetual_long_hedge_bps": (perpetual_bid / hedge_ask - 1.0) * 10_000.0,
        "long_perpetual_short_hedge_bps": (perpetual_ask / hedge_bid - 1.0) * 10_000.0,
    }


def sensitivity_accrual_usdc(
    *,
    notional_usdc: float,
    observed_value: float,
    holding_hours: float,
    assumed_cadence_hours: float,
    assumed_rate_unit: str | None,
    position_cashflow_sign: float,
) -> float:
    """Simple hypothetical funding cash flow under fully explicit assumptions.

    ``position_cashflow_sign`` is +1 for receiving the assumed rate and -1 for
    paying it.  Fractional cadence counts are deliberate simple accrual, not a
    claim about Deribit's actual payment schedule.
    """
    if assumed_rate_unit not in RATE_UNITS:
        raise ValueError("Funding rate unit is unknown; choose an explicit sensitivity unit")
    inputs = (notional_usdc, observed_value, holding_hours, assumed_cadence_hours, position_cashflow_sign)
    if any(not math.isfinite(float(value)) for value in inputs):
        raise ValueError("Sensitivity inputs must be finite")
    if notional_usdc < 0 or holding_hours < 0 or assumed_cadence_hours <= 0:
        raise ValueError("Notional/holding must be nonnegative and cadence must be positive")
    rate = observed_value / RATE_UNITS[assumed_rate_unit]
    return float(position_cashflow_sign * notional_usdc * rate * holding_hours / assumed_cadence_hours)


def funding_cash_pnl_supported(audit: dict[str, Any]) -> bool:
    """Fail closed unless the audited artifact explicitly approves cash PnL."""
    usability = audit.get("funding_perpetuals_and_indexes", {}).get("funding_usability", {})
    return usability.get("usable_for_funding_cash_pnl") is True


def align_point_in_time(
    decisions: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    decision_col: str = "ts_ms",
    observation_col: str = "source_ts_ms",
    max_age_ms: int = CONTEXT_MAX_AGE_MS,
) -> pd.DataFrame:
    """Backward-only as-of alignment with source timestamps retained for audit."""
    if max_age_ms < 0:
        raise ValueError("max_age_ms must be nonnegative")
    left = decisions.sort_values(decision_col, kind="stable").copy()
    right = observations.sort_values(observation_col, kind="stable").drop_duplicates(
        observation_col, keep="last"
    )
    aligned = pd.merge_asof(
        left,
        right,
        left_on=decision_col,
        right_on=observation_col,
        direction="backward",
        tolerance=max_age_ms,
    )
    valid = aligned[observation_col].notna()
    if (aligned.loc[valid, observation_col] > aligned.loc[valid, decision_col]).any():
        raise AssertionError("Point-in-time alignment selected a future observation")
    aligned["context_age_ms"] = aligned[decision_col] - aligned[observation_col]
    return aligned


def _fetch_quotes(bucket_ms: int) -> pd.DataFrame:
    # The timestamp is the bucket END.  Every selected update was received no
    # later than the stated decision time, unlike labeling argMax at bucket start.
    sql = f"""
    WITH {bucket_ms} AS bucket_ms
    SELECT
        (intDiv(received_at_ms, bucket_ms) + 1) * bucket_ms AS ts_ms,
        instrument_key,
        max(received_at_ms) AS source_ts_ms,
        argMax(toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(bids_json)[1], 'price')), received_at_ms) AS bid,
        argMax(toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(asks_json)[1], 'price')), received_at_ms) AS ask
    FROM {DATABASE}.book_snapshots
    WHERE instrument_key = '{PERPETUAL}'
       OR instrument_key = '{SPOT}'
       OR (instrument_key LIKE 'future:BTC_USDC-%' AND instrument_key != '{PERPETUAL}')
    GROUP BY ts_ms, instrument_key
    HAVING bid > 0 AND ask > 0 AND bid <= ask
    ORDER BY ts_ms, instrument_key
    """
    frame = pd.DataFrame(ch(sql))
    if frame.empty:
        raise RuntimeError("No executable BTC_USDC quotes returned")
    for column in ("ts_ms", "source_ts_ms", "bid", "ask"):
        frame[column] = pd.to_numeric(frame[column])
    # Drop the last, potentially incomplete receive-time bucket.
    completed_through = int(frame.source_ts_ms.max()) // bucket_ms * bucket_ms
    return frame[frame.ts_ms <= completed_through].copy()


def _fetch_funding(bucket_ms: int) -> pd.DataFrame:
    sql = f"""
    WITH {bucket_ms} AS bucket_ms
    SELECT
        max(received_at_ms) AS source_ts_ms,
        argMax(toFloat64(funding), received_at_ms) AS raw_funding
    FROM {DATABASE}.asset_contexts
    WHERE instrument_key = '{PERPETUAL}' AND funding IS NOT NULL
    GROUP BY intDiv(received_at_ms, bucket_ms)
    ORDER BY source_ts_ms
    """
    frame = pd.DataFrame(ch(sql))
    if frame.empty:
        return pd.DataFrame({
            "source_ts_ms": pd.Series(dtype="int64"),
            "raw_funding": pd.Series(dtype="float64"),
        })
    frame["source_ts_ms"] = pd.to_numeric(frame.source_ts_ms)
    frame["raw_funding"] = pd.to_numeric(frame.raw_funding)
    return frame


def _fetch_perpetual_context(bucket_ms: int) -> pd.DataFrame:
    sql = f"""
    WITH {bucket_ms} AS bucket_ms
    SELECT
        max(received_at_ms) AS source_ts_ms,
        argMax(toFloat64(interest), received_at_ms) AS raw_interest,
        argMax(toFloat64(index_price), received_at_ms) AS stored_index_price
    FROM {DATABASE}.perpetuals
    WHERE instrument_key = '{PERPETUAL}'
    GROUP BY intDiv(received_at_ms, bucket_ms)
    ORDER BY source_ts_ms
    """
    frame = pd.DataFrame(ch(sql))
    if frame.empty:
        return pd.DataFrame(columns=["source_ts_ms", "raw_interest", "stored_index_price"])
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column])
    return frame


def _pair_panel(
    quotes: pd.DataFrame,
    hedge: str,
    funding: pd.DataFrame,
    context: pd.DataFrame,
) -> pd.DataFrame:
    legs = quotes[quotes.instrument_key.isin((PERPETUAL, hedge))]
    wide = legs.pivot(index="ts_ms", columns="instrument_key", values=["bid", "ask", "source_ts_ms"])
    required = [(field, key) for field in ("bid", "ask", "source_ts_ms") for key in (PERPETUAL, hedge)]
    if any(column not in wide for column in required):
        return pd.DataFrame()
    wide = wide.dropna(subset=required).reset_index().sort_values("ts_ms", kind="stable")
    panel = pd.DataFrame({"ts_ms": wide.ts_ms.astype("int64")})
    pb, pa = wide[("bid", PERPETUAL)].astype(float), wide[("ask", PERPETUAL)].astype(float)
    hb, ha = wide[("bid", hedge)].astype(float), wide[("ask", hedge)].astype(float)
    panel["perpetual_mid"] = (pb + pa) / 2.0
    panel["hedge_mid"] = (hb + ha) / 2.0
    panel["basis_mid_bps"] = (panel.perpetual_mid / panel.hedge_mid - 1.0) * 10_000.0
    panel["short_perpetual_long_hedge_bps"] = (pb / ha - 1.0) * 10_000.0
    panel["long_perpetual_short_hedge_bps"] = (pa / hb - 1.0) * 10_000.0
    panel["perpetual_quote_source_ts_ms"] = wide[("source_ts_ms", PERPETUAL)].astype("int64")
    panel["hedge_quote_source_ts_ms"] = wide[("source_ts_ms", hedge)].astype("int64")
    if funding.empty:
        panel["funding_source_ts_ms"] = pd.Series(np.nan, index=panel.index, dtype="float64")
        panel["raw_funding"] = pd.Series(np.nan, index=panel.index, dtype="float64")
        panel["funding_age_ms"] = pd.Series(np.nan, index=panel.index, dtype="float64")
    else:
        panel = align_point_in_time(panel, funding, max_age_ms=CONTEXT_MAX_AGE_MS)
        panel = panel.rename(columns={"source_ts_ms": "funding_source_ts_ms", "context_age_ms": "funding_age_ms"})
    if not context.empty:
        panel = align_point_in_time(panel, context, max_age_ms=CONTEXT_MAX_AGE_MS)
        panel = panel.rename(columns={"source_ts_ms": "perpetual_context_source_ts_ms", "context_age_ms": "perpetual_context_age_ms"})
    rolling = panel.basis_mid_bps.rolling(60, min_periods=10)
    rolling_std = rolling.std(ddof=0).replace(0.0, np.nan)
    panel["basis_z_60_observations"] = (panel.basis_mid_bps - rolling.mean()) / rolling_std
    if "raw_funding" in panel:
        fund_roll = panel.raw_funding.rolling(60, min_periods=10)
        panel["funding_z_60_observations"] = (
            (panel.raw_funding - fund_roll.mean()) / fund_roll.std(ddof=0).replace(0.0, np.nan)
        )
        panel["funding_change"] = panel.raw_funding.diff()
    for minutes in HORIZONS_MINUTES:
        future = panel[["ts_ms", "basis_mid_bps"]].copy()
        future["ts_ms"] -= minutes * 60_000
        future = future.rename(columns={"basis_mid_bps": f"future_basis_{minutes}m_bps"})
        panel = panel.merge(future, on="ts_ms", how="left", validate="one_to_one")
        panel[f"basis_change_{minutes}m_bps"] = panel[f"future_basis_{minutes}m_bps"] - panel.basis_mid_bps
        if "raw_funding" in panel:
            future_funding = panel[["ts_ms", "raw_funding"]].copy()
            future_funding["ts_ms"] -= minutes * 60_000
            future_funding = future_funding.rename(columns={"raw_funding": f"future_funding_{minutes}m"})
            panel = panel.merge(future_funding, on="ts_ms", how="left", validate="one_to_one")
            panel[f"funding_change_{minutes}m"] = panel[f"future_funding_{minutes}m"] - panel.raw_funding
    panel["hedge"] = hedge
    return panel


def _distribution(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return {"observations": 0, "min": None, "p01": None, "p25": None, "p50": None, "p75": None, "p99": None, "max": None, "mean": None, "std": None}
    return {
        "observations": int(len(values)),
        "min": float(values.min()),
        "p01": float(values.quantile(0.01)),
        "p25": float(values.quantile(0.25)),
        "p50": float(values.quantile(0.50)),
        "p75": float(values.quantile(0.75)),
        "p99": float(values.quantile(0.99)),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
    }


def _partition_stat(frame: pd.DataFrame, signal: str, target: str) -> dict[str, Any]:
    sample = frame[[signal, target]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sample) < 3:
        return {"observations": int(len(sample)), "pearson": None, "bottom_minus_top_quintile_target": None}
    correlation = sample[signal].corr(sample[target])
    low, high = sample[signal].quantile([0.2, 0.8])
    spread = sample.loc[sample[signal] <= low, target].mean() - sample.loc[sample[signal] >= high, target].mean()
    return {
        "observations": int(len(sample)),
        "pearson": float(correlation) if pd.notna(correlation) else None,
        "bottom_minus_top_quintile_target": float(spread) if pd.notna(spread) else None,
    }


def _chronological_evaluation(
    frame: pd.DataFrame,
    signal: str,
    target: str,
    *,
    horizon_ms: int,
) -> dict[str, Any]:
    sample = frame[["ts_ms", signal, target]].replace([np.inf, -np.inf], np.nan).dropna().sort_values("ts_ms")
    if sample.empty:
        empty = _partition_stat(sample, signal, target)
        return {
            "signal": signal,
            "target": target,
            "target_horizon_ms": horizon_ms,
            "split_ts_ms": None,
            "purged_train_rows": 0,
            "train": empty,
            "holdout": empty,
        }
    split_index = max(1, min(len(sample) - 1, int(len(sample) * (1.0 - HOLDOUT_FRACTION)))) if len(sample) > 1 else 1
    split_ts = int(sample.iloc[split_index].ts_ms) if split_index < len(sample) else None
    if split_ts is None:
        train = sample
        holdout = sample.iloc[0:0]
        purged = 0
    else:
        pre_split = sample[sample.ts_ms < split_ts]
        train = pre_split[pre_split.ts_ms + horizon_ms < split_ts]
        holdout = sample[sample.ts_ms >= split_ts]
        purged = int(len(pre_split) - len(train))
    return {
        "signal": signal,
        "target": target,
        "target_horizon_ms": horizon_ms,
        "split_ts_ms": split_ts,
        "purged_train_rows": purged,
        "train": _partition_stat(train, signal, target),
        "holdout": _partition_stat(holdout, signal, target),
    }


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _sizing_assessment(specs: dict[str, Any], market_last_ms: int) -> dict[str, Any]:
    instruments = specs.get("normalized_instruments", [])
    perpetual = next((row for row in instruments if row.get("instrument_name") == "BTC_USDC-PERPETUAL"), None)
    spot = next((row for row in instruments if row.get("instrument_name") == "BTC_USDC"), None)
    captured = specs.get("method", {}).get("captured_at")
    captured_ms = None
    if captured:
        captured_ms = int(datetime.fromisoformat(captured.replace("Z", "+00:00")).timestamp() * 1000)
    return {
        "leg_sizing_performed": False,
        "historical_multiplier_verified": False,
        "reason": "Current metadata is snapshot-scoped and does not establish specifications at earlier quote timestamps; BTC_USDC spot amount_unit is also unverified.",
        "market_last_ms": market_last_ms,
        "metadata_captured_at": captured,
        "metadata_captured_at_ms": captured_ms,
        "market_precedes_metadata_snapshot": bool(captured_ms is not None and market_last_ms < captured_ms),
        "current_snapshot_only": {
            "perpetual_contract_size": None if perpetual is None else perpetual.get("contract_size"),
            "perpetual_contract_size_unit": None if perpetual is None else perpetual.get("contract_size_unit"),
            "perpetual_quantity_unit": None if perpetual is None else perpetual.get("quantity_unit"),
            "spot_amount_unit": None if spot is None else spot.get("amount_unit"),
            "historical_validity": None if perpetual is None else perpetual.get("provenance", {}).get("historical_validity"),
        },
    }


def build_report(
    quotes: pd.DataFrame,
    funding: pd.DataFrame,
    context: pd.DataFrame,
    audit: dict[str, Any],
    specs: dict[str, Any],
    *,
    bucket_ms: int = BUCKET_MS,
) -> dict[str, Any]:
    if quotes.empty:
        raise ValueError("quotes must not be empty")
    hedge_keys = [SPOT] + sorted(
        key for key in quotes.instrument_key.unique() if key.startswith("future:BTC_USDC-") and key != PERPETUAL
    )
    panels = [(hedge, _pair_panel(quotes, hedge, funding, context)) for hedge in hedge_keys]
    panels = [(hedge, panel) for hedge, panel in panels if not panel.empty]
    basis_results: list[dict[str, Any]] = []
    predictiveness: list[dict[str, Any]] = []
    for hedge, panel in panels:
        basis_results.append({
            "hedge": hedge,
            "observations": int(len(panel)),
            "first_decision_ts_ms": int(panel.ts_ms.min()),
            "last_decision_ts_ms": int(panel.ts_ms.max()),
            "basis_mid_bps": _distribution(panel.basis_mid_bps),
            "short_perpetual_long_hedge_bps": _distribution(panel.short_perpetual_long_hedge_bps),
            "long_perpetual_short_hedge_bps": _distribution(panel.long_perpetual_short_hedge_bps),
            "point_in_time_alignment": {
                "funding_aligned_rows": int(panel.raw_funding.notna().sum()),
                "funding_unmatched_rows": int(panel.raw_funding.isna().sum()),
                "funding_age_ms": _distribution(panel.funding_age_ms),
                "perpetual_context_aligned_rows": int(panel.raw_interest.notna().sum()) if "raw_interest" in panel else 0,
                "perpetual_context_age_ms": _distribution(panel.perpetual_context_age_ms) if "perpetual_context_age_ms" in panel else None,
                "future_quote_source_rows": int(
                    (panel.perpetual_quote_source_ts_ms > panel.ts_ms).sum()
                    + (panel.hedge_quote_source_ts_ms > panel.ts_ms).sum()
                ),
                "future_funding_source_rows": int(
                    (panel.loc[panel.funding_source_ts_ms.notna(), "funding_source_ts_ms"]
                     > panel.loc[panel.funding_source_ts_ms.notna(), "ts_ms"]).sum()
                ),
                "future_perpetual_context_source_rows": int(
                    (panel.loc[panel.perpetual_context_source_ts_ms.notna(), "perpetual_context_source_ts_ms"]
                     > panel.loc[panel.perpetual_context_source_ts_ms.notna(), "ts_ms"]).sum()
                ) if "perpetual_context_source_ts_ms" in panel else 0,
            },
        })
        for minutes in HORIZONS_MINUTES:
            predictiveness.append({
                "hedge": hedge,
                "horizon_minutes": minutes,
                "mean_reversion": _chronological_evaluation(panel, "basis_z_60_observations", f"basis_change_{minutes}m_bps", horizon_ms=minutes * 60_000),
                "raw_funding_to_future_basis": _chronological_evaluation(panel, "raw_funding", f"basis_change_{minutes}m_bps", horizon_ms=minutes * 60_000),
                "raw_funding_to_future_change": _chronological_evaluation(panel, "raw_funding", f"funding_change_{minutes}m", horizon_ms=minutes * 60_000),
                "funding_persistence": _chronological_evaluation(panel, "raw_funding", f"future_funding_{minutes}m", horizon_ms=minutes * 60_000),
            })
    funding_dist = _distribution(funding.raw_funding) if "raw_funding" in funding else _distribution(pd.Series(dtype=float))
    interest_dist = _distribution(context.raw_interest) if "raw_interest" in context else _distribution(pd.Series(dtype=float))
    scenario_specs = [
        ("raw_as_decimal_each_hour", "decimal_per_cadence", 1.0),
        ("raw_as_decimal_each_8h", "decimal_per_cadence", 8.0),
        ("raw_as_basis_points_each_8h", "basis_points_per_cadence", 8.0),
    ]
    scenario_rows: list[dict[str, Any]] = []
    values = {name: funding_dist[name] for name in ("p01", "p50", "p99")}
    for label, unit, cadence in scenario_specs:
        cashflows = {
            quantile: None if value is None else sensitivity_accrual_usdc(
                notional_usdc=100_000.0,
                observed_value=float(value),
                holding_hours=24.0,
                assumed_cadence_hours=cadence,
                assumed_rate_unit=unit,
                position_cashflow_sign=-1.0,
            )
            for quantile, value in values.items()
        }
        scenario_rows.append({
            "label": label,
            "status": "hypothetical_sensitivity_not_cash_pnl_evidence",
            "notional_usdc": 100_000.0,
            "holding_hours": 24.0,
            "assumed_rate_unit": unit,
            "assumed_cadence_hours": cadence,
            "assumed_long_perpetual_cashflow_sign": -1.0,
            "simple_fractional_cadence_accrual": True,
            "cashflow_usdc_at_raw_funding_quantiles": cashflows,
            "envelope_usdc": None if all(value is None for value in cashflows.values()) else {
                "min": min(value for value in cashflows.values() if value is not None),
                "max": max(value for value in cashflows.values() if value is not None),
            },
        })
    quote_coverage = [
        {
            "instrument": str(key),
            "decision_rows": int(len(group)),
            "first_decision_ts_ms": int(group.ts_ms.min()),
            "last_decision_ts_ms": int(group.ts_ms.max()),
            "max_quote_age_ms": int((group.ts_ms - group.source_ts_ms).max()),
        }
        for key, group in quotes.groupby("instrument_key", sort=True)
    ]
    funding_supported = funding_cash_pnl_supported(audit)
    sizing = _sizing_assessment(specs, int(quotes.ts_ms.max()))
    return {
        "method": {
            "database": DATABASE,
            "venue_scope": "Deribit only; no Binance execution, hedge, or mark",
            "decision_bucket_ms": bucket_ms,
            "decision_time": "end of completed receive-time bucket",
            "quote_selection": "last positive non-crossed stored BBO received within each completed bucket",
            "point_in_time_context": f"backward as-of on received_at_ms with maximum age {CONTEXT_MAX_AGE_MS} ms",
            "basis_units": "basis points of perpetual price divided by hedge price minus one",
            "executable_sides": {
                "short_perpetual_long_hedge": "perpetual_bid / hedge_ask - 1",
                "long_perpetual_short_hedge": "perpetual_ask / hedge_bid - 1",
            },
            "feature_policy": "rolling features include current and prior observations only; raw funding/interest remain uninterpreted numeric diagnostics",
            "targets": [f"exact-timestamp future basis change at {minutes} minutes" for minutes in HORIZONS_MINUTES],
            "chronological_holdout_fraction": HOLDOUT_FRACTION,
            "trade_pnl_modeled": False,
        },
        "coverage": {
            "quotes": quote_coverage,
            "funding_observations": int(len(funding)),
            "perpetual_context_observations": int(len(context)),
            "pair_panels": [{"hedge": hedge, "observations": int(len(panel))} for hedge, panel in panels],
        },
        "summary": {
            "stored_funding_supports_real_cash_pnl": funding_supported,
            "funding_is_uninterpreted_diagnostic_feature": True,
            "perpetual_spot_panel_observed": any(hedge == SPOT for hedge, _ in panels),
            "dated_future_panels_observed": sum(hedge != SPOT for hedge, _ in panels),
            "trade_or_cash_pnl_results": 0,
            "deployable_recommendation": False,
            "recommendation": "none: funding cash semantics and point-in-time leg sizing/margin inputs are incomplete",
        },
        "results": {
            "evidence_class": "diagnostic_signal_evidence_only",
            "funding_audit": {
                "usable_for_funding_cash_pnl": funding_supported,
                "classification": audit.get("funding_perpetuals_and_indexes", {}).get("funding_usability", {}).get("classification"),
                "missing_semantics": audit.get("funding_perpetuals_and_indexes", {}).get("funding_usability", {}).get("missing_semantics", []),
            },
            "sizing_assessment": sizing,
            "basis_distributions": basis_results,
            "raw_funding_distribution": funding_dist,
            "raw_interest_distribution": interest_dist,
            "predictiveness": predictiveness,
            "trade_pnl_evidence": [],
        },
        "scenarios": {
            "classification": "explicit cash-accrual sensitivities only; not realized or forecast PnL",
            "rows": scenario_rows,
        },
        "limitations": [
            "Stored funding has no verified rate unit, cadence, accrual convention, notional definition, settlement currency conversion, or payment event; it cannot support real cash PnL.",
            "Stored perpetual interest and index_price are context fields only; their economic semantics are not inferred from names or empirical cadence.",
            "The official instrument metadata is a current snapshot with historical_validity not asserted; it is not applied backward to size historical legs, and the BTC_USDC spot amount unit is unverified.",
            "No positions or trades are simulated. Executable BBO ratios measure entry-side price basis, not round-trip fills or profitability.",
            "Book snapshots do not identify queue position, order acknowledgements, own fills, or latency between legs; simultaneous paired execution is not established.",
            "Fees, spot borrow availability/cost, collateral yield, delivery mechanics, and settlement conversion are not modeled.",
            "Margin schedules, portfolio offsets, maintenance margin, liquidation price/path, liquidation fees, and intraperiod mark extremes are unavailable; liquidation survival is not evaluated.",
            "Chronological holdout is descriptive on a short single regime and is not an independent live or out-of-sample deployment validation.",
            "Dated-future comparisons are price-signal diagnostics; expiry alignment and delivery cash PnL are intentionally excluded.",
        ],
    }


def _json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_clean(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bucket-seconds", type=int, default=BUCKET_MS // 1000)
    args = parser.parse_args()
    if args.bucket_seconds <= 0:
        raise ValueError("bucket-seconds must be positive")
    resolved_output = args.output.resolve()
    allowed_dir = Path("basis/out").resolve()
    if resolved_output.parent != allowed_dir:
        raise ValueError(f"Output must be directly under {allowed_dir}")
    bucket_ms = args.bucket_seconds * 1000
    audit = _load_json(AUDIT_PATH)
    specs = _load_json(SPECS_PATH)
    quotes = _fetch_quotes(bucket_ms)
    funding = _fetch_funding(bucket_ms)
    context = _fetch_perpetual_context(bucket_ms)
    report = _json_clean(build_report(quotes, funding, context, audit, specs, bucket_ms=bucket_ms))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
