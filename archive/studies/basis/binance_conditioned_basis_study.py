#!/usr/bin/env python3
"""Point-in-time Binance-conditioned diagnostics for Deribit BTC_USDC curves.

Binance Vision BTCUSDC trades are delayed reference data only.  The study makes
no Binance execution, hedge, fill, or PnL claim.  Deribit BBO mids define
non-executable diagnostic basis/calendar states at completed ten-second buckets.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

BUCKET_MS = 10_000
FRESHNESS_MS = 10_000
HORIZONS_MS = (10_000, 60_000, 300_000, 1_800_000)
TRAIN_FRACTION = 0.70
RIDGE_ALPHA = 1.0
SPOT_KEY = "spot:BTC_USDC"
BASELINE_FEATURES = ("state_bps", "state_change_10s_bps")
PRICE_FEATURE = "binance_vwap_innovation_bps"
FLOW_FEATURE = "binance_signed_flow"


def _load_shared() -> Any:
    path = Path(__file__).with_name("deribit_btc_basis_research.py")
    spec = importlib.util.spec_from_file_location("deribit_btc_basis_research_conditioned", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load shared helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


shared = _load_shared()


def _json_float(value: Any) -> float | None:
    return float(value) if value is not None and pd.notna(value) and np.isfinite(value) else None


def _horizon_label(horizon_ms: int) -> str:
    return {10_000: "10s", 60_000: "1m", 300_000: "5m", 1_800_000: "30m"}[horizon_ms]


def _empty_binance_features() -> pd.DataFrame:
    return pd.DataFrame({
        "bar_start_ts_ms": pd.Series(dtype="int64"),
        "feature_complete_ts_ms": pd.Series(dtype="int64"),
        "binance_trade_vwap": pd.Series(dtype="float64"),
        PRICE_FEATURE: pd.Series(dtype="float64"),
        FLOW_FEATURE: pd.Series(dtype="float64"),
        "trade_count": pd.Series(dtype="int64"),
    })


def _buyer_maker(values: pd.Series) -> pd.Series:
    """Parse known maker flags, preserving unknown values as nullable booleans."""
    normalized = values.astype("string").str.strip().str.lower()
    return normalized.map({
        "true": True,
        "1": True,
        "t": True,
        "yes": True,
        "false": False,
        "0": False,
        "f": False,
        "no": False,
    }).astype("boolean")


def build_completed_binance_features(trades: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trades into completed 10s bars and one-bar VWAP innovations.

    A bar labelled ``bar_start_ts_ms`` includes only trades in
    ``[bar_start, bar_start + 10s)`` and is available at ``feature_complete_ts_ms``.
    Innovation is computed only against the immediately preceding completed bar;
    gaps fail closed instead of turning a stale comparison into a fresh signal.
    """
    required = {"time_us", "price", "quantity", "quote_quantity", "is_buyer_maker"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"trades missing required columns: {sorted(missing)}")
    if trades.empty:
        return _empty_binance_features()

    frame = trades.loc[:, sorted(required)].copy()
    for column in ("time_us", "price", "quantity", "quote_quantity"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame = frame.loc[
        (frame["time_us"] >= 0) & (frame["price"] > 0) &
        (frame["quantity"] > 0) & (frame["quote_quantity"] > 0)
    ].copy()
    if frame.empty:
        return _empty_binance_features()

    maker = _buyer_maker(frame["is_buyer_maker"])
    known_side = maker.notna()
    frame = frame.loc[known_side].copy()
    maker = maker.loc[known_side].astype(bool)
    if frame.empty:
        return _empty_binance_features()

    frame["bar_start_ts_ms"] = ((frame["time_us"].astype("int64") // 1_000) // BUCKET_MS) * BUCKET_MS
    frame["signed_quantity"] = np.where(maker, -frame["quantity"], frame["quantity"])
    bars = (
        frame.groupby("bar_start_ts_ms", sort=True, as_index=False)
        .agg(
            quote_quantity=("quote_quantity", "sum"),
            quantity=("quantity", "sum"),
            signed_quantity=("signed_quantity", "sum"),
            trade_count=("quantity", "size"),
        )
    )
    bars["binance_trade_vwap"] = bars["quote_quantity"] / bars["quantity"]
    bars[FLOW_FEATURE] = bars["signed_quantity"] / bars["quantity"]
    previous_vwap = bars["binance_trade_vwap"].shift(1)
    consecutive = bars["bar_start_ts_ms"].diff().eq(BUCKET_MS)
    bars[PRICE_FEATURE] = np.where(
        consecutive,
        np.log(bars["binance_trade_vwap"] / previous_vwap) * 10_000.0,
        np.nan,
    )
    bars["feature_complete_ts_ms"] = bars["bar_start_ts_ms"] + BUCKET_MS
    return bars[[
        "bar_start_ts_ms", "feature_complete_ts_ms", "binance_trade_vwap",
        PRICE_FEATURE, FLOW_FEATURE, "trade_count",
    ]].replace([np.inf, -np.inf], np.nan)


def attach_completed_binance_features(
    decision_times_ms: pd.Series, features: pd.DataFrame, *, max_age_ms: int = FRESHNESS_MS
) -> pd.DataFrame:
    """Strictly backward-join completed Binance features with a hard freshness cap."""
    if max_age_ms <= 0:
        raise ValueError("max_age_ms must be positive")
    required = {
        "bar_start_ts_ms", "feature_complete_ts_ms", "binance_trade_vwap",
        PRICE_FEATURE, FLOW_FEATURE, "trade_count",
    }
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"features missing required columns: {sorted(missing)}")
    decisions = pd.DataFrame({
        "ts_ms": pd.to_numeric(pd.Series(decision_times_ms), errors="raise").astype("int64")
    }).drop_duplicates().sort_values("ts_ms", kind="stable")
    if features.empty:
        joined = decisions.copy()
        joined["bar_start_ts_ms"] = pd.Series(pd.NA, index=joined.index, dtype="Int64")
        joined["feature_complete_ts_ms"] = pd.Series(pd.NA, index=joined.index, dtype="Int64")
        joined["binance_trade_vwap"] = pd.Series(np.nan, index=joined.index, dtype="float64")
        joined[PRICE_FEATURE] = pd.Series(np.nan, index=joined.index, dtype="float64")
        joined[FLOW_FEATURE] = pd.Series(np.nan, index=joined.index, dtype="float64")
        joined["trade_count"] = pd.Series(pd.NA, index=joined.index, dtype="Int64")
        joined["binance_feature_age_ms"] = pd.Series(np.nan, index=joined.index, dtype="float64")
        return joined
    fair = features.sort_values("feature_complete_ts_ms", kind="stable").drop_duplicates(
        "feature_complete_ts_ms", keep="last"
    )
    joined = pd.merge_asof(
        decisions,
        fair,
        left_on="ts_ms",
        right_on="feature_complete_ts_ms",
        direction="backward",
        tolerance=max_age_ms,
        allow_exact_matches=False,
    )
    joined["binance_feature_age_ms"] = joined["ts_ms"] - joined["feature_complete_ts_ms"]
    fresh = joined["binance_feature_age_ms"].gt(0) & joined["binance_feature_age_ms"].le(max_age_ms)
    feature_columns = list(required)
    joined.loc[~fresh, feature_columns] = np.nan
    joined.loc[~fresh, "binance_feature_age_ms"] = np.nan
    return joined


def _completed_quotes(quotes: pd.DataFrame) -> pd.DataFrame:
    required = {"ts_ms", "instrument_key", "bid", "ask"}
    missing = required.difference(quotes.columns)
    if missing:
        raise ValueError(f"quotes missing required columns: {sorted(missing)}")
    frame = quotes.loc[:, ["ts_ms", "instrument_key", "bid", "ask"]].copy()
    frame["quote_bucket_start_ts_ms"] = pd.to_numeric(frame.pop("ts_ms"), errors="raise").astype("int64")
    frame["bid"] = pd.to_numeric(frame["bid"], errors="raise")
    frame["ask"] = pd.to_numeric(frame["ask"], errors="raise")
    frame = frame.loc[(frame["bid"] > 0) & (frame["ask"] >= frame["bid"])].copy()
    frame = frame.sort_values(
        ["quote_bucket_start_ts_ms", "instrument_key"], kind="stable"
    ).drop_duplicates(["quote_bucket_start_ts_ms", "instrument_key"], keep="last")
    frame["ts_ms"] = frame["quote_bucket_start_ts_ms"] + BUCKET_MS
    frame["mid"] = (frame["bid"] + frame["ask"]) / 2.0
    return frame.reset_index(drop=True)


def _dated_usdc_futures(completed: pd.DataFrame) -> list[tuple[str, int]]:
    futures: list[tuple[str, int]] = []
    for key in sorted(completed["instrument_key"].drop_duplicates()):
        if not key.startswith("future:BTC_USDC-"):
            continue
        expiry = shared.expiry_ms(key)
        if expiry is not None:
            futures.append((key, expiry))
    return futures


def build_deribit_state_panel(quotes: pd.DataFrame) -> pd.DataFrame:
    """Build simultaneous BBO-mid basis and calendar states.

    These are diagnostic marks, not executable round-trip prices or PnL.  Every
    state requires both Deribit instruments in the same completed 10s bucket.
    """
    completed = _completed_quotes(quotes)
    spot = completed.loc[completed["instrument_key"] == SPOT_KEY, ["ts_ms", "mid"]].rename(
        columns={"mid": "spot_mid"}
    )
    futures = _dated_usdc_futures(completed)
    rows: list[pd.DataFrame] = []
    future_frames: dict[str, pd.DataFrame] = {}
    for key, expiry in futures:
        future = completed.loc[completed["instrument_key"] == key, ["ts_ms", "mid"]].rename(
            columns={"mid": "future_mid"}
        )
        future = future.loc[future["ts_ms"] < expiry]
        future_frames[key] = future
        aligned = future.merge(spot, on="ts_ms", how="inner", validate="one_to_one")
        if aligned.empty:
            continue
        aligned["series_type"] = "spot_future_basis"
        aligned["series_id"] = key
        aligned["near_instrument"] = SPOT_KEY
        aligned["far_instrument"] = key
        aligned["near_expiry_ts_ms"] = np.nan
        aligned["far_expiry_ts_ms"] = expiry
        aligned["state_bps"] = np.log(aligned["future_mid"] / aligned["spot_mid"]) * 10_000.0
        rows.append(aligned[[
            "ts_ms", "series_type", "series_id", "near_instrument", "far_instrument",
            "near_expiry_ts_ms", "far_expiry_ts_ms", "state_bps",
        ]])

    for (near_key, near_expiry), (far_key, far_expiry) in combinations(futures, 2):
        if near_expiry > far_expiry:
            near_key, far_key = far_key, near_key
            near_expiry, far_expiry = far_expiry, near_expiry
        near = future_frames[near_key].rename(columns={"future_mid": "near_mid"})
        far = future_frames[far_key].rename(columns={"future_mid": "far_mid"})
        aligned = near.merge(far, on="ts_ms", how="inner", validate="one_to_one")
        aligned = aligned.loc[aligned["ts_ms"] < near_expiry]
        if aligned.empty:
            continue
        aligned["series_type"] = "calendar_residual"
        aligned["series_id"] = f"{near_key}|{far_key}"
        aligned["near_instrument"] = near_key
        aligned["far_instrument"] = far_key
        aligned["near_expiry_ts_ms"] = near_expiry
        aligned["far_expiry_ts_ms"] = far_expiry
        aligned["state_bps"] = np.log(aligned["far_mid"] / aligned["near_mid"]) * 10_000.0
        rows.append(aligned[[
            "ts_ms", "series_type", "series_id", "near_instrument", "far_instrument",
            "near_expiry_ts_ms", "far_expiry_ts_ms", "state_bps",
        ]])

    columns = (
        "ts_ms", "series_type", "series_id", "near_instrument", "far_instrument",
        "near_expiry_ts_ms", "far_expiry_ts_ms", "state_bps",
    )
    if not rows:
        return pd.DataFrame(columns=columns)
    panel = pd.concat(rows, ignore_index=True).sort_values(
        ["series_type", "series_id", "ts_ms"], kind="stable"
    ).reset_index(drop=True)
    lag = panel[["series_id", "ts_ms", "state_bps"]].rename(columns={"state_bps": "prior_state_bps"})
    lag["ts_ms"] += BUCKET_MS
    panel = panel.merge(lag, on=["series_id", "ts_ms"], how="left", validate="one_to_one")
    panel["state_change_10s_bps"] = panel["state_bps"] - panel["prior_state_bps"]
    return panel


def add_exact_targets(panel: pd.DataFrame, horizons_ms: Iterable[int] = HORIZONS_MS) -> pd.DataFrame:
    """Attach same-series endpoint states only at exact completed-bucket offsets."""
    required = {"ts_ms", "series_id", "state_bps"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"panel missing required columns: {sorted(missing)}")
    result = panel.copy()
    endpoint = panel[["series_id", "ts_ms", "state_bps"]]
    for horizon_ms in horizons_ms:
        if horizon_ms <= 0 or horizon_ms % BUCKET_MS:
            raise ValueError("target horizons must be positive multiples of the 10s bucket")
        label = _horizon_label(int(horizon_ms))
        future = endpoint.rename(columns={
            "ts_ms": f"target_complete_ts_ms_{label}",
            "state_bps": f"target_state_bps_{label}",
        })
        anchors = result[["series_id", "ts_ms", "state_bps"]].copy()
        anchors[f"target_complete_ts_ms_{label}"] = anchors["ts_ms"] + int(horizon_ms)
        anchors = anchors.merge(
            future,
            on=["series_id", f"target_complete_ts_ms_{label}"],
            how="left",
            validate="one_to_one",
        )
        result[f"target_complete_ts_ms_{label}"] = anchors[f"target_complete_ts_ms_{label}"]
        result[f"target_state_bps_{label}"] = anchors[f"target_state_bps_{label}"]
        result[f"target_change_bps_{label}"] = anchors[f"target_state_bps_{label}"] - anchors["state_bps"]
    return result


def build_study_frame(quotes: pd.DataFrame, trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = build_completed_binance_features(trades)
    panel = add_exact_targets(build_deribit_state_panel(quotes))
    attached = attach_completed_binance_features(panel["ts_ms"], features)
    panel = panel.merge(attached, on="ts_ms", how="left", validate="many_to_one")
    return panel, features


def chronological_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int | None]:
    """Split by unique decision time; target-endpoint exclusion happens per horizon."""
    if frame.empty:
        return frame.copy(), frame.copy(), None
    times = np.sort(frame["ts_ms"].drop_duplicates().to_numpy(dtype="int64"))
    train_count = max(1, int(np.floor(len(times) * TRAIN_FRACTION)))
    if len(times) > 1:
        train_count = min(train_count, len(times) - 1)
    cutoff = int(times[train_count - 1])
    return frame.loc[frame["ts_ms"] <= cutoff].copy(), frame.loc[frame["ts_ms"] > cutoff].copy(), cutoff


def fit_frozen_ridge(rows: pd.DataFrame, feature_names: Sequence[str], target: str) -> dict[str, Any] | None:
    """Fit standardized ridge using only the supplied training rows."""
    valid = rows.loc[:, [*feature_names, target]].replace([np.inf, -np.inf], np.nan).dropna()
    if valid.empty:
        return None
    means = valid.loc[:, feature_names].mean(axis=0).to_numpy(dtype=float)
    scales = valid.loc[:, feature_names].std(axis=0, ddof=0).to_numpy(dtype=float)
    scales = np.where((scales > 0) & np.isfinite(scales), scales, 1.0)
    standardized = (valid.loc[:, feature_names].to_numpy(dtype=float) - means) / scales
    design = np.column_stack((np.ones(len(valid)), standardized))
    penalty = np.eye(design.shape[1]) * RIDGE_ALPHA
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ valid[target].to_numpy(dtype=float))
    return {
        "feature_names": list(feature_names),
        "feature_means": means.tolist(),
        "feature_scales": scales.tolist(),
        "intercept": float(coefficients[0]),
        "standardized_coefficients": coefficients[1:].tolist(),
        "ridge_alpha": RIDGE_ALPHA,
        "fit_rows": int(len(valid)),
    }


def predict_frozen_ridge(rows: pd.DataFrame, model: dict[str, Any] | None) -> np.ndarray:
    if model is None:
        return np.full(len(rows), np.nan)
    names = model["feature_names"]
    values = rows.loc[:, names].to_numpy(dtype=float)
    standardized = (values - np.asarray(model["feature_means"])) / np.asarray(model["feature_scales"])
    return float(model["intercept"]) + standardized @ np.asarray(model["standardized_coefficients"])


def _metrics(rows: pd.DataFrame, target: str, prediction: np.ndarray) -> dict[str, Any]:
    actual = rows[target].to_numpy(dtype=float)
    current = rows["state_bps"].to_numpy(dtype=float)
    finite = np.isfinite(actual) & np.isfinite(current) & np.isfinite(prediction)
    actual, current, prediction = actual[finite], current[finite], prediction[finite]
    if not len(actual):
        return {
            "rows": 0, "rmse_bps": None, "mae_bps": None,
            "directional_accuracy": None, "convergence_accuracy": None,
            "predicted_convergence_rows": 0,
            "predicted_convergence_realized_bps": None,
        }
    error = prediction - actual
    directional = actual != 0
    actual_future = current + actual
    predicted_future = current + prediction
    actual_converges = np.abs(actual_future) < np.abs(current)
    predicted_converges = np.abs(predicted_future) < np.abs(current)
    predicted_count = int(predicted_converges.sum())
    realized_convergence = -np.sign(current) * actual
    return {
        "rows": int(len(actual)),
        "rmse_bps": _json_float(np.sqrt(np.mean(error * error))),
        "mae_bps": _json_float(np.mean(np.abs(error))),
        "directional_accuracy": _json_float(
            np.mean(np.sign(prediction[directional]) == np.sign(actual[directional]))
        ) if directional.any() else None,
        "convergence_accuracy": _json_float(np.mean(predicted_converges == actual_converges)),
        "predicted_convergence_rows": predicted_count,
        "predicted_convergence_realized_bps": _json_float(
            np.mean(realized_convergence[predicted_converges])
        ) if predicted_count else None,
    }


def _difference(augmented: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    def delta(left: str, right: str, *, reverse: bool = False) -> float | None:
        a, b = augmented[left], baseline[right]
        if a is None or b is None:
            return None
        return float(b - a) if reverse else float(a - b)

    return {
        "rmse_reduction_bps": delta("rmse_bps", "rmse_bps", reverse=True),
        "mae_reduction_bps": delta("mae_bps", "mae_bps", reverse=True),
        "directional_accuracy_delta": delta("directional_accuracy", "directional_accuracy"),
        "convergence_accuracy_delta": delta("convergence_accuracy", "convergence_accuracy"),
        "predicted_convergence_realized_bps_delta": delta(
            "predicted_convergence_realized_bps", "predicted_convergence_realized_bps"
        ),
    }


def evaluate_horizon(
    frame: pd.DataFrame, *, family: str, horizon_ms: int, cutoff_ts_ms: int | None
) -> dict[str, Any]:
    label = _horizon_label(horizon_ms)
    target = f"target_change_bps_{label}"
    endpoint = f"target_complete_ts_ms_{label}"
    feature_sets = {
        "baseline": BASELINE_FEATURES,
        "augmented": (*BASELINE_FEATURES, PRICE_FEATURE, FLOW_FEATURE),
        "price_only_ablation": (*BASELINE_FEATURES, PRICE_FEATURE),
        "flow_only_ablation": (*BASELINE_FEATURES, FLOW_FEATURE),
    }
    family_rows = frame.loc[frame["series_type"] == family].copy()
    required = [*BASELINE_FEATURES, PRICE_FEATURE, FLOW_FEATURE, target]
    comparable = family_rows.dropna(subset=required)
    if cutoff_ts_ms is None:
        train = comparable.iloc[0:0].copy()
        holdout = comparable.iloc[0:0].copy()
    else:
        # No label whose endpoint crosses the split may fit a train-frozen model.
        train = comparable.loc[
            (comparable["ts_ms"] <= cutoff_ts_ms) &
            (comparable[endpoint] <= cutoff_ts_ms)
        ].copy()
        holdout = comparable.loc[comparable["ts_ms"] > cutoff_ts_ms].copy()
    models: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    for name, features in feature_sets.items():
        model = fit_frozen_ridge(train, features, target)
        models[name] = model
        metrics[name] = _metrics(holdout, target, predict_frozen_ridge(holdout, model))
    return {
        "target": target,
        "target_offset_ms": horizon_ms,
        "train_rows": int(len(train)),
        "holdout_rows": int(len(holdout)),
        "excluded_train_rows_crossing_cutoff": int(
            ((comparable["ts_ms"] <= cutoff_ts_ms) & (comparable[endpoint] > cutoff_ts_ms)).sum()
        ) if cutoff_ts_ms is not None else 0,
        "baseline": {"features": list(feature_sets["baseline"]), "model": models["baseline"], "metrics": metrics["baseline"]},
        "augmented": {"features": list(feature_sets["augmented"]), "model": models["augmented"], "metrics": metrics["augmented"]},
        "incremental_oos": _difference(metrics["augmented"], metrics["baseline"]),
        "ablations": {
            "price_only": {"features": list(feature_sets["price_only_ablation"]), "model": models["price_only_ablation"], "metrics": metrics["price_only_ablation"]},
            "flow_only": {"features": list(feature_sets["flow_only_ablation"]), "model": models["flow_only_ablation"], "metrics": metrics["flow_only_ablation"]},
        },
    }


def _conclusion(results: dict[str, Any]) -> dict[str, Any]:
    comparisons: list[dict[str, Any]] = []
    for family, family_result in results.items():
        for horizon, result in family_result["horizons"].items():
            baseline = result["baseline"]["metrics"]
            augmented = result["augmented"]["metrics"]
            if baseline["rmse_bps"] is None or augmented["rmse_bps"] is None:
                continue
            comparisons.append({
                "family": family,
                "horizon": horizon,
                "rows": augmented["rows"],
                "baseline_rmse_bps": baseline["rmse_bps"],
                "augmented_rmse_bps": augmented["rmse_bps"],
                "rmse_reduction_bps": baseline["rmse_bps"] - augmented["rmse_bps"],
            })
    weight = sum(item["rows"] for item in comparisons)
    weighted_reduction = (
        sum(item["rows"] * item["rmse_reduction_bps"] for item in comparisons) / weight
        if weight else None
    )
    improving = sum(item["rmse_reduction_bps"] > 0 for item in comparisons)
    # A feature pair intended for every family/horizon is retained only when it
    # does not worsen any reported holdout.  This is a consistency rule, not a
    # statistical-significance or profitability threshold.
    keep = bool(comparisons) and improving == len(comparisons)
    return {
        "decision": "keep" if keep else "remove",
        "basis": "Keep only when augmented chronological-holdout RMSE improves in every available family/horizon comparison. This is a conservative consistency rule; no profitability or statistical-significance claim is made.",
        "improving_comparisons": improving,
        "available_comparisons": len(comparisons),
        "row_weighted_holdout_rmse_reduction_bps": _json_float(weighted_reduction),
        "comparisons": comparisons,
        "conclusion": (
            "Keep Binance completed VWAP innovation and signed flow as diagnostic model features."
            if keep else
            "Remove Binance completed VWAP innovation and signed flow from this diagnostic model specification."
        ),
    }


def make_report(quotes: pd.DataFrame, trades: pd.DataFrame) -> dict[str, Any]:
    frame, features = build_study_frame(quotes, trades)
    _, _, cutoff = chronological_split(frame)
    results: dict[str, Any] = {}
    for family in ("spot_future_basis", "calendar_residual"):
        family_rows = frame.loc[frame["series_type"] == family]
        results[family] = {
            "series_count": int(family_rows["series_id"].nunique()),
            "simultaneous_state_rows": int(len(family_rows)),
            "fresh_binance_rows": int(family_rows[[PRICE_FEATURE, FLOW_FEATURE]].notna().all(axis=1).sum()),
            "horizons": {
                _horizon_label(horizon): evaluate_horizon(
                    frame, family=family, horizon_ms=horizon, cutoff_ts_ms=cutoff
                ) for horizon in HORIZONS_MS
            },
        }
    decision = _conclusion(results)
    ablation = {}
    for family, family_result in results.items():
        ablation[family] = {
            horizon: {
                "full_rmse_bps": result["augmented"]["metrics"]["rmse_bps"],
                "price_only_rmse_bps": result["ablations"]["price_only"]["metrics"]["rmse_bps"],
                "flow_only_rmse_bps": result["ablations"]["flow_only"]["metrics"]["rmse_bps"],
            }
            for horizon, result in family_result["horizons"].items()
        }
    fresh = frame[[PRICE_FEATURE, FLOW_FEATURE]].notna().all(axis=1) if not frame.empty else pd.Series(dtype=bool)
    return {
        "method": {
            "venue_scope": "Deribit is the only potential execution/hedge venue. Binance Vision BTCUSDC trades are delayed, non-executable reference data only; this report contains signal diagnostics, not Binance or strategy PnL.",
            "deribit_state": "Final valid Deribit BBO in each source 10s bucket is conservatively available at bucket completion. Simultaneous BBO mids form log future/spot basis or far/near calendar residual states in bps; mids are diagnostic marks, not executable round trips.",
            "binance_features": "Per-bar BTCUSDC trade VWAP innovation versus the immediately previous 10s bar and aggressive-buy-minus-aggressive-sell quantity divided by total quantity. A buyer-maker trade is signed as aggressive sell.",
            "feature_timing": "Binance bars are labelled at completion and joined strictly backward (exact completion-time matches forbidden) with maximum age 10s. Thus a Deribit decision never consumes trades from its contemporaneous incomplete interval.",
            "targets": "Exact same-series Deribit state changes at completed 10s, 1m, 5m, and 30m bucket offsets. Missing exact simultaneous endpoints remain missing.",
            "split": "First 70% of unique Deribit decision completion times is train; later times are chronological holdout. Training labels whose endpoints cross the cutoff are excluded.",
            "models": "Train-standardized ridge with alpha 1 and unpenalized intercept. Means, scales, and coefficients are frozen from train only. Baseline uses current state and exact prior-10s state change; augmented adds completed Binance VWAP innovation and signed flow.",
            "metrics": "OOS RMSE/MAE are state-change errors. Directional accuracy predicts change sign. Convergence accuracy predicts whether absolute state shrinks. Predicted-convergence realized bps is -sign(current state) times realized change among predicted-convergence rows and is diagnostic, not PnL.",
        },
        "coverage": {
            "deribit_quote_rows": int(len(quotes)),
            "binance_trade_rows": int(len(trades)),
            "completed_binance_bars": int(len(features)),
            "completed_binance_bars_with_innovation": int(features[PRICE_FEATURE].notna().sum()) if not features.empty else 0,
            "state_rows": int(len(frame)),
            "state_first_complete_ts_ms": int(frame["ts_ms"].min()) if not frame.empty else None,
            "state_last_complete_ts_ms": int(frame["ts_ms"].max()) if not frame.empty else None,
            "fresh_feature_state_rows": int(fresh.sum()) if len(fresh) else 0,
            "fresh_feature_coverage_fraction": _json_float(fresh.mean()) if len(fresh) else None,
            "train_cutoff_ts_ms": cutoff,
            "train_decision_rows": int((frame["ts_ms"] <= cutoff).sum()) if cutoff is not None else 0,
            "holdout_decision_rows": int((frame["ts_ms"] > cutoff).sum()) if cutoff is not None else 0,
            "series": [
                {
                    "series_type": str(row.series_type),
                    "series_id": str(row.series_id),
                    "rows": int(row.rows),
                    "fresh_feature_rows": int(row.fresh_feature_rows),
                }
                for row in (
                    frame.assign(fresh_feature=fresh)
                    .groupby(["series_type", "series_id"], sort=True)
                    .agg(rows=("ts_ms", "size"), fresh_feature_rows=("fresh_feature", "sum"))
                    .reset_index()
                    .itertuples(index=False)
                )
            ] if not frame.empty else [],
        },
        "summary": {
            "binance_feature_conclusion": decision,
            "ablation_result": ablation,
            "interpretation": "Incremental metrics compare the same fresh-feature holdout rows. Positive RMSE/MAE reduction and positive accuracy deltas favor Binance features; they are predictiveness diagnostics only.",
        },
        "results": results,
        "limitations": [
            "Binance Vision is delayed trade tape, not an executable BBO, and is never an execution or hedge venue.",
            "Deribit BBO mid states are diagnostic signals, not executable paired entry/exit prices; no trade, fill, fee, latency, queue, borrow, funding, delivery, multiplier, or PnL semantics are inferred.",
            "The source quote helper exposes each bucket start and final BBO but not that update's exact event time, so completion time is conservatively bucket start plus 10s.",
            "Current instrument metadata is not projected backward. Dated USDC contracts are identified from observed keys and parsed expiries only; no contract-size or settlement assumption is used.",
            "The fixed chronological holdout is descriptive. Overlapping horizons, cross-series dependence, regime selection, and statistical uncertainty are not adjusted.",
            "A positive keep conclusion means only lower row-weighted holdout RMSE in this sample; it is not profitability evidence or a production deployment recommendation.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", nargs="+", required=True, help="UTC Binance Vision dates, e.g. 2026-08-08 2026-08-09")
    parser.add_argument("--out", type=Path, default=Path("basis/out/binance_conditioned_basis_study.json"))
    args = parser.parse_args()
    trades = shared.load_binance_vision_btcusdc_trades(args.days)
    quotes = shared.fetch_quotes(bucket_ms=BUCKET_MS)
    report = make_report(quotes, trades)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    args.out.write_text(payload + "\n")
    compact = {
        "coverage": {
            "state_rows": report["coverage"]["state_rows"],
            "fresh_feature_state_rows": report["coverage"]["fresh_feature_state_rows"],
            "train_cutoff_ts_ms": report["coverage"]["train_cutoff_ts_ms"],
        },
        "decision": report["summary"]["binance_feature_conclusion"]["decision"],
        "row_weighted_holdout_rmse_reduction_bps": report["summary"]["binance_feature_conclusion"]["row_weighted_holdout_rmse_reduction_bps"],
        "out": str(args.out),
    }
    print(json.dumps(compact, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
