#!/usr/bin/env python3
"""Point-in-time Binance-reference feature study for Deribit BTC_USDC quoting.

Binance Vision is used only as a delayed, non-executable reference/flow input.
Every price used in a forward target is an executable Deribit BTC_USDC quote.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DERIBIT_SPOT = "spot:BTC_USDC"
BUCKET_MS = 1_000

HORIZONS_SECONDS = (1, 5, 10, 30)
FRESHNESS_MS = 2_000
TRAIN_FRACTION = 0.70
QUANTILES = 5


def _load_shared() -> Any:
    """Load the shared research helpers when executed directly from the repo root."""
    path = Path(__file__).with_name("deribit_btc_basis_research.py")
    spec = importlib.util.spec_from_file_location("deribit_btc_basis_research_shared", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load shared helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


shared = _load_shared()


def _spot_quotes(quotes: pd.DataFrame) -> pd.DataFrame:
    """Select one valid Deribit BBO per bucket, available at bucket completion.

    The shared query labels an argMax quote with the *start* of its one-second
    bucket, while its final update may have occurred anywhere in that bucket.
    Without the raw final-update time, this study treats the complete bucket as
    the earliest conservative availability time.
    """
    required = {"ts_ms", "instrument_key", "bid", "ask"}
    missing = required.difference(quotes.columns)
    if missing:
        raise ValueError(f"quotes missing required columns: {sorted(missing)}")
    spot = quotes.loc[quotes["instrument_key"] == DERIBIT_SPOT, ["ts_ms", "bid", "ask"]].copy()
    spot["quote_bucket_start_ts_ms"] = pd.to_numeric(spot.pop("ts_ms"), errors="raise").astype("int64")
    spot["bid"] = pd.to_numeric(spot["bid"], errors="raise")
    spot["ask"] = pd.to_numeric(spot["ask"], errors="raise")
    spot = spot.loc[(spot["bid"] > 0) & (spot["ask"] > 0) & (spot["ask"] >= spot["bid"])]
    # fetch_quotes supplies one row per bucket. Sorting/deduplicating also makes
    # synthetic inputs deterministic without choosing data from a later timestamp.
    spot = spot.sort_values("quote_bucket_start_ts_ms", kind="stable").drop_duplicates(
        "quote_bucket_start_ts_ms", keep="last"
    ).reset_index(drop=True)
    spot["ts_ms"] = spot["quote_bucket_start_ts_ms"] + BUCKET_MS
    spot["deribit_mid"] = (spot["bid"] + spot["ask"]) / 2.0
    return spot


def attach_reference_features(spot_quotes: pd.DataFrame, fair_price: pd.DataFrame) -> pd.DataFrame:
    """Attach a completed Binance feature observed no more than two seconds earlier.

    ``binance_trade_fair_price`` labels a one-second aggregate by its bucket
    start. A feature therefore becomes available only at the bucket completion,
    after every incorporated trade has occurred.
    """
    required = {"ts_ms", "binance_vwap", "binance_flow_imbalance"}
    missing = required.difference(fair_price.columns)
    if missing:
        raise ValueError(f"fair_price missing required columns: {sorted(missing)}")
    fair = fair_price.copy()
    fair["feature_bucket_start_ts_ms"] = pd.to_numeric(fair.pop("ts_ms"), errors="raise").astype("int64")
    fair["fair_observed_ts_ms"] = fair["feature_bucket_start_ts_ms"] + BUCKET_MS
    # The shared as-of helper joins on ``ts_ms``; use the conservative feature
    # availability boundary rather than the aggregate's bucket-start label.
    fair["ts_ms"] = fair["fair_observed_ts_ms"]
    joined = shared.attach_binance_fair_price(
        spot_quotes["ts_ms"], fair, max_age_ms=FRESHNESS_MS
    )
    frame = spot_quotes.merge(joined, on="ts_ms", how="left", validate="one_to_one")
    frame["reference_age_ms"] = frame["ts_ms"] - frame["fair_observed_ts_ms"]
    # merge_asof's backward direction and tolerance are the gate. This explicit
    # check makes a source-data violation fail closed rather than leak future tape.
    fresh = frame["reference_age_ms"].between(0, FRESHNESS_MS, inclusive="both")
    feature_columns = [
        "binance_vwap", "binance_flow_imbalance", "last_trade_price",
        "fair_observed_ts_ms", "feature_bucket_start_ts_ms",
    ]
    frame.loc[~fresh, [column for column in feature_columns if column in frame]] = np.nan
    frame.loc[~fresh, "reference_age_ms"] = np.nan
    frame["cross_venue_edge_bps"] = (frame["binance_vwap"] / frame["deribit_mid"] - 1.0) * 10_000.0
    return frame


def construct_forward_targets(frame: pd.DataFrame, horizons_seconds: Iterable[int] = HORIZONS_SECONDS) -> pd.DataFrame:
    """Add forward returns between conservatively completed Deribit quote buckets.

    Shared quote rows are final updates for one-second buckets but expose only
    bucket starts, not their exact update times. ``*_Ns`` values are therefore
    nominal N-second completed-bucket interval returns, never exact
    observation-to-observation N-second markouts. Missing endpoint buckets
    remain missing rather than being replaced by later data.

    A passive bid is valued at the endpoint executable Deribit bid (sell to
    exit), while a passive ask is valued at the endpoint executable Deribit ask
    (buy to cover). Their negative mean is an adverse-selection cost proxy:
    positive values are unfavorable conditional markouts, not claimed fills.
    """
    required = {"ts_ms", "bid", "ask", "deribit_mid"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"frame missing required columns: {sorted(missing)}")
    result = frame.copy()
    future = result[["ts_ms", "bid", "ask", "deribit_mid"]].rename(
        columns={
            "ts_ms": "target_bucket_complete_ts_ms",
            "bid": "target_bid",
            "ask": "target_ask",
            "deribit_mid": "target_mid",
        }
    )
    for seconds in horizons_seconds:
        if seconds <= 0:
            raise ValueError("target horizons must be positive")
        suffix = f"{int(seconds)}s"
        anchored = result[["ts_ms", "bid", "ask", "deribit_mid"]].copy()
        anchored[f"target_bucket_complete_ts_ms_{suffix}"] = anchored["ts_ms"] + int(seconds) * BUCKET_MS
        target = future.rename(columns={
            "target_bucket_complete_ts_ms": f"target_bucket_complete_ts_ms_{suffix}",
            "target_bid": f"target_bid_{suffix}",
            "target_ask": f"target_ask_{suffix}",
            "target_mid": f"target_mid_{suffix}",
        })
        anchored = anchored.merge(
            target, on=f"target_bucket_complete_ts_ms_{suffix}", how="left", validate="one_to_one"
        )
        result[f"target_bucket_complete_ts_ms_{suffix}"] = anchored[f"target_bucket_complete_ts_ms_{suffix}"]
        result[f"mid_return_bps_{suffix}"] = (anchored[f"target_mid_{suffix}"] / anchored["deribit_mid"] - 1.0) * 10_000.0
        result[f"passive_bid_markout_bps_{suffix}"] = (anchored[f"target_bid_{suffix}"] / anchored["bid"] - 1.0) * 10_000.0
        result[f"passive_ask_markout_bps_{suffix}"] = (anchored["ask"] / anchored[f"target_ask_{suffix}"] - 1.0) * 10_000.0
        result[f"passive_adverse_selection_bps_{suffix}"] = -(
            result[f"passive_bid_markout_bps_{suffix}"] + result[f"passive_ask_markout_bps_{suffix}"]
        ) / 2.0
    return result


def build_study_frame(quotes: pd.DataFrame, fair_price: pd.DataFrame) -> pd.DataFrame:
    """Create point-in-time features and forward targets from supplied source data."""
    return construct_forward_targets(attach_reference_features(_spot_quotes(quotes), fair_price))


def _as_float(value: Any) -> float | None:
    return float(value) if value is not None and pd.notna(value) else None


def _chronological_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int | None]:
    ordered = frame.sort_values("ts_ms", kind="stable").reset_index(drop=True)
    if ordered.empty:
        return ordered.copy(), ordered.copy(), None
    unique_times = ordered["ts_ms"].drop_duplicates().to_numpy()
    train_times = max(1, int(np.floor(len(unique_times) * TRAIN_FRACTION)))
    if len(unique_times) > 1:
        train_times = min(train_times, len(unique_times) - 1)
    cutoff = int(unique_times[train_times - 1])
    return ordered.loc[ordered["ts_ms"] <= cutoff].copy(), ordered.loc[ordered["ts_ms"] > cutoff].copy(), cutoff


def _cutpoints(train: pd.Series) -> list[float] | None:
    values = train.dropna().to_numpy(dtype=float)
    if not len(values):
        return None
    return [float(value) for value in np.quantile(values, np.linspace(0.0, 1.0, QUANTILES + 1))]


def _bucket_number(values: pd.Series, cutpoints: list[float] | None) -> pd.Series:
    if cutpoints is None:
        return pd.Series(pd.NA, index=values.index, dtype="Int64")
    # Train-derived edges are deliberately reused on holdout. Repeated quantiles
    # can yield empty buckets but never cause a data-dependent fallback split.
    return pd.Series(np.searchsorted(np.asarray(cutpoints[1:-1]), values.to_numpy(dtype=float), side="right") + 1,
                     index=values.index, dtype="Int64").where(values.notna())


def _target_summary(rows: pd.DataFrame, feature: str, target: str, directional: bool) -> dict[str, Any]:
    valid = rows[[feature, target]].dropna()
    if valid.empty:
        return {"count": 0, "mean_bps": None, "median_bps": None, "directional_hit_rate": None}
    values = valid[target]
    hit_rate = None
    if directional:
        hit_rate = float((np.sign(valid[feature]) == np.sign(values)).mean())
    return {
        "count": int(len(valid)),
        "mean_bps": _as_float(values.mean()),
        "median_bps": _as_float(values.median()),
        "directional_hit_rate": hit_rate,
    }


def _bucket_report(rows: pd.DataFrame, feature: str, cutpoints: list[float] | None) -> list[dict[str, Any]]:
    numbered = rows.copy()
    numbered["bucket"] = _bucket_number(numbered[feature], cutpoints)
    buckets: list[dict[str, Any]] = []
    for bucket in range(1, QUANTILES + 1):
        subset = numbered.loc[numbered["bucket"] == bucket]
        targets: dict[str, Any] = {}
        for seconds in HORIZONS_SECONDS:
            suffix = f"{seconds}s"
            targets[suffix] = {
                "mid_return": _target_summary(subset, feature, f"mid_return_bps_{suffix}", directional=True),
                "passive_adverse_selection": _target_summary(subset, feature, f"passive_adverse_selection_bps_{suffix}", directional=False),
            }
        buckets.append({
            "bucket": bucket,
            "feature_count": int(subset[feature].notna().sum()),
            "targets": targets,
        })
    return buckets


def _feature_evaluation(train: pd.DataFrame, holdout: pd.DataFrame, feature: str) -> dict[str, Any]:
    cutpoints = _cutpoints(train[feature])
    return {
        "feature": feature,
        "train_cutpoints": cutpoints,
        "train": _bucket_report(train, feature, cutpoints),
        "holdout": _bucket_report(holdout, feature, cutpoints),
    }


def _skew_evidence(cross_venue: dict[str, Any]) -> dict[str, Any]:
    """Make the evidence decision on untouched chronological holdout only."""
    holdout = cross_venue["holdout"]
    one_second = [bucket["targets"]["1s"]["mid_return"] for bucket in holdout]
    low, high = one_second[0], one_second[-1]
    spread = None
    if low["mean_bps"] is not None and high["mean_bps"] is not None:
        spread = high["mean_bps"] - low["mean_bps"]
    enough = low["count"] >= 30 and high["count"] >= 30
    hit_rate = high["directional_hit_rate"]
    supports = bool(enough and spread is not None and spread > 0.0 and hit_rate is not None and hit_rate > 0.5)
    return {
        "supports_quote_skew": supports,
        "conclusion": "Evidence supports quote skew from the Binance reference." if supports else "Evidence does not support quote skew from the Binance reference.",
        "criterion": "Support requires at least 30 holdout observations in each extreme train-derived edge bucket, a positive Q5-minus-Q1 1-second Deribit mid-return spread, and Q5 directional hit rate above 50%.",
        "holdout_q5_minus_q1_mid_return_bps": _as_float(spread),
        "holdout_q1_count": low["count"],
        "holdout_q5_count": high["count"],
        "holdout_q5_directional_hit_rate": hit_rate,
    }


def make_report(quotes: pd.DataFrame, trades: pd.DataFrame) -> dict[str, Any]:
    """Build the JSON-safe report; inputs make the analysis unit-testable."""
    fair = shared.binance_trade_fair_price(trades, window_seconds=5)
    frame = build_study_frame(quotes, fair)
    observed = frame.loc[frame["binance_vwap"].notna() & frame["binance_flow_imbalance"].notna()].copy()
    train, holdout, cutoff = _chronological_split(observed)
    cross_venue = _feature_evaluation(train, holdout, "cross_venue_edge_bps")
    flow = _feature_evaluation(train, holdout, "binance_flow_imbalance")
    spot = _spot_quotes(quotes)
    return {
        "method": {
            "venue_and_execution": "Deribit BTC_USDC only. Binance Vision BTCUSDC trades are a delayed fair-price and aggressive-flow feature only; no Binance trade, order, hedge, or execution is modeled.",
            "deribit_quote_bucket_seconds": 1,
            "binance_vwap_window_seconds": 5,
            "feature_join": "backward as-of join on completed Binance one-second buckets with a strict 2-second maximum age",
            "cross_venue_edge": "(completed backward-looking Binance 5-second VWAP / completed Deribit bucket mid - 1) in bps",
            "flow": "completed five-second Binance buyer-initiated minus seller-initiated quantity, divided by total aggressive quantity",
            "targets": "Nominal 1/5/10/30-second returns between completed Deribit quote buckets only; these are not exact observation-to-observation horizons because the shared quote query retains each bucket's final update but not its update time. No later endpoint bucket is substituted for a missing target. Mid return is endpoint/current Deribit mid in bps. Passive adverse selection is the negative mean of a passive-bid endpoint executable-bid markout and passive-ask endpoint executable-ask markout.",
            "split": "First 70% of observed feature timestamps train the quantile cutpoints; later timestamps are untouched chronological holdout.",
            "directional_hit_rate": "share where target Deribit mid-return sign equals the contemporaneous feature sign; zero signs do not count as a hit",
        },
        "coverage": {
            "deribit_spot_quote_rows": int(len(spot)),
            "deribit_first_ts_ms": int(spot["ts_ms"].min()) if not spot.empty else None,
            "deribit_last_ts_ms": int(spot["ts_ms"].max()) if not spot.empty else None,
            "binance_trade_rows": int(len(trades)),
            "binance_feature_seconds": int(len(fair)),
            "fresh_feature_rows": int(len(observed)),
            "train_feature_rows": int(len(train)),
            "holdout_feature_rows": int(len(holdout)),
            "train_cutoff_ts_ms": cutoff,
        },
        "summary": {
            "quote_skew_evidence": _skew_evidence(cross_venue),
            "observed_feature_rows": int(len(observed)),
        },
        "results": {
            "cross_venue_edge_bps": cross_venue,
            "binance_flow_imbalance": flow,
        },
        "limitations": [
            "Binance Vision is a delayed trade tape rather than a Binance BBO; its VWAP and signed flow are non-executable reference features.",
            "A passive-fill probability, queue position, latency, cancellations, fees, inventory, and quote-placement policy are not modeled. Passive adverse-selection values are conditional counterfactual markouts, not realized trading PnL.",
            "The shared quote query buckets updates to one second, so this study measures bucketed point-in-time predictiveness rather than event-level latency or causality.",
            "The report's evidence rule is descriptive and does not establish statistical significance or live deployability.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", nargs="+", required=True, help="UTC Binance Vision dates, e.g. 2026-08-01 2026-08-02")
    parser.add_argument("--out", type=Path, default=Path("basis/out/binance_reference_feature_study.json"))
    args = parser.parse_args()
    trades = shared.load_binance_vision_btcusdc_trades(args.days)
    quotes = shared.fetch_quotes(bucket_ms=1_000)
    report = make_report(quotes, trades)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    args.out.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
