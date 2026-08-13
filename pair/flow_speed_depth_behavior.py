#!/usr/bin/env python3
"""Fixed-bin causal footprint-flow and aggregate-depth behavior study.

A row's features and decision are known at footprint ``close[i]``.  Its forward
return interval starts at ``close[i]`` and ends strictly after *i* at
``close[i+h]``.  April 2026 is feature warmup only; May, June, and
July are reported as separate, predeclared descriptive cohorts.  The depth
inputs are Binance Vision ``bookDepth`` aggregate percentage-band quantities,
not top-of-book size, an L2 queue, or executable liquidity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:
    from band_depth import load_band_depth_cache
    from footprint300 import ASSETS, load_footprint_cache
    from footprint_direction import HORIZONS, build_feature_rows
except ImportError:  # pragma: no cover - supports package-style imports
    from .band_depth import load_band_depth_cache
    from .footprint300 import ASSETS, load_footprint_cache
    from .footprint_direction import HORIZONS, build_feature_rows

HERE = Path(__file__).resolve().parent
REPORT_MONTHS = ("2026-05", "2026-06", "2026-07")
JSON_NAME = "flow_speed_depth_behavior.json"
MARKDOWN_NAME = "FLOW_SPEED_DEPTH_BEHAVIOR.md"
DEFAULT_BOOTSTRAP_REPLICATES = 2_000
DEFAULT_BOOTSTRAP_SEED = 20260810
FLOW_SIGN_THRESHOLD = 0.1
DEPTH_SIGN_THRESHOLD = 0.1
SPEED_LOW = 0.5
SPEED_HIGH = 2.0

BIN_LABELS: Mapping[str, tuple[str, ...]] = {
    "flow_delta": ("negative", "neutral", "positive"),
    "relative_trade_speed": ("slow", "typical", "fast"),
    "depth_imbalance_0_2pct": ("negative", "neutral", "positive"),
    "flow_depth_relation": (
        "negative_agreement",
        "positive_agreement",
        "flow_positive_depth_negative",
        "flow_negative_depth_positive",
        "neutral_or_one_sided",
    ),
}

BIN_DEFINITIONS: Mapping[str, str] = {
    "flow_delta": "normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1",
    "relative_trade_speed": "trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2",
    "depth_imbalance_0_2pct": "aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2",
    "flow_depth_relation": "using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided",
}


@dataclass(frozen=True, slots=True)
class BehaviorObservation:
    """One observable forward outcome assigned to its decision's UTC day."""

    day: str
    return_bps: float
    up: bool

    def __post_init__(self) -> None:
        if not isinstance(self.day, str) or not self.day:
            raise ValueError("day must be a nonempty UTC-day label")
        if not math.isfinite(float(self.return_bps)):
            raise ValueError("return_bps must be finite")
        if not isinstance(self.up, (bool, np.bool_)):
            raise TypeError("up must be boolean")
        object.__setattr__(self, "return_bps", float(self.return_bps))
        object.__setattr__(self, "up", bool(self.up))


def fixed_bin(value: float | None, family: str) -> str | None:
    """Assign one predeclared scalar bin; unavailable values return ``None``."""

    if family not in {"flow_delta", "relative_trade_speed", "depth_imbalance_0_2pct"}:
        raise ValueError(f"unknown scalar bin family: {family}")
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    if family == "relative_trade_speed":
        if number < SPEED_LOW:
            return "slow"
        if number <= SPEED_HIGH:
            return "typical"
        return "fast"
    threshold = FLOW_SIGN_THRESHOLD if family == "flow_delta" else 0.2
    if number < -threshold:
        return "negative"
    if number <= threshold:
        return "neutral"
    return "positive"


def assign_behavior_bins(
    normalized_notional_delta: float | None,
    relative_trade_speed: float | None,
    depth_imbalance_0_2pct: float | None,
) -> dict[str, str | None]:
    """Assign all fixed behavior families without examining an outcome."""

    flow_bin = fixed_bin(normalized_notional_delta, "flow_delta")
    speed_bin = fixed_bin(relative_trade_speed, "relative_trade_speed")
    depth_bin = fixed_bin(depth_imbalance_0_2pct, "depth_imbalance_0_2pct")
    relation: str | None
    if normalized_notional_delta is None or depth_imbalance_0_2pct is None:
        relation = None
    else:
        flow = float(normalized_notional_delta)
        depth = float(depth_imbalance_0_2pct)
        if not math.isfinite(flow) or not math.isfinite(depth):
            relation = None
        elif flow < -DEPTH_SIGN_THRESHOLD and depth < -DEPTH_SIGN_THRESHOLD:
            relation = "negative_agreement"
        elif flow > DEPTH_SIGN_THRESHOLD and depth > DEPTH_SIGN_THRESHOLD:
            relation = "positive_agreement"
        elif flow > DEPTH_SIGN_THRESHOLD and depth < -DEPTH_SIGN_THRESHOLD:
            relation = "flow_positive_depth_negative"
        elif flow < -DEPTH_SIGN_THRESHOLD and depth > DEPTH_SIGN_THRESHOLD:
            relation = "flow_negative_depth_positive"
        else:
            relation = "neutral_or_one_sided"
    return {
        "flow_delta": flow_bin,
        "relative_trade_speed": speed_bin,
        "depth_imbalance_0_2pct": depth_bin,
        "flow_depth_relation": relation,
    }


def utc_day_cluster_bootstrap(
    observations: Sequence[BehaviorObservation], *, replicates: int, seed: int
) -> dict[str, Any]:
    """Percentile uncertainty from deterministic resampling of whole UTC days.

    A sampled day contributes all of its observations, and a multiply sampled day
    contributes the entire cluster with the same multiplicity.  Thus unequal daily
    row counts remain part of the observation-weighted mean/up-rate estimands.
    """

    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 0:
        raise ValueError("replicates must be a nonnegative integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    values = list(observations)
    if not all(isinstance(item, BehaviorObservation) for item in values):
        raise TypeError("observations must contain BehaviorObservation values")
    days = sorted({item.day for item in values})
    point_mean = float(np.mean([item.return_bps for item in values])) if values else None
    point_up = float(np.mean([item.up for item in values])) if values else None
    output: dict[str, Any] = {
        "cluster_unit": "UTC decision day",
        "cluster_count": len(days),
        "observation_count": len(values),
        "requested_replicates": replicates,
        "successful_replicates": 0,
        "seed": int(seed),
        "mean_forward_close_return_bps": {
            "point_estimate": point_mean,
            "bootstrap_standard_error": None,
            "percentile_95_interval": None,
        },
        "up_rate": {
            "point_estimate": point_up,
            "bootstrap_standard_error": None,
            "percentile_95_interval": None,
        },
    }
    if not values:
        output.update(status="not_computed", reason="no complete-case observations")
        return output
    if replicates == 0:
        output.update(status="not_computed", reason="zero requested replicates")
        return output
    if len(days) < 2:
        output.update(status="not_computed", reason="requires at least two UTC-day clusters")
        return output

    day_index = {day: index for index, day in enumerate(days)}
    counts = np.zeros(len(days), dtype=np.int64)
    return_sums = np.zeros(len(days), dtype=np.float64)
    up_sums = np.zeros(len(days), dtype=np.int64)
    for item in values:
        index = day_index[item.day]
        counts[index] += 1
        return_sums[index] += item.return_bps
        up_sums[index] += int(item.up)

    rng = np.random.default_rng(int(seed))
    mean_samples = np.empty(replicates, dtype=np.float64)
    up_samples = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        chosen = rng.integers(0, len(days), size=len(days))
        denominator = int(np.sum(counts[chosen]))
        mean_samples[replicate] = float(np.sum(return_sums[chosen])) / denominator
        up_samples[replicate] = float(np.sum(up_sums[chosen])) / denominator

    for field, samples in (
        ("mean_forward_close_return_bps", mean_samples),
        ("up_rate", up_samples),
    ):
        output[field]["bootstrap_standard_error"] = (
            float(np.std(samples, ddof=1)) if replicates > 1 else None
        )
        output[field]["percentile_95_interval"] = [
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        ]
    output["successful_replicates"] = replicates
    output["status"] = "computed"
    return output


def _stable_seed(base_seed: int, *parts: object) -> int:
    payload = "\x1f".join((str(int(base_seed)), *(str(part) for part in parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _row_value(row: Any, name: str) -> float | None:
    return _finite(getattr(row, name, None))


def _relative_trade_speed(row: Any) -> float | None:
    direct = _row_value(row, "relative_trade_speed")
    if direct is not None:
        return direct
    logged = _row_value(row, "log_trade_speed_relative_median")
    if logged is None:
        return None
    try:
        result = math.exp(logged)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def _row_day(row: Any) -> str:
    day = getattr(row, "day", None)
    if day is not None:
        if hasattr(day, "isoformat"):
            day = day.isoformat()
        result = str(day)
        if len(result) >= 10:
            return result[:10]
    milliseconds = getattr(row, "end_ms", getattr(row, "end_ts", None))
    if milliseconds is None:
        raise ValueError("feature row lacks day and completion timestamp")
    return datetime.fromtimestamp(int(milliseconds) / 1000.0, tz=timezone.utc).date().isoformat()


def _forward_return(row: Any, horizon: int) -> float | None:
    values = getattr(row, "forward_close_return_bps", None)
    if isinstance(values, Mapping):
        return _finite(values.get(horizon, values.get(str(horizon))))
    if values is not None:
        try:
            index = tuple(HORIZONS).index(horizon)
            return _finite(values[index])
        except (IndexError, TypeError, ValueError):
            pass
    return _row_value(row, f"forward_return_bps_{horizon}")


def _summarize_bin(
    observations: Sequence[BehaviorObservation], *, replicates: int, seed: int
) -> dict[str, Any]:
    bootstrap = utc_day_cluster_bootstrap(observations, replicates=replicates, seed=seed)
    return {
        "denominator": len(observations),
        "utc_day_clusters": len({item.day for item in observations}),
        "mean_forward_close_return_bps": bootstrap["mean_forward_close_return_bps"][
            "point_estimate"
        ],
        "up_rate": bootstrap["up_rate"]["point_estimate"],
        "day_cluster_bootstrap": bootstrap,
    }


def _family_summary(
    records: Sequence[tuple[str, float | None, Mapping[str, str | None]]],
    family: str,
    *,
    asset: str,
    month: str,
    horizon: int,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    feature_available = sum(record[2][family] is not None for record in records)
    target_observable = sum(record[1] is not None for record in records)
    complete = [record for record in records if record[1] is not None and record[2][family] is not None]
    bins: dict[str, Any] = {}
    for label in BIN_LABELS[family]:
        observations = [
            BehaviorObservation(day=day, return_bps=float(outcome), up=float(outcome) > 0.0)
            for day, outcome, assignments in complete
            if assignments[family] == label and outcome is not None
        ]
        bins[label] = _summarize_bin(
            observations,
            replicates=replicates,
            seed=_stable_seed(seed, asset, month, horizon, family, label),
        )
    return {
        "definition": BIN_DEFINITIONS[family],
        "denominators": {
            "candidate_rows": len(records),
            "feature_available_rows": feature_available,
            "feature_missing_rows": len(records) - feature_available,
            "target_observable_rows": target_observable,
            "target_censored_rows": len(records) - target_observable,
            "complete_case_rows": len(complete),
            "feature_available_but_target_censored_rows": sum(
                assignments[family] is not None and outcome is None
                for _, outcome, assignments in records
            ),
            "target_observable_but_feature_missing_rows": sum(
                outcome is not None and assignments[family] is None
                for _, outcome, assignments in records
            ),
        },
        "bins": bins,
    }


def build_behavior_study(
    feature_rows_by_asset: Mapping[str, Iterable[Any]],
    *,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build the fixed May/June/July descriptive study from shared causal rows."""

    if set(feature_rows_by_asset) != set(ASSETS):
        raise ValueError(f"feature rows must contain exactly {tuple(ASSETS)}")
    if isinstance(bootstrap_replicates, bool) or not isinstance(bootstrap_replicates, int) or bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates must be a nonnegative integer")
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, (int, np.integer)):
        raise ValueError("bootstrap_seed must be an integer")

    rows_by_asset: dict[str, list[Any]] = {}
    coverage: dict[str, Any] = {}
    for asset in ASSETS:
        rows = list(feature_rows_by_asset[asset])
        for row in rows:
            row_asset = getattr(row, "asset", asset)
            if str(row_asset) != asset:
                raise ValueError(f"{asset} collection contains a {row_asset} feature row")
        rows_by_asset[asset] = rows
        days = [_row_day(row) for row in rows]
        report_count = sum(day[:7] in REPORT_MONTHS for day in days)
        coverage[asset] = {
            "shared_feature_rows": len(rows),
            "april_warmup_rows_not_reported": sum(day[:7] == "2026-04" for day in days),
            "may_july_report_rows": report_count,
            "rows_outside_april_and_report_months_not_reported": len(rows)
            - report_count
            - sum(day[:7] == "2026-04" for day in days),
        }

    results: dict[str, Any] = {}
    for asset in ASSETS:
        results[asset] = {}
        for month in REPORT_MONTHS:
            month_rows = [row for row in rows_by_asset[asset] if _row_day(row)[:7] == month]
            records = []
            for row in month_rows:
                flow = _row_value(row, "normalized_notional_delta")
                speed = _relative_trade_speed(row)
                depth = _row_value(row, "depth_imbalance_0_2pct")
                records.append((_row_day(row), row, assign_behavior_bins(flow, speed, depth)))
            horizon_results: dict[str, Any] = {}
            for horizon in HORIZONS:
                outcome_records = [
                    (day, _forward_return(row, int(horizon)), assignments)
                    for day, row, assignments in records
                ]
                horizon_results[str(int(horizon))] = {
                    family: _family_summary(
                        outcome_records,
                        family,
                        asset=asset,
                        month=month,
                        horizon=int(horizon),
                        replicates=bootstrap_replicates,
                        seed=int(bootstrap_seed),
                    )
                    for family in BIN_LABELS
                }
            results[asset][month] = {
                "candidate_rows": len(month_rows),
                "horizons": horizon_results,
            }

    return {
        "schema_version": 1,
        "study": "fixed_bin_causal_flow_speed_aggregate_depth_behavior",
        "assets": list(ASSETS),
        "report_months": list(REPORT_MONTHS),
        "horizons_footprints": [int(value) for value in HORIZONS],
        "protocol": {
            "decision_time": "features and decision are known at footprint close[i]",
            "causality": "features at i use only records and timestamps no later than close[i]; the forward return starts at close[i] and ends strictly after i at close[i+h]",
            "warmup": "April 2026 supplies trailing references only and is not reported as an outcome cohort",
            "cohorts": "May, June, and July 2026 are reported separately with fixed bins; no cohort selects a parameter, model, threshold, or strategy",
            "outcome": "close-to-close return from close[i] to close[i+h], in basis points; close[i+h] is strictly after i; up means strictly positive return",
            "depth_input": "Binance Vision bookDepth aggregate bid/ask base quantities within percentage bands, causally latest-prior aligned",
            "bootstrap": "observation-weighted point estimates with whole UTC decision days resampled with replacement; percentile 95% intervals use the predeclared deterministic seed",
        },
        "bin_definitions": dict(BIN_DEFINITIONS),
        "bootstrap": {
            "method": "UTC-day nonparametric cluster bootstrap",
            "confidence_interval": "2.5th and 97.5th percentiles",
            "requested_replicates_per_bin": bootstrap_replicates,
            "base_seed": int(bootstrap_seed),
            "derived_seed": "SHA-256(base seed, asset, month, horizon, family, bin), first 64 bits",
            "minimum_clusters": 2,
        },
        "denominator_definitions": {
            "candidate_rows": "shared causal feature rows whose close[i] UTC month is the displayed cohort",
            "feature_available_rows": "candidate rows with every feature required for that bin family finite",
            "target_observable_rows": "candidate rows with close[i+h] available for the displayed horizon",
            "target_censored_rows": "candidate rows lacking close[i+h] at the data boundary",
            "complete_case_rows": "rows with both the bin-family feature(s) and the return from close[i] to close[i+h]",
            "bin_denominator": "complete-case rows assigned to the displayed fixed bin",
            "up_rate": "strictly positive forward returns divided by the bin denominator; zero returns are not up",
        },
        "coverage": coverage,
        "results": results,
        "limitations": [
            "This is a descriptive conditional-behavior study, not a parameter search, model comparison, trading strategy, quote/fill simulation, or causal intervention estimate.",
            "Binance Vision bookDepth fields are aggregate bid/ask base depth within percentage bands. They are not top-of-book size, L2 queue position or size, executable liquidity, or a fill guarantee.",
            "Latest-prior depth can be stale; staleness is part of the shared causal feature row, while this predeclared report bins only the specified 0.2% aggregate-depth imbalance.",
            "Overlapping forward horizons create dependent observations. Intervals resample complete UTC days rather than treating footprint rows as independent, but do not remove dependence across adjacent days or establish causality.",
            "A missing required feature is excluded only from that family's complete-case denominator. An unavailable close[i+h] is reported as target censoring and excluded for that horizon.",
            "May, June, and July results remain separate; no reported result is used to select or rank bins, thresholds, models, or months.",
        ],
    }


def _percent(value: Any) -> str:
    return "—" if value is None else f"{100.0 * float(value):.2f}%"


def _number(value: Any) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def _interval(value: Any, *, percent: bool = False) -> str:
    if value is None:
        return "not computed"
    if percent:
        return f"[{100.0 * float(value[0]):.2f}%, {100.0 * float(value[1]):.2f}%]"
    return f"[{float(value[0]):.4f}, {float(value[1]):.4f}]"


def render_markdown(study: Mapping[str, Any]) -> str:
    """Render every cohort, denominator, estimate, and available interval."""

    bootstrap = study["bootstrap"]
    lines = [
        "# Flow, Event-Speed, and Aggregate-Depth Behavior Study",
        "",
        "## Fixed design",
        "",
        "This is a descriptive BTCUSDT/HYPEUSDT study on causal 300-aggTrade footprint rows. A row's features and decision are known at footprint `close[i]`; its forward return interval starts at `close[i]` and ends strictly after *i* at `close[i+h]`. April 2026 is warmup only. May, June, and July are shown separately; nothing here selects a parameter, model, threshold, month, or trading strategy.",
        "",
        "**Aggregate-depth limitation:** Binance Vision `bookDepth` is aggregate bid/ask base quantity within percentage bands. It is **not** top-of-book size, an L2 queue or queue position, executable liquidity, or a fill guarantee.",
        "",
        "### Fixed bins",
        "",
    ]
    lines.extend(f"- **{family}:** {definition}." for family, definition in study["bin_definitions"].items())
    lines.extend(
        [
            "",
            "### Outcomes and uncertainty",
            "",
            study["protocol"]["outcome"] + ".",
            "",
            f"Intervals are deterministic percentile 95% UTC-day cluster-bootstrap intervals ({bootstrap['requested_replicates_per_bin']} requested replicates per bin; base seed {bootstrap['base_seed']}). Each sampled UTC decision day contributes all of its rows with its sampled multiplicity. An interval is not computed with fewer than two day clusters or zero requested replicates.",
            "",
            "## Coverage",
            "",
            "| Asset | Shared feature rows | April warmup only | May–July report rows | Other excluded rows |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for asset, item in study["coverage"].items():
        lines.append(
            f"| {asset} | {item['shared_feature_rows']} | {item['april_warmup_rows_not_reported']} | {item['may_july_report_rows']} | {item['rows_outside_april_and_report_months_not_reported']} |"
        )

    lines.extend(("", "## Complete fixed-bin results", ""))
    for asset, months in study["results"].items():
        lines.extend((f"### {asset}", ""))
        for month, month_result in months.items():
            lines.extend((f"#### {month} ({month_result['candidate_rows']} candidate rows)", ""))
            for horizon, families in month_result["horizons"].items():
                lines.extend((f"##### Forward horizon: {horizon} footprints", ""))
                for family, summary in families.items():
                    denominators = summary["denominators"]
                    lines.extend(
                        (
                            f"**{family}** — {summary['definition']}.",
                            "",
                            "| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |",
                            "|---:|---:|---:|---:|---:|---:|---:|---:|",
                            f"| {denominators['candidate_rows']} | {denominators['feature_available_rows']} | {denominators['feature_missing_rows']} | {denominators['target_observable_rows']} | {denominators['target_censored_rows']} | {denominators['complete_case_rows']} | {denominators['feature_available_but_target_censored_rows']} | {denominators['target_observable_but_feature_missing_rows']} |",
                            "",
                            "| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |",
                            "|---|---:|---:|---:|---:|---:|---:|---|",
                        )
                    )
                    for label, bin_result in summary["bins"].items():
                        clustered = bin_result["day_cluster_bootstrap"]
                        mean_interval = clustered["mean_forward_close_return_bps"]["percentile_95_interval"]
                        up_interval = clustered["up_rate"]["percentile_95_interval"]
                        status = clustered["status"]
                        if status != "computed":
                            status = f"{status}: {clustered['reason']}"
                        lines.append(
                            f"| {label} | {bin_result['denominator']} | {bin_result['utc_day_clusters']} | {_number(bin_result['mean_forward_close_return_bps'])} | {_interval(mean_interval)} | {_percent(bin_result['up_rate'])} | {_interval(up_interval, percent=True)} | {status} |"
                        )
                    lines.append("")

    lines.extend(
        [
            "## Denominators, censoring, and missingness",
            "",
        ]
    )
    lines.extend(f"- **{name}:** {definition}." for name, definition in study["denominator_definitions"].items())
    lines.extend(("", "## Interpretation limits", ""))
    lines.extend(f"- {item}" for item in study["limitations"])
    lines.append("")
    return "\n".join(lines)


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--footprint-cache", type=Path, required=True, help="verified footprint300 cache")
    parser.add_argument("--depth-cache", type=Path, required=True, help="verified Binance Vision aggregate-band cache")
    parser.add_argument("--manifest-fingerprint", default=None, help="optional expected footprint source fingerprint")
    parser.add_argument("--depth-source-fingerprint", default=None, help="optional expected aggregate-depth source fingerprint")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    if args.bootstrap_replicates < 0:
        parser.error("--bootstrap-replicates must be nonnegative")

    footprints = load_footprint_cache(
        args.footprint_cache, manifest_fingerprint=args.manifest_fingerprint
    )
    depth = load_band_depth_cache(
        args.depth_cache, source_fingerprint=args.depth_source_fingerprint
    )
    rows = build_feature_rows(footprints, depth)
    study = build_behavior_study(
        rows,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
    )
    study["source"] = {
        "footprint_cache": str(args.footprint_cache.expanduser().resolve()),
        "aggregate_depth_cache": str(args.depth_cache.expanduser().resolve()),
    }
    document = _json_ready(study)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / JSON_NAME
    markdown_path = args.output_dir / MARKDOWN_NAME
    json_path.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(document), encoding="utf-8")
    print(
        json.dumps(
            {"json": str(json_path), "markdown": str(markdown_path)},
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


__all__ = [
    "REPORT_MONTHS",
    "HORIZONS",
    "BIN_LABELS",
    "BIN_DEFINITIONS",
    "DEFAULT_BOOTSTRAP_REPLICATES",
    "DEFAULT_BOOTSTRAP_SEED",
    "BehaviorObservation",
    "fixed_bin",
    "assign_behavior_bins",
    "utc_day_cluster_bootstrap",
    "build_behavior_study",
    "render_markdown",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
