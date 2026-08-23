"""Evidence-gated backtest manifest creation over local normalized trades.

This module retains injectable feature and target builders for general
experiments. Its command-line entry point also exposes one named, frozen
candidate whose feature and quote-derived target are defined by the signal and
target builder modules without manufacturing a strategy result.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import polars as pl

from .experiments import ExperimentConfig, ExperimentResult, PromotionEvidence, run_experiment
from .signals_value import build_session_vwap_deviation
from .storage import read_raw_trades
from .targets import build_forward_midpoint_log_return


UTC = timezone.utc
TradeReader = Callable[[str | Path, str, datetime, datetime], pl.DataFrame]
FrameBuilder = Callable[[pl.DataFrame], pl.DataFrame]

SESSION_VWAP_DEVIATION = "session_vwap_deviation"


@dataclass(frozen=True)
class EligibilityCounts:
    """Rows eligible at each real feature/target construction stage."""

    raw_rows: int
    feature_rows: int
    target_rows: int
    joined_rows: int

    def to_dict(self) -> dict[str, int]:
        return {
            "raw_rows": self.raw_rows,
            "feature_rows": self.feature_rows,
            "target_rows": self.target_rows,
            "joined_rows": self.joined_rows,
        }


@dataclass(frozen=True)
class ActualCoverage:
    """Observed data extent inside the requested half-open interval."""

    rows: int
    first_observation: datetime | None
    last_observation: datetime | None

    def to_dict(self) -> dict[str, object]:
        return {
            "rows": self.rows,
            "first_observation": _format_instant(self.first_observation),
            "last_observation": _format_instant(self.last_observation),
        }


@dataclass(frozen=True)
class BacktestResult:
    """Auditable result of a bounded, local-data backtest request."""

    input_path: str
    symbol: str
    start: datetime
    end: datetime
    actual_coverage: ActualCoverage
    disposition: str
    experiment: ExperimentResult | None
    signal_target_frames_supplied: bool
    signal: str | None
    eligibility: EligibilityCounts

    def to_dict(self) -> dict[str, object]:
        """Return deterministic JSON-compatible run manifest data."""
        return {
            "schema_version": 1,
            "input": self.input_path,
            "symbol": self.symbol,
            "requested_interval": {
                "start": _format_instant(self.start),
                "end": _format_instant(self.end),
            },
            "actual_coverage": self.actual_coverage.to_dict(),
            "eligibility": self.eligibility.to_dict(),
            "signal": self.signal,
            "disposition": self.disposition,
            "evidence": {
                "signal_target_frames_supplied": self.signal_target_frames_supplied,
                "experiment": None if self.experiment is None else self.experiment.to_dict(),
            },
        }


def parse_utc_instant(value: str) -> datetime:
    """Parse an offset-bearing ISO-8601 instant and normalize it to UTC."""
    if not isinstance(value, str):
        raise ValueError("must be an ISO-8601 UTC date-time instant")
    normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    if "T" not in normalized and "t" not in normalized:
        raise ValueError("must be an ISO-8601 date-time instant")
    try:
        instant = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError("must be an ISO-8601 date-time instant") from exc
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("must include a timezone offset or Z suffix")
    return instant.astimezone(UTC)


def _format_instant(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _observed_coverage(trades: pl.DataFrame) -> ActualCoverage:
    if not isinstance(trades, pl.DataFrame):
        raise TypeError("local dataset reader must return a Polars DataFrame")
    if trades.height == 0:
        return ActualCoverage(rows=0, first_observation=None, last_observation=None)
    if "ts" not in trades.columns:
        raise ValueError("local dataset reader result is missing required 'ts' column")
    first, last = trades.select(
        pl.col("ts").min().alias("first"), pl.col("ts").max().alias("last")
    ).row(0)
    if not isinstance(first, datetime) or not isinstance(last, datetime):
        raise TypeError("local dataset reader result 'ts' column must contain datetimes")
    return ActualCoverage(rows=trades.height, first_observation=first, last_observation=last)


def _raw_decision_times(trades: pl.DataFrame) -> pl.DataFrame:
    """Use each observed trade timestamp as a point-in-time decision boundary."""
    return trades.select("symbol", "ts").unique().sort(["symbol", "ts"])


def _session_vwap_deviation_features(trades: pl.DataFrame) -> pl.DataFrame:
    return build_session_vwap_deviation(trades, decision_times=_raw_decision_times(trades))


def _session_vwap_deviation_targets(trades: pl.DataFrame) -> pl.DataFrame:
    return build_forward_midpoint_log_return(trades, decision_times=_raw_decision_times(trades))


def run_backtest(
    input_path: str | Path,
    symbol: str,
    start: datetime,
    end: datetime,
    *,
    feature_builder: FrameBuilder | None = None,
    target_builder: FrameBuilder | None = None,
    config: ExperimentConfig = ExperimentConfig(),
    promotion_evidence: PromotionEvidence = PromotionEvidence(),
    reader: TradeReader = read_raw_trades,
    signal: str | None = None,
) -> BacktestResult:
    """Read local trades and, only with supplied frames, run an evidence-gated experiment.

    ``feature_builder`` and ``target_builder`` receive precisely the normalized
    trades read from ``[start, end)``.  They are intentionally required as a pair:
    the runner cannot infer a signal, target, or strategy from raw trades.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must not be empty")
    if not isinstance(start, datetime) or not isinstance(end, datetime):
        raise TypeError("start and end must be datetimes")
    if start.tzinfo is None or start.utcoffset() is None or end.tzinfo is None or end.utcoffset() is None:
        raise ValueError("start and end must be timezone-aware UTC instants")
    start = start.astimezone(UTC)
    end = end.astimezone(UTC)
    if start >= end:
        raise ValueError("start must be earlier than end")
    if (feature_builder is None) != (target_builder is None):
        raise ValueError("feature_builder and target_builder must be supplied together")
    if feature_builder is not None and not callable(feature_builder):
        raise TypeError("feature_builder must be callable")
    if target_builder is not None and not callable(target_builder):
        raise TypeError("target_builder must be callable")
    if signal is not None and (not isinstance(signal, str) or not signal):
        raise ValueError("signal must be a non-empty string or None")

    trades = reader(input_path, symbol, start, end)
    coverage = _observed_coverage(trades)
    experiment: ExperimentResult | None = None
    eligibility = EligibilityCounts(
        raw_rows=coverage.rows,
        feature_rows=0,
        target_rows=0,
        joined_rows=0,
    )
    if feature_builder is not None and target_builder is not None:
        features = feature_builder(trades)
        targets = target_builder(trades)
        experiment = run_experiment(
            features,
            targets,
            config=config,
            promotion_evidence=promotion_evidence,
        )
        eligibility = EligibilityCounts(
            raw_rows=coverage.rows,
            feature_rows=features.height,
            target_rows=targets.height,
            joined_rows=experiment.dataset_coverage.joined_rows,
        )
        disposition = experiment.disposition
    else:
        disposition = "insufficient_data"

    return BacktestResult(
        input_path=str(input_path),
        symbol=symbol,
        start=start,
        end=end,
        actual_coverage=coverage,
        disposition=disposition,
        experiment=experiment,
        signal_target_frames_supplied=feature_builder is not None,
        signal=signal,
        eligibility=eligibility,
    )


def write_backtest_result(result: BacktestResult, output: str | Path) -> None:
    """Write one stable, inspectable JSON backtest manifest."""
    if not isinstance(result, BacktestResult):
        raise TypeError("result must be a BacktestResult")
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(result.to_dict(), stream, indent=2, sort_keys=True)
        stream.write("\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record an evidence-gated backtest request from local normalized Parquet data."
    )
    parser.add_argument("--input", required=True, help="Normalized raw-trade dataset directory")
    parser.add_argument("--symbol", required=True, help="Symbol partition to read, for example BTCUSDT")
    parser.add_argument("--start", required=True, help="Inclusive UTC ISO-8601 instant")
    parser.add_argument("--end", required=True, help="Exclusive UTC ISO-8601 instant")
    parser.add_argument("--output", required=True, help="JSON manifest output path")
    parser.add_argument(
        "--signal",
        choices=(SESSION_VWAP_DEVIATION,),
        help="Frozen signal candidate to evaluate with its named target",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    reader: TradeReader = read_raw_trades,
    feature_builder: FrameBuilder | None = None,
    target_builder: FrameBuilder | None = None,
    config: ExperimentConfig = ExperimentConfig(),
    promotion_evidence: PromotionEvidence = PromotionEvidence(),
) -> int:
    """Execute a bounded local-data request and write its manifest."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    if not args.symbol.strip():
        print("error: --symbol must not be empty", file=sys.stderr)
        return 2
    try:
        start = parse_utc_instant(args.start)
        end = parse_utc_instant(args.end)
        if start >= end:
            raise ValueError("--start must be earlier than --end")
    except ValueError as exc:
        print(f"error: invalid UTC time range: {exc}", file=sys.stderr)
        return 2
    try:
        selected_feature_builder = feature_builder
        selected_target_builder = target_builder
        selected_config = config
        selected_signal: str | None = None
        if args.signal == SESSION_VWAP_DEVIATION:
            if feature_builder is not None or target_builder is not None:
                raise ValueError("--signal cannot be combined with injected frame builders")
            selected_feature_builder = _session_vwap_deviation_features
            selected_target_builder = _session_vwap_deviation_targets
            selected_config = replace(config, join_columns=("symbol", "ts"))
            selected_signal = SESSION_VWAP_DEVIATION
        result = run_backtest(
            args.input,
            args.symbol,
            start,
            end,
            reader=reader,
            feature_builder=selected_feature_builder,
            target_builder=selected_target_builder,
            config=selected_config,
            promotion_evidence=promotion_evidence,
            signal=selected_signal,
        )
        write_backtest_result(result, args.output)
    except Exception as exc:
        print(f"error: backtest failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result.to_dict(), separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
