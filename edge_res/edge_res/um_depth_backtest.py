"""Evidence-gated UM relative-depth versus future realized-volatility backtest.

The UM ``bookDepth`` archive contains relative percentage levels, not quotes.  This
module therefore evaluates only paired relative-depth observations and uses UM
aggregate-trade prices for the strictly-future realized-volatility target.  It
makes no directional return, PnL, or liquidation claim.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Callable, Sequence

import polars as pl

from .backtest import parse_utc_instant
from .experiments import ExperimentConfig, ExperimentResult, PromotionEvidence, run_experiment
from .storage import read_raw_trades
from .um_depth_signals import build_um_depth_signals
from .um_evidence import UmEvidenceConfig, UmEvidenceResult, analyze_um_depth_evidence
from .um_storage import read_um_depth
from .um_targets import build_forward_realized_volatility

UTC = timezone.utc
DEFAULT_HORIZON_SECONDS = 60
DEFAULT_POSITIVE_PERCENTAGE = 1.0
DEFAULT_NEGATIVE_PERCENTAGE = -1.0
DEFAULT_SHOCK_WINDOW = 20
DEPTH_IMBALANCE_SIGNAL = "relative_depth_imbalance"
FORWARD_REALIZED_VOLATILITY_TARGET = "forward_trade_price_realized_volatility"

TradeReader = Callable[[str | Path, str, datetime, datetime], pl.DataFrame]
DepthReader = Callable[[str | Path, str, datetime, datetime], pl.DataFrame]
DepthFeatureBuilder = Callable[[pl.DataFrame], pl.DataFrame]
TargetBuilder = Callable[[pl.DataFrame, pl.DataFrame], pl.DataFrame]


@dataclass(frozen=True)
class Coverage:
    """Row count and time extent of one materialized backtest stage."""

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
class UmDepthBacktestResult:
    """Auditable output of a bounded UM depth/volatility experiment."""

    trades_path: str
    depth_path: str
    symbol: str
    start: datetime
    end: datetime
    horizon_seconds: int
    positive_percentage: float
    negative_percentage: float
    shock_window: int
    raw_coverage: Coverage
    depth_coverage: Coverage
    feature_coverage: Coverage
    target_coverage: Coverage
    um_evidence: UmEvidenceResult
    experiment: ExperimentResult

    @property
    def disposition(self) -> str:
        return self.experiment.disposition

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON manifest without claiming a tradable strategy."""
        dataset_coverage = self.experiment.dataset_coverage
        return {
            "schema_version": 1,
            "inputs": {"trades": self.trades_path, "depth": self.depth_path},
            "symbol": self.symbol,
            "requested_interval": {
                "start": _format_instant(self.start),
                "end": _format_instant(self.end),
            },
            "trade_read_interval": {
                "start": _format_instant(self.start),
                "end": _format_instant(self.end + timedelta(seconds=self.horizon_seconds)),
            },
            "feature": {
                "name": DEPTH_IMBALANCE_SIGNAL,
                "positive_percentage": self.positive_percentage,
                "negative_percentage": self.negative_percentage,
                "shock_window": self.shock_window,
            },
            "target": {
                "name": FORWARD_REALIZED_VOLATILITY_TARGET,
                "horizon_seconds": self.horizon_seconds,
                "source": "same-symbol UM aggregate-trade prices",
                "strictly_after_decision_timestamp": True,
            },
            "coverage": {
                "raw": self.raw_coverage.to_dict(),
                "depth": self.depth_coverage.to_dict(),
                "features": self.feature_coverage.to_dict(),
                "targets": self.target_coverage.to_dict(),
                "joined": {
                    "rows": dataset_coverage.joined_rows,
                    "complete_observations": dataset_coverage.complete_observations,
                    "dropped_observations": dataset_coverage.dropped_observations,
                    "distinct_timestamps": dataset_coverage.distinct_timestamps,
                },
            },
            "liquidation": {
                "disposition": "no_result",
                "reason": "No liquidation input was supplied; no liquidation relation was evaluated.",
            },
            "disposition": self.disposition,
            "um_evidence": _um_evidence_to_dict(self.um_evidence),
            "evidence": self.experiment.to_dict(),
        }


def _format_instant(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _json_default(value: object) -> object:
    if isinstance(value, datetime):
        return _format_instant(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

def _um_evidence_to_dict(evidence: UmEvidenceResult) -> dict[str, object]:
    """Return every measured UM evidence field in JSON-ready form."""
    return {
        "disposition": evidence.disposition,
        "reason": evidence.reason,
        "coverage": asdict(evidence.coverage),
        "fold_contrasts": [
            {
                "fold": fold.fold,
                "train_start": _format_instant(fold.train_start),
                "train_end": _format_instant(fold.train_end),
                "test_start": _format_instant(fold.test_start),
                "test_end": _format_instant(fold.test_end),
                "test_rows": fold.test_rows,
                "top_count": fold.top_count,
                "bottom_count": fold.bottom_count,
                "observed_contrast": fold.observed_contrast,
                "null_contrast": fold.null_contrast,
                "control_contrast": fold.control_contrast,
            }
            for fold in evidence.fold_contrasts
        ],
        "observed_contrast": evidence.observed_contrast,
        "null_contrast": evidence.null_contrast,
        "control_contrast": evidence.control_contrast,
        "bootstrap_interval": (
            None
            if evidence.bootstrap_interval is None
            else {
                "lower": evidence.bootstrap_interval[0],
                "upper": evidence.bootstrap_interval[1],
            }
        ),
        "promotion_evidence": (
            None if evidence.promotion_evidence is None else asdict(evidence.promotion_evidence)
        ),
    }



def _validate_utc_interval(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    if not isinstance(start, datetime) or not isinstance(end, datetime):
        raise TypeError("start and end must be datetimes")
    if start.tzinfo is None or start.utcoffset() is None:
        raise ValueError("start must be timezone-aware")
    if end.tzinfo is None or end.utcoffset() is None:
        raise ValueError("end must be timezone-aware")
    start, end = start.astimezone(UTC), end.astimezone(UTC)
    if start >= end:
        raise ValueError("start must be earlier than end")
    return start, end


def _coverage(frame: pl.DataFrame, name: str) -> Coverage:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} reader or builder must return a Polars DataFrame")
    if frame.height == 0:
        return Coverage(0, None, None)
    if "ts" not in frame.columns:
        raise ValueError(f"{name} is missing required 'ts' column")
    first, last = frame.select(
        pl.col("ts").min().alias("first"), pl.col("ts").max().alias("last")
    ).row(0)
    if not isinstance(first, datetime) or not isinstance(last, datetime):
        raise TypeError(f"{name}['ts'] must contain datetimes")
    return Coverage(frame.height, first, last)


def _same_symbol_in_interval(
    frame: pl.DataFrame, symbol: str, start: datetime, end: datetime, name: str
) -> pl.DataFrame:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} reader must return a Polars DataFrame")
    missing = {"symbol", "ts"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(sorted(missing))}")
    if frame.schema["ts"] != pl.Datetime("us", time_zone="UTC"):
        raise ValueError(f"{name}['ts'] must be datetime64[us, UTC]")
    return frame.filter(
        (pl.col("symbol") == symbol) & (pl.col("ts") >= start) & (pl.col("ts") < end)
    )


def _bounded_output(
    frame: pl.DataFrame, symbol: str, start: datetime, end: datetime, name: str
) -> pl.DataFrame:
    bounded = _same_symbol_in_interval(frame, symbol, start, end, name)
    if bounded.select(["symbol", "ts"]).is_duplicated().any():
        raise ValueError(f"{name} must contain at most one row per symbol and timestamp")
    return bounded.sort(["symbol", "ts"])


def run_um_depth_backtest(
    trades_path: str | Path,
    depth_path: str | Path,
    symbol: str,
    start: datetime,
    end: datetime,
    *,
    positive_percentage: float = DEFAULT_POSITIVE_PERCENTAGE,
    negative_percentage: float = DEFAULT_NEGATIVE_PERCENTAGE,
    shock_window: int = DEFAULT_SHOCK_WINDOW,
    horizon_seconds: int = DEFAULT_HORIZON_SECONDS,
    trade_reader: TradeReader = read_raw_trades,
    depth_reader: DepthReader = read_um_depth,
    depth_feature_builder: DepthFeatureBuilder | None = None,
    target_builder: TargetBuilder = build_forward_realized_volatility,
    config: ExperimentConfig | None = None,
    evidence_config: UmEvidenceConfig = UmEvidenceConfig(),
) -> UmDepthBacktestResult:
    """Evaluate complete relative-depth snapshots against future trade volatility.

    Trades are read through ``end + horizon_seconds`` solely so an observation
    before ``end`` can have a complete future target. Depth snapshots remain
    bounded to ``[start, end)`` and are never used as quotes. The analyzer receives
    the same joined observations that the experiment evaluates, including unmatched
    targets, and a candidate remains impossible unless the measured UM evidence
    satisfies all of its null, control, and bootstrap gates.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must not be empty")
    if not isinstance(horizon_seconds, int) or isinstance(horizon_seconds, bool) or horizon_seconds < 1:
        raise ValueError("horizon_seconds must be a positive integer")
    start, end = _validate_utc_interval(start, end)
    trade_end = end + timedelta(seconds=horizon_seconds)

    raw = _same_symbol_in_interval(
        trade_reader(trades_path, symbol, start, trade_end), symbol, start, trade_end, "raw trades"
    )
    depth = _same_symbol_in_interval(
        depth_reader(depth_path, symbol, start, end), symbol, start, end, "depth"
    )
    if depth_feature_builder is None:
        features = build_um_depth_signals(
            depth,
            positive_percentage=positive_percentage,
            negative_percentage=negative_percentage,
            shock_window=shock_window,
        )
    else:
        features = depth_feature_builder(depth)
    features = _bounded_output(features, symbol, start, end, "depth features")
    decision_times = features.select("symbol", "ts")
    targets = target_builder(raw, decision_times)
    targets = _bounded_output(targets, symbol, start, end, "volatility targets")

    experiment_config = ExperimentConfig(join_columns=("symbol", "ts")) if config is None else config
    evidence_observations = features.join(
        targets.select([*experiment_config.join_columns, "target"]),
        on=list(experiment_config.join_columns),
        how="left",
    ).select("symbol", "ts", "signal", "target")
    um_evidence = analyze_um_depth_evidence(evidence_observations, config=evidence_config)
    promotion_evidence = (
        um_evidence.promotion_evidence
        if um_evidence.disposition == "candidate" and um_evidence.promotion_evidence is not None
        else PromotionEvidence()
    )
    experiment = run_experiment(
        features,
        targets,
        config=experiment_config,
        promotion_evidence=promotion_evidence,
    )
    return UmDepthBacktestResult(
        trades_path=str(trades_path),
        depth_path=str(depth_path),
        symbol=symbol,
        start=start,
        end=end,
        horizon_seconds=horizon_seconds,
        positive_percentage=float(positive_percentage),
        negative_percentage=float(negative_percentage),
        shock_window=shock_window,
        raw_coverage=_coverage(raw, "raw trades"),
        depth_coverage=_coverage(depth, "depth"),
        feature_coverage=_coverage(features, "depth features"),
        target_coverage=_coverage(targets, "volatility targets"),
        um_evidence=um_evidence,
        experiment=experiment,
    )


def write_um_depth_backtest_result(result: UmDepthBacktestResult, output: str | Path) -> None:
    """Write one inspectable JSON manifest."""
    if not isinstance(result, UmDepthBacktestResult):
        raise TypeError("result must be an UmDepthBacktestResult")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(result.to_dict(), stream, indent=2, sort_keys=True, default=_json_default)
        stream.write("\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate UM relative book-depth imbalance against forward realized volatility."
    )
    parser.add_argument("--trades", required=True, help="UM aggregate-trade storage root")
    parser.add_argument("--depth", required=True, help="UM bookDepth storage root")
    parser.add_argument("--symbol", required=True, help="UM symbol, for example BTCUSDT")
    parser.add_argument("--start", required=True, help="Inclusive UTC ISO-8601 instant")
    parser.add_argument("--end", required=True, help="Exclusive UTC ISO-8601 instant")
    parser.add_argument("--output", required=True, help="JSON manifest output path")
    parser.add_argument("--positive-percentage", type=float, default=DEFAULT_POSITIVE_PERCENTAGE)
    parser.add_argument("--negative-percentage", type=float, default=DEFAULT_NEGATIVE_PERCENTAGE)
    parser.add_argument("--shock-window", type=int, default=DEFAULT_SHOCK_WINDOW)
    parser.add_argument("--horizon-seconds", type=int, default=DEFAULT_HORIZON_SECONDS)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    trade_reader: TradeReader = read_raw_trades,
    depth_reader: DepthReader = read_um_depth,
    depth_feature_builder: DepthFeatureBuilder | None = None,
    target_builder: TargetBuilder = build_forward_realized_volatility,
    config: ExperimentConfig | None = None,
    evidence_config: UmEvidenceConfig = UmEvidenceConfig(),
) -> int:
    """Run the explicit local-data CLI and persist its evidence-gated manifest."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        start = parse_utc_instant(args.start)
        end = parse_utc_instant(args.end)
        result = run_um_depth_backtest(
            args.trades,
            args.depth,
            args.symbol,
            start,
            end,
            positive_percentage=args.positive_percentage,
            negative_percentage=args.negative_percentage,
            shock_window=args.shock_window,
            horizon_seconds=args.horizon_seconds,
            trade_reader=trade_reader,
            depth_reader=depth_reader,
            depth_feature_builder=depth_feature_builder,
            target_builder=target_builder,
            config=config,
            evidence_config=evidence_config,
        )
        write_um_depth_backtest_result(result, args.output)
    except Exception as exc:
        print(f"error: UM depth backtest failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result.to_dict(), separators=(",", ":"), sort_keys=True, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
