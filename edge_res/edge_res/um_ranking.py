"""Deterministic reports over persisted UM signal-validation JSON.

This module ranks measured validation artifacts only.  It does not calculate a
signal, rerun evidence, or turn an unavailable dependency into a performance claim.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import argparse
import json
import math
from pathlib import Path
from typing import Literal

Disposition = Literal["candidate", "rejected", "unavailable", "insufficient_data"]


class ValidationResultError(ValueError):
    """A result artifact is malformed or cannot support an auditable ranking."""


@dataclass(frozen=True)
class MeasuredEffect:
    observed_contrast: float
    control_contrast: float
    null_contrast: float
    bootstrap_lower: float
    bootstrap_upper: float


@dataclass(frozen=True)
class MeasuredCoverage:
    feature_rows: int
    target_rows: int
    joined_rows: int
    complete_observations: int
    distinct_timestamps: int | None


@dataclass(frozen=True)
class ComputationalCost:
    feature_rows: int
    target_rows: int

    @property
    def total_rows(self) -> int:
        return self.feature_rows + self.target_rows


@dataclass(frozen=True)
class RankedSignal:
    signal: str
    disposition: Literal["candidate", "rejected"]
    target: str
    effect: MeasuredEffect
    coverage: MeasuredCoverage
    computational_cost: ComputationalCost
    conditional_distributions: Mapping[str, object]
    fold_metrics: tuple[Mapping[str, object], ...]
    shadow_eligible: bool
    validation_result: Mapping[str, object]


@dataclass(frozen=True)
class UnavailableSignal:
    signal: str
    disposition: Literal["unavailable", "insufficient_data"]
    target: str | None
    data_dependency: str
    validation_result: Mapping[str, object]


@dataclass(frozen=True)
class UmRankingReport:
    """Stable report model; candidates are the sole shadow-eligible rows."""

    ranked: tuple[RankedSignal, ...]
    unavailable: tuple[UnavailableSignal, ...]
    insufficient_data: tuple[UnavailableSignal, ...]

    @property
    def shadow_eligible(self) -> bool:
        return any(row.shadow_eligible for row in self.ranked)

    @property
    def shadow_candidates(self) -> tuple[str, ...]:
        return tuple(row.signal for row in self.ranked if row.shadow_eligible)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "ranked": [_ranked_row(row, rank) for rank, row in enumerate(self.ranked, start=1)],
            "unavailable": [_unavailable_row(row) for row in self.unavailable],
            "insufficient_data": [_unavailable_row(row) for row in self.insufficient_data],
            "shadow_eligible": self.shadow_eligible,
            "shadow_candidates": list(self.shadow_candidates),
        }


def _json_native(value: object) -> object:
    """Convert report payload containers to their JSON equivalents recursively."""
    if isinstance(value, Mapping):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native(item) for item in value]
    return value


def _ranked_row(row: RankedSignal, rank: int) -> dict[str, object]:
    """Add ranking metadata without discarding any validation-artifact fields."""
    payload = dict(_json_native(row.validation_result))
    payload.update({
        "rank": rank,
        "signal": row.signal,
        "target_name": row.target,
        "shadow_eligible": row.shadow_eligible,
    })
    return payload


def _unavailable_row(row: UnavailableSignal) -> dict[str, object]:
    """Add canonical exclusion metadata without discarding source evidence."""
    payload = dict(_json_native(row.validation_result))
    payload.update({
        "signal": row.signal,
        "target_name": row.target,
        "data_dependency": row.data_dependency,
        "shadow_eligible": False,
    })
    return payload


def _mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValidationResultError(f"{field} must be an object")
    return value


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationResultError(f"{field} must be a non-empty string")
    return value.strip()


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationResultError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationResultError(f"{field} must be a finite number")
    return result


def _count(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationResultError(f"{field} must be a non-negative integer")
    return value


def _required(record: Mapping[str, object], field: str, context: str) -> object:
    if field not in record:
        raise ValidationResultError(f"{context}.{field} is required")
    return record[field]


def _one_of(record: Mapping[str, object], fields: tuple[str, ...], context: str) -> object:
    for field in fields:
        if field in record:
            return record[field]
    raise ValidationResultError(f"{context}.{' or '.join(fields)} is required")


def _signal_name(record: Mapping[str, object]) -> str:
    for field in ("signal", "signal_id", "name"):
        if field in record:
            return _string(record[field], field)
    feature = record.get("feature")
    if isinstance(feature, Mapping) and "name" in feature:
        return _string(feature["name"], "feature.name")
    raise ValidationResultError("signal identifier is required")


def _target(record: Mapping[str, object]) -> str | None:
    target = record.get("target")
    if target is None:
        return None
    if isinstance(target, Mapping):
        return _string(_required(target, "name", "target"), "target.name")
    return _string(target, "target")


def _disposition(record: Mapping[str, object]) -> Disposition:
    value = _string(_required(record, "disposition", "result"), "disposition")
    if value not in {"candidate", "rejected", "unavailable", "insufficient_data"}:
        raise ValidationResultError("disposition must be candidate, rejected, unavailable, or insufficient_data")
    return value  # type: ignore[return-value]


def _effect(record: Mapping[str, object]) -> MeasuredEffect:
    effect = _mapping(_one_of(record, ("evidence", "effect", "um_evidence"), "result"), "evidence")
    observed = _number(_one_of(effect, ("observed_contrast", "observed"), "evidence"), "evidence.observed_contrast")
    control = _number(_one_of(effect, ("control_contrast", "control"), "evidence"), "evidence.control_contrast")
    null = _number(_one_of(effect, ("null_contrast", "null"), "evidence"), "evidence.null_contrast")
    bootstrap = _mapping(_one_of(effect, ("bootstrap_interval", "bootstrap"), "evidence"), "evidence.bootstrap")
    lower = _number(_required(bootstrap, "lower", "evidence.bootstrap"), "evidence.bootstrap.lower")
    upper = _number(_required(bootstrap, "upper", "evidence.bootstrap"), "evidence.bootstrap.upper")
    if lower > upper:
        raise ValidationResultError("evidence.bootstrap.lower must not exceed upper")
    return MeasuredEffect(observed, control, null, lower, upper)


def _coverage(record: Mapping[str, object]) -> MeasuredCoverage:
    coverage = _mapping(_required(record, "coverage", "result"), "coverage")
    joined = _mapping(coverage.get("joined", coverage), "coverage.joined")
    feature_rows = _count(
        _one_of(coverage.get("features", coverage), ("rows", "feature_rows"), "coverage.features"),
        "coverage.features.rows",
    )
    target_rows = _count(
        _one_of(coverage.get("targets", coverage), ("rows", "target_rows"), "coverage.targets"),
        "coverage.targets.rows",
    )
    joined_rows = _count(_one_of(joined, ("rows", "joined_rows"), "coverage.joined"), "coverage.joined.rows")
    complete = _count(
        _one_of(joined, ("complete_observations", "complete_rows"), "coverage.joined"),
        "coverage.joined.complete_observations",
    )
    timestamps = joined.get("distinct_timestamps")
    if timestamps is None:
        evidence = record.get("evidence")
        if isinstance(evidence, Mapping):
            evidence_coverage = evidence.get("coverage")
            if isinstance(evidence_coverage, Mapping):
                timestamps = evidence_coverage.get("distinct_timestamps")
    return MeasuredCoverage(
        feature_rows,
        target_rows,
        joined_rows,
        complete,
        _count(timestamps, "coverage.joined.distinct_timestamps") if timestamps is not None else None,
    )


def _cost(record: Mapping[str, object], coverage: MeasuredCoverage) -> ComputationalCost:
    raw = record.get("computational_cost")
    if raw is None:
        raw = record.get("cost") or record.get("costs")
    if raw is None:
        return ComputationalCost(coverage.feature_rows, coverage.target_rows)
    cost = _mapping(raw, "computational_cost")
    feature_rows = _count(_required(cost, "feature_rows", "computational_cost"), "computational_cost.feature_rows")
    target_rows = _count(_required(cost, "target_rows", "computational_cost"), "computational_cost.target_rows")
    return ComputationalCost(feature_rows, target_rows)


def _details(record: Mapping[str, object]) -> tuple[Mapping[str, object], tuple[Mapping[str, object], ...]]:
    distributions = _mapping(_required(record, "conditional_distributions", "result"), "conditional_distributions")
    raw_folds = _required(record, "fold_metrics", "result")
    if isinstance(raw_folds, (str, bytes)) or not isinstance(raw_folds, Sequence) or not raw_folds:
        raise ValidationResultError("fold_metrics must be a non-empty array")
    folds = tuple(_mapping(fold, f"fold_metrics[{index}]") for index, fold in enumerate(raw_folds))
    return distributions, folds


def _rank_key(row: RankedSignal) -> tuple[int, float, float, int, int, str]:
    return (
        0 if row.disposition == "candidate" else 1,
        -row.effect.observed_contrast,
        -row.effect.bootstrap_lower,
        -row.coverage.complete_observations,
        row.computational_cost.total_rows,
        row.signal,
    )


def build_um_ranking_report(results: Iterable[Mapping[str, object]]) -> UmRankingReport:
    """Build a deterministic ranking from per-signal measured validation results.

    Candidate/rejected entries require all measured evidence, post-join coverage,
    computational-cost, conditional-distribution, and chronological-fold fields.
    Unavailable/insufficient entries are deliberately not ranked and must carry an
    exact ``data_dependency`` instead of an inferred substitute.
    """
    ranked: list[RankedSignal] = []
    unavailable: list[UnavailableSignal] = []
    insufficient: list[UnavailableSignal] = []
    seen: set[str] = set()
    for index, raw in enumerate(results):
        record = _mapping(raw, f"results[{index}]")
        signal = _signal_name(record)
        if signal in seen:
            raise ValidationResultError(f"duplicate signal result: {signal}")
        seen.add(signal)
        disposition = _disposition(record)
        target = _target(record)
        if disposition in {"candidate", "rejected"}:
            if target is None:
                raise ValidationResultError("result.target is required for a measured result")
            coverage = _coverage(record)
            distributions, folds = _details(record)
            ranked.append(RankedSignal(
                signal=signal,
                disposition=disposition,
                target=target,
                effect=_effect(record),
                coverage=coverage,
                computational_cost=_cost(record, coverage),
                conditional_distributions=distributions,
                fold_metrics=folds,
                shadow_eligible=disposition == "candidate",
                validation_result=dict(record),
            ))
        else:
            dependency = _string(
                record.get("data_dependency", record.get("reason")),
                "data_dependency or reason",
            )
            excluded = UnavailableSignal(signal, disposition, target, dependency, dict(record))
            (unavailable if disposition == "unavailable" else insufficient).append(excluded)
    return UmRankingReport(
        ranked=tuple(sorted(ranked, key=_rank_key)),
        unavailable=tuple(sorted(unavailable, key=lambda row: row.signal)),
        insufficient_data=tuple(sorted(insufficient, key=lambda row: row.signal)),
    )


def load_um_validation_results(paths: Iterable[str | Path]) -> tuple[Mapping[str, object], ...]:
    """Load individual validation JSON files or reports with a ``signals`` mapping."""
    loaded: list[Mapping[str, object]] = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationResultError(f"could not load validation JSON {path}: {exc}") from exc
        root = _mapping(payload, str(path))
        if "signals" in root:
            signals = _mapping(root["signals"], f"{path}.signals")
            for signal, result in signals.items():
                item = dict(_mapping(result, f"{path}.signals[{signal!r}]"))
                if "signal" in item and item["signal"] != signal:
                    raise ValidationResultError(f"{path}.signals[{signal!r}] has a conflicting signal field")
                item["signal"] = signal
                loaded.append(item)
        elif "results" in root:
            results = root["results"]
            if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
                raise ValidationResultError(f"{path}.results must be an array")
            loaded.extend(_mapping(item, f"{path}.results[{index}]") for index, item in enumerate(results))
        else:
            loaded.append(root)
    return tuple(loaded)


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def render_um_ranking_markdown(report: UmRankingReport) -> str:
    """Render measured ranks and dependency exclusions as auditable Markdown."""
    if not isinstance(report, UmRankingReport):
        raise TypeError("report must be an UmRankingReport")
    lines = ["# UM measured signal ranking", "", "## Ranked validation results", ""]
    if report.ranked:
        lines += [
            "| Rank | Signal | Disposition | Target | Observed | Control | Null | Bootstrap 95% | Complete observations | Computational rows | Shadow eligible |",
            "| ---: | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |",
        ]
        for rank, row in enumerate(report.ranked, 1):
            effect = row.effect
            lines.append(
                f"| {rank} | {_cell(row.signal)} | {row.disposition} | {_cell(row.target)} | "
                f"{effect.observed_contrast:.12g} | {effect.control_contrast:.12g} | "
                f"{effect.null_contrast:.12g} | [{effect.bootstrap_lower:.12g}, {effect.bootstrap_upper:.12g}] | "
                f"{row.coverage.complete_observations} | {row.computational_cost.total_rows} | "
                f"{str(row.shadow_eligible).lower()} |"
            )
    else:
        lines.append("No candidate or rejected signal has complete measured evidence.")
    lines += ["", "## Unavailable or insufficient data", ""]
    excluded = (*report.unavailable, *report.insufficient_data)
    if excluded:
        lines += ["| Signal | Disposition | Target | Exact data dependency |", "| --- | --- | --- | --- |"]
        lines += [f"| {_cell(row.signal)} | {row.disposition} | {_cell(row.target or '—')} | {_cell(row.data_dependency)} |" for row in excluded]
    else:
        lines.append("None.")
    lines += ["", "## Shadow shortlist", "", f"Eligible: {'yes' if report.shadow_eligible else 'no'}.", f"Candidates: {', '.join(report.shadow_candidates) if report.shadow_candidates else 'none'}.", ""]
    return "\n".join(lines)


def write_um_ranking_report(
    results: Iterable[Mapping[str, object]] | Iterable[str | Path], *, markdown_path: str | Path, json_path: str | Path
) -> UmRankingReport:
    """Persist matching deterministic Markdown and JSON reports."""
    materialized = tuple(results)
    if materialized and all(isinstance(item, (str, Path)) for item in materialized):
        report = build_um_ranking_report(load_um_validation_results(materialized))
    else:
        report = build_um_ranking_report(materialized)  # type: ignore[arg-type]
    Path(markdown_path).write_text(render_um_ranking_markdown(report), encoding="utf-8")
    Path(json_path).write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Build deterministic ranking files from one or more validation artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="VALIDATION_JSON",
        help="validation artifact to rank; repeat for multiple artifacts",
    )
    parser.add_argument("--json", required=True, dest="json_path", metavar="OUTPUT_JSON")
    parser.add_argument("--markdown", required=True, dest="markdown_path", metavar="OUTPUT_MD")
    args = parser.parse_args(argv)
    try:
        write_um_ranking_report(args.input, markdown_path=args.markdown_path, json_path=args.json_path)
    except ValidationResultError as exc:
        parser.error(str(exc))
    return 0


build_um_ranking = build_um_ranking_report

__all__ = [
    "ComputationalCost", "Disposition", "MeasuredCoverage", "MeasuredEffect", "RankedSignal",
    "UnavailableSignal", "UmRankingReport", "ValidationResultError", "build_um_ranking",
    "build_um_ranking_report", "load_um_validation_results", "main", "render_um_ranking_markdown",
    "write_um_ranking_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
