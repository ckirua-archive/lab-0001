"""Deterministic, evidence-only audit reports for persisted research artifacts.

The report deliberately summarizes the measurements present in an experiment
artifact.  It never turns a research verdict into a live-trading or deployment
claim.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite, sqrt
from pathlib import Path
from typing import Any, Mapping

_DAY_MS = 86_400_000
DEFAULT_SOURCE_MANIFEST = Path("results/btcusdt-2026-07-10_2026-08-08.fast-manifest.json")


class RealReportError(ValueError):
    """Raised when an artifact or source manifest cannot support an audit report."""


@dataclass(frozen=True, slots=True)
class RealReportConfig:
    """Minimum evidence required before a result is more than insufficient research.

    These are report gates, separate from the experiment's own acceptance gates.
    Passing them still does not demonstrate that a strategy is deployable.
    """

    min_coverage_ms: int = 28 * _DAY_MS
    min_folds: int = 2
    source_manifest_path: Path | None = DEFAULT_SOURCE_MANIFEST

    def __post_init__(self) -> None:
        for name in ("min_coverage_ms", "min_folds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.source_manifest_path is not None:
            object.__setattr__(self, "source_manifest_path", Path(self.source_manifest_path))


@dataclass(frozen=True, slots=True)
class RealReport:
    """Paths and rendered contents of one persisted-artifact audit report."""

    artifact_path: Path
    json_path: Path
    markdown_path: Path
    payload: Mapping[str, object]
    markdown: str


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise RealReportError(f"cannot read {label} {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise RealReportError(f"invalid JSON in {label} {path}: {error.msg}") from error
    if not isinstance(raw, dict):
        raise RealReportError(f"{label} must be a JSON object")
    return raw


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RealReportError(f"artifact {label} must be an object")
    return value


def _list(value: object, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise RealReportError(f"artifact {label} must be an array")
    return value


def _number(value: object, label: str, *, allow_none: bool = False) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
        raise RealReportError(f"artifact {label} must be a finite number")
    return float(value)


def _integer(value: object, label: str) -> int:
    number = _number(value, label)
    assert number is not None
    if not number.is_integer() or number < 0:
        raise RealReportError(f"artifact {label} must be a non-negative integer")
    return int(number)


def _metrics(value: object, label: str) -> dict[str, object]:
    metrics = _mapping(value, label)
    observations = _integer(metrics.get("observations"), f"{label}.observations")
    active_observations = _integer(metrics.get("active_observations"), f"{label}.active_observations")
    if active_observations > observations:
        raise RealReportError(f"artifact {label}.active_observations exceeds observations")
    active_rate = _number(metrics.get("active_rate"), f"{label}.active_rate")
    assert active_rate is not None
    if not 0.0 <= active_rate <= 1.0:
        raise RealReportError(f"artifact {label}.active_rate must be between zero and one")

    def pair(name: str) -> dict[str, float]:
        values = _mapping(metrics.get(name), f"{label}.{name}")
        total = _number(values.get("sum"), f"{label}.{name}.sum")
        mean = _number(values.get("mean"), f"{label}.{name}.mean")
        assert total is not None and mean is not None
        return {"sum": total, "mean": mean}

    markout = _mapping(metrics.get("markout"), f"{label}.markout")
    tail = _mapping(metrics.get("tail"), f"{label}.tail")
    mean_active = _number(markout.get("mean_active"), f"{label}.markout.mean_active", allow_none=True)
    median_active = _number(markout.get("median_active"), f"{label}.markout.median_active", allow_none=True)
    if active_observations == 0 and (mean_active is not None or median_active is not None):
        raise RealReportError(f"artifact {label}.markout must be null without active observations")
    return {
        "observations": observations,
        "active_observations": active_observations,
        "active_rate": active_rate,
        "gross_return": pair("gross_return"),
        "net_return": pair("net_return"),
        "cost": pair("cost"),
        "markout": {"mean_active": mean_active, "median_active": median_active},
        "tail": {
            "net_q01": _number(tail.get("net_q01"), f"{label}.tail.net_q01"),
            "net_q05": _number(tail.get("net_q05"), f"{label}.tail.net_q05"),
        },
    }


def _fold_net_dispersion(folds: list[Any]) -> dict[str, object] | None:
    means: list[float] = []
    for index, fold in enumerate(folds):
        item = _mapping(fold, f"folds[{index}]")
        oos = item.get("out_of_sample")
        if oos is None:
            continue
        signal = _mapping(oos, f"folds[{index}].out_of_sample").get("signal_metrics")
        if signal is None:
            continue
        metrics = _metrics(signal, f"folds[{index}].out_of_sample.signal_metrics")
        means.append(float(_mapping(metrics["net_return"], "net_return")["mean"]))
    if not means:
        return None
    mean = sum(means) / len(means)
    variance = sum((value - mean) ** 2 for value in means) / len(means)
    return {
        "folds_with_metrics": len(means),
        "net_return_mean": {
            "mean": mean,
            "minimum": min(means),
            "maximum": max(means),
            "population_standard_deviation": sqrt(variance),
        },
    }


def _parameter_stability(folds: list[Any], selected_ids: list[Any]) -> dict[str, object]:
    ids: list[str] = []
    for index, parameter_id in enumerate(selected_ids):
        if not isinstance(parameter_id, str) or not parameter_id:
            raise RealReportError(f"artifact selected_parameter_ids[{index}] must be a non-empty string")
        ids.append(parameter_id)
    if not ids:
        for index, fold in enumerate(folds):
            selection = _mapping(fold, f"folds[{index}]").get("selection")
            if selection is None:
                continue
            parameter_id = _mapping(selection, f"folds[{index}].selection").get("parameter_id")
            if not isinstance(parameter_id, str) or not parameter_id:
                raise RealReportError(f"artifact folds[{index}].selection.parameter_id must be a non-empty string")
            ids.append(parameter_id)
    counts = {parameter_id: ids.count(parameter_id) for parameter_id in sorted(set(ids))}
    if not ids:
        return {"selection_count": 0, "unique_parameter_count": 0, "parameter_counts": {}, "dominant_parameter_id": None, "dominant_selection_rate": None}
    dominant_count = max(counts.values())
    dominant = min(parameter_id for parameter_id, count in counts.items() if count == dominant_count)
    return {
        "selection_count": len(ids),
        "unique_parameter_count": len(counts),
        "parameter_counts": counts,
        "dominant_parameter_id": dominant,
        "dominant_selection_rate": dominant_count / len(ids),
    }


def _source_evidence(artifact: Mapping[str, Any], config: RealReportConfig) -> dict[str, object]:
    declared = _mapping(artifact.get("source_manifest"), "source_manifest")
    reference = declared.get("reference")
    sources = _list(declared.get("sources"), "source_manifest.sources")
    if not isinstance(reference, str) or not reference:
        raise RealReportError("artifact source_manifest.reference must be a non-empty string")
    evidence: dict[str, object] = {"reference": reference, "declared_source_count": len(sources)}
    if config.source_manifest_path is None:
        return evidence
    expected = config.source_manifest_path.resolve()
    resolved_reference = Path(reference).resolve()
    if resolved_reference != expected:
        raise RealReportError(f"artifact source manifest reference {reference!r} does not match required {str(config.source_manifest_path)!r}")
    manifest = _read_object(expected, "source manifest")
    status = manifest.get("status")
    row_count = manifest.get("row_count")
    if status != "completed":
        raise RealReportError("source manifest status must be completed")
    manifest_sources = _list(manifest.get("sources"), "source manifest sources")
    declared_checksums = {
        source.get("checksum_sha256")
        for source in sources
        if isinstance(source, Mapping)
        and isinstance(source.get("checksum_sha256"), str)
        and source.get("checksum_sha256")
    }
    manifest_checksums = {
        source.get("checksum_sha256")
        for source in manifest_sources
        if isinstance(source, Mapping)
        and isinstance(source.get("checksum_sha256"), str)
        and source.get("checksum_sha256")
    }
    if declared_checksums and declared_checksums != manifest_checksums:
        raise RealReportError("artifact source checksums do not match the required source manifest")
    evidence["status"] = status
    evidence["row_count"] = _integer(row_count, "source manifest row_count")
    evidence["manifest_source_count"] = len(manifest_sources)
    evidence["checksum_set_verified"] = bool(declared_checksums)
    return evidence


def _render_markdown(payload: Mapping[str, object]) -> str:
    def value(item: object, digits: int = 8) -> str:
        if item is None:
            return "n/a"
        if isinstance(item, float):
            return f"{item:.{digits}g}"
        return str(item)

    classification = _mapping(payload["assessment"], "assessment")["classification"]
    data = _mapping(payload["data_coverage"], "data_coverage")
    source = _mapping(data["source_manifest"], "source_manifest")
    oos = payload["out_of_sample"]
    lines = [
        "# Research audit report",
        "",
        f"- Run ID: `{payload['run_id']}`",
        f"- Classification: **{classification}**",
        "- Deployment assessment: **not demonstrated**",
        "",
        "## Evidence boundary",
        "",
        "This report summarizes persisted counterfactual research measurements. It does not demonstrate a deployable strategy or authorize live trading.",
        "",
        "## Data coverage",
        "",
        "| Field | Value |",
        "| --- | ---: |",
        f"| Trades/bars recorded | {value(data['record_count'])} |",
        f"| Coverage (ms) | {value(data['coverage_ms'])} |",
        f"| Coverage (days) | {value(data['coverage_days'])} |",
        f"| Complete OOS folds | {value(data['complete_fold_count'])} |",
        f"| Source manifest | `{source['reference']}` |",
        "",
        "## Out-of-sample measurements",
        "",
    ]
    if oos is None:
        lines.extend(["No complete aggregate OOS measurement is present in this artifact.", ""])
    else:
        metrics = _mapping(oos, "out_of_sample")
        net = _mapping(metrics["net_return"], "net_return")
        markout = _mapping(metrics["markout"], "markout")
        tail = _mapping(metrics["tail"], "tail")
        activity = _mapping(metrics["activity"], "activity")
        baseline = _mapping(metrics["baseline_comparison"], "baseline_comparison")
        lines.extend([
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Net return sum | {value(net['sum'])} |",
            f"| Net return mean | {value(net['mean'])} |",
            f"| Active markout mean | {value(markout['mean_active'])} |",
            f"| Net return q01 / q05 | {value(tail['net_q01'])} / {value(tail['net_q05'])} |",
            f"| Active observations / rate | {value(activity['active_observations'])} / {value(activity['active_rate'])} |",
            f"| Net mean versus zero-signal baseline | {value(baseline['net_return_mean_difference'])} |",
            "",
        ])
    reasons = _list(_mapping(payload["assessment"], "assessment")["reasons"], "assessment.reasons")
    lines.extend(["## Assessment", ""])
    if reasons:
        lines.extend(f"- {reason}" for reason in reasons)
    else:
        lines.append("- No report-level rejection reason; findings remain exploratory research evidence.")
    lines.append("")
    return "\n".join(lines)


def generate_real_report(
    artifact_path: str | Path,
    *,
    output_directory: str | Path | None = None,
    config: RealReportConfig = RealReportConfig(),
) -> RealReport:
    """Generate deterministic JSON and Markdown evidence reports from one artifact.

    A rejected artifact is always reported as rejected.  An accepted artifact
    that misses either report threshold is explicitly exploratory/insufficient;
    all other accepted artifacts remain exploratory measurements, never a
    deployment claim.
    """
    if not isinstance(config, RealReportConfig):
        raise TypeError("config must be a RealReportConfig")
    artifact_file = Path(artifact_path)
    artifact = _read_object(artifact_file, "experiment artifact")
    run_id = artifact.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise RealReportError("artifact run_id must be a non-empty string")
    verdict = artifact.get("verdict")
    if verdict not in {"accepted", "rejected"}:
        raise RealReportError("artifact verdict must be accepted or rejected")
    artifact_reasons = _list(artifact.get("reasons"), "reasons")
    if any(not isinstance(reason, str) or not reason for reason in artifact_reasons):
        raise RealReportError("artifact reasons must contain non-empty strings")
    data = _mapping(artifact.get("data"), "data")
    coverage_ms = _integer(data.get("coverage_ms"), "data.coverage_ms")
    record_count_value = data.get("bar_count", data.get("trade_count"))
    record_count = _integer(record_count_value, "data.bar_count or data.trade_count")
    folds = _list(artifact.get("folds"), "folds")
    selected_ids = _list(artifact.get("selected_parameter_ids"), "selected_parameter_ids")
    complete_fold_count = sum(
        1
        for index, fold in enumerate(folds)
        if _mapping(fold, f"folds[{index}]").get("out_of_sample") is not None
    )
    oos_raw = artifact.get("out_of_sample")
    oos: dict[str, object] | None = None
    if oos_raw is not None:
        aggregate = _mapping(oos_raw, "out_of_sample")
        signal = _metrics(aggregate.get("signal_metrics"), "out_of_sample.signal_metrics")
        baseline = _metrics(aggregate.get("baseline_metrics"), "out_of_sample.baseline_metrics")
        signal_net = _mapping(signal["net_return"], "signal.net_return")
        baseline_net = _mapping(baseline["net_return"], "baseline.net_return")
        oos = {
            "observations": signal["observations"],
            "net_return": signal_net,
            "gross_return": signal["gross_return"],
            "transaction_cost": signal["cost"],
            "markout": signal["markout"],
            "tail": signal["tail"],
            "activity": {"active_observations": signal["active_observations"], "active_rate": signal["active_rate"]},
            "baseline_metrics": baseline,
            "baseline_comparison": {
                "baseline_id": _mapping(artifact.get("baseline"), "baseline").get("id"),
                "net_return_sum_difference": float(signal_net["sum"]) - float(baseline_net["sum"]),
                "net_return_mean_difference": float(signal_net["mean"]) - float(baseline_net["mean"]),
                "active_observations_difference": int(signal["active_observations"]) - int(baseline["active_observations"]),
                "active_rate_difference": float(signal["active_rate"]) - float(baseline["active_rate"]),
            },
        }
    report_reasons: list[str] = []
    if verdict == "rejected":
        report_reasons.extend(artifact_reasons or ["artifact verdict is rejected without a supplied reason"])
    if coverage_ms < config.min_coverage_ms:
        report_reasons.append(f"coverage {coverage_ms}ms is below report minimum {config.min_coverage_ms}ms")
    if complete_fold_count < config.min_folds:
        report_reasons.append(f"complete OOS folds {complete_fold_count} is below report minimum {config.min_folds}")
    if verdict == "rejected":
        classification = "rejected"
    elif report_reasons:
        classification = "exploratory_insufficient"
    else:
        classification = "exploratory_measured"
    payload: dict[str, object] = {
        "report_kind": "evidence_only_research_audit",
        "run_id": run_id,
        "artifact_verdict": verdict,
        "assessment": {
            "classification": classification,
            "deployment_assessment": "not_demonstrated",
            "reasons": report_reasons,
        },
        "data_coverage": {
            "record_count": record_count,
            "coverage_ms": coverage_ms,
            "coverage_days": coverage_ms / _DAY_MS,
            "complete_fold_count": complete_fold_count,
            "minimum_coverage_ms": config.min_coverage_ms,
            "minimum_folds": config.min_folds,
            "source_manifest": _source_evidence(artifact, config),
        },
        "out_of_sample": oos,
        "fold_dispersion": _fold_net_dispersion(folds),
        "parameter_stability": _parameter_stability(folds, selected_ids),
    }
    markdown = _render_markdown(payload)
    destination = Path(output_directory) if output_directory is not None else artifact_file.parent
    json_path = destination / f"{artifact_file.stem}.report.json"
    markdown_path = destination / f"{artifact_file.stem}.report.md"
    destination.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(markdown, encoding="utf-8")
    return RealReport(artifact_file, json_path, markdown_path, payload, markdown)


__all__ = [
    "DEFAULT_SOURCE_MANIFEST",
    "RealReport",
    "RealReportConfig",
    "RealReportError",
    "generate_real_report",
]
