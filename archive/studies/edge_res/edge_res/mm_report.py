"""Deterministic, explicitly non-execution results artifacts for MM walk-forward runs."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from math import isfinite
from pathlib import Path
from typing import Any


class MmReportError(ValueError):
    """Raised when a walk-forward result cannot support an auditable report."""


_PERIODS = ("training", "validation", "test")
_OUTPUT_LABEL = "walk-forward trade-through proxy results; not real execution PnL"


def _mapping(value: object, location: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise MmReportError(f"{location} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise MmReportError(f"{location} keys must be strings")
    return value


def _sequence(value: object, location: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise MmReportError(f"{location} must be an array")
    return value


def _text(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MmReportError(f"{location} must be a non-empty string")
    return value.strip()


def _number(value: object, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise MmReportError(f"{location} must be a finite number")
    return float(value)


def _count(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MmReportError(f"{location} must be a non-negative integer")
    return value


def _json_copy(value: object, location: str) -> Any:
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise MmReportError(f"{location} must be JSON-compatible") from exc


def _validate_metrics(value: object, location: str) -> None:
    artifact = _mapping(value, location)
    metrics = _mapping(artifact.get("metrics"), f"{location}.metrics")
    pnl = _mapping(metrics.get("pnl"), f"{location}.metrics.pnl")
    costs = _mapping(metrics.get("costs"), f"{location}.metrics.costs")
    fills = _mapping(metrics.get("fills"), f"{location}.metrics.fills")
    drawdown = _mapping(metrics.get("drawdown"), f"{location}.metrics.drawdown")
    _number(pnl.get("net"), f"{location}.metrics.pnl.net")
    _number(costs.get("fill_fees"), f"{location}.metrics.costs.fill_fees")
    _number(costs.get("terminal_close_penalty"), f"{location}.metrics.costs.terminal_close_penalty")
    _number(costs.get("total"), f"{location}.metrics.costs.total")
    _count(fills.get("total"), f"{location}.metrics.fills.total")
    _number(metrics.get("terminal_inventory"), f"{location}.metrics.terminal_inventory")
    _number(drawdown.get("maximum"), f"{location}.metrics.drawdown.maximum")


def _validate_period(value: object, location: str) -> None:
    period = _mapping(value, location)
    _text(period.get("status"), f"{location}.status")
    _count(period.get("decision_count"), f"{location}.decision_count")
    summary = period.get("simulation_summary")
    metrics = period.get("ledger_metrics")
    inventory = period.get("maximum_absolute_inventory")
    if summary is None or metrics is None or inventory is None:
        if any(item is not None for item in (summary, metrics, inventory)):
            raise MmReportError(f"{location} must omit all metrics together when unavailable")
        return
    simulation = _mapping(summary, f"{location}.simulation_summary")
    _number(simulation.get("net_pnl"), f"{location}.simulation_summary.net_pnl")
    _validate_metrics(metrics, f"{location}.ledger_metrics")
    _number(inventory, f"{location}.maximum_absolute_inventory")


def validate_walk_forward_report(report: Mapping[str, object]) -> dict[str, Any]:
    """Validate and canonically copy a ``run_walk_forward`` report."""
    root = _mapping(report, "report")
    if root.get("schema_version") != 1:
        raise MmReportError("report.schema_version must be 1")
    result_label = _text(root.get("result_label"), "report.result_label")
    if "trade-through proxy" not in result_label.lower():
        raise MmReportError("report.result_label must disclose the trade-through proxy")
    if root.get("is_real_pnl") is not False:
        raise MmReportError("report.is_real_pnl must be false")

    limitations = _sequence(root.get("proxy_limitations"), "report.proxy_limitations")
    if not limitations:
        raise MmReportError("report.proxy_limitations must not be empty")
    for index, limitation in enumerate(limitations):
        _text(limitation, f"report.proxy_limitations[{index}]")

    folds = _mapping(root.get("folds"), "report.folds")
    for period in _PERIODS:
        fold = _mapping(folds.get(period), f"report.folds.{period}")
        _count(fold.get("decision_count"), f"report.folds.{period}.decision_count")
        _text(fold.get("start"), f"report.folds.{period}.start")
        _text(fold.get("end"), f"report.folds.{period}.end")

    selection = _mapping(root.get("selection"), "report.selection")
    selected_id = _text(selection.get("selected_config_id"), "report.selection.selected_config_id")
    _text(selection.get("selected_strategy"), "report.selection.selected_strategy")
    _mapping(selection.get("selected_parameters"), "report.selection.selected_parameters")
    _text(selection.get("criterion"), "report.selection.criterion")
    _text(selection.get("selection_rationale"), "report.selection.selection_rationale")
    _number(selection.get("selected_validation_proxy_net_pnl"), "report.selection.selected_validation_proxy_net_pnl")
    if selection.get("test_data_used_for_selection") is not False:
        raise MmReportError("report.selection.test_data_used_for_selection must be false")

    configurations = _sequence(root.get("configurations"), "report.configurations")
    if not configurations:
        raise MmReportError("report.configurations must not be empty")
    ids: set[str] = set()
    for index, raw_record in enumerate(configurations):
        location = f"report.configurations[{index}]"
        record = _mapping(raw_record, location)
        config_id = _text(record.get("config_id"), f"{location}.config_id")
        if config_id in ids:
            raise MmReportError(f"{location}.config_id is duplicated")
        ids.add(config_id)
        _text(record.get("strategy"), f"{location}.strategy")
        _mapping(record.get("parameters"), f"{location}.parameters")
        candidate_selection = _mapping(record.get("selection"), f"{location}.selection")
        if not isinstance(candidate_selection.get("eligible"), bool):
            raise MmReportError(f"{location}.selection.eligible must be boolean")
        _text(candidate_selection.get("rationale"), f"{location}.selection.rationale")
        for period in _PERIODS:
            _validate_period(record.get(period), f"{location}.{period}")
    if selected_id not in ids:
        raise MmReportError("report.selection.selected_config_id must name a tried configuration")

    copied = _json_copy(root, "report")
    copied["configurations"] = sorted(copied["configurations"], key=lambda record: record["config_id"])
    return copied


def build_mm_results_artifact(report: Mapping[str, object]) -> dict[str, Any]:
    """Build the portable JSON artifact with immutable non-execution disclosures."""
    clean = validate_walk_forward_report(report)
    return {
        "schema_version": 1,
        "result_label": _OUTPUT_LABEL,
        "is_real_execution_pnl": False,
        "is_real_pnl": False,
        "frozen_limitations": clean["proxy_limitations"],
        "walk_forward_report": clean,
    }


def render_mm_results_json(report: Mapping[str, object]) -> str:
    """Render a canonical JSON results artifact ending in one newline."""
    return json.dumps(build_mm_results_artifact(report), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _value(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def _period_values(period: Mapping[str, Any]) -> tuple[str, str, str, str, str, str, str]:
    if period["simulation_summary"] is None:
        return ("—", "—", "—", "—", "—", "—", "—")
    metrics = period["ledger_metrics"]["metrics"]
    return (
        _value(metrics["pnl"]["net"]),
        _value(metrics["fills"]["total"]),
        _value(period["maximum_absolute_inventory"]),
        _value(metrics["terminal_inventory"]),
        _value(metrics["drawdown"]["maximum"]),
        _value(metrics["costs"]["fill_fees"]),
        _value(metrics["costs"]["terminal_close_penalty"]),
    )


def render_mm_results_markdown(report: Mapping[str, object]) -> str:
    """Render all candidates and all folds as a compact Markdown audit artifact."""
    clean = validate_walk_forward_report(report)
    selection = clean["selection"]
    lines = [
        "# Walk-forward market-making trade-through proxy results",
        "",
        "> **Disclosure:** This is a **trade-through proxy**, not real execution PnL.",
        "> It does not establish observed maker fills, queue priority, or live performance.",
        "",
        "## Selection",
        "",
        f"- Selected configuration: `{_cell(selection['selected_config_id'])}` ({_cell(selection['selected_strategy'])}).",
        f"- Rationale: {_cell(selection['selection_rationale'])}",
        f"- Criterion: {_cell(selection['criterion'])}",
        f"- Test data used for selection: {'yes' if selection['test_data_used_for_selection'] else 'no'} (untouched test fold).",
        f"- Selected validation proxy net PnL: {_value(selection['selected_validation_proxy_net_pnl'])}.",
        "",
        "## All tried configurations",
        "",
        "| Config | Strategy | Parameters | Eligible | Selection rationale |",
        "| --- | --- | --- | --- | --- |",
    ]
    for record in clean["configurations"]:
        parameters = json.dumps(record["parameters"], sort_keys=True, separators=(",", ":"), allow_nan=False)
        candidate = record["selection"]
        lines.append(
            f"| `{_cell(record['config_id'])}` | {_cell(record['strategy'])} | `{_cell(parameters)}` | "
            f"{str(candidate['eligible']).lower()} | {_cell(candidate['rationale'])} |"
        )

    lines += [
        "",
        "## Train, validation, and untouched-test proxy metrics",
        "",
        "All values below are trade-through proxy measurements, not real execution PnL.",
        "",
        "| Config | Fold | Status | Decisions | Net proxy PnL | Fills | Max abs inventory | Terminal inventory | Max drawdown | Fill fees | Terminal-close fee |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    display_period = {"training": "Train", "validation": "Validation", "test": "Untouched test"}
    for record in clean["configurations"]:
        for name in _PERIODS:
            period = record[name]
            net, fills, maximum_inventory, terminal_inventory, drawdown, fill_fees, close_fee = _period_values(period)
            lines.append(
                f"| `{_cell(record['config_id'])}` | {display_period[name]} | {_cell(period['status'])} | "
                f"{period['decision_count']} | {net} | {fills} | {maximum_inventory} | {terminal_inventory} | "
                f"{drawdown} | {fill_fees} | {close_fee} |"
            )

    lines += ["", "## Frozen limitations", ""]
    lines.extend(f"- {_cell(limitation)}" for limitation in clean["proxy_limitations"])
    lines += ["", "This report is a trade-through proxy artifact and not real execution PnL.", ""]
    return "\n".join(lines)


def write_mm_results_report(
    report: Mapping[str, object], *, markdown_path: str | Path, json_path: str | Path
) -> dict[str, Any]:
    """Persist matching deterministic Markdown and JSON artifacts."""
    artifact = build_mm_results_artifact(report)
    Path(markdown_path).write_text(render_mm_results_markdown(report), encoding="utf-8")
    Path(json_path).write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return artifact


__all__ = [
    "MmReportError",
    "build_mm_results_artifact",
    "render_mm_results_json",
    "render_mm_results_markdown",
    "validate_walk_forward_report",
    "write_mm_results_report",
]
