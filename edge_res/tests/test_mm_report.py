from __future__ import annotations

import copy
import json

import pytest

from edge_res.mm_report import MmReportError, render_mm_results_json, render_mm_results_markdown, write_mm_results_report


def _period(net_pnl: float, fills: int) -> dict[str, object]:
    return {
        "status": "ok",
        "decision_count": 12,
        "simulation_summary": {"net_pnl": net_pnl},
        "maximum_absolute_inventory": 1.0,
        "ledger_metrics": {
            "metrics": {
                "pnl": {"net": net_pnl},
                "costs": {"fill_fees": 0.25, "terminal_close_penalty": 0.5, "total": 0.75},
                "fills": {"total": fills},
                "terminal_inventory": 0.0,
                "drawdown": {"maximum": 1.5},
            }
        },
    }


def _record(config_id: str, eligible: bool, validation_pnl: float) -> dict[str, object]:
    return {
        "config_id": config_id,
        "strategy": "baseline",
        "parameters": {"inventory_skew": 0.0, "base_offset": 0.001},
        "training": _period(2.0, 4),
        "validation": _period(validation_pnl, 3),
        "test": _period(-0.25, 2),
        "selection": {
            "eligible": eligible,
            "rationale": "eligible: validation proxy outcome met constraints" if eligible else "rejected: drawdown limit",
        },
    }


def _report() -> dict[str, object]:
    return {
        "schema_version": 1,
        "result_label": "simulated trade-through proxy result; not real PnL",
        "is_real_pnl": False,
        "proxy_limitations": [
            "Aggregate-trade trade-through proxy; inferred fills are not observed maker fills.",
            "No historical BBO, queue position, latency, order-book depth, or real fill probability is available.",
        ],
        "folds": {
            name: {"decision_count": 12, "start": "2025-05-01T00:00:00Z", "end": "2025-05-01T00:11:00Z"}
            for name in ("training", "validation", "test")
        },
        "selection": {
            "criterion": "highest validation simulated proxy net PnL subject to constraints",
            "test_data_used_for_selection": False,
            "selected_config_id": "config-b",
            "selected_strategy": "baseline",
            "selected_parameters": {"base_offset": 0.001, "inventory_skew": 0.0},
            "selected_validation_proxy_net_pnl": 1.25,
            "selection_rationale": "eligible: validation proxy outcome met constraints",
        },
        "configurations": [_record("config-b", True, 1.25), _record("config-a", False, 0.5)],
    }


def test_renderer_discloses_proxy_scope_and_frozen_limitations(tmp_path) -> None:
    report = _report()
    markdown = render_mm_results_markdown(report)
    json_text = render_mm_results_json(report)
    markdown_path = tmp_path / "report.md"
    json_path = tmp_path / "report.json"
    artifact = write_mm_results_report(report, markdown_path=markdown_path, json_path=json_path)

    assert "trade-through proxy" in markdown
    assert "not real execution PnL" in markdown
    assert "Untouched test" in markdown
    assert "Frozen limitations" in markdown
    assert report["proxy_limitations"][0] in markdown
    assert artifact["is_real_execution_pnl"] is False
    assert "not real execution PnL" in artifact["result_label"]
    assert json.loads(json_text) == json.loads(json_path.read_text(encoding="utf-8"))
    assert markdown_path.read_text(encoding="utf-8") == markdown


def test_renderer_orders_configuration_tables_and_json_deterministically() -> None:
    report = _report()
    reordered_report = copy.deepcopy(report)
    reordered_report["configurations"].reverse()

    first = render_mm_results_markdown(report)
    second = render_mm_results_markdown(reordered_report)
    encoded_first = render_mm_results_json(report)
    encoded_second = render_mm_results_json(reordered_report)

    assert first == second
    assert encoded_first == encoded_second
    configuration_table = first.split("## All tried configurations\n", maxsplit=1)[1].split("\n## ", maxsplit=1)[0]
    assert configuration_table.index("`config-a`") < configuration_table.index("`config-b`")
    artifact = json.loads(encoded_first)
    assert [record["config_id"] for record in artifact["walk_forward_report"]["configurations"]] == ["config-a", "config-b"]
    assert all(config_id in first for config_id in ("config-a", "config-b"))


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda report: report.pop("proxy_limitations"), "proxy_limitations"),
        (lambda report: report["selection"].__setitem__("test_data_used_for_selection", True), "test_data_used_for_selection"),
        (lambda report: report["configurations"][0]["test"].pop("ledger_metrics"), "must omit all metrics together"),
    ],
)
def test_renderer_rejects_missing_or_invalid_walk_forward_reports(mutate, message: str) -> None:
    report = _report()
    mutate(report)

    with pytest.raises(MmReportError, match=message):
        render_mm_results_markdown(report)
