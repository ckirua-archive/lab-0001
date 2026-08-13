from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import polars as pl
import pytest
import edge_res.mm_walkforward as mm_walkforward


from edge_res.mm_sim import MmSimulationConfig
from edge_res.mm_walkforward import WalkForwardTuningConfig, main, run_walk_forward

UTC = timezone.utc
BASE = datetime(2025, 5, 1, tzinfo=UTC)
TS = pl.Datetime("us", time_zone="UTC")


def _trades(test_tail: tuple[float, float] = (100.0, 100.0)) -> pl.DataFrame:
    prices = [100.0, 99.0, 101.0, 99.0, 101.0, 99.0, 101.0, 99.0, 101.0, 99.0, *test_tail]
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * len(prices),
            "ts": [BASE + timedelta(minutes=index) for index in range(len(prices))],
            "price": prices,
            "quantity": [1.0] * len(prices),
        },
        schema={"symbol": pl.String, "ts": TS, "price": pl.Float64, "quantity": pl.Float64},
    )


def _config() -> WalkForwardTuningConfig:
    return WalkForwardTuningConfig(
        base_offsets=(0.005, 0.02),
        inventory_skews=(0.0,),
        strategies=("baseline",),
        train_blocks=1,
        validation_blocks=1,
        test_blocks=1,
        min_decisions_per_block=1,
        simulation=MmSimulationConfig(maker_fee_rate=0.0, terminal_taker_cost_rate=0.0, max_inventory=2.0, quote_size=1.0),
    )


def test_walk_forward_never_uses_test_period_for_configuration_selection() -> None:
    # The final third is the test fold. Altering only it may alter reported test
    # proxy metrics but cannot alter a configuration selected before test runs.
    first = run_walk_forward(_trades((100.0, 100.0)), config=_config())
    changed_test = run_walk_forward(_trades((60.0, 160.0)), config=_config())

    assert first["selection"]["test_data_used_for_selection"] is False
    assert first["selection"]["selected_config_id"] == changed_test["selection"]["selected_config_id"]
    assert first["selection"]["selected_validation_proxy_net_pnl"] == changed_test["selection"]["selected_validation_proxy_net_pnl"]


def test_walk_forward_selection_is_deterministic_and_reports_every_configuration() -> None:
    report = run_walk_forward(_trades(), config=_config())
    assert all({"training", "validation", "test", "selection"}.issubset(record) for record in report["configurations"])
    assert report == run_walk_forward(_trades(), config=_config())
    assert len(report["configurations"]) == 2
    assert all({"training", "validation", "test", "ledger_metrics", "simulation_summary"}.issubset(record["test"]) | {"training", "validation", "test"}.issubset(record) for record in report["configurations"])
    assert report["selection"]["selected_config_id"] in {record["config_id"] for record in report["configurations"]}
    json.dumps(report, allow_nan=False)


def test_walk_forward_output_states_proxy_limitations_and_rejects_short_history(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mm_walkforward, "LIMITATIONS", "  Aggregate trades cannot establish queue priority.  ")
    report = run_walk_forward(_trades(), config=_config())

    assert report["is_real_pnl"] is False
    assert "not real PnL" in report["result_label"]
    assert any("test period is untouched" in limitation for limitation in report["proxy_limitations"])
    assert any("queue position" in limitation for limitation in report["proxy_limitations"])
    assert all(isinstance(limitation, str) and limitation.strip() for limitation in report["proxy_limitations"])
    for record in report["configurations"]:
        for period in ("training", "validation", "test"):
            metrics = record[period]["ledger_metrics"]
            assert metrics is not None
            limitations = metrics["provenance"]["limitations"]
            assert "Aggregate trades cannot establish queue priority." in limitations
            assert all(isinstance(limitation, str) and limitation.strip() for limitation in limitations)
    with pytest.raises(ValueError, match="insufficient history"):
        run_walk_forward(_trades().head(2), config=_config())


def test_walk_forward_cli_persists_materialized_proxy_report_with_injected_loaders(tmp_path: object) -> None:
    run_path = tmp_path / "may-2025"
    run_path.mkdir()
    (run_path / "classified_trades.parquet").touch()
    (run_path / "profile_histogram.parquet").touch()
    output = tmp_path / "walk-forward.json"
    signals = pl.DataFrame(
        {
            "symbol": ["BTCUSDT"],
            "ts": [BASE],
            "signal": [1.0],
            "profile_end": [BASE - timedelta(minutes=1)],
        },
        schema={"symbol": pl.String, "ts": TS, "signal": pl.Float64, "profile_end": TS},
    )

    status = main(
        ["--run", str(run_path), "--output", str(output)],
        classified_trades_loader=lambda _: _trades(),
        profile_histogram_loader=lambda _: pl.DataFrame(),
        signal_builder=lambda _profiles, _loaded_trades: signals,
    )

    assert status == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["result_label"] == "simulated trade-through proxy result; not real PnL"
    assert report["is_real_pnl"] is False
    assert report["materialized_inputs"]["run_path"] == str(run_path)
    assert report["materialized_inputs"]["hvn_lvn_signal_rows"] == 1
    assert report["tuning_config"]["strategies"] == ["baseline", "hvn_lvn"]
    assert {record["strategy"] for record in report["configurations"]} == {"baseline", "hvn_lvn"}
    assert report["selection"]["test_data_used_for_selection"] is False
