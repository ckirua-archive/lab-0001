from __future__ import annotations

import duckdb
import numpy as np
import pytest

from volume_mm.research_store import (
    EventLineage,
    ExperimentResult,
    ExperimentRun,
    FeatureObservation,
    ForwardTarget,
    ResearchStore,
)


def _event(market_type: str, symbol: str, event_id: str, event_time_ms: int) -> EventLineage:
    return EventLineage(
        market_type=market_type,
        symbol=symbol,
        event_id=event_id,
        event_time_ms=event_time_ms,
        event_kind="trade",
        venue="binance",
        source_file=f"{market_type}-{symbol}.csv",
        source_sha256="a" * 64,
        ingest_version="phase-0",
    )


def test_lineage_and_features_are_isolated_by_market_identity(tmp_path: object) -> None:
    database = tmp_path / "research.duckdb"  # type: ignore[operator]
    with ResearchStore(database) as store:
        store.append_event_lineage([_event("um", "BTCUSDT", "same-id", 1_000)])
        store.append_event_lineage([_event("cm", "BTCUSD_PERP", "same-id", 1_000)])

        features = np.array(
            [("um", "BTCUSDT", "same-id", 1_000, "delta", 2.5)],
            dtype=[
                ("market_type", "U2"),
                ("symbol", "U16"),
                ("event_id", "U16"),
                ("observed_time_ms", "i8"),
                ("feature_name", "U16"),
                ("value", "f8"),
            ],
        )
        store.append_feature_observations(features)

    with ResearchStore(database) as store:
        assert store.query_event_lineage("um", "BTCUSDT", 0, 2_000) == (_event("um", "BTCUSDT", "same-id", 1_000),)
        assert store.query_event_lineage("cm", "BTCUSD_PERP", 0, 2_000) == (_event("cm", "BTCUSD_PERP", "same-id", 1_000),)
        assert store.query_feature_observations("cm", "BTCUSD_PERP", 0, 2_000) == ()
        assert store.query_feature_observations("um", "BTCUSDT", 0, 2_000)[0].value == pytest.approx(2.5)



def test_duplicate_event_is_rejected_and_failed_batch_is_atomic(tmp_path: object) -> None:
    database = tmp_path / "research.duckdb"  # type: ignore[operator]
    with ResearchStore(database) as store:
        event = _event("um", "BTCUSDT", "one", 1_000)
        store.append_event_lineage([event])

        with pytest.raises(duckdb.ConstraintException):
            store.append_event_lineage([
                _event("um", "BTCUSDT", "two", 999),
                event,
            ])

        assert [row.event_id for row in store.query_event_lineage("um", "BTCUSDT", 0, 2_000)] == ["one"]


def test_phase_two_results_are_costed_baselined_and_out_of_sample(tmp_path: object) -> None:
    database = tmp_path / "research.duckdb"  # type: ignore[operator]
    with ResearchStore(database) as store:
        event = _event("um", "BTCUSDT", "signal-event", 2_100)
        store.append_event_lineage([event])
        store.append_forward_targets([
            ForwardTarget("um", "BTCUSDT", "signal-event", 2_100, 2_200, "return_100ms", 0.01),
        ])
        store.append_experiment_runs([
            ExperimentRun("run-1", "um", "BTCUSDT", "signal-a", 1_000, 1_900, 2_000, 3_000),
        ])
        result = ExperimentResult(
            "run-1", "um", "BTCUSDT", "signal-event", 2_100, "signal-a", "return_100ms",
            0.012, 0.01, 0.001, 2.0,
        )
        store.append_experiment_results([result])

        assert store.query_experiment_results("um", "BTCUSDT", 2_000, 3_000) == (result,)
        with pytest.raises(ValueError, match="out-of-sample"):
            store.append_experiment_results([
                ExperimentResult("run-1", "um", "BTCUSDT", "signal-event", 1_900, "signal-a", "other", 0.0, 0.0, 0.0, 0.0),
            ])
