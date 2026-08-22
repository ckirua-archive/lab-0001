from __future__ import annotations

import numpy as np
import pytest

from volume_mm.parameter_sweep import (
    ParameterSet,
    filter_completed_runs,
    parameter_grid,
    stratify_regime_session,
)


def test_parameter_grid_sweeps_bars_and_signal_parameters_jointly() -> None:
    configurations = parameter_grid(
        "delta_reversal",
        bar_types=("time", "volume"),
        bar_sizes=(1, 5),
        signal_parameters={"lookback": (10, 20), "threshold": (0.5, 1.0)},
    )

    assert len(configurations) == 16
    assert {
        (configuration.bar_type, configuration.bar_size, configuration.parameters)
        for configuration in configurations
    } == {
        (bar_type, float(bar_size), (("lookback", lookback), ("threshold", threshold)))
        for bar_type in ("time", "volume")
        for bar_size in (1, 5)
        for lookback in (10, 20)
        for threshold in (0.5, 1.0)
    }


def test_parameter_ids_are_canonical_and_completed_runs_are_excluded() -> None:
    forward = parameter_grid(
        "delta_reversal",
        bar_types=("time",),
        bar_sizes=(5,),
        signal_parameters=(("threshold", (0.75,)), ("lookback", (20,))),
    )
    reversed_names = parameter_grid(
        "delta_reversal",
        bar_types=("time",),
        bar_sizes=(5,),
        signal_parameters=(("lookback", (20,)), ("threshold", (0.75,))),
    )

    assert forward[0].parameters == (("lookback", 20), ("threshold", 0.75))
    assert forward[0].parameter_id == reversed_names[0].parameter_id
    assert len(forward[0].parameter_id) == 64
    assert filter_completed_runs(forward, (forward[0].parameter_id,)) == ()


def test_parameter_validation_rejects_ambiguous_or_invalid_values() -> None:
    with pytest.raises(ValueError, match="duplicate parameter name"):
        parameter_grid(
            "signal",
            bar_types=("time",),
            bar_sizes=(1,),
            signal_parameters=(("window", (10,)), ("window", (20,))),
        )
    with pytest.raises(ValueError, match="finite"):
        parameter_grid("signal", bar_types=("time",), bar_sizes=(np.nan,))
    with pytest.raises(ValueError, match="immutable"):
        ParameterSet("signal", "time", 1, (("threshold", [0.5]),))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unique parameter IDs"):
        configuration = ParameterSet("signal", "time", 1, (("window", 10),))
        filter_completed_runs((configuration, configuration), ())


def test_regime_session_stratification_preserves_market_identity_and_alignment() -> None:
    strata = stratify_regime_session(
        np.array([100, 200, 300, 400]),
        regimes=("range", "trend", "range", "trend"),
        sessions=("asia", "asia", "europe", "asia"),
        market_types="um",
        values=np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]]),
    )

    assert [(item.market_type, item.regime, item.session, item.indices.tolist()) for item in strata] == [
        ("um", "range", "asia", [0]),
        ("um", "range", "europe", [2]),
        ("um", "trend", "asia", [1, 3]),
    ]
    assert not strata[0].indices.flags.writeable
    with pytest.raises(ValueError, match="must not mix"):
        stratify_regime_session(
            [100, 200],
            ("range", "range"),
            ("asia", "asia"),
            market_types=("um", "cm"),
        )
    with pytest.raises(ValueError, match="nondecreasing"):
        stratify_regime_session(
            [200, 100], ("range", "range"), ("asia", "asia"), market_types="um"
        )
