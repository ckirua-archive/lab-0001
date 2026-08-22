from __future__ import annotations

import pytest

from kraken_mm.strategy.carry_target import (
    CarryTargetConfig,
    CausalCarryTarget,
    leg_action,
)


def test_defaults_are_inert():
    tracker = CausalCarryTarget()
    for i, ff in enumerate((100.0, 100.1, 100.2, 100.4)):
        out = tracker.update(i * 60_000, 100.0, ff)
        assert not out.active
        assert out.gross_target_coin == 0.0


def test_positive_persistent_basis_maps_long_pf_short_ff():
    tracker = CausalCarryTarget(
        CarryTargetConfig(
            enabled=True,
            fast_halflife_s=10.0,
            slow_halflife_s=600.0,
            persistence_halflife_s=10.0,
            entry_z=0.1,
            min_persistence=0.05,
            max_gross_coin=0.016,
        )
    )
    out = None
    for i, ff in enumerate((100.0, 100.1, 100.3, 100.6, 100.9)):
        out = tracker.update(i * 60_000, 100.0, ff)
    assert out is not None and out.active
    assert out.pf_target_coin > 0
    assert out.ff_target_coin < 0
    assert out.net_target_coin == pytest.approx(0.0)
    assert out.gross_target_coin <= 0.016 + 1e-12


def test_signal_is_lagged_not_current_observation():
    tracker = CausalCarryTarget(
        CarryTargetConfig(enabled=True, entry_z=0.01, min_persistence=0.01)
    )
    tracker.update(0, 100.0, 100.0)
    # First shock cannot activate: z/persistence use state ending at t-1.
    shock = tracker.update(60_000, 100.0, 101.0)
    assert shock.z == pytest.approx(0.0)
    assert not shock.active


@pytest.mark.parametrize(
    ("position", "target", "band", "expected"),
    [(-0.01, 0.0, 0.004, "buy"), (0.01, 0.0, 0.004, "sell"), (0.002, 0.0, 0.004, "hold")],
)
def test_leg_action(position, target, band, expected):
    assert leg_action(position, target, band) == expected
