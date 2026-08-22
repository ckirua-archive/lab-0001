from __future__ import annotations

import numpy as np
import pytest

from volume_mm.distributions import empirical_interval_mass, fit_profile_distribution


def test_unimodal_profile_selects_normal_and_measures_empirical_value_area_mass() -> None:
    prices = np.linspace(90.0, 110.0, 801)
    weights = np.exp(-0.5 * ((prices - 100.0) / 2.0) ** 2)

    diagnostics = fit_profile_distribution(prices, weights, value_area=(98.0, 102.0))

    assert diagnostics.criterion == "bic"
    assert diagnostics.selected.family == "normal"
    assert diagnostics.selected.is_multimodal is False
    assert diagnostics.selected.mean == pytest.approx(100.0, abs=0.01)
    assert diagnostics.selected.scale == pytest.approx(2.0, abs=0.01)
    assert diagnostics.selected.value_area_mass == pytest.approx(0.683, abs=0.01)
    assert empirical_interval_mass(prices, weights, (98.0, 102.0)) == diagnostics.selected.value_area_mass


def test_bimodal_profile_selects_seeded_mixture_and_reports_multimodality() -> None:
    prices = np.linspace(80.0, 120.0, 1_601)
    weights = np.exp(-0.5 * ((prices - 94.0) / 0.8) ** 2) + np.exp(-0.5 * ((prices - 106.0) / 0.8) ** 2)

    first = fit_profile_distribution(prices, weights, seed=17)
    second = fit_profile_distribution(prices, weights, seed=17)

    assert first.selected.family == "gaussian_mixture"
    assert first.selected.is_multimodal is True
    assert len(first.selected.components) == 2
    assert first.selected.components == second.selected.components
    assert first.selected.score == second.selected.score
    assert first.selected.score > next(item.score for item in first.candidates if item.family == "normal")


@pytest.mark.parametrize(
    ("prices", "weights"),
    [
        ([100.0, np.nan], [1.0, 1.0]),
        ([100.0, 101.0], [1.0, -1.0]),
        ([100.0, 101.0], [0.0, 0.0]),
        ([100.0], [1.0, 2.0]),
    ],
)
def test_invalid_profile_inputs_are_rejected(prices: list[float], weights: list[float]) -> None:
    with pytest.raises(ValueError):
        fit_profile_distribution(prices, weights)


def test_invalid_value_area_is_rejected() -> None:
    with pytest.raises(ValueError, match="low <= high"):
        fit_profile_distribution([100.0, 101.0], [1.0, 1.0], value_area=(102.0, 101.0))
