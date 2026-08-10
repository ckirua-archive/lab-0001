import pytest

import numpy as np
from portfolio_momentum import hma, wma

def test_weighted_moving_average_uses_recent_prices_more_heavily():
    out=wma(np.array([1.,2.,3.]),3)
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert out[2] == pytest.approx(np.average([1.,2.,3.],weights=[1.,2.,3.]))

def test_hma_has_expected_warmup():
    out=hma(np.arange(20.,dtype=float),8)
    assert np.isnan(out[:8]).all()
    assert np.isfinite(out[-1])
