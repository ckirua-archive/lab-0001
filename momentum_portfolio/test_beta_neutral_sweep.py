import pytest

import numpy as np

def test_hedge_ratio_recovers_linear_log_relation():
    y=np.linspace(0.,1.,100); x=2.*y+0.1
    beta=np.cov(x,y,ddof=1)[0,1]/np.var(y,ddof=1)
    assert beta == pytest.approx(2.)
