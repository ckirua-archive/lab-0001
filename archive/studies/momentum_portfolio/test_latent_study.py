import numpy as np
from latent_study import lag_return

def test_lag_return_is_causal():
    out=lag_return(np.log(np.array([1.,2.,4.])),1)
    assert np.isnan(out[0])
    assert out[1] == np.log(2.)
