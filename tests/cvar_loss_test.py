import numpy as np
from hedging.metrics import cvar
def test_cvar_tail():
    x = np.array([-10, -5, -1, 0, 1, 2, 3, 4])
    cv = cvar(x, 0.25)
    assert cv <= np.quantile(x,0.25) + 1e-8
