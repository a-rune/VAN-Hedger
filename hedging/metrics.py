import numpy as np


def cvar(pnls, alpha=0.05):
    q = np.quantile(pnls, alpha)
    tail = pnls[pnls <= q]
    return float(tail.mean()) if len(tail) else float(q)

def pnl_variance(pnls): 
    return float(np.var(pnls))

def turnover_rate(actions):
    import numpy as np
    actions = np.asarray(actions)
    diffs = np.diff(actions, prepend=0.0)
    return float(np.mean(np.abs(diffs)))
