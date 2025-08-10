import numpy as np

def quadratic_skew_surface(m_grid, tau_grid, level, skew, curv=0.1):
    m = np.array(m_grid, dtype=float)
    tau = np.array(tau_grid, dtype=float)
    L = np.array([level * (0.6 + 0.4*np.exp(-2*t)) for t in tau])
    S = np.array([skew * (0.8 + 0.2*np.exp(-3*t)) for t in tau])
    surf = np.zeros((len(tau), len(m)), dtype=float)
    for i, t in enumerate(tau):
        var = np.maximum(1e-6, L[i] + S[i]*m + curv*(m**2))
        surf[i] = np.sqrt(var)
    return surf
