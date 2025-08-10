import numpy as np
from scipy.stats import norm

def interp_surface(m_grid, tau_grid, surface, m, tau):
    m_arr = np.array(m_grid); t_arr = np.array(tau_grid)
    m = np.clip(m, m_arr[0], m_arr[-1])
    tau = np.clip(tau, t_arr[0], t_arr[-1])
    i = np.searchsorted(t_arr, tau) - 1
    j = np.searchsorted(m_arr,  m)  - 1
    i = np.clip(i, 0, len(t_arr)-2)
    j = np.clip(j, 0, len(m_arr)-2)
    t0, t1 = t_arr[i], t_arr[i+1]
    m0, m1 = m_arr[j], m_arr[j+1]
    w_t = 0 if t1==t0 else (tau - t0)/(t1 - t0)
    w_m = 0 if m1==m0 else (m - m0)/(m1 - m0)
    s00 = surface[i, j]; s01 = surface[i, j+1]
    s10 = surface[i+1, j]; s11 = surface[i+1, j+1]
    s0 = (1-w_m)*s00 + w_m*s01
    s1 = (1-w_m)*s10 + w_m*s11
    s = (1-w_t)*s0 + w_t*s1
    return max(1e-6, float(s))

def bs_price(S, K, tau, sigma, call=True, r=0.0, q=0.0):
    if tau <= 0:
        return max(0.0, S - K) if call else max(0.0, K - S)
    if sigma <= 0:
        f = np.exp(-q*tau)*S - np.exp(-r*tau)*K
        return max(f, 0.0) if call else max(-f, 0.0)
    d1 = (np.log(S/K) + (r - q + 0.5*sigma*sigma)*tau) / (sigma*np.sqrt(tau))
    d2 = d1 - sigma*np.sqrt(tau)
    if call:
        return np.exp(-q*tau)*S*norm.cdf(d1) - np.exp(-r*tau)*K*norm.cdf(d2)
    else:
        return np.exp(-r*tau)*K*norm.cdf(-d2) - np.exp(-q*tau)*S*norm.cdf(-d1)

def bs_greeks(S, K, tau, sigma, r=0.0, q=0.0):
    if tau <= 0 or sigma <= 0:
        return (1.0 if S > K else 0.0, 0.0)
    d1 = (np.log(S/K) + (r - q + 0.5*sigma*sigma)*tau) / (sigma*np.sqrt(tau))
    pdf = norm.pdf(d1)
    delta = np.exp(-q*tau) * norm.cdf(d1)
    gamma = np.exp(-q*tau) * pdf / (S*sigma*np.sqrt(tau))
    return float(delta), float(gamma)
