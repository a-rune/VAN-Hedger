import numpy as np
from typing import Dict
from sim.pricer import bs_greeks, bs_price, interp_surface

def delta_hedge(path: Dict, m_grid, tau_grid, call=True, costs=None, dt=1/252):
    S, F, surfaces, K, tau_steps = path["S"], path["F"], path["surfaces"], path["K"], path["tau_steps"]
    steps = len(S) - 1
    inv = 0.0
    pnl = 0.0
    actions = []
    for t in range(steps):
        tau_rem = max(1, tau_steps - t) * dt
        m_t = np.log(K / S[t])
        sigma = interp_surface(m_grid, tau_grid, surfaces[t], m_t, tau_rem)
        delta, gamma = bs_greeks(S[t], K, tau_rem, sigma)
        a = delta - inv
        price = F[t]
        if costs:
            pnl -= (costs["linear"] + costs["proportional_bps"]*1e-4*abs(a)*price)
        inv += a
        dV = (bs_price(S[t+1], K, max(0.0, tau_rem - dt), 
                       interp_surface(m_grid, tau_grid, surfaces[t+1], np.log(K/S[t+1]), max(0.0, tau_rem-dt)), call) -
              bs_price(S[t], K, tau_rem, sigma, call))
        dF = F[t+1] - F[t]
        pnl += dV - inv * dF
        actions.append(inv)
    payoff = max(0.0, S[-1] - K) if call else max(0.0, K - S[-1])
    vT = payoff
    v0 = bs_price(S[0], K, tau_steps*dt, interp_surface(m_grid, tau_grid, surfaces[0], np.log(K/S[0]), tau_steps*dt), call)
    pnl += vT - v0
    return pnl, np.array(actions)

def delta_gamma_hedge(path: Dict, m_grid, tau_grid, ref_option_tau_idx=0, costs=None, dt=1/252, call=True):
    S, F, surfaces, K, tau_steps = path["S"], path["F"], path["surfaces"], path["K"], path["tau_steps"]
    steps = len(S) - 1
    invF = 0.0
    invOpt = 0.0
    pnl = 0.0
    actionsF = []
    for t in range(steps):
        tau_rem = max(1, tau_steps - t) * dt
        m_t = np.log(K / S[t])
        sigma = interp_surface(m_grid, tau_grid, surfaces[t], m_t, tau_rem)
        delta, gamma = bs_greeks(S[t], K, tau_rem, sigma)
        Kref = S[t]
        tau_ref = tau_grid[ref_option_tau_idx]
        sig_ref = interp_surface(m_grid, tau_grid, surfaces[t], 0.0, tau_ref)
        d_ref, g_ref = bs_greeks(S[t], Kref, tau_ref, sig_ref)
        target_invOpt = 0.0 if abs(g_ref) < 1e-8 else - gamma / g_ref
        d_invOpt = target_invOpt - invOpt
        total_delta = delta + invOpt * d_ref
        target_invF = total_delta
        d_invF = target_invF - invF
        priceF = F[t]
        priceRef = bs_price(S[t], Kref, tau_ref, sig_ref, call=True)
        if costs:
            pnl -= (costs["linear"] + costs["proportional_bps"]*1e-4*(abs(d_invF)*priceF + abs(d_invOpt)*priceRef))
        invF += d_invF
        invOpt += d_invOpt
        dF = F[t+1]-F[t]
        sig_ref_next = interp_surface(m_grid, tau_grid, surfaces[t+1], 0.0, max(0.0, tau_ref - dt))
        opt_ref_next = bs_price(S[t+1], Kref, max(0.0, tau_ref - dt), sig_ref_next, call=True)
        opt_ref_now  = priceRef
        dOpt = opt_ref_next - opt_ref_now
        dV = (bs_price(S[t+1], K, max(0.0, tau_rem - dt), 
                       interp_surface(m_grid, tau_grid, surfaces[t+1], np.log(K/S[t+1]), max(0.0, tau_rem-dt)), call) -
              bs_price(S[t], K, tau_rem, sigma, call))
        pnl += dV + invOpt*dOpt - invF*dF
        actionsF.append(invF)
    payoff = max(0.0, S[-1] - K) if call else max(0.0, K - S[-1])
    vT = payoff
    v0 = bs_price(S[0], K, tau_steps*dt, interp_surface(m_grid, tau_grid, surfaces[0], np.log(K/S[0]), tau_steps*dt), call)
    pnl += vT - v0
    return pnl, np.array(actionsF)
