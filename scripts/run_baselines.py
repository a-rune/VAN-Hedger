import yaml, numpy as np
from sim.generator import MarketSimulator
from hedging.baselines import delta_hedge, delta_gamma_hedge
from hedging.metrics import cvar, pnl_variance

def main():
    with open("configs/market.yaml","r") as f:
        d = yaml.safe_load(f)
        
    sim = MarketSimulator.from_yaml(d)
    steps = 60; tenor_steps = 60; m_log = 0.0
    costs = d["costs"]; m_grid = d["surface_grid"]["m_grid"]
    tau_grid = [x/252.0 for x in d["surface_grid"]["tau_grid_days"]]
    N = 64
    pnls_delta, pnls_dg, t_delta, t_dg = [], [], [], []
    
    for _ in range(N):
        path = sim.sample_episode(steps, tenor_steps, m_log)
        p, a = delta_hedge(path, m_grid, tau_grid, costs=costs)
        pnls_delta.append(p); t_delta.append(np.mean(np.abs(np.diff(a))) if len(a)>1 else 0.0)
        p2, a2 = delta_gamma_hedge(path, m_grid, tau_grid, costs=costs)
        pnls_dg.append(p2); t_dg.append(np.mean(np.abs(np.diff(a2))) if len(a2)>1 else 0.0)
        
    pnls_delta = np.array(pnls_delta); pnls_dg = np.array(pnls_dg)
    
    print("Δ hedge:  CVaR5%%=%.4f, Std=%.4f, Turnover=%.4f" % (cvar(pnls_delta,0.05), np.std(pnls_delta), np.mean(t_delta)))
    print("ΔΓ hedge: CVaR5%%=%.4f, Std=%.4f, Turnover=%.4f" % (cvar(pnls_dg,0.05), np.std(pnls_dg), np.mean(t_dg)))

if __name__ == "__main__":
    main()
