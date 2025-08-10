import numpy as np
from dataclasses import dataclass
from .regimes import MarkovRegime
from .svi import quadratic_skew_surface

@dataclass
class SimConfig:
    annual_steps: int
    dt: float
    mu: float
    s0: float
    leverage_corr: float
    m_grid: np.ndarray
    tau_grid_years: np.ndarray
    trans_mat: np.ndarray
    level_by_regime: np.ndarray
    skew_by_regime: np.ndarray
    seed: int = 0

class MarketSimulator:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.regime = MarkovRegime(cfg.trans_mat, seed=cfg.seed, start_state=1)

    def sample_episode(self, steps: int, tenor_steps: int, m_log: float):
        S = np.zeros(steps+1); S[0] = self.cfg.s0
        F = np.zeros_like(S); F[0] = S[0]
        tau_grid_years = self.cfg.tau_grid_years
        m_grid = self.cfg.m_grid

        rho = self.cfg.leverage_corr
        z1 = self.rng.standard_normal(steps)
        z2 = self.rng.standard_normal(steps)
        skew_shock = rho*z1 + np.sqrt(1-rho**2)*z2

        reg = self.regime.state
        level_ar = self.cfg.level_by_regime[reg]
        skew_ar = -abs(self.cfg.skew_by_regime[reg])

        surfaces = np.zeros((steps+1, len(tau_grid_years), len(m_grid)))
        surfaces[0] = quadratic_skew_surface(m_grid, tau_grid_years, level_ar, skew_ar)

        for t in range(steps):
            if self.rng.random() < 0.25:
                reg = self.regime.step()
            level_target = self.cfg.level_by_regime[reg]
            skew_target  = -abs(self.cfg.skew_by_regime[reg])
            level_ar = 0.95*level_ar + 0.05*level_target + 0.02*skew_shock[t]
            skew_ar  = 0.95*skew_ar  + 0.05*skew_target  + 0.05*skew_shock[t]

            sigma_atm = np.sqrt(abs(level_ar))
            dW = z1[t]*np.sqrt(self.cfg.dt)
            S[t+1] = S[t] * np.exp((self.cfg.mu - 0.5*sigma_atm**2)*self.cfg.dt + sigma_atm*dW)
            F[t+1] = S[t+1]

            surfaces[t+1] = quadratic_skew_surface(m_grid, tau_grid_years, level_ar, skew_ar)

        K = S[0] * np.exp(m_log)
        return dict(S=S, F=F, surfaces=surfaces, K=K, tau_steps=tenor_steps)

    @staticmethod
    def from_yaml(d):
        annual_steps = int(d["annual_steps"])
        tau_days = np.array(d["surface_grid"]["tau_grid_days"], dtype=float)
        dt = float(d["dt"])
        return MarketSimulator(SimConfig(
            annual_steps=annual_steps,
            dt=dt,
            mu=float(d["spot"]["mu"]),
            s0=float(d["spot"]["s0"]),
            leverage_corr=float(d["spot"]["leverage_corr"]),
            m_grid=np.array(d["surface_grid"]["m_grid"], dtype=float),
            tau_grid_years=tau_days/252.0,
            trans_mat=np.array(d["regimes"]["transition"], dtype=float),
            level_by_regime=np.array(d["regimes"]["level_vol"], dtype=float),
            skew_by_regime=np.array(d["regimes"]["skew_vol"], dtype=float),
            seed=int(d["seed"]),
        ))
