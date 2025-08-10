import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sim.pricer import bs_price, interp_surface, bs_greeks
from hedging.costs import trade_cost

class HedgingDataset(Dataset):
    def __init__(self, simulator, episodes, steps, tenor_steps, m_log):
        self.sim = simulator
        self.N = episodes
        self.steps = steps
        self.tenor_steps = tenor_steps
        self.m_log = m_log
        
    def __len__(self): 
        return self.N
    
    def __getitem__(self, idx): 
        return self.sim.sample_episode(self.steps, self.tenor_steps, self.m_log)

def build_state_features(path, t, dt, m_grid, tau_grid, iv_embed, a_prev, inventory):
    S, surfaces, K, tau_steps = path["S"], path["surfaces"], path["K"], path["tau_steps"]
    tau_rem = max(1, tau_steps - t) * dt
    m_t = float(np.log(K / S[t]))
    flat = surfaces[t].reshape(-1)[None, :]
    z = iv_embed.transform(flat)[0]
    if t >= 5:
        rv = np.std(np.diff(np.log(S[t-5:t+1])))/np.sqrt(dt)
    else:
        rv = 0.0
        
    logS0 = np.log(S[0] + 1e-12)
    logSt = np.log(S[t] + 1e-12)
    s_feat = logSt - logS0

    feats = np.concatenate([z, [s_feat, m_t, tau_rem, rv, inventory, a_prev]]).astype(np.float32)
    return feats

def run_policy_epoch(model, iv_embed, dataloader, cfg, m_grid, tau_grid, device="cpu"):
    from sim.pricer import bs_greeks
    model.train()
    alpha      = float(cfg["training"]["alpha"])
    lambda_var = float(cfg["training"]["lambda_var"])
    lambda_tc  = float(cfg["training"]["lambda_tc"])
    lambda_resid = float(cfg["training"].get("lambda_resid", 0.0))
    lr         = float(cfg["training"]["lr"])
    B          = int(cfg["training"].get("batch_paths", 16))
    dt         = 1.0 / 252.0
    costs = cfg.get("costs", {"linear": 0.0, "proportional_bps": 0.0})
    lin = float(costs.get("linear", 0.0))
    pbs = float(costs.get("proportional_bps", 0.0)) * 1e-4
    deadzone = float(cfg.get("action", {}).get("deadzone", 0.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    pnls_epoch = []
    y_batch, tc_batch, resid_batch = [], [], []
    for ep_idx, path in enumerate(dataloader):
        steps = len(path["S"]) - 1
        pnl = torch.tensor(0.0, dtype=torch.float32, device=device)
        inventory = torch.tensor(0.0, dtype=torch.float32, device=device)
        a_prev_feat = 0.0
        actions_torch = []
        residuals_torch = []
        for t in range(steps):
            S = path["S"]; K = path["K"]; tau_steps = path["tau_steps"]
            tau_now  = max(1, tau_steps - t) * dt
            tau_next = max(0.0, tau_now - dt)
            m_now  = float(np.log(K / S[t]))
            m_next = float(np.log(K / S[t+1]))
            sig_now = interp_surface(m_grid, tau_grid, path["surfaces"][t],   m_now,  tau_now)
            sig_nxt = interp_surface(m_grid, tau_grid, path["surfaces"][t+1], m_next, tau_next)
            delta_val, _ = bs_greeks(S[t], K, tau_now, sig_now)
            delta_t = torch.tensor(float(delta_val), dtype=torch.float32, device=device)
            feats = build_state_features(path, t, dt, m_grid, tau_grid, iv_embed, a_prev_feat, float(inventory.detach().cpu().item()))
            x = torch.tensor(feats, dtype=torch.float32, device=device).unsqueeze(0)
            resid = model(x).squeeze(0)
            if deadzone > 0.0:
                resid = torch.where(torch.abs(resid) < deadzone, torch.zeros_like(resid), resid)
            a  = delta_t + resid
            da = a - inventory
            price_t = torch.tensor(float(path["F"][t]), dtype=torch.float32, device=device)
            pnl = pnl - (lin + pbs * torch.abs(da) * price_t)
            v_now = bs_price(S[t],   K, tau_now,  sig_now, call=True)
            v_nxt = bs_price(S[t+1], K, tau_next, sig_nxt, call=True)
            dV = v_nxt - v_now
            dF = float(path["F"][t+1] - path["F"][t])
            pnl = pnl + torch.tensor(dV, dtype=torch.float32, device=device) - a * torch.tensor(dF, dtype=torch.float32, device=device)
            inventory = a
            a_prev_feat = float(a.detach().cpu().item())
            actions_torch.append(a)
            residuals_torch.append(resid)
        payoff = max(0.0, float(path["S"][-1] - path["K"]))
        v0 = bs_price(
            path["S"][0], path["K"], path["tau_steps"]*dt,
            interp_surface(m_grid, tau_grid, path["surfaces"][0], float(np.log(path['K']/path['S'][0])), path['tau_steps']*dt),
            call=True
        )
        pnl = pnl + torch.tensor(payoff - v0, dtype=torch.float32, device=device)
        pnls_epoch.append(float(pnl.detach().cpu().item()))
        y_batch.append(pnl)
        if len(actions_torch) > 1:
            acts = torch.stack(actions_torch)
            tc_batch.append(torch.abs(acts[1:] - acts[:-1]).mean())
        else:
            tc_batch.append(torch.tensor(0.0, device=device))
        if len(residuals_torch) > 0:
            resid_batch.append(torch.stack(residuals_torch).abs().mean())
        else:
            resid_batch.append(torch.tensor(0.0, device=device))
        last = (ep_idx + 1 == len(dataloader))
        if len(y_batch) == B or last:
            Y = torch.stack(y_batch)
            pinball = torch.maximum(alpha*(-Y), (alpha-1)*(-Y)).mean()
            var_term = torch.var(Y, unbiased=False)
            tc_term  = torch.stack(tc_batch).mean()
            R = torch.stack(resid_batch).mean()
            loss = pinball + lambda_var * var_term + lambda_tc * tc_term + lambda_resid * R
            if torch.isfinite(loss):
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            y_batch.clear(); tc_batch.clear(); resid_batch.clear()
    return np.array(pnls_epoch, dtype=float)




def evaluate_policy(model, iv_embed, simulator, episodes, steps, tenor_steps, m_log, m_grid, tau_grid, costs, dt=1/252.0, device="cpu"):
    model.eval()
    pnls, turns = [], []
    with torch.no_grad():
        for _ in range(episodes):
            path = simulator.sample_episode(steps, tenor_steps, m_log)
            inventory = 0.0; a_prev = 0.0; pnl = 0.0; actions = []
            for t in range(steps):
                feats = build_state_features(path, t, dt, m_grid, tau_grid, iv_embed, a_prev, inventory)
                x = torch.tensor(feats, dtype=torch.float32, device=device).unsqueeze(0)
                a = model(x).squeeze(0).item()
                da = a - inventory
                price = path["F"][t]
                pnl -= (costs["linear"] + costs["proportional_bps"]*1e-4*abs(da)*price)
                inventory = a; a_prev = a; actions.append(a)
                S = path["S"]; K = path["K"]; tau_steps = path["tau_steps"]
                tau_now = max(1, tau_steps - t) * dt
                tau_next = max(0.0, tau_now - dt)
                m_now = float(np.log(K / S[t]))
                m_next = float(np.log(K / S[t+1]))
                sig_now = interp_surface(m_grid, tau_grid, path["surfaces"][t], m_now, tau_now)
                sig_nxt = interp_surface(m_grid, tau_grid, path["surfaces"][t+1], m_next, tau_next)
                v_now = bs_price(S[t], K, tau_now, sig_now, call=True)
                v_nxt = bs_price(S[t+1], K, tau_next, sig_nxt, call=True)
                pnl += (v_nxt - v_now) - inventory * (path["F"][t+1]-path["F"][t])
            payoff = max(0.0, path["S"][-1] - path["K"])
            v0 = bs_price(path["S"][0], path["K"], path["tau_steps"]*dt,
                          interp_surface(m_grid, tau_grid, path["surfaces"][0], float(np.log(path['K']/path['S'][0])), path['tau_steps']*dt),
                          call=True)
            pnl += payoff - v0
            pnls.append(pnl)
            diffs = np.abs(np.diff(np.array(actions))) if len(actions) > 1 else np.array([0.0])
            turns.append(diffs.mean())
            
    return np.array(pnls), float(np.mean(turns))
