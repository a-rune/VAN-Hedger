import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sim.pricer import bs_price, interp_surface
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
    feats = np.concatenate([z, [S[t], m_t, tau_rem, rv, inventory, a_prev]]).astype(np.float32)
    return feats

def run_policy_epoch(model, iv_embed, dataloader, cfg, m_grid, tau_grid, device="cpu"):

    model.train()
    alpha = float(cfg["training"]["alpha"])
    lambda_var = float(cfg["training"]["lambda_var"])
    lambda_tc  = float(cfg["training"]["lambda_tc"])
    dt = 1.0/252.0
    costs = cfg.get("costs", {"linear": 0.0, "proportional_bps": 0.0})
    lin = float(costs.get("linear", 0.0))
    pbs = float(costs.get("proportional_bps", 0.0)) * 1e-4

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]))
    pnls_epoch = []

    for ep_idx, path in enumerate(dataloader):
        steps = len(path["S"]) - 1

        pnl = torch.tensor(0.0, dtype=torch.float32, device=device)
        inventory = torch.tensor(0.0, dtype=torch.float32, device=device)

        a_prev_feat = 0.0

        actions_torch = []
        prices = path["F"]

        for t in range(steps):
            feats = build_state_features(path, t, dt, m_grid, tau_grid, iv_embed, a_prev_feat, float(inventory.detach().cpu().item()))
            x = torch.tensor(feats, dtype=torch.float32, device=device).unsqueeze(0)

            a = model(x).squeeze(0)
            da = a - inventory

            price_t = torch.tensor(float(prices[t]), dtype=torch.float32, device=device)
            pnl = pnl - (lin + pbs * torch.abs(da) * price_t)

            S = path["S"]; K = path["K"]; tau_steps = path["tau_steps"]
            tau_now = max(1, tau_steps - t) * dt
            tau_next = max(0.0, tau_now - dt)
            m_now = float(np.log(K / S[t]))
            m_next = float(np.log(K / S[t+1]))
            sig_now = interp_surface(m_grid, tau_grid, path["surfaces"][t],   m_now,  tau_now)
            sig_nxt = interp_surface(m_grid, tau_grid, path["surfaces"][t+1], m_next, tau_next)
            v_now = bs_price(S[t],   K, tau_now,  sig_now, call=True)
            v_nxt = bs_price(S[t+1], K, tau_next, sig_nxt, call=True)
            dV = v_nxt - v_now
            dF = float(path["F"][t+1] - path["F"][t])

            pnl = pnl + torch.tensor(dV, dtype=torch.float32, device=device) - inventory * torch.tensor(dF, dtype=torch.float32, device=device)

            inventory = a

            a_prev_feat = float(a.detach().cpu().item())
            actions_torch.append(a)

        payoff = max(0.0, float(path["S"][-1] - path["K"]))
        v0 = bs_price(path["S"][0], path["K"], path["tau_steps"]*dt,
                      interp_surface(m_grid, tau_grid, path["surfaces"][0], float(np.log(path['K']/path['S'][0])), path['tau_steps']*dt),
                      call=True)
        pnl = pnl + torch.tensor(payoff - v0, dtype=torch.float32, device=device)

        pnls_epoch.append(float(pnl.detach().cpu().item()))

        y = pnl.view(1)
        q = alpha
        pinball = torch.maximum(q*(-y), (q-1)*(-y)).mean()
        var_term = torch.var(y, unbiased = False)
        loss = pinball + lambda_var * var_term

        if not torch.isfinite(loss):
            optimizer.zero_grad()
            continue

        if len(actions_torch) > 1:
            acts = torch.stack(actions_torch)
            diffs = torch.abs(acts[1:] - acts[:-1]).mean()
            loss = loss + lambda_tc * diffs

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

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
