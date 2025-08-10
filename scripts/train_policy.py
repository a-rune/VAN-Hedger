import yaml, numpy as np, torch
from torch.utils.data import DataLoader
from pathlib import Path
from sim.generator import MarketSimulator
from hedging.engine import HedgingDataset, run_policy_epoch, evaluate_policy
from models.iv_embed import PCAEmbed
from models.policy_mlp import PolicyMLP

def main():
    with open("configs/market.yaml","r") as f:
        market = yaml.safe_load(f)
        
    with open("configs/model_pca.yaml","r") as f:
        modelcfg = yaml.safe_load(f)
    
    modelcfg["costs"] = market["costs"]
    sim = MarketSimulator.from_yaml(market)
    steps = modelcfg["training"]["steps_per_episode"]
    tenor_steps = modelcfg["option"]["tenor_days"]
    m_log = modelcfg["option"]["moneyness_log"]
    costs = market["costs"]
    m_grid = market["surface_grid"]["m_grid"]
    tau_grid = [x/252.0 for x in market["surface_grid"]["tau_grid_days"]]
    pool = []
    
    for _ in range(64):
        path = sim.sample_episode(steps, tenor_steps, m_log)
        for t in range(0, steps+1, 5):
            pool.append(path["surfaces"][t].reshape(-1))
            
    X = np.stack(pool, axis=0)
    pca = PCAEmbed(modelcfg["iv_embed"]["n_components"])
    pca.fit(X)
    Path("artifacts").mkdir(exist_ok=True, parents=True)
    pca.save("artifacts/pca.npz")
    input_dim = modelcfg["iv_embed"]["n_components"] + 6
    resid_max = float(modelcfg["action"].get("resid_max", 1.0))
    model = PolicyMLP(
        input_dim=input_dim,
        hidden_sizes=tuple(modelcfg["policy"]["hidden_sizes"]),
        dropout=modelcfg["policy"].get("dropout", 0.0),
        layernorm=modelcfg["policy"].get("layernorm", True),
        amax=resid_max,
    )
    
    ds = HedgingDataset(sim, episodes=modelcfg["training"]["episodes_per_epoch"],
                        steps=steps, tenor_steps=tenor_steps, m_log=m_log)
    
    loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=lambda batch: batch[0])
        
    for epoch in range(modelcfg["training"]["epochs"]):
        pnls = run_policy_epoch(model, pca, loader, modelcfg, m_grid, tau_grid)
        print(f"Epoch {epoch+1}: mean PnL={np.mean(pnls):.4f}, CVaR5%={np.quantile(pnls,0.05):.4f}, Std={np.std(pnls):.4f}")
    
    torch.save(model.state_dict(), "artifacts/policy.pt")
    
    pnls, turns = evaluate_policy(model, pca, sim, episodes=modelcfg["training"]["val_episodes"],
                                  steps=steps, tenor_steps=tenor_steps, m_log=m_log,
                                  m_grid=m_grid, tau_grid=tau_grid, costs=costs)
    
    print("Eval: CVaR5%%=%.4f, Std=%.4f, Turnover=%.4f" % (np.quantile(pnls,0.05), np.std(pnls), turns))

if __name__ == "__main__":
    main()
