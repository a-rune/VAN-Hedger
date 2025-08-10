import yaml, numpy as np, torch
from sim.generator import MarketSimulator
from models.iv_embed import PCAEmbed
from models.policy_mlp import PolicyMLP
from hedging.engine import evaluate_policy

def main():
    with open("configs/market.yaml","r") as f:
        market = yaml.safe_load(f)
    with open("configs/model_pca.yaml","r") as f:
        modelcfg = yaml.safe_load(f)
    sim = MarketSimulator.from_yaml(market)
    steps = modelcfg["training"]["steps_per_episode"]
    tenor_steps = modelcfg["option"]["tenor_days"]
    m_log = modelcfg["option"]["moneyness_log"]
    costs = market["costs"]
    m_grid = market["surface_grid"]["m_grid"]
    tau_grid = [x/252.0 for x in market["surface_grid"]["tau_grid_days"]]
    data = np.load("artifacts/pca.npz")
    
    class PCAWrap:
        pass
    
    pca = PCAWrap()
    pca.mean_ = data["mean"]
    pca.components_ = data["comps"]
    
    def transform(X): 
        return (X - pca.mean_) @ pca.components_.T
    
    pca.transform = transform
    model = PolicyMLP(
        input_dim=modelcfg["iv_embed"]["n_components"] + 6,
        hidden_sizes=tuple(modelcfg["policy"]["hidden_sizes"]),
        dropout=modelcfg["policy"].get("dropout", 0.0),
        layernorm=modelcfg["policy"].get("layernorm", True),
        amax=modelcfg["action"]["amax"],
    )
    
    model.load_state_dict(torch.load("artifacts/policy.pt", map_location="cpu"))
    pnls, turns = evaluate_policy(model, pca, sim, episodes=64, steps=steps, tenor_steps=tenor_steps, m_log=m_log,
                                  m_grid=m_grid, tau_grid=tau_grid, costs=costs)
    print("Policy: CVaR5%%=%.4f, Std=%.4f, Turnover=%.4f" % (np.quantile(pnls,0.05), np.std(pnls), turns))

if __name__ == "__main__":
    main()
