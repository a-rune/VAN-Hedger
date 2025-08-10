import yaml
from sim.generator import MarketSimulator
def test_shapes():
    d = yaml.safe_load(open("configs/market.yaml"))
    sim = MarketSimulator.from_yaml(d)
    path = sim.sample_episode(steps=10, tenor_steps=10, m_log=0.0)
    assert path["S"].shape == (11,)
    assert path["surfaces"].ndim == 3
