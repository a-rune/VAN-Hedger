import numpy as np

class MarkovRegime:
    def __init__(self, transition: np.ndarray, seed: int = 0, start_state: int = 0):
        self.P = np.array(transition, dtype=float)
        assert self.P.shape[0] == self.P.shape[1]
        self.n = self.P.shape[0]
        self.rng = np.random.default_rng(seed)
        self.state = start_state

    def step(self):
        self.state = self.rng.choice(self.n, p=self.P[self.state])
        return self.state
