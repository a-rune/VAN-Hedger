import numpy as np
import torch
import torch.nn as nn

class PCAEmbed:
    def __init__(self, n_components: int):
        self.n = n_components
        self.mean_ = None
        self.components_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0, keepdims=True)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:self.n]

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        Xc = X - self.mean_
        return Xc @ self.components_.T

    def save(self, path):
        np.savez(path, mean=self.mean_, comps=self.components_)

class SmallCNN(nn.Module):
    def __init__(self, in_channels=1, channels=8, kernel_size=3):
        super().__init__()
        pad = kernel_size//2
        self.conv = nn.Conv2d(in_channels, channels, kernel_size=kernel_size, padding=pad)
        self.act = nn.GELU()
        self.pool = nn.AdaptiveMaxPool2d((4, 4))
        self.flat = nn.Flatten()

    def forward(self, x):
        h = self.conv(x)
        h = self.act(h)
        h = self.pool(h)
        return self.flat(h)
