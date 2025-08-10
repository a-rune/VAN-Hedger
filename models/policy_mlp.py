import torch
import torch.nn as nn

class PolicyMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes=(256,256), dropout=0.0, layernorm=True, amax=5.0):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden_sizes:
            layers += [nn.Linear(last, h), nn.GELU()]
            if layernorm:
                layers += [nn.LayerNorm(h)]
            if dropout > 1e-6:
                layers += [nn.Dropout(dropout)]
            last = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(last, 1)
        self.tanh = nn.Tanh()
        self.amax = float(amax)

    def forward(self, x):
        h = self.backbone(x)
        a = self.tanh(self.head(h)) * self.amax
        return a.squeeze(-1)
