import torch


def quantile_loss(y, q=0.05):
    u = -y
    e = u
    return torch.mean(torch.maximum(q*e, (q-1)*e))
