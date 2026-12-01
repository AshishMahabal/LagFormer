from __future__ import annotations

import torch


def balance_weights(y, lo, hi, n_bins=64, alpha=0.5):
    if alpha <= 0:
        return None
    b = ((y - lo) / (hi - lo) * n_bins).long().clamp(0, n_bins - 1)
    cnt = torch.bincount(b, minlength=n_bins).float().clamp_min(1.0)
    w = cnt[b].pow(-alpha)
    return w / w.sum()


def train_prior(y, lo, hi, n_bins, sigma_bins=2.0):
    import math
    edges = torch.linspace(lo, hi, n_bins + 1, device=y.device)
    sigma = sigma_bins * (hi - lo) / n_bins
    cdf = torch.erf((edges.view(1, -1) - y.view(-1, 1)) / (sigma * math.sqrt(2.0)))
    p = (cdf[:, 1:] - cdf[:, :-1]) * 0.5
    p = p / p.sum(1, keepdim=True).clamp_min(1e-8)
    return p.mean(0).clamp_min(1e-12).log()


def logit_adjust(logits, log_prior, tau):
    return logits if tau == 0.0 else logits + tau * log_prior.view(1, -1)
