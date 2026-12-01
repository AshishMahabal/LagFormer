from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GammaPool(nn.Module):

    def __init__(self, n_outputs: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(n_outputs))

    def forward(self, outs, valid):
        g = torch.softmax(self.gamma, dim=0)
        if hasattr(outs, "means"):
            pooled = outs.means()
        else:
            w = valid.unsqueeze(-1)
            denom = w.sum(dim=1).clamp_min(1.0)
            pooled = torch.stack([(z * w).sum(dim=1) / denom for z in outs], dim=1)
        return (pooled * g.view(1, -1, 1).to(pooled.dtype)).sum(dim=1)

    def weights(self, outs, valid):
        g = torch.softmax(self.gamma, dim=0)
        if hasattr(outs, "stack"):
            return outs.unpack(torch.tensordot(g.to(outs.stack.dtype), outs.stack, dims=1))
        return sum(g[i] * z for i, z in enumerate(outs))


class GlobalBias(nn.Module):

    def __init__(self, d_model: int, n_bins: int, hidden: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model + 1, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_bins))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, pooled, logamp=None):
        if logamp is None:
            logamp = pooled.new_zeros(pooled.shape[0])
        return self.net(torch.cat(
            [pooled, logamp.view(-1, 1).to(pooled.dtype)], dim=1))


class HLGauss(nn.Module):

    def __init__(self, lo, hi, n_bins, sigma_bins=2.0, win=8):
        super().__init__()
        edges = torch.linspace(lo, hi, n_bins + 1)
        self.register_buffer("edges", edges)
        self.register_buffer("centers", 0.5 * (edges[1:] + edges[:-1]))
        self.sigma = sigma_bins * (hi - lo) / n_bins
        self.n_bins, self.win = n_bins, win

    def soft_target(self, y):
        e = self.edges.view(1, -1)
        cdf = torch.erf((e - y.view(-1, 1)) / (self.sigma * math.sqrt(2.0)))
        p = (cdf[:, 1:] - cdf[:, :-1]) * 0.5
        return p / p.sum(dim=1, keepdim=True).clamp_min(1e-8)

    def loss(self, logits, y):
        p = self.soft_target(y)
        return -(p * torch.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()

    def _window_logprob(self, lsm, y, half):
        lo, hi = float(self.edges[0]), float(self.edges[-1])
        k = torch.bucketize(y, self.edges) - 1
        inside = (y > lo) & (y < hi)
        k = k.clamp(0, self.n_bins - 1)
        off = torch.arange(-half, half + 1, device=lsm.device).view(1, -1)
        idx = (k.view(-1, 1) + off).clamp(0, self.n_bins - 1)
        return torch.logsumexp(torch.gather(lsm, 1, idx), dim=1), inside

    def harmonic_loss(self, logits, y, ratios=(0.5, 2.0, 1 / 3, 3.0),
                      margin=1.0, half=None):
        if half is None:
            half = max(1, int(round(2.0 * self.sigma * self.n_bins /
                                    (float(self.edges[-1]) - float(self.edges[0])))))
        lsm = torch.log_softmax(logits.float(), dim=1)
        l_true, ok_true = self._window_logprob(lsm, y, half)
        tot = logits.new_zeros(())
        n = 0
        for r in ratios:
            l_h, ok = self._window_logprob(lsm, y + math.log10(r), half)
            m = ok & ok_true
            if not bool(m.any()):
                continue
            tot = tot + F.relu(margin + l_h[m] - l_true[m]).mean()
            n += 1
        return tot / max(n, 1)

    @torch.no_grad()
    def predict(self, logits, mode="local"):
        logits = logits.float()
        p = torch.softmax(logits, dim=1)
        if mode == "mean":
            return (p * self.centers.view(1, -1)).sum(dim=1)
        k = logits.argmax(dim=1)
        idx = (k.view(-1, 1) + torch.arange(-self.win, self.win + 1,
                                           device=logits.device).view(1, -1))
        idx = idx.clamp(0, self.n_bins - 1)
        pw = torch.gather(p, 1, idx)
        cw = self.centers[idx]
        return (pw * cw).sum(1) / pw.sum(1).clamp_min(1e-8)
