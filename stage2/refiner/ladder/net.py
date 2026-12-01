"""Transformer mapping lag tokens to a Gaussian mixture over the in-band frequency offset."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LagEncoder(nn.Module):

    def __init__(
        self,
        in_dim: int,
        n_global: int,
        n_comp: int,
        d_model: int = 192,
        depth: int = 4,
        heads: int = 6,
        ff_mult: int = 4,
        dropout: float = 0.1,
        n_pos: int = 8,
    ) -> None:
        super().__init__()
        self.n_comp = n_comp
        self.n_pos = n_pos
        self.embed = nn.Sequential(
            nn.Linear(in_dim + 2 * n_pos, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        self.gembed = nn.Sequential(
            nn.Linear(n_global, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.query = nn.Parameter(torch.randn(1, n_comp, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, d_model * ff_mult, dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(d_model)

    def _pos(self, nu: torch.Tensor) -> torch.Tensor:
        k = torch.arange(self.n_pos, device=nu.device, dtype=nu.dtype)
        a = nu.unsqueeze(-1) * (2.0 ** k) * math.pi
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        N, D, _ = x.shape
        nu = x[:, :, -3]
        h = self.embed(torch.cat([x, self._pos(nu)], dim=-1))
        gtok = self.gembed(g).unsqueeze(1)
        q = self.query.expand(N, -1, -1) + gtok
        seq = torch.cat([gtok, q, h], dim=1)
        pad = torch.cat([
            torch.zeros(N, 1 + self.n_comp, dtype=torch.bool, device=x.device),
            ~mask], dim=1)
        out = self.enc(seq, src_key_padding_mask=pad)
        return self.norm(out[:, :1 + self.n_comp])


class LagMixture(nn.Module):

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.enc = LagEncoder(
            cfg.in_dim, cfg.n_global, cfg.n_comp, cfg.d_model, cfg.depth,
            cfg.heads, cfg.ff_mult, cfg.dropout)
        self.head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.d_model, 3))
        self.contains = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.d_model, 1))
        spread = torch.linspace(-1.0, 1.0, cfg.n_comp).clamp(-0.99, 0.99)
        self.query_bias = nn.Parameter(torch.atanh(spread))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, g: torch.Tensor):
        h = self.enc(x, mask, g)
        gtok, q = h[:, 0], h[:, 1:]
        out = self.head(q)
        logit = out[:, :, 0]
        xk = torch.tanh(out[:, :, 1] + self.query_bias[None, :])
        sig = self.cfg.sigma_min + nn.functional.softplus(out[:, :, 2] - 2.0)
        return logit, xk, sig.clamp(max=2.0), self.contains(gtok).squeeze(-1)
