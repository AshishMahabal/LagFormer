from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from model.lag_fused import lag_pair_stats as _fused_pair_stats
except Exception:
    _fused_pair_stats = None

BIG = 1.0e12


class LagCorrelogram(nn.Module):

    def __init__(self, d_model: int, n_channels: int, lo: float, bin_width: float,
                 n_lag: int, chunk: int = 32, kappa: float = 4.0,
                 fused: bool = True):
        super().__init__()
        assert n_channels >= 1
        self.C, self.n_lag, self.chunk = n_channels, n_lag, chunk
        self.kappa = kappa
        self.fused = bool(fused)
        self.proj = nn.Linear(d_model, n_channels - 1) if n_channels > 1 else None
        e = lo + bin_width * torch.arange(n_lag + 1, dtype=torch.float64)
        self.register_buffer("edges", torch.pow(10.0, e))
        self.n_out = n_channels + 3

    def _chunk(self, za, qa, Z, Q, V, t_s, ta, edges):
        B, A, C = za.shape
        m = edges.numel()
        with torch.no_grad():
            bt = (ta.unsqueeze(-1) + edges.view(1, 1, -1)).reshape(B, A * m)
            i = torch.searchsorted(t_s, bt).clamp_(0, t_s.shape[1])
        G = Z.gather(1, i.unsqueeze(-1).expand(B, A * m, C)).view(B, A, m, C)
        N = V.gather(1, i).view(B, A, m)
        Qc = Q.gather(1, i).view(B, A, m)
        dG = G[:, :, 1:] - G[:, :, :-1]
        dN = N[:, :, 1:] - N[:, :, :-1]
        dQ = Qc[:, :, 1:] - Qc[:, :, :-1]

        corr = torch.einsum("bac,bakc->bkc", za, dG)
        cnt = dN.sum(1)
        disp = (torch.einsum("ba,bak->bk", qa, dN) + dQ.sum(1) - 2.0 * corr.sum(-1))
        return corr, disp, cnt

    def _reference_stats(self, z, q, v, t_s, nv):
        B, L, _ = z.shape
        A = max(int(nv.max().item()), 1)
        va = v[:, :A]
        za = z[:, :A] * va.unsqueeze(-1)
        qa = q[:, :A] * va
        ta = t_s[:, :A]

        zero_c = z.new_zeros(B, 1, self.C)
        zero_1 = z.new_zeros(B, 1)
        Z = torch.cat([zero_c, z.cumsum(1)], dim=1)
        Q = torch.cat([zero_1, q.cumsum(1)], dim=1)
        V = torch.cat([zero_1, v.cumsum(1)], dim=1)

        cs, ds, ns = [], [], []
        for i0 in range(0, self.n_lag, self.chunk):
            i1 = min(i0 + self.chunk, self.n_lag)
            a, b, c = checkpoint(self._chunk, za, qa, Z, Q, V, t_s, ta,
                                 self.edges[i0:i1 + 1], use_reentrant=False)
            cs.append(a); ds.append(b); ns.append(c)
        return torch.cat(cs, 1), torch.cat(ds, 1), torch.cat(ns, 1)

    def forward(self, z_tok, t, valid, mag):
        with torch.autocast(z_tok.device.type, enabled=False):
            if z_tok.dtype not in (torch.float32, torch.float64):
                z_tok = z_tok.float()
            return self._forward(z_tok, t, valid.to(z_tok.dtype), mag.float())

    def _forward(self, z_tok, t, valid, mag):
        B, L, _ = z_tok.shape
        z = (mag.unsqueeze(-1) if self.proj is None
             else torch.cat([mag.unsqueeze(-1), self.proj(z_tok)], dim=-1))

        t_eff = torch.where(valid > 0, t, torch.full_like(t, BIG))
        t_s, order = torch.sort(t_eff, dim=1)
        z = z.gather(1, order.unsqueeze(-1).expand_as(z))
        v = valid.gather(1, order)

        n = v.sum(1).clamp_min(1.0)
        z = z - (z * v.unsqueeze(-1)).sum(1, keepdim=True) / n.view(-1, 1, 1)
        z = z * v.unsqueeze(-1)
        q = (z ** 2).sum(-1)
        scale = (q.sum(1) / n).clamp_min(1e-8)

        nv = v.sum(1, keepdim=True)
        if self.fused and _fused_pair_stats is not None and z.is_cuda:
            corr, disp, cnt = _fused_pair_stats(z, q, v, t_s, self.edges)
        else:
            corr, disp, cnt = self._reference_stats(z, q, v, t_s, nv)

        k0 = self.kappa
        den = (cnt + k0) * scale.view(-1, 1)
        rho = corr / den.unsqueeze(-1)
        dsp = (disp + 2.0 * k0 * scale.view(-1, 1)) / (2.0 * den)
        win = torch.log1p(cnt) / torch.log1p(nv)
        return torch.cat([rho.transpose(1, 2), rho.sum(-1).unsqueeze(1),
                          dsp.unsqueeze(1), win.unsqueeze(1)], dim=1)


class HarmonicComb(nn.Module):

    def __init__(self, in_ch: int, out_ch: int, bin_width: float, n_bins: int,
                 n_harm: int = 24, refine: int = 1,
                 cnn_width: int = 0, cnn_layers: int = 3, cnn_kp: int = 1):
        super().__init__()
        lbw = bin_width / refine
        offs = [int(round(math.log10(k) / lbw)) for k in range(1, n_harm + 1)]
        self.offs, self.n_bins, self.r = offs, n_bins, refine
        self.need = refine * n_bins + max(offs)
        self.norm = nn.GroupNorm(1, in_ch)
        self.cnn = (HarmonicMapCNN(in_ch, n_harm, cnn_width, cnn_layers, cnn_kp)
                    if cnn_width > 0 else None)
        flat = (cnn_width if self.cnn is not None else in_ch) * n_harm
        self.mix = nn.Conv1d(flat, out_ch, 1)

    def forward(self, x):
        assert x.shape[-1] >= self.need, f"lag axis {x.shape[-1]} < {self.need}"
        x = self.norm(x)
        n, r = self.n_bins, self.r
        teeth = [x[..., o:o + r * n:r] for o in self.offs]
        if self.cnn is None:
            return self.mix(torch.cat(teeth, dim=1))
        m = torch.stack(teeth, dim=2)
        h = self.cnn.run(m)
        return self.mix(h.flatten(1, 2))


class _ChannelLN(nn.Module):

    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, width, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, width, 1, 1))
        self.eps = eps

    def forward(self, h):
        mu = h.mean(1, keepdim=True)
        var = h.var(1, unbiased=False, keepdim=True)
        return (h - mu) * torch.rsqrt(var + self.eps) * self.w + self.b


def _map_cnn_impl(cnn, m):
    h = cnn.stem(m) + cnn.pos
    for blk in cnn.blocks:
        h = h + blk(h)
    return h


_map_cnn_compiled = None


class HarmonicMapCNN(nn.Module):

    def __init__(self, in_ch: int, n_harm: int, width: int = 32, layers: int = 3,
                 kp: int = 1, compile: bool = True):
        super().__init__()
        assert kp % 2 == 1, "period-axis kernel must be odd"
        self.kp, self.compile = kp, compile
        self.stem = nn.Sequential(nn.Conv2d(in_ch, width, 1),
                                  _ChannelLN(width), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, width, n_harm, 1))
        self.blocks = nn.ModuleList()
        for i in range(layers):
            d = 2 ** i
            self.blocks.append(nn.Sequential(
                nn.Conv2d(width, width, (3, kp), padding=(d, kp // 2), dilation=(d, 1)),
                _ChannelLN(width), nn.GELU(),
                nn.Conv2d(width, width, 1)))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, m):
        global _map_cnn_compiled
        if not self.compile:
            return _map_cnn_impl(self, m)
        if _map_cnn_compiled is None:
            _map_cnn_compiled = torch.compile(_map_cnn_impl, dynamic=False)
        return _map_cnn_compiled(self, m)

    def run(self, m, chunk: int = 128):
        P = m.shape[-1]
        if not (self.training and torch.is_grad_enabled()) or P <= chunk:
            return self.forward(m)
        halo = len(self.blocks) * (self.kp // 2)
        outs = []
        for a in range(0, P, chunk):
            b = min(a + chunk, P)
            lo, hi = max(a - halo, 0), min(b + halo, P)
            h = checkpoint(self.forward, m[..., lo:hi], use_reentrant=False)
            outs.append(h[..., a - lo:a - lo + (b - a)])
        return torch.cat(outs, dim=-1)
