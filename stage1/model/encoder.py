"""Transformer encoder over irregularly sampled observations (time encoding + magnitude + error)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimePositionalEncoding(nn.Module):

    def __init__(self, d_model: int, p_min: float = 0.002, p_max: float = 1000.0,
                 learn_freq: bool = False):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even (sin/cos halves)"
        wl = torch.logspace(math.log10(p_min), math.log10(p_max), d_model // 2,
                            dtype=torch.float64)
        omega = 2.0 * math.pi / wl
        self.learn_freq = learn_freq
        if learn_freq:
            self.log_omega = nn.Parameter(omega.log())
        else:
            self.register_buffer("omega", omega)

    def frequencies(self) -> torch.Tensor:
        return self.log_omega.exp() if self.learn_freq else self.omega

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        a = t.to(torch.float64).unsqueeze(-1) * self.frequencies()
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1).to(torch.float32)


class InputEmbedding(nn.Module):

    def __init__(self, d_model: int, p_min: float, p_max: float, use_err: bool = False,
                 pe_proj: bool = False, pe_learn_freq: bool = False):
        super().__init__()
        self.pe = TimePositionalEncoding(d_model, p_min, p_max, learn_freq=pe_learn_freq)
        self.pe_proj = _identity_linear(d_model) if pe_proj else None
        self.mag_proj = nn.Linear(1, d_model, bias=False)
        self.err_proj = nn.Linear(1, d_model, bias=False) if use_err else None
        if self.err_proj is not None:
            nn.init.zeros_(self.err_proj.weight)
        self.mask_token = nn.Parameter(torch.zeros(d_model))

    def forward(self, t, mag, err=None, hard_mask=None):
        x = self.mag_proj(mag.unsqueeze(-1))
        if hard_mask is not None:
            x = torch.where(hard_mask.unsqueeze(-1),
                            self.mask_token.expand_as(x), x)
        if self.err_proj is not None and err is not None:
            x = x + self.err_proj(err.clamp_min(1e-3).log().unsqueeze(-1))
        pe = self.pe(t)
        if self.pe_proj is not None:
            pe = _fp32_linear(self.pe_proj, pe)
        return pe + x


def _identity_linear(d: int) -> nn.Linear:
    lin = nn.Linear(d, d, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.eye(d))
    return lin


def _fp32_linear(lin: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    with torch.autocast(x.device.type, enabled=False):
        return lin(x.float())


OBS_FUSIONS = ("add",)


class PackedOutputs:

    def __init__(self, stack, keep, seg, nv):
        self.stack, self.keep, self.seg, self.nv = stack, keep, seg, nv
        self.B, self.L = keep.shape

    def __len__(self):
        return self.stack.shape[0]

    def unpack(self, rows):
        full = rows.new_zeros(self.B, self.L, rows.shape[-1])
        full[self.keep] = rows
        return full

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self.unpack(r) for r in self.stack[i]]
        return self.unpack(self.stack[i])

    def __iter__(self):
        return (self.unpack(r) for r in self.stack)

    def means(self):
        M, N, d = self.stack.shape
        acc = self.stack.new_zeros(M, self.B, d)
        acc.index_add_(1, self.seg, self.stack)
        return (acc / self.nv.to(acc.dtype).clamp_min(1.0).view(1, -1, 1)).transpose(0, 1)


class DeltaTBias(nn.Module):

    def __init__(self, n_heads: int, n_freqs: int, spread_init: bool = True,
                 block_idx: int = 0, n_blocks: int = 1):
        super().__init__()
        self.a = nn.Parameter(torch.randn(n_heads, n_freqs) * 0.02)
        self.b = nn.Parameter(torch.randn(n_heads, n_freqs) * 0.02)
        if spread_init:
            with torch.no_grad():
                total = n_blocks * n_heads
                k = torch.arange(n_freqs, dtype=torch.float32)
                for h in range(n_heads):
                    slot = block_idx * n_heads + h
                    ctr = (slot + 0.5) / total * (n_freqs - 1)
                    band = torch.exp(-0.5 * ((k - ctr) / max(1.0, n_freqs / total / 2)) ** 2)
                    self.a[h] += 0.25 * band
                    self.b[h] *= 0.1

    def forward(self, cs):
        c, s = cs
        a, b = self.a.unsqueeze(1), self.b.unsqueeze(1)
        q = torch.cat([c.unsqueeze(1) * a + s.unsqueeze(1) * b,
                       s.unsqueeze(1) * a - c.unsqueeze(1) * b], dim=-1)
        k = torch.cat([c, s], dim=-1).unsqueeze(1)
        return q @ k.transpose(-1, -2)


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh, self.p = n_heads, d_model // n_heads, dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x, key_padding_mask=None, bias=None):
        B, L, D = x.shape
        q, k, v = (self.qkv(x).view(B, L, 3, self.h, self.dh)
                   .permute(2, 0, 3, 1, 4).unbind(0))
        if bias is not None:
            attn_mask = bias
            if key_padding_mask is not None:
                attn_mask = attn_mask.masked_fill(
                    key_padding_mask.view(B, 1, 1, L), float("-inf"))
        elif key_padding_mask is not None:
            attn_mask = ~key_padding_mask.view(B, 1, 1, L)
        else:
            attn_mask = None
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.p if self.training else 0.0)
        return self.proj(o.transpose(1, 2).reshape(B, L, D))

    def forward_packed(self, xp, offsets):
        N, D = xp.shape
        q, k, v = self.qkv(xp).view(N, 3, self.h, self.dh).unbind(1)
        qn, kn, vn = (torch.nested.nested_tensor_from_jagged(z, offsets).transpose(1, 2)
                      for z in (q, k, v))
        o = F.scaled_dot_product_attention(
            qn, kn, vn, dropout_p=self.p if self.training else 0.0)
        return self.proj(o.transpose(1, 2).values().reshape(N, D))


class AttentionBlock(nn.Module):

    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int, dropout: float,
                 dt_bias_freqs: int = 0, spread_init: bool = True,
                 block_idx: int = 0, n_blocks: int = 1):
        super().__init__()
        self.n_heads = n_heads
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.dt_bias = (DeltaTBias(n_heads, dt_bias_freqs, spread_init,
                                   block_idx, n_blocks) if dt_bias_freqs else None)
        self.drop1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden), nn.Tanh(), nn.Linear(ffn_hidden, d_model))
        self.drop2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, key_padding_mask=None, cs=None):
        bias = self.dt_bias(cs) if self.dt_bias is not None else None
        z = self.attn(x, key_padding_mask=key_padding_mask, bias=bias)
        x = self.norm1(x + self.drop1(z))
        return self.norm2(x + self.drop2(self.ffn(x)))

    def forward_packed(self, xp, offsets):
        z = self.attn.forward_packed(xp, offsets)
        xp = self.norm1(xp + self.drop1(z))
        return self.norm2(xp + self.drop2(self.ffn(xp)))


class Encoder(nn.Module):
    def __init__(self, d_model=256, n_blocks=6, n_heads=8, ffn_hidden=1024,
                 dropout=0.1, pe_p_min=0.002, pe_p_max=1000.0,
                 dt_bias=False, dt_bias_freqs=64, spread_init=True,
                 use_err=False, grad_ckpt=False,
                 obs_fusion="add", pe_proj=False, pe_learn_freq=False,
                 packed=True):
        super().__init__()
        self.packed = bool(packed)
        if obs_fusion not in OBS_FUSIONS:
            raise ValueError(f"obs_fusion must be one of {OBS_FUSIONS}, got {obs_fusion!r}")
        self.obs_fusion = obs_fusion
        self.embed = InputEmbedding(d_model, pe_p_min, pe_p_max, use_err=use_err,
                                    pe_proj=pe_proj, pe_learn_freq=pe_learn_freq)
        k = dt_bias_freqs if dt_bias else 0
        self.blocks = nn.ModuleList([
            AttentionBlock(d_model, n_heads, ffn_hidden, dropout, dt_bias_freqs=k,
                           spread_init=spread_init, block_idx=i, n_blocks=n_blocks)
            for i in range(n_blocks)])
        self.d_model, self.n_blocks, self.use_dt_bias = d_model, n_blocks, dt_bias
        self.grad_ckpt = grad_ckpt
        if dt_bias:
            wl = torch.logspace(math.log10(pe_p_min), math.log10(pe_p_max), k,
                                dtype=torch.float64)
            self.register_buffer("dt_omega", 2.0 * math.pi / wl)

    def forward(self, t, mag, err=None, hard_mask=None, pad_mask=None):
        x = self.embed(t, mag, err, hard_mask)
        kpm = pad_mask
        if hard_mask is not None:
            kpm = hard_mask if kpm is None else (kpm | hard_mask)
        cs = None
        if self.use_dt_bias:
            a = t.to(torch.float64).unsqueeze(-1) * self.dt_omega
            cs = (torch.cos(a).float(), torch.sin(a).float())
        if (self.packed and pad_mask is not None and hard_mask is None
                and cs is None and x.is_cuda and x.dtype != torch.float64):
            return self._forward_packed(x, pad_mask)
        outs = [x]
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    blk, x, kpm, cs, use_reentrant=False)
            else:
                x = blk(x, key_padding_mask=kpm, cs=cs)
            outs.append(x)
        return outs

    def _forward_packed(self, x, pad_mask):
        B, L, d = x.shape
        keep = ~pad_mask
        nv = keep.sum(1)
        offsets = torch.cat([nv.new_zeros(1), nv.cumsum(0)])
        seg = torch.repeat_interleave(torch.arange(B, device=x.device), nv)
        xp = x[keep]
        outs = [xp]
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                xp = torch.utils.checkpoint.checkpoint(
                    blk.forward_packed, xp, offsets, use_reentrant=False)
            else:
                xp = blk.forward_packed(xp, offsets)
            outs.append(xp)
        return PackedOutputs(torch.stack([o.float() for o in outs]), keep, seg, nv)
