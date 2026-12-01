"""Stellingwerf theta of a fold, averaged over every bin alignment (lower = tighter fold).

theta_all_nbins: for each of N phase bins the variance is pooled over all
1440/N bin origins (1440 fine phase cells, a quarter degree each), so the value
does not depend on where the bins start. theta_naive is the direct per-offset
loop, kept for checking.
"""
from __future__ import annotations

import h5py
import numpy as np
import torch

FINE = 1440
NBINS = (10, 12, 15, 18, 20, 24, 30)


def theta_all_nbins(t, mag, valid, periods, nbins=NBINS, fine=FINE):
    B, L = t.shape
    R = periods.shape[1]
    dev = t.device
    ph = torch.remainder(t.unsqueeze(1) / periods.unsqueeze(2), 1.0)

    w = valid.unsqueeze(1).expand(B, R, L).reshape(-1).double()
    m = mag.double().unsqueeze(1).expand(B, R, L).reshape(-1)
    base = torch.arange(B * R, device=dev).view(B, R, 1) * fine
    flat = (base + (ph * fine).long().clamp_(0, fine - 1)).reshape(-1)
    cells = B * R * fine

    def hist(v):
        return torch.zeros(cells, dtype=torch.float64, device=dev) \
            .index_add_(0, flat, v).view(B, R, fine)

    h = [hist(w), hist(w * m), hist(w * m * m)]

    nv = valid.sum(1, keepdim=True).double().clamp_min(2)
    mu = (mag.double() * valid).sum(1, keepdim=True) / nv
    tot = (((mag.double() - mu) * valid) ** 2).sum(1, keepdim=True) / (nv - 1)

    out = {}
    for N in nbins:
        W = fine // N
        cnt, s1, s2 = (_windows(x, W) for x in h)
        cnt, s1, s2 = (x.view(B, R, N, W) for x in (cnt, s1, s2))
        ok = cnt >= 2
        ss = (s2 - s1 * s1 / cnt.clamp_min(1.0)).clamp_min(0.0)
        num = (ss * ok).sum((2, 3))
        den = ((cnt - 1.0) * ok).sum((2, 3))
        out[N] = torch.where(den > 0, (num / den) / tot.clamp_min(1e-12),
                             torch.full_like(num, float("nan")))
    return out


def _windows(x, W):
    c = torch.cat([torch.zeros_like(x[..., :1]),
                   torch.cat([x, x[..., :W - 1]], -1).cumsum(-1)], -1)
    return c[..., W:] - c[..., :-W]


def theta_naive(t, mag, valid, periods, N, covers):
    B, L = t.shape
    R = periods.shape[1]
    dev = t.device
    ph0 = torch.remainder(t.unsqueeze(1) / periods.unsqueeze(2), 1.0)
    w = valid.unsqueeze(1).expand(B, R, L).reshape(-1).double()
    m = mag.double().unsqueeze(1).expand(B, R, L).reshape(-1)
    base = torch.arange(B * R, device=dev).view(B, R, 1) * N
    cells = B * R * N
    num = torch.zeros(B, R, dtype=torch.float64, device=dev)
    den = torch.zeros_like(num)
    for c in range(covers):
        ph = torch.remainder(ph0 - c / (N * covers), 1.0)
        flat = (base + (ph * N).long().clamp_(0, N - 1)).reshape(-1)
        cnt = torch.zeros(cells, dtype=torch.float64, device=dev).index_add_(0, flat, w)
        s1 = torch.zeros(cells, dtype=torch.float64, device=dev).index_add_(0, flat, w * m)
        s2 = torch.zeros(cells, dtype=torch.float64, device=dev).index_add_(0, flat, w * m * m)
        cnt, s1, s2 = (x.view(B, R, N) for x in (cnt, s1, s2))
        ok = cnt >= 2
        ss = (s2 - s1 * s1 / cnt.clamp_min(1.0)).clamp_min(0.0)
        num += (ss * ok).sum(-1)
        den += ((cnt - 1.0) * ok).sum(-1)
    nv = valid.sum(1, keepdim=True).double().clamp_min(2)
    mu = (mag.double() * valid).sum(1, keepdim=True) / nv
    tot = (((mag.double() - mu) * valid) ** 2).sum(1, keepdim=True) / (nv - 1)
    return torch.where(den > 0, (num / den) / tot.clamp_min(1e-12),
                       torch.full_like(num, float("nan")))


def load_rows(h5, rows, block=8192):
    with h5py.File(h5, "r") as f:
        n_valid = f["n_valid"][:][rows].astype(np.int64)
        L = int(n_valid.max())
        order = np.argsort(rows, kind="stable")
        want = rows[order]
        t = np.zeros((len(want), L), np.float64)
        mag = np.zeros((len(want), L), np.float32)
        total = f["t"].shape[0]
        for lo in range(0, total, block):
            hi = min(lo + block, total)
            k = np.searchsorted(want, [lo, hi])
            if k[0] == k[1]:
                continue
            loc = want[k[0]:k[1]] - lo
            t[k[0]:k[1]] = f["t"][lo:hi][loc, :L]
            mag[k[0]:k[1]] = f["mag"][lo:hi][loc, :L]
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return t[inv], mag[inv], n_valid
