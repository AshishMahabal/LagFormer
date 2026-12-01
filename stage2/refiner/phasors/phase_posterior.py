"""Chunk phasor helpers used by the contraction ladder."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .chunk_estimator import softbin_phasors
from .config import PosteriorConfig

TWO_PI = 2.0 * math.pi


class PosteriorTrace(NamedTuple):

    P: torch.Tensor
    sigma: torch.Tensor
    span: torch.Tensor
    n_chunks: torch.Tensor
    peak_frac: torch.Tensor
    logpost: torch.Tensor
    df_grid: torch.Tensor


def _masked_min(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(~mask, float("inf")).amin(dim=1)


def _masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(~mask, float("-inf")).amax(dim=1)


def _center(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    n = mask.sum(1, keepdim=True).clamp(min=1)
    mean = (x * mask).sum(1, keepdim=True) / n
    return (x - mean) * mask


def _chunk_phasors(
    t: torch.Tensor,
    m: torch.Tensor,
    w: torch.Tensor,
    mask: torch.Tensor,
    f: torch.Tensor,
    Ts: torch.Tensor,
    cfg: PosteriorConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L = t.shape
    dev = t.device
    T_obs = _masked_max(t, mask)

    n_grid = torch.ceil(T_obs / Ts).long().clamp(min=1)
    K = int(n_grid.max().clamp(max=cfg.max_chunks).item())
    Ts = torch.maximum(Ts, T_obs / K)
    cid = torch.floor(t / Ts[:, None]).long().clamp_(0, K - 1)
    cid = torch.where(mask, cid, torch.zeros_like(cid))

    zero = torch.zeros(B, K, dtype=t.dtype, device=dev)
    cnt = zero.clone().scatter_add_(1, cid, mask.to(t.dtype))
    tsum = zero.clone().scatter_add_(1, cid, t * mask)

    if cfg.estimator == "softbin":
        re, im, _ = softbin_phasors(
            t, m, w, mask, f, cid, K,
            cfg.n_bins, cfg.kappa_scale, cfg.var_shrink, cfg.var_scope,
            cfg.chunk_norm, cfg.dc_remove, cfg.n_harm,
        )
    elif cfg.estimator == "phasor":
        ang = -TWO_PI * f[:, None] * t
        wm = m * w * mask
        re = zero.clone().scatter_add_(1, cid, wm * torch.cos(ang)).unsqueeze(2)
        im = zero.clone().scatter_add_(1, cid, wm * torch.sin(ang)).unsqueeze(2)
    else:
        raise ValueError(f"unknown estimator {cfg.estimator!r}")

    valid = (cnt >= cfg.min_pts) & (torch.arange(K, device=dev)[None, :] < n_grid[:, None])
    tc = tsum / cnt.clamp(min=1.0)
    v = valid.to(t.dtype)[:, :, None]
    return re * v, im * v, tc * valid.to(t.dtype), valid


def _power_on_grid(
    re: torch.Tensor,
    im: torch.Tensor,
    tc: torch.Tensor,
    df: torch.Tensor,
    tile: int,
    hw: torch.Tensor,
) -> torch.Tensor:
    B, C, H = re.shape
    G = df.shape[1]
    out = torch.zeros(B, G, dtype=re.dtype, device=re.device)
    for h in range(H):
        zr = re[:, :, h].unsqueeze(1)
        zi = im[:, :, h].unsqueeze(1)
        a = hw[h]
        for lo in range(0, G, tile):
            hi = min(lo + tile, G)
            ang = -TWO_PI * (h + 1) * tc.unsqueeze(2) * df[:, None, lo:hi]
            cs, sn = torch.cos(ang), torch.sin(ang)
            Zr = torch.bmm(zr, cs) - torch.bmm(zi, sn)
            Zi = torch.bmm(zr, sn) + torch.bmm(zi, cs)
            out[:, lo:hi] += a * (Zr * Zr + Zi * Zi).squeeze(1)
    return out


def _local_soft_argmax(
    logp: torch.Tensor,
    df: torch.Tensor,
    cfg: PosteriorConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, G = logp.shape
    W = cfg.decode_window
    peak = logp.argmax(dim=1)
    peak = peak.detach()
    off = torch.arange(-W, W + 1, device=logp.device)
    idx = (peak[:, None] + off[None, :]).clamp_(0, G - 1)

    lw = logp.gather(1, idx)
    dw = df.gather(1, idx)
    p = torch.softmax((lw - lw.amax(1, keepdim=True)) / cfg.temperature, dim=1)

    df_hat = (p * dw).sum(1)
    var = (p * (dw - df_hat[:, None]) ** 2).sum(1)
    sigma = var.clamp(min=0).sqrt()

    full = torch.softmax(logp - logp.amax(1, keepdim=True), dim=1)
    peak_frac = full.gather(1, idx).sum(1)
    return df_hat, sigma, peak_frac


def phase_posterior(
    t: torch.Tensor,
    mag: torch.Tensor,
    mask: torch.Tensor,
    P0: torch.Tensor,
    cfg: PosteriorConfig | None = None,
    magerr: torch.Tensor | None = None,
    return_trace: bool = False,
):
    cfg = cfg or PosteriorConfig()
    if t.dtype != torch.float64:
        raise TypeError(f"phase posterior needs float64 times, got {t.dtype}")
    mask = mask.to(torch.bool)

    t = (t - _masked_min(t, mask)[:, None]) * mask
    m = _center(mag, mask)
    if cfg.err_weight:
        if magerr is None:
            raise ValueError("cfg.err_weight is set but magerr is None")
        w = torch.where(mask, 1.0 / magerr.clamp(min=1e-6) ** 2, torch.zeros_like(mag))
        w = w / w.amax(dim=1, keepdim=True).clamp(min=1e-30)
    else:
        w = mask.to(t.dtype)
    w = w * mask

    T_obs = _masked_max(t, mask).clamp(min=1e-9)
    f = 1.0 / P0
    R = cfg.span0 * f

    hh = torch.arange(1, cfg.n_harm + 1, dtype=t.dtype, device=t.device)
    hw = hh ** (-float(cfg.harm_decay))

    G = cfg.grid | 1
    u = torch.linspace(-1.0, 1.0, G, dtype=t.dtype, device=t.device)

    Ps, sigmas, spans, ncs, pfs = [1.0 / f], [], [], [], []
    logp = df = None
    for _ in range(cfg.zooms):
        Ts = torch.minimum(cfg.chunk_frac / R.clamp(min=1e-30), T_obs / cfg.min_chunks)
        Ts = Ts.clamp(min=1e-9)

        re, im, tc, valid = _chunk_phasors(t, m, w, mask, f, Ts, cfg)
        df = R[:, None] * u[None, :]
        power = _power_on_grid(re, im, tc, df, cfg.grid_tile, hw)
        logp = torch.log(power / power.amax(1, keepdim=True).clamp(min=1e-300) + cfg.floor)

        df_hat, sigma, peak_frac = _local_soft_argmax(logp, df, cfg)

        n_ok = valid.sum(1)
        usable = n_ok >= cfg.min_chunks
        f = f + torch.where(usable, df_hat, torch.zeros_like(df_hat))

        R_new = (cfg.zoom_k * sigma).clamp(min=cfg.span_floor / T_obs)
        R = torch.minimum(torch.where(usable, R_new, R), R)

        Ps.append(1.0 / f.clamp(min=1e-12))
        sigmas.append(sigma)
        spans.append(R)
        ncs.append(n_ok)
        pfs.append(peak_frac)

    P = 1.0 / f.clamp(min=1e-12)
    P = torch.where(torch.isfinite(P) & (P > 0), P, P0)
    if not return_trace:
        return P
    return P, PosteriorTrace(
        torch.stack(Ps), torch.stack(sigmas), torch.stack(spans),
        torch.stack(ncs), torch.stack(pfs), logp, df,
    )


def pdm_theta(
    t: torch.Tensor,
    mag: torch.Tensor,
    mask: torch.Tensor,
    P: torch.Tensor,
    n_bins: int = 20,
) -> torch.Tensor:
    B = t.shape[0]
    dev = t.device
    ph = torch.remainder(t / P[:, None], 1.0)
    b = torch.clamp((ph * n_bins).long(), max=n_bins - 1)
    b = torch.where(mask, b, torch.zeros_like(b))
    w = mask.to(t.dtype)
    m = _center(mag, mask)

    cnt = torch.zeros(B, n_bins, dtype=t.dtype, device=dev).scatter_add_(1, b, w)
    s1 = torch.zeros(B, n_bins, dtype=t.dtype, device=dev).scatter_add_(1, b, m * w)
    s2 = torch.zeros(B, n_bins, dtype=t.dtype, device=dev).scatter_add_(1, b, m * m * w)
    occupied = cnt > 1
    ss = torch.where(occupied, s2 - s1 * s1 / cnt.clamp(min=1.0), torch.zeros_like(s2))
    dof = torch.where(occupied, cnt - 1.0, torch.zeros_like(cnt)).sum(1)

    n = w.sum(1)
    var = (m * m * w).sum(1) / (n - 1).clamp(min=1.0)
    theta = (ss.sum(1) / dof.clamp(min=1.0)) / var.clamp(min=1e-30)
    return torch.where((dof > 0) & (var > 0), theta, torch.full_like(theta, float("inf")))


def refine(
    t: torch.Tensor,
    mag: torch.Tensor,
    mask: torch.Tensor,
    P0: torch.Tensor,
    cfg: PosteriorConfig | None = None,
    magerr: torch.Tensor | None = None,
    return_trace: bool = False,
):
    cfg = cfg or PosteriorConfig()
    cands, thetas, traces = [], [], []

    cands.append(P0)
    thetas.append(pdm_theta(t, mag, mask, P0))

    for s0 in cfg.spans:
        sub = cfg.replace(span0=float(s0))
        out = phase_posterior(t, mag, mask, P0, sub, magerr=magerr, return_trace=True)
        P_s, tr = out
        cands.append(P_s)
        thetas.append(pdm_theta(t, mag, mask, P_s))
        traces.append(tr)

    C = torch.stack(cands)
    T = torch.stack(thetas)
    T = torch.where(torch.isfinite(T), T, torch.full_like(T, float("inf")))
    if cfg.select == "none":
        pick = torch.ones_like(T[0], dtype=torch.long)
    else:
        pick = T.argmin(dim=0)
    P = C.gather(0, pick[None, :]).squeeze(0)

    if not return_trace:
        return P
    return P, traces[-1], pick, T
