"""Per-chunk folded-profile Fourier coefficients (soft-binned, 1/e^2 weighted)."""
from __future__ import annotations

import math

import torch

TWO_PI = 2.0 * math.pi


def softbin_phasors(
    t: torch.Tensor,
    m: torch.Tensor,
    w: torch.Tensor,
    mask: torch.Tensor,
    f: torch.Tensor,
    cid: torch.Tensor,
    K: int,
    n_bins: int,
    kappa_scale: float,
    var_shrink: float,
    var_scope: str,
    chunk_norm: str,
    dc_remove: bool,
    n_harm: int = 1,
    eps: float = 1e-30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L = t.shape
    dev, dt = t.device, t.dtype
    Nb = int(n_bins)

    kappa = kappa_scale * (Nb / TWO_PI) ** 2
    phi = torch.remainder(f[:, None] * t, 1.0)
    centres = (torch.arange(Nb, device=dev, dtype=dt) + 0.5) / Nb

    wm = w * m
    wmm = wm * m
    zero = torch.zeros(B, K, dtype=dt, device=dev)

    O = torch.empty(B, K, Nb, dtype=dt, device=dev)
    S = torch.empty(B, K, Nb, dtype=dt, device=dev)
    Q = torch.empty(B, K, Nb, dtype=dt, device=dev)
    A2 = torch.empty(B, K, Nb, dtype=dt, device=dev)
    for b in range(Nb):
        a = torch.exp(kappa * (torch.cos(TWO_PI * (phi - centres[b])) - 1.0))
        a = torch.where(mask, a, torch.zeros_like(a))
        aw = a * w
        O[:, :, b] = zero.clone().scatter_add_(1, cid, aw)
        S[:, :, b] = zero.clone().scatter_add_(1, cid, a * wm)
        Q[:, :, b] = zero.clone().scatter_add_(1, cid, a * wmm)
        A2[:, :, b] = zero.clone().scatter_add_(1, cid, aw * aw)

    Osafe = O.clamp(min=eps)
    mu = S / Osafe
    V = (Q / Osafe - mu * mu).clamp(min=0.0)
    occupied = O > eps

    if var_scope == "object":
        Ob, Sb, Qb, A2b = (x.sum(1, keepdim=True) for x in (O, S, Q, A2))
        mub = Sb / Ob.clamp(min=eps)
        Vv = (Qb / Ob.clamp(min=eps) - mub * mub).clamp(min=0.0)
        ess = Ob * Ob / A2b.clamp(min=eps)
        Ow = Ob
    elif var_scope == "chunk":
        Vv, Ow = V, O
        ess = O * O / A2.clamp(min=eps)
    else:
        raise ValueError(f"unknown var_scope {var_scope!r}")

    Vbar = ((Ow * Vv).sum(2, keepdim=True) / Ow.sum(2, keepdim=True).clamp(min=eps)).clamp(min=eps)
    Vhat = (ess * Vv + var_shrink * Vbar) / (ess + var_shrink).clamp(min=eps)

    g = torch.where(occupied, O / Vhat.clamp(min=eps), torch.zeros_like(O))

    gsum = g.sum(2, keepdim=True).clamp(min=eps)
    if dc_remove:
        mu = mu - (g * mu).sum(2, keepdim=True) / gsum

    h = torch.arange(1, n_harm + 1, device=dev, dtype=dt)
    ang = -TWO_PI * h[:, None] * centres[None, :]
    gm = (g * mu * occupied).reshape(B * K, Nb)
    re = (gm @ torch.cos(ang).T).reshape(B, K, n_harm)
    im = (gm @ torch.sin(ang).T).reshape(B, K, n_harm)

    if chunk_norm == "sqrt_g":
        scale = (1.0 / gsum.clamp(min=eps).sqrt())
        re, im = re * scale, im * scale
    elif chunk_norm != "none":
        raise ValueError(f"unknown chunk_norm {chunk_norm!r}")

    return re, im, O.sum(2)
