"""Lag products S_{d,h} of chunk phasors and their token features."""
from __future__ import annotations

import math

import torch

TWO_PI = 2.0 * math.pi
_CNT_REF = 512.0


def band_correlogram(
    re: torch.Tensor,
    im: torch.Tensor,
    tc: torch.Tensor,
    valid: torch.Tensor,
    n_lag: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, K, H = re.shape
    dt, dev = re.dtype, re.device
    D = min(int(n_lag), max(K - 1, 1))
    Sr = torch.zeros(N, n_lag, H, dtype=dt, device=dev)
    Si = torch.zeros(N, n_lag, H, dtype=dt, device=dev)
    tau = torch.zeros(N, n_lag, dtype=dt, device=dev)
    cnt = torch.zeros(N, n_lag, dtype=dt, device=dev)

    for d in range(1, D + 1):
        a = slice(0, K - d)
        b = slice(d, K)
        ok = (valid[:, a] & valid[:, b]).to(dt)
        ra, ia = re[:, a, :], im[:, a, :]
        rb, ib = re[:, b, :], im[:, b, :]
        pr = rb * ra + ib * ia
        pi_ = ib * ra - rb * ia
        o = ok.unsqueeze(2)
        Sr[:, d - 1, :] = (pr * o).sum(1)
        Si[:, d - 1, :] = (pi_ * o).sum(1)
        cnt[:, d - 1] = ok.sum(1)
        tau[:, d - 1] = ((tc[:, b] - tc[:, a]) * ok).sum(1)

    tau = tau / cnt.clamp(min=1.0)
    return Sr, Si, tau, cnt, cnt > 0


def lag_tokens(
    Sr: torch.Tensor,
    Si: torch.Tensor,
    tau: torch.Tensor,
    cnt: torch.Tensor,
    ok: torch.Tensor,
    bound: torch.Tensor,
    reach: float,
    max_nu: float = float("inf"),
) -> tuple[torch.Tensor, torch.Tensor]:
    N, Lg, H = Sr.shape
    amp = torch.sqrt(Sr * Sr + Si * Si)
    psi = torch.atan2(Si, Sr)
    ref = (amp * ok.unsqueeze(2)).sum(1, keepdim=True) / ok.sum(1, keepdim=True).clamp(min=1.0).unsqueeze(2)
    la = torch.log1p(amp / ref.clamp(min=1e-30))

    nu_raw = (bound[:, None] * tau).clamp(min=0.0)
    ok = ok & (nu_raw <= max_nu)
    nu = nu_raw / max(reach, 1e-9)
    lc = torch.log1p(cnt) / math.log(1.0 + _CNT_REF)

    feats = [torch.cos(psi), torch.sin(psi), psi / math.pi, la]
    x = torch.cat([f for f in feats], dim=2)
    x = torch.cat([x, nu.unsqueeze(2), lc.unsqueeze(2), ok.to(Sr.dtype).unsqueeze(2)], dim=2)
    x = torch.where(ok.unsqueeze(2), x, torch.zeros_like(x))
    return x.float(), ok


def global_features(
    P: torch.Tensor,
    T_obs: torch.Tensor,
    bound: torch.Tensor,
    n_pts: torch.Tensor,
    rung: int,
    rungs: int,
    n_ok: torch.Tensor,
    n_lag: int,
) -> torch.Tensor:
    e = 1e-30
    g = torch.stack([
        torch.log10(P.clamp(min=e)),
        torch.log10(T_obs.clamp(min=e)),
        torch.log10((bound * T_obs).clamp(min=e)),
        torch.full_like(P, rung / max(rungs - 1, 1)),
        torch.log10(n_pts.clamp(min=1.0)),
        n_ok.to(P.dtype) / float(n_lag),
    ], dim=1)
    return g.float()
