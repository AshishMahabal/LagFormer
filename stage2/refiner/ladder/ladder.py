"""Contraction ladder: rung-by-rung band contraction around a first-stage period (Appendix, second stage)."""
from __future__ import annotations

import math

import torch

from ..phasors.config import PosteriorConfig
from ..phasors.phase_posterior import _center, _chunk_phasors, _masked_max, _masked_min
from .lag_tokens import band_correlogram, global_features, lag_tokens
from .losses import rung_loss

NEG = -1e30


def posterior_cfg(cfg) -> PosteriorConfig:
    return PosteriorConfig(
        estimator="softbin", n_bins=cfg.n_bins, kappa_scale=cfg.kappa_scale,
        var_shrink=(cfg.var_shrink if cfg.var_weight else 1e12),
        var_scope="object", chunk_norm="none",
        dc_remove=False, n_harm=cfg.n_harm, min_pts=cfg.min_pts,
        min_chunks=cfg.min_chunks, max_chunks=cfg.max_chunks,
        err_weight=cfg.err_weight,
    )


def prepare(t, mag, mask, magerr, err_weight: bool):
    if t.dtype != torch.float64:
        raise TypeError(f"the ladder needs float64 times, got {t.dtype}")
    mask = mask.to(torch.bool)
    t = (t - _masked_min(t, mask)[:, None]) * mask
    m = _center(mag, mask)
    if err_weight:
        if magerr is None:
            raise ValueError("err_weight is set but magerr is None")
        w = torch.where(mask, 1.0 / magerr.clamp(min=1e-6) ** 2, torch.zeros_like(mag))
        w = w / w.amax(dim=1, keepdim=True).clamp(min=1e-30)
    else:
        w = mask.to(t.dtype)
    return t, m, w * mask, mask


@torch.no_grad()
def observe(t, m, w, mask, f, bound, T_obs, n_pts, rung, cfg, pcfg):
    Ts = (cfg.chunk_frac / bound.clamp(min=1e-30))
    Ts = torch.minimum(Ts, T_obs / cfg.min_chunks).clamp(min=1e-9)
    re, im, tc, valid = _chunk_phasors(t, m, w, mask, f, Ts, pcfg)
    Sr, Si, tau, cnt, ok = band_correlogram(re, im, tc, valid, cfg.n_lag)
    x, tok_mask = lag_tokens(Sr, Si, tau, cnt, ok, bound, cfg.reach, cfg.max_nu)
    g = global_features(1.0 / f.clamp(min=1e-30), T_obs, bound, n_pts,
                        rung, cfg.rungs, ok.sum(1), cfg.n_lag)
    return x, tok_mask, g


def _select(logw, f_child, b_child, inside, beam, gold_keep):
    val, idx = torch.topk(logw, min(beam, logw.shape[1]), dim=1)
    if gold_keep and inside is not None:
        sel_in = inside.gather(1, idx).any(1)
        any_in = inside.any(1)
        need = any_in & ~sel_in
        best = torch.where(inside, logw, torch.full_like(logw, NEG)).argmax(1)
        idx = idx.clone()
        idx[:, -1] = torch.where(need, best, idx[:, -1])
        val = logw.gather(1, idx)
    return (f_child.gather(1, idx), b_child.gather(1, idx), val)


def rollout(
    model,
    t, mag, magerr, mask, P0,
    cfg,
    P_true=None,
    train: bool = False,
    return_trace: bool = False,
):
    pcfg = posterior_cfg(cfg)
    t, m, w, mask = prepare(t, mag, mask, magerr, cfg.err_weight)
    B = t.shape[0]
    dev = t.device
    T_obs = _masked_max(t, mask).clamp(min=1e-9)
    n_pts = mask.sum(1).to(t.dtype)
    f_true = (1.0 / P_true.clamp(min=1e-30)) if P_true is not None else None

    f = (1.0 / P0.clamp(min=1e-30))[:, None]
    bound = cfg.span0 * f
    logw = torch.zeros(B, 1, dtype=torch.float32, device=dev)
    floor = cfg.floor_cycles / T_obs

    loss = torch.zeros((), device=dev)
    wsum, stats, trace = 0.0, [], []
    for r in range(cfg.rungs):
        W = f.shape[1]
        flat = lambda z: z.reshape(B * W)
        rep = lambda z: z[:, None, :].expand(B, W, z.shape[1]).reshape(B * W, -1)

        x, tok_mask, g = observe(
            rep(t), rep(m), rep(w), rep(mask), flat(f), flat(bound),
            T_obs.repeat_interleave(W), n_pts.repeat_interleave(W), r, cfg, pcfg)
        logit, mu, sig, clogit = model(x, tok_mask, g)
        K = mu.shape[1]

        if f_true is not None:
            tgt = ((f_true.repeat_interleave(W) - flat(f)) / flat(bound).clamp(min=1e-30))
            inside_p = tgt.abs() < 1.0
            alive_p = flat(logw) > NEG / 2
            lr_, st = rung_loss(logit, mu, sig, clogit, tgt.float(), inside_p,
                                alive_p, cfg.w_contains)
            gam = cfg.discount ** (cfg.rungs - 1 - r)
            loss = loss + gam * lr_
            wsum += gam
            st["rung"] = r
            stats.append(st)

        with torch.no_grad():
            b = flat(bound)[:, None]
            f_child = (flat(f)[:, None] + mu.double() * b).reshape(B, W * K)
            b_child = (cfg.k_sigma * sig.double() * b)
            b_child = torch.minimum(b_child.clamp(min=1e-30), b).reshape(B, W * K)
            b_child = torch.maximum(b_child, floor[:, None])
            lw = (torch.log_softmax(logit, dim=1)
                  + torch.nn.functional.logsigmoid(clogit)[:, None]).reshape(B, W * K)
            lw = lw + logw.repeat_interleave(K, dim=1)
            lw = torch.where(torch.isfinite(lw), lw, torch.full_like(lw, NEG))

            ins = None
            if train and cfg.gold_keep and f_true is not None:
                ins = (f_true[:, None] - f_child).abs() < b_child
            f, bound, logw = _select(lw, f_child, b_child, ins, cfg.beam,
                                     train and cfg.gold_keep)
            if return_trace:
                trace.append({"f": f.clone(), "bound": bound.clone(),
                              "logw": logw.clone()})

    best = logw.argmax(1)
    P = 1.0 / f.gather(1, best[:, None]).squeeze(1).clamp(min=1e-30)
    P = torch.where(torch.isfinite(P) & (P > 0), P, P0)
    out = {"P": P, "beam_P": 1.0 / f.clamp(min=1e-30), "logw": logw,
           "bound": bound}
    if return_trace:
        out["trace"] = trace
    if f_true is not None:
        out["loss"] = loss / max(wsum, 1e-9)
        out["stats"] = stats
    return out
