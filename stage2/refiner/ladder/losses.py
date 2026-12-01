"""Per-rung loss: mixture NLL of the normalised offset + band-containment BCE."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_LOG2PI = math.log(2.0 * math.pi)


def mixture_nll(
    logit: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    logpi = torch.log_softmax(logit, dim=1)
    z = (target[:, None] - mu) / sigma
    comp = logpi - torch.log(sigma) - 0.5 * (z * z) - 0.5 * _LOG2PI
    return -torch.logsumexp(comp, dim=1)


def rung_loss(
    logit: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    clogit: torch.Tensor,
    target: torch.Tensor,
    inside: torch.Tensor,
    alive: torch.Tensor,
    w_contains: float,
) -> tuple[torch.Tensor, dict]:
    alive = alive & torch.isfinite(target)
    ins = inside & alive
    nll = mixture_nll(logit, mu, sigma, target.clamp(-4.0, 4.0))
    n_in = ins.sum().clamp(min=1)
    l_nll = (nll * ins).sum() / n_in
    bce = F.binary_cross_entropy_with_logits(
        clogit, ins.to(clogit.dtype), reduction="none")
    l_bce = (bce * alive).sum() / alive.sum().clamp(min=1)
    stats = {"nll": float(l_nll.detach()), "bce": float(l_bce.detach()),
             "frac_inside": float((ins.sum() / alive.sum().clamp(min=1)).detach())}
    return l_nll + w_contains * l_bce, stats
