from __future__ import annotations

import math

import numpy as np
import torch

from datasets import train_prior

def period_metrics(pred_log, true_log):
    p, t = 10.0 ** pred_log, 10.0 ** true_log
    rel = np.abs(p - t) / t
    return dict(mae_log=float(np.abs(pred_log - true_log).mean()),
                mre=float(rel.mean()),
                within_10pct=float((rel < 0.10).mean()),
                within_20pct=float((rel < 0.20).mean()))


def regime_report(pred_log, true_log):
    d = pred_log - true_log
    rel = np.abs(10.0 ** pred_log - 10.0 ** true_log) / 10.0 ** true_log
    out = {"regimes": {}, "aliases": {}}
    for name, lo, hi in (("P<0.2", -9, np.log10(0.2)), ("0.2-1", np.log10(0.2), 0.0),
                         ("1-5", 0.0, np.log10(5.0)), ("P>5", np.log10(5.0), 9)):
        m = (true_log >= lo) & (true_log < hi)
        out["regimes"][name] = dict(n=int(m.sum()),
                                    w10=float((rel[m] < 0.1).mean()) if m.any() else 0.0,
                                    med_abs_dlog=float(np.median(np.abs(d[m]))) if m.any() else 0.0)
    for name, r in (("P/2", 0.5), ("2P", 2.0), ("P/3", 1 / 3), ("3P", 3.0)):
        out["aliases"][name] = float((np.abs(d - math.log10(r)) < 0.0414).mean())
    out["aliases"]["gross(|dlog|>0.5)"] = float((np.abs(d) > 0.5).mean())
    return out


def prior_baselines(splits, cfg, device):
    y, yt = splits["train"]["y"], splits["test"]["y"]
    lo, hi, nb = cfg["hl_lo"], cfg["hl_hi"], cfg["hl_bins"]
    lp = train_prior(y, lo, hi, nb, cfg["hl_sigma_bins"])
    edges = torch.linspace(lo, hi, nb + 1, device=device)
    sigma = cfg["hl_sigma_bins"] * (hi - lo) / nb
    cdf = torch.erf((edges.view(1, -1) - y.view(-1, 1)) / (sigma * math.sqrt(2.0)))
    p = (cdf[:, 1:] - cdf[:, :-1]) * 0.5
    p = p / p.sum(1, keepdim=True).clamp_min(1e-8)
    ce = float(-(p * lp.view(1, -1)).sum(1).mean())
    med = float(y.median())
    m = period_metrics(np.full(yt.numel(), med), yt.cpu().numpy())
    return ce, m, lp
