"""Checkpoint loading and alias-aware metrics shared by the evaluation scripts."""
from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np
import torch

from model import build_encoder, build_regressor

ALIASES = (1.0, 0.5, 2.0, 1.0 / 3.0, 3.0)


def load_ckpt(path):
    fd, tmp = tempfile.mkstemp(suffix=".pt", prefix="_ckpt_")
    os.close(fd)
    try:
        shutil.copyfile(path, tmp)
        return torch.load(tmp, map_location="cpu", weights_only=False)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def build_from_ckpt(sd, device):
    cfg = sd["cfg"]
    net = build_regressor(cfg, build_encoder(cfg).to(device)).to(device)
    net.load_state_dict(sd["model"])
    net.eval()
    return net, cfg


def alias_metrics(pred_log, true_log, tol=0.10):
    p, t = 10.0 ** pred_log, 10.0 ** true_log
    rel = np.abs(p - t) / t
    ali = np.min([np.abs(p - r * t) / (r * t) for r in ALIASES], axis=0)
    return dict(n=int(len(p)),
                strict5=float((rel < 0.05).mean()),
                strict10=float((rel < 0.10).mean()),
                strict20=float((rel < 0.20).mean()),
                alias10=float((ali < 0.10).mean()),
                alias20=float((ali < 0.20).mean()),
                mae_log=float(np.abs(pred_log - true_log).mean()))
