from __future__ import annotations

import contextlib
import math
import time

import torch


def amp_ctx(cfg, device):
    if not cfg.get("amp", True) or device.type != "cuda":
        return contextlib.nullcontext
    return lambda: torch.autocast("cuda", dtype=torch.bfloat16)


def fit_epochs_to_budget(cfg, steps_per_epoch, step_fn, n_probe=12):
    budget = cfg["time_budget_h"] * 3600.0
    t0 = time.time()
    for i in range(n_probe):
        step_fn(i)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    per_step = (time.time() - t0) / n_probe
    per_epoch = per_step * steps_per_epoch
    overhead = 0.06 * budget + 600.0
    n = int((budget - overhead) // per_epoch)
    n = max(1, min(n, cfg["epochs"]))
    print(f"  timing probe: {per_step*1e3:.0f} ms/step x {steps_per_epoch} steps "
          f"= {per_epoch:.0f} s/epoch")
    print(f"  budget {cfg['time_budget_h']:.1f} h - {overhead/3600:.2f} h overhead "
          f"-> epochs {n} (cap {cfg['epochs']})"
          + ("  ** CAPPED, budget underused **" if n == cfg["epochs"] else ""),
          flush=True)
    return n


def cosine_lr(step, total, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def shrink_splits(splits, n_max):
    for name in ("train", "val", "test"):
        d = splits[name]
        n = min(d["n"], n_max)
        for k in ("t", "mag", "err", "nv", "y"):
            d[k] = d[k][:n]
        d["n"] = n
    return splits


class EMA:

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}
        self.backup = None
        self.n = 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)

    def store(self, model):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if k in self.shadow}

    @torch.no_grad()
    def copy_to(self, model):
        sd = model.state_dict()
        for k, v in self.shadow.items():
            sd[k].copy_(v.to(sd[k].dtype))

    @torch.no_grad()
    def restore(self, model):
        if self.backup is None:
            return
        sd = model.state_dict()
        for k, v in self.backup.items():
            sd[k].copy_(v)
        self.backup = None
