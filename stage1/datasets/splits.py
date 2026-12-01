"""Load a light-curve store onto the GPU and cut training/evaluation batches.

Store layout (HDF5, one row per light curve, padded to max_len columns):
  t (N, L) float64 times in days, mag (N, L) float32, magerr (N, L) float32,
  n_valid (N,) int number of real observations per row, log_period (N,) float32
  log10 of the period in days, oid_source (N,) int id of the template a row was
  generated from, split (N,) str in {train, val, test} (template-disjoint).
"""
from __future__ import annotations

import h5py
import numpy as np
import torch


def load_splits(h5_path, train_frac=0.6, val_frac=0.2, seed=42, device="cuda",
                split_from_file=False):
    with h5py.File(h5_path, "r") as f:
        t = f["t"][:]
        mag = f["mag"][:]
        err = f["magerr"][:]
        logp = f["log_period"][:]
        src = f["oid_source"][:]
        store_len = int(f.attrs.get("max_len", t.shape[1]))
        nv = (f["n_valid"][:] if "n_valid" in f
              else np.full(len(t), t.shape[1], np.int32))
        file_split = None
        if split_from_file:
            if "split" not in f:
                raise RuntimeError(f"{h5_path} has no `split` column; set split_from_file: false")
            names = f["split"][:].astype(str)
            file_split = np.select([names == "train", names == "val", names == "test"],
                                   [0, 1, 2], default=-1)
            if (file_split < 0).any():
                raise RuntimeError(f"unknown split labels in {h5_path}: "
                                   f"{sorted(set(names[file_split < 0]))}")

    if file_split is not None:
        split = file_split
    else:
        rng = np.random.default_rng(seed)
        uoid = np.unique(src)
        rng.shuffle(uoid)
        n_tr, n_va = int(train_frac * len(uoid)), int(val_frac * len(uoid))
        tr_o, va_o = set(uoid[:n_tr].tolist()), set(uoid[n_tr:n_tr + n_va].tolist())
        split = np.where(np.isin(src, list(tr_o)), 0,
                         np.where(np.isin(src, list(va_o)), 1, 2))

    if set(src[split == 0]) & set(src[split == 2]):
        raise RuntimeError("Template leakage between train and test — split is broken.")

    dev = torch.device(device)
    out = {}
    for name, s in (("train", 0), ("val", 1), ("test", 2)):
        r = np.where(split == s)[0]
        d = dict(
            t=torch.from_numpy(t[r]).to(dev, torch.float64),
            mag=torch.from_numpy(mag[r]).to(dev, torch.float32),
            err=torch.from_numpy(err[r]).to(dev, torch.float32),
            nv=torch.from_numpy(nv[r]).to(dev, torch.long),
            y=torch.from_numpy(logp[r]).to(dev, torch.float32),
            n=len(r))
        out[name] = d
    out["store_len"] = store_len
    return out


def make_batch(d, idx, seq_len, generator=None, random_crop=True, obs_dropout=0.0):
    store = d["t"].shape[1]
    B = idx.numel()
    nv = d["nv"][idx]

    max_start = (nv - seq_len).clamp_min(0)
    if random_crop:
        u = torch.rand(B, device=idx.device, generator=generator)
        starts = (u * (max_start + 1).float()).long().clamp(max=max_start)
    else:
        starts = torch.zeros(B, dtype=torch.long, device=idx.device)

    cols = starts.view(-1, 1) + torch.arange(seq_len, device=idx.device).view(1, -1)
    valid = cols < nv.view(-1, 1)
    cols = cols.clamp(max=store - 1)

    t = torch.gather(d["t"][idx], 1, cols)
    mag = torch.gather(d["mag"][idx], 1, cols)
    err = torch.gather(d["err"][idx], 1, cols)

    if obs_dropout > 0.0:
        keep = torch.rand(B, seq_len, device=idx.device, generator=generator) >= obs_dropout
        keep[:, 0] = True
        valid = valid & keep

    vf = valid.float()
    nvf = vf.sum(1, keepdim=True).clamp_min(1.0)
    t = (t - t[:, :1]) * vf.double()
    mag = (mag - (mag * vf).sum(1, keepdim=True) / nvf) * vf

    s0 = ((mag ** 2 * vf).sum(1, keepdim=True) / nvf).sqrt().clamp_min(1e-6)
    mc = mag.clamp(-4.0 * s0, 4.0 * s0) * vf
    s = ((mc ** 2 * vf).sum(1, keepdim=True) / nvf).sqrt().clamp_min(1e-3)

    mag = (mag / s) * vf
    err = torch.where(valid, (err / s).clamp(0.02, 20.0), torch.ones_like(err))
    return t, mag, err, d["y"][idx], ~valid, s.squeeze(1).log10()
