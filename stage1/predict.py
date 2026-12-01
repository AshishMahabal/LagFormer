"""First-stage inference on any light-curve store (e.g. the real held-out set).

    python predict.py --ckpt runs/lagformer_s42/best.pt --h5 data/real.h5 \
        --out runs/lagformer_s42/real_pred.npz

The logit adjustment tau and the decoding rule are read from the run's
test_metrics.json (both were chosen on the validation split during training).
The log-prior used by the adjustment is the period distribution of the training
split of the store the checkpoint was trained on. Writes an npz with `pred` and
`true` (log10 P, one entry per row of the store) plus the store's `held_out`
column when present, and a json with alias-aware metrics.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import h5py
import numpy as np
import torch
import yaml

from datasets import logit_adjust, make_batch, train_prior
from model import build_encoder, build_regressor
from paths import resolve
from processor.evaluate import alias_metrics, load_ckpt


def training_prior(cfg, dev):
    with h5py.File(resolve(cfg["h5_path"]), "r") as f:
        y = f["log_period"][:].astype(np.float32)
        if cfg.get("split_from_file", False):
            keep = f["split"][:].astype(str) == "train"
        else:
            oid = f["oid_source"][:]
            u = np.unique(oid)
            rng = np.random.default_rng(cfg["split_seed"])
            perm = u[rng.permutation(len(u))]
            n_tr = int(round(cfg["train_frac"] * len(u)))
            keep = np.isin(oid, perm[:n_tr])
    y = torch.as_tensor(y[keep]).to(dev)
    return train_prior(y, cfg["hl_lo"], cfg["hl_hi"], cfg["hl_bins"], cfg["hl_sigma_bins"])


def report(name, pred, true):
    m = alias_metrics(pred, true)
    print(f"  {name:10s} n={m['n']:7d}  Acc10 {m['strict10']:.4f}  Acc20 {m['strict20']:.4f}  "
          f"| harmonic-tolerant Acc10 {m['alias10']:.4f}  | MAE_log {m['mae_log']:.4f}")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--h5", required=True)
    ap.add_argument("--out", default=None, help="npz (default: <run>/<h5 stem>_pred.npz)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=8192, help="rows read from disk per step")
    ap.add_argument("--limit", type=int, default=None, help="first N rows only")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    run = os.path.dirname(os.path.abspath(a.ckpt))
    cfg = yaml.safe_load(open(os.path.join(run, "config.yaml")))
    tm = json.load(open(os.path.join(run, "test_metrics.json")))
    tau, mode = tm["inference"]["tau"], tm["inference"]["predict_mode"]
    dev = torch.device(a.device)

    net = build_regressor(cfg, build_encoder(cfg).to(dev)).to(dev)
    net.load_state_dict(load_ckpt(a.ckpt)["model"])
    net.eval()
    h5 = resolve(a.h5)

    with h5py.File(h5, "r") as f:
        n = min(a.limit or f["t"].shape[0], f["t"].shape[0])
        held = f["held_out"][:n].astype(bool) if "held_out" in f else np.ones(n, bool)
        print(f"{a.ckpt}\n  {h5}: {n:,} rows | tau {tau} | decode {mode}")
        log_prior = training_prior(cfg, dev)
        L = cfg["seq_len"]
        preds, trues = [], []
        t0 = time.time()
        with torch.no_grad():
            for c0 in range(0, n, a.chunk):
                c1 = min(c0 + a.chunk, n)
                d = dict(t=torch.as_tensor(f["t"][c0:c1]).to(dev).double(),
                         mag=torch.as_tensor(f["mag"][c0:c1]).to(dev).float(),
                         err=torch.as_tensor(f["magerr"][c0:c1]).to(dev).float(),
                         y=torch.as_tensor(f["log_period"][c0:c1]).to(dev).float(),
                         nv=torch.as_tensor(f["n_valid"][c0:c1].astype(np.int64)).to(dev),
                         n=c1 - c0)
                lg = []
                for i in range(0, d["n"], a.batch):
                    idx = torch.arange(i, min(i + a.batch, d["n"]), device=dev)
                    t, mag, err, y, pad, la = make_batch(d, idx, L, None, random_crop=False)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg.append(net(t, mag, err, pad_mask=pad, logamp=la).float())
                logits = logit_adjust(torch.cat(lg), log_prior, tau)
                preds.append(net.predict(logits, mode).float().cpu().numpy())
                trues.append(d["y"].cpu().numpy())
                el = time.time() - t0
                print(f"  {c1:7d}/{n}  {el:6.0f}s", flush=True)
    pred, true = np.concatenate(preds), np.concatenate(trues)

    res = {"all": report("all", pred, true)}
    if not held.all():
        res["held_out"] = report("held_out", pred[held], true[held])

    out = a.out or os.path.join(run, os.path.splitext(os.path.basename(h5))[0] + "_pred.npz")
    np.savez(out, pred=pred, true=true, held_out=held)
    with open(out.replace(".npz", ".json"), "w") as fh:
        json.dump(dict(ckpt=os.path.basename(a.ckpt), h5=os.path.basename(h5), tau=tau,
                       mode=mode, n=int(n), metrics=res), fh, indent=1)
    print(f"\n  saved -> {out}")


if __name__ == "__main__":
    main()
