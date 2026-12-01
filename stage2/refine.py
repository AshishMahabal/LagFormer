"""Second stage, step 1: the learned contraction ladder.

Refines one or more candidate periods per series with the trained contraction
network: the band starts at +-span0 in frequency around P0 (0.0125 in the
paper), 8 rungs, beam 1.

    python refine.py --h5 data/real.h5 --mask held_out --span0 0.0125 \
        --ckpt runs/refiner/best.pt \
        --arm lagformer_s42=../stage1/runs/lagformer_s42/real_pred.npz \
        --arm catalogue=CATALOGUE --out runs/real

Each --arm is name=path, where path is an npz with a `pred` (log10 P) field, an
npy of log10 P, a (2, N) test_pred.npy, or the literal TRUTH / CATALOGUE (the
store's own log_period column). Arrays covering the whole store are subset to
the selected rows. Writes <out>/refined.npz with rows, log_true, P_<arm> (input)
and Pref_<arm> (refined) in days.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from refiner.ladder.config import LagConfig
from refiner.ladder.ladder import rollout
from refiner.ladder.net import LagMixture
from refiner.phasors.data import make_loader


class RowSet(Dataset):

    def __init__(self, h5, rows, P0, P_true, block=8192):
        self.h5, self.rows = str(h5), np.asarray(rows, np.int64)
        self.P_pred = np.asarray(P0, np.float64)
        self.P_true = np.asarray(P_true, np.float64)
        with h5py.File(self.h5, "r") as f:
            self.n_valid = f["n_valid"][:][self.rows].astype(np.int64)
            L = int(self.n_valid.max())
            order = np.argsort(self.rows, kind="stable")
            want = self.rows[order]
            t = np.zeros((len(want), L), np.float64)
            mag = np.zeros((len(want), L), np.float32)
            err = np.ones((len(want), L), np.float32)
            total = f["t"].shape[0]
            for lo in range(0, total, block):
                hi = min(lo + block, total)
                k = np.searchsorted(want, [lo, hi])
                if k[0] == k[1]:
                    continue
                loc = want[k[0]:k[1]] - lo
                t[k[0]:k[1]] = f["t"][lo:hi][loc, :L]
                mag[k[0]:k[1]] = f["mag"][lo:hi][loc, :L]
                err[k[0]:k[1]] = f["magerr"][lo:hi][loc, :L]
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            self.t, self.mag, self.err = t[inv], mag[inv], err[inv]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        n = int(self.n_valid[i])
        return {
            "t": torch.from_numpy(np.ascontiguousarray(self.t[i, :n])),
            "mag": torch.from_numpy(np.ascontiguousarray(self.mag[i, :n].astype(np.float64))),
            "magerr": torch.from_numpy(np.ascontiguousarray(self.err[i, :n].astype(np.float64))),
            "P0": float(self.P_pred[i]),
            "P_true": float(self.P_true[i]),
            "pre_err": 0.0,
            "n_valid": n,
            "index": i,
        }


def load_arm(spec, sel, log_true):
    name, _, path = spec.partition("=")
    if path in ("TRUTH", "CATALOGUE"):
        return name, 10.0 ** log_true
    d = np.load(path)
    if path.endswith(".npz"):
        lp, tr = d["pred"], d.get("true")
    else:
        lp = d[0] if (d.ndim == 2 and d.shape[0] == 2) else d
        tr = d[1] if (d.ndim == 2 and d.shape[0] == 2) else None
    if len(lp) == len(sel) and len(sel) != len(log_true):
        lp = lp[sel]
        tr = tr[sel] if tr is not None else None
    assert len(lp) == len(log_true), f"{path}: {len(lp)} vs {len(log_true)} rows"
    if tr is not None:
        assert np.allclose(tr, log_true, atol=1e-4), f"{path}: reference period mismatch"
    return name, 10.0 ** lp.astype(np.float64)


@torch.no_grad()
def refine(model, cfg, ds, device, batch, workers):
    loader = make_loader(ds, batch, workers)
    out = []
    for b in loader:
        r = rollout(model, b["t"].to(device), b["mag"].to(device),
                    b["magerr"].to(device), b["mask"].to(device),
                    b["P0"].to(device), cfg)
        out.append(r["P"].detach().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", required=True)
    ap.add_argument("--split", default="", help="split column value, e.g. test")
    ap.add_argument("--mask", default="", help="bool column to require, e.g. held_out")
    ap.add_argument("--arm", action="append", required=True, help="name=path|TRUTH|CATALOGUE")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--span0", type=float, default=0.0125)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = a.device if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    with h5py.File(a.h5, "r") as f:
        n = f["log_period"].shape[0]
        sel = np.ones(n, bool)
        if a.split:
            sel &= f["split"][:].astype(str) == a.split
        if a.mask:
            sel &= f[a.mask][:].astype(bool)
        rows = np.flatnonzero(sel)
        log_true = f["log_period"][:][rows].astype(np.float64)
    arms = [load_arm(s, sel, log_true) for s in a.arm]
    if a.limit:
        rows, log_true = rows[:a.limit], log_true[:a.limit]
        arms = [(nm, P[:a.limit]) for nm, P in arms]
    print(f"{os.path.basename(a.h5)} split={a.split!r} mask={a.mask!r}: {len(rows):,} rows",
          flush=True)

    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = LagConfig.from_dict(ck["cfg"]).replace(gold_keep=False, beam=1, span0=a.span0)
    model = LagMixture(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"span0 {a.span0} | rungs {cfg.rungs} | beam 1", flush=True)

    P_true = 10.0 ** log_true
    raw, ref = {}, {}
    for nm, P0 in arms:
        ds = RowSet(a.h5, rows, P0, P_true)
        t0 = time.time()
        ref[nm] = refine(model, cfg, ds, dev, a.batch_size, a.num_workers)
        raw[nm] = P0
        med = np.median(np.abs(np.log10(ref[nm] / P0)))
        print(f"  refined {nm}: {time.time() - t0:.0f}s, median |dlog10 P| moved {med:.2e}",
              flush=True)

    np.savez(os.path.join(a.out, "refined.npz"), rows=rows, log_true=log_true,
             **{f"P_{k}": v for k, v in raw.items()},
             **{f"Pref_{k}": v for k, v in ref.items()})
    json.dump({"h5": os.path.basename(a.h5), "split": a.split, "mask": a.mask,
               "n": int(len(rows)), "span0": a.span0, "rungs": cfg.rungs, "beam": 1,
               "arms": [nm for nm, _ in arms]},
              open(os.path.join(a.out, "refined.json"), "w"), indent=1)
    print(f"  saved -> {a.out}/refined.npz")


if __name__ == "__main__":
    main()
