"""Second stage, step 2: grid-free Gauss-Newton polish of the ladder output.

For a fixed frequency the K-harmonic Fourier model (plus a constant) is fitted by
weighted least squares with weights 1/e^2 normalised to mean one; chi^2(nu) and
its frequency derivative are then closed-form, and a Gauss-Newton step (trust
region |dnu| <= 2e-3 nu, accepted only if chi^2 does not increase) is taken.
K = 8, 30 steps. No trial frequencies are enumerated.

    python polish.py --refined runs/real --h5 data/real.h5 --out runs/real

Every refined arm (Pref_<arm>) is polished. A reference arm named `catalogue`
(or `truth`) is polished from its unrefined input value, as in the paper.
Writes <out>/polished.npz with rows, names, P0 (input to the polish) and P_K8.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from theta import load_rows


def design_solve(t, mag, w, nu, K, ridge=1e-10):
    B, L = t.shape
    k = torch.arange(1, K + 1, device=t.device, dtype=torch.float64).view(1, K, 1)
    ph = 2 * np.pi * k * nu.view(B, 1, 1) * t.unsqueeze(1)
    c, s = torch.cos(ph), torch.sin(ph)
    X = torch.cat([torch.ones(B, 1, L, dtype=t.dtype, device=t.device), c, s], 1)
    Xw = X * w.unsqueeze(1)
    A = Xw @ X.transpose(1, 2)
    b = (Xw * mag.unsqueeze(1)).sum(-1, keepdim=True)
    A = A + ridge * torch.eye(A.shape[-1], dtype=A.dtype, device=A.device) * \
        A.diagonal(dim1=-2, dim2=-1).abs().amax(-1).view(B, 1, 1).clamp_min(1.0)
    coef = torch.linalg.solve(A, b)
    fit = (coef * X).sum(1)
    a_k, b_k = coef[:, 1:K + 1], coef[:, K + 1:]
    dfit = (2 * np.pi * k * t.unsqueeze(1) * (-a_k.view(B, K, 1) * s
                                              + b_k.view(B, K, 1) * c)).sum(1)
    r = mag - fit
    return r, dfit, (w * r * r).sum(-1)


@torch.no_grad()
def polish(t, mag, w, P0, K=8, steps=30, trust=2e-3):
    nu = 1.0 / P0
    r, dfit, chi2 = design_solve(t, mag, w, nu, K)
    for _ in range(steps):
        g = -2.0 * (w * r * dfit).sum(-1)
        h = 2.0 * (w * dfit * dfit).sum(-1)
        step = torch.where(h > 0, -g / h.clamp_min(1e-30), torch.zeros_like(g))
        step = torch.clamp(step, -trust * nu.abs(), trust * nu.abs())
        nu_try = nu + step
        r2, dfit2, chi2_2 = design_solve(t, mag, w, nu_try, K)
        take = chi2_2 <= chi2
        nu = torch.where(take, nu_try, nu)
        r = torch.where(take.unsqueeze(1), r2, r)
        dfit = torch.where(take.unsqueeze(1), dfit2, dfit)
        chi2 = torch.where(take, chi2_2, chi2)
    return 1.0 / nu


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refined", required=True, help="output dir of refine.py")
    ap.add_argument("--h5", required=True)
    ap.add_argument("--split", default="")
    ap.add_argument("--mask", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--harmonics", type=int, nargs="+", default=[8])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    d = np.load(os.path.join(a.refined, "refined.npz"))
    rows = d["rows"]
    if a.limit:
        rows = rows[:a.limit]
    n = len(rows)
    ref = ("catalogue" if "P_catalogue" in d.files else
           "truth" if "P_truth" in d.files else None)
    arms = {ref: d[f"P_{ref}"][:n]} if ref else {}
    for k in d.files:
        if k.startswith("Pref_") and k[5:] != ref:
            arms[k[5:]] = d[k][:n]
    names = list(arms)
    P0 = np.stack([arms[k] for k in names], 1)
    print(f"{n:,} rows | reference {ref!r} | polishing {names}", flush=True)

    t_all, mag_all, nv = load_rows(a.h5, rows)
    with __import__("h5py").File(a.h5, "r") as f:
        err_all = f["magerr"][:][rows][:, :t_all.shape[1]].astype(np.float64)

    out = {K: np.zeros_like(P0) for K in a.harmonics}
    t0 = time.time()
    for i0 in range(0, n, a.batch_size):
        i1 = min(i0 + a.batch_size, n)
        L = int(nv[i0:i1].max())
        t = torch.from_numpy(t_all[i0:i1, :L]).to(dev)
        mg = torch.from_numpy(mag_all[i0:i1, :L].astype(np.float64)).to(dev)
        er = torch.from_numpy(err_all[i0:i1, :L]).to(dev)
        idx = torch.arange(L, device=dev)[None, :]
        valid = (idx < torch.from_numpy(nv[i0:i1]).to(dev)[:, None])
        t = (t - t.min(1, keepdim=True).values) * valid
        w = torch.where(valid, 1.0 / er.clamp_min(1e-3) ** 2, torch.zeros_like(er))
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-30) * valid.sum(-1, keepdim=True)
        mg = mg * valid
        for K in a.harmonics:
            for j in range(len(names)):
                Pb = torch.from_numpy(P0[i0:i1, j]).to(dev)
                out[K][i0:i1, j] = polish(t, mg, w, Pb, K=K, steps=a.steps).cpu().numpy()
        if i0 % (a.batch_size * 40) == 0:
            print(f"    {i1:,}/{n:,}  {time.time() - t0:.0f}s", flush=True)
    print(f"  polish: {time.time() - t0:.0f}s", flush=True)

    np.savez(os.path.join(a.out, "polished.npz"), rows=rows, names=np.array(names),
             P0=P0, **{f"P_K{K}": v for K, v in out.items()})
    json.dump({"h5": os.path.basename(a.h5), "n": int(n), "reference": ref, "names": names,
               "harmonics": a.harmonics, "steps": a.steps,
               "median_abs_dlogP": {str(K): {nm: float(np.median(np.abs(
                   np.log10(out[K][:, j] / P0[:, j])))) for j, nm in enumerate(names)}
                   for K in a.harmonics}},
              open(os.path.join(a.out, "polish_meta.json"), "w"), indent=1)
    for K in a.harmonics:
        s = "  ".join(f"{nm}={np.median(np.abs(np.log10(out[K][:, j] / P0[:, j]))):.2e}"
                      for j, nm in enumerate(names))
        print(f"  K={K} median |dlog10 P| moved: {s}")
    print(f"  saved -> {a.out}/polished.npz")


if __name__ == "__main__":
    main()
