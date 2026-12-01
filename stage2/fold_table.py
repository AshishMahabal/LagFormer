"""Second stage, step 3: fold quality against the reference period (Table 2 of the paper).

For every period source the observations are folded and scored with the
alignment-averaged Stellingwerf theta (18 phase bins, 80 bin origins; theta.py).
A series enters the comparison only if the reference period itself folds
(theta < 0.7), and theta is only compared between periods at the same harmonic
(within 10%). Reported: the share of series on which each estimate folds more
tightly than the reference period (with a 2,000-resample bootstrap interval),
for the first-stage estimate alone, after the ladder, and after the polish, on
the common subset where every seed agrees with the reference; plus the
reference itself refined (the ceiling) and an optional control arm on its own
same-harmonic subset.

    python fold_table.py --refined runs/real --polished runs/real --h5 data/real.h5 \\
        --seeds lagformer_s42 lagformer_s43 lagformer_s44 --control periodogram
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from theta import load_rows, theta_all_nbins

GATE, W10 = 0.7, 0.10


def ci(rng, d, n=2000):
    v = [(d[rng.integers(0, len(d), len(d))] > 0).mean() for _ in range(n)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def theta(h5, rows, P, nb, dev, batch=384):
    t_all, mag_all, nv = load_rows(h5, rows)
    out = np.zeros(P.shape)
    for i0 in range(0, len(rows), batch):
        i1 = min(i0 + batch, len(rows))
        L = int(nv[i0:i1].max())
        t = torch.from_numpy(t_all[i0:i1, :L]).to(dev)
        mg = torch.from_numpy(mag_all[i0:i1, :L].astype(np.float64)).to(dev)
        valid = torch.arange(L, device=dev)[None, :] < torch.from_numpy(nv[i0:i1]).to(dev)[:, None]
        t = (t - t.min(1, keepdim=True).values) * valid
        r = theta_all_nbins(t, mg, valid, torch.from_numpy(P[i0:i1]).to(dev), nbins=(nb,))
        out[i0:i1] = r[nb].cpu().numpy()
    return out


def common_table(T, cols, seeds, control):
    rng = np.random.default_rng(0)
    Pcat = cols["cat"]
    common = T["cat"] < GATE
    for s in seeds:
        common &= np.abs(cols["pol_" + s] / Pcat - 1) < W10
    for k in ["cat", "catpol"] + [p + s for s in seeds for p in ("raw_", "ref_", "pol_")]:
        common &= np.isfinite(T[k])
    r = {"n": int(common.sum()), "cat_median": float(np.median(T["cat"][common]))}
    for tag in ("raw_", "ref_", "pol_"):
        w = [float((T["cat"][common] - T[tag + s][common] > 0).mean()) for s in seeds]
        m = [float(np.median(T[tag + s][common])) for s in seeds]
        r[tag] = {"median": m, "win": w,
                  "ci": list(ci(rng, T["cat"][common] - T[tag + seeds[0]][common]))}
    d = T["cat"][common] - T["catpol"][common]
    r["ceiling"] = {"win": float((d > 0).mean()), "ci": list(ci(rng, d)),
                    "median": float(np.median(T["catpol"][common]))}
    if control:
        sg = (T["cat"] < GATE) & (np.abs(cols["ctl_pol"] / Pcat - 1) < W10) \
            & np.isfinite(T["ctl_pol"]) & np.isfinite(T["cat"])
        r["control"] = {"n": int(sg.sum()),
                        "win": float((T["cat"][sg] - T["ctl_pol"][sg] > 0).mean())}
    return r


def own_subsets(T, cols, seeds, control):
    rng = np.random.default_rng(0)
    Pcat = cols["cat"]
    g = T["cat"] < GATE
    keys = [("catalogue/polished (the ceiling)", "catpol")]
    for s in seeds:
        keys += [(s + "/refined", "ref_" + s), (s + "/refined+polish", "pol_" + s)]
    if control:
        keys += [(control + "/refined", "ctl_ref"), (control + "/refined+polish", "ctl_pol")]
    out = {}
    for name, k in keys:
        s = g & (np.abs(cols[k] / Pcat - 1) < W10)
        x, y = T[k][s], T["cat"][s]
        ok = np.isfinite(x) & np.isfinite(y)
        d = y[ok] - x[ok]
        lo, hi = ci(rng, d)
        out[name] = {"n": int(len(d)), "median": float(np.median(x[ok])),
                     "median_cat": float(np.median(y[ok])), "win": float((d > 0).mean()),
                     "win_ci": [lo, hi], "mean_delta": float(d.mean())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refined", required=True, help="output dir of refine.py")
    ap.add_argument("--polished", required=True, help="output dir of polish.py")
    ap.add_argument("--h5", required=True)
    ap.add_argument("--seeds", nargs="+", required=True, help="arm names of the model runs")
    ap.add_argument("--control", default=None, help="optional arm scored on its own subset")
    ap.add_argument("--nbins", type=int, default=18)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--out", default=None, help="json (default: <polished>/fold_table.json)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"

    z = np.load(os.path.join(a.polished, "polished.npz"))
    f = np.load(os.path.join(a.refined, "refined.npz"))
    names, rows, P0, P1 = list(z["names"]), z["rows"], z["P0"], z[f"P_K{a.K}"]
    if "catalogue" not in names:
        raise SystemExit("fold_table needs a `catalogue` arm (refine.py --arm catalogue=CATALOGUE)")
    ir = names.index("catalogue")
    cols = {"cat": P0[:, ir], "catpol": P1[:, ir]}
    if a.control:
        cols["ctl_ref"] = P0[:, names.index(a.control)]
        cols["ctl_pol"] = P1[:, names.index(a.control)]
    for s in a.seeds:
        cols["raw_" + s] = f["P_" + s][:len(rows)]
        cols["ref_" + s] = P0[:, names.index(s)]
        cols["pol_" + s] = P1[:, names.index(s)]
    th = theta(a.h5, rows, np.stack(list(cols.values()), 1), a.nbins, dev)
    T = {k: th[:, j] for j, k in enumerate(cols)}
    rep = {"nbins": a.nbins, "alignments": 1440 // a.nbins, "gate": GATE, "harmonic_tol": W10,
           "common": common_table(T, cols, a.seeds, a.control),
           "own_subsets": own_subsets(T, cols, a.seeds, a.control)}
    out = a.out or os.path.join(a.polished, "fold_table.json")
    json.dump(rep, open(out, "w"), indent=1)

    c = rep["common"]
    pct = lambda v: f"{100 * v:.1f}"
    print(f"common subset n = {c['n']:,}  (theta_cat < {GATE}, all seeds at the catalogue harmonic)")
    print(f"  folds tighter than the catalogue period, % (per seed):")
    for tag, lab in (("raw_", "first stage only"), ("ref_", "+ ladder"), ("pol_", "+ polish (full)")):
        lo, hi = c[tag]["ci"]
        print(f"    {lab:18s} {' / '.join(pct(w) for w in c[tag]['win'])}   "
              f"[{pct(lo)}, {pct(hi)}] ({a.seeds[0]})")
    lo, hi = c["ceiling"]["ci"]
    print(f"    catalogue, second stage (ceiling) {pct(c['ceiling']['win'])} [{pct(lo)}, {pct(hi)}]")
    if a.control:
        g = rep["own_subsets"][a.control + "/refined+polish"]
        lo, hi = g["win_ci"]
        print(f"    {a.control}, full (own subset n={g['n']:,}) {pct(g['win'])} [{pct(lo)}, {pct(hi)}]")
    print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
