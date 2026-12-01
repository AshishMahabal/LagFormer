"""Train the second-stage contraction network on synthetic data.

    cd stage2
    python -m refiner.ladder.train --config refiner/configs/refiner.yaml --out runs/refiner

Selection is on validation (fraction within 1e-3 of the true period); writes
<out>/best.pt, last.pt, config.yaml, history.json.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_config, save_config
from .data import TABLE_H5, dataset, make_loader
from .ladder import rollout
from .net import LagMixture


def _w(pred, true, th):
    return float((np.abs(pred - true) / true < th).mean())


@torch.no_grad()
def evaluate(model, loader, cfg, device) -> dict:
    model.eval()
    P0s, Ps, Ts = [], [], []
    for b in loader:
        out = rollout(model, b["t"].to(device), b["mag"].to(device),
                      b["magerr"].to(device), b["mask"].to(device),
                      b["P0"].to(device), cfg, P_true=None, train=False)
        P0s.append(b["P0"].numpy())
        Ps.append(out["P"].cpu().numpy())
        Ts.append(b["P_true"].numpy())
    P0 = np.concatenate(P0s); P = np.concatenate(Ps); T = np.concatenate(Ts)
    return {"n": int(len(T)),
            "pre_w20": _w(P0, T, 1e-3), "w20": _w(P, T, 1e-3),
            "pre_w1": _w(P0, T, 1e-2), "w1": _w(P, T, 1e-2),
            "w10": _w(P, T, 1e-1),
            "median_rel": float(np.median(np.abs(P - T) / T))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/refiner")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=3000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-gold-keep", action="store_true",
                    help="ablate the beam's teacher forcing")
    for f in ("epochs", "batch_size", "rungs", "beam", "n_comp", "n_lag",
              "d_model", "depth", "heads", "num_workers", "seed"):
        ap.add_argument(f"--{f.replace('_', '-')}", type=int, default=None)
    for f in ("lr", "chunk_frac", "span0", "k_sigma", "discount", "w_contains",
              "dropout"):
        ap.add_argument(f"--{f.replace('_', '-')}", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    over = {k: getattr(args, k) for k in
            ("epochs", "batch_size", "rungs", "beam", "n_comp", "n_lag",
             "d_model", "depth", "heads", "num_workers", "seed", "lr",
             "chunk_frac", "span0", "k_sigma", "discount", "w_contains",
             "dropout") if getattr(args, k) is not None}
    if over:
        cfg = cfg.replace(**over)
    if args.no_gold_keep:
        cfg = cfg.replace(gold_keep=False)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    tr = dataset("train", limit=args.limit, seed=cfg.seed)
    va = dataset("val", limit=args.val_limit, seed=cfg.seed)
    trl = make_loader(tr, cfg.batch_size, cfg.num_workers, shuffle=True)
    val = make_loader(va, cfg.batch_size, cfg.num_workers)
    print(f"table {TABLE_H5}\ntrain {len(tr)}  val {len(va)}  device {device}",
          flush=True)

    model = LagMixture(cfg).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device)["model"])
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}"
          f"   reach {cfg.reach:.2f} cycles   evaluations/object {cfg.rungs * cfg.beam}",
          flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = max(cfg.epochs * len(trl), 1)
    warm = max(int(cfg.warmup_frac * steps), 1)

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        p = (s - warm) / max(steps - warm, 1)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    hist, best = [], -1.0

    for ep in range(cfg.epochs):
        model.train()
        t0, tot, seen, ins = time.time(), 0.0, 0, []
        for b in trl:
            res = rollout(model, b["t"].to(device), b["mag"].to(device),
                          b["magerr"].to(device), b["mask"].to(device),
                          b["P0"].to(device), cfg,
                          P_true=b["P_true"].to(device), train=True)
            loss = res["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step(); sched.step()
            n = len(b["P0"])
            tot += float(loss) * n; seen += n
            ins.append(res["stats"][-1]["frac_inside"])
        m = evaluate(model, val, cfg, device)
        m.update(epoch=ep, train_loss=tot / max(seen, 1),
                 final_rung_inside=float(np.mean(ins)),
                 lr=sched.get_last_lr()[0], secs=time.time() - t0)
        hist.append(m)
        flag = ""
        if m["w20"] > best:
            best = m["w20"]
            torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(),
                        "epoch": ep, "val": m}, out / "best.pt")
            flag = "  <-- best"
        torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(),
                    "epoch": ep, "val": m}, out / "last.pt")
        print(f"ep {ep:3d}  loss {m['train_loss']:8.4f}  val w20 {m['w20']:.4f}"
              f"  (pre {m['pre_w20']:.4f})  w1 {m['w1']:.4f}"
              f"  inside {m['final_rung_inside']:.3f}  {m['secs']:.0f}s{flag}",
              flush=True)
        json.dump({"config": cfg.to_dict(), "table": str(TABLE_H5),
                   "history": hist, "best_val_w20": best},
                  open(out / "history.json", "w"), indent=2)
    print(f"\nbest val w20 {best:.4f} -> {out}/best.pt")


if __name__ == "__main__":
    main()
