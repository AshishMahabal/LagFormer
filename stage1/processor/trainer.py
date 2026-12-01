"""Period-regression training loop (the first stage) and its final test evaluation.

Checkpoint selection uses validation Acc10 (within 10% of the true period), scored
every `eval_every` epochs with EMA weights. The logit adjustment tau and the
decoding rule are then chosen on validation only, and the selected checkpoint is
scored once on the test split (test_metrics.json, test_pred.npy).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from datasets import balance_weights, logit_adjust, make_batch
from model import build_encoder, build_regressor
from processor.metrics import period_metrics, prior_baselines, regime_report
from processor.runtime import EMA, amp_ctx, cosine_lr, fit_epochs_to_budget


def run_regress(cfg, splits, out_dir, device, gen):
    L, bs = cfg["seq_len"], cfg["batch_size"]
    enc = build_encoder(cfg).to(device)
    net = build_regressor(cfg, enc).to(device)
    n_enc = sum(p.numel() for p in enc.parameters())
    n_all = sum(p.numel() for p in net.parameters())
    print(f"  arch {cfg['arch']} | params {n_all:,} "
          f"(encoder {n_enc:,}, head {n_all - n_enc:,})")

    if cfg["freeze_encoder"]:
        for p in enc.parameters():
            p.requires_grad = False
        enc.eval()
        print("  encoder FROZEN (linear-probe mode)")

    amp = amp_ctx(cfg, device)
    ce_floor, base_m, log_prior = prior_baselines(splits, cfg, device)
    print("  --- reference points ---")
    print(f"  marginal-prior loss floor   : {ce_floor:.4f}   "
          f"(a train loss here means NOTHING about period was learned)")
    print(f"  constant-median-P           : w10 {base_m['within_10pct']:.3f}  "
          f"w20 {base_m['within_20pct']:.3f}")
    print("  ------------------------", flush=True)

    enc_ids = {id(p) for p in enc.parameters()}
    groups = [
        {"params": [p for p in net.parameters() if p.requires_grad and id(p) in enc_ids],
         "lr_scale": cfg.get("enc_lr_mult", 1.0)},
        {"params": [p for p in net.parameters() if p.requires_grad and id(p) not in enc_ids],
         "lr_scale": 1.0}]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    params = [p for g in groups for p in g["params"]]

    ema_decay = float(cfg.get("ema", 0.0))
    ema = EMA(net, ema_decay) if ema_decay > 0.0 else None
    if ema is not None:
        print(f"  weight EMA: decay {ema_decay}")

    tr = splits["train"]
    w_bal = balance_weights(tr["y"], cfg["hl_lo"], cfg["hl_hi"],
                            alpha=cfg.get("balance_alpha", 0.0))
    if w_bal is not None:
        print(f"  period-balanced sampling: alpha {cfg['balance_alpha']}")
    steps_per_epoch = max(1, tr["n"] // bs)
    w_harm = float(cfg.get("harm_weight", 0.0))

    def one_step(i):
        idx = torch.randint(tr["n"], (bs,), device=device, generator=gen)
        t, mag, err, y, pad, la = make_batch(
            tr, idx, L, gen, random_crop=True, obs_dropout=cfg["obs_dropout"])
        with amp():
            logits = net(t, mag, err, pad_mask=pad, logamp=la)
        loss = net.loss(logits, y)
        if w_harm > 0.0:
            loss = loss + w_harm * net.harmonic_loss(
                logits, y, margin=cfg["harm_margin"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    if cfg.get("time_budget_h"):
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * 0.05 * g["lr_scale"]
        cfg["epochs"] = fit_epochs_to_budget(cfg, steps_per_epoch, one_step)
    total = steps_per_epoch * cfg["epochs"]
    warmup = int(0.05 * total)
    harm_warm = int(cfg.get("harm_warmup_frac", 0.15) * total)
    if w_harm > 0.0:
        print(f"  harmonic hinge: weight {w_harm} margin {cfg['harm_margin']} "
              f"nats, ramped in over {harm_warm} steps, ratios 1/2,2,1/3,3",
              flush=True)

    _sub = {}

    def _subset(d, max_n):
        n = d["n"]
        if not max_n or max_n >= n:
            return torch.arange(n, device=device)
        key = id(d)
        if key not in _sub:
            g_sub = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)
            _sub[key] = torch.randperm(n, device=device, generator=g_sub)[:max_n]
        return _sub[key]

    @torch.no_grad()
    def forward_all(d, max_n=None):
        net.eval()
        rows = _subset(d, max_n)
        n = rows.numel()
        lg, ys = [], []
        for i in range(0, n, bs):
            idx = rows[i:i + bs]
            t, mag, err, y, pad, la = make_batch(d, idx, L, gen,
                                                       random_crop=False)
            with amp():
                lg.append(net(t, mag, err, pad_mask=pad, logamp=la).float())
            ys.append(y)
        return torch.cat(lg), torch.cat(ys)

    def score(logits, y, tau=0.0, mode="local"):
        adj = logit_adjust(logits, log_prior, tau)
        m = period_metrics(net.predict(adj, mode).float().cpu().numpy(),
                           y.cpu().numpy())
        m["loss"] = float(net.loss(logits, y))
        return m

    hist, best, step = [], -1.0, 0
    for ep in range(1, cfg["epochs"] + 1):
        net.train()
        if cfg["freeze_encoder"]:
            enc.eval()
        if w_bal is not None:
            perm = torch.multinomial(w_bal, steps_per_epoch * bs, replacement=True)
        else:
            perm = torch.randperm(tr["n"], device=device, generator=gen)
        tl, hl_acc, t0 = 0.0, 0.0, time.time()
        for i in range(steps_per_epoch):
            lr = cosine_lr(step, total, cfg["lr"], warmup)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_scale"]
            idx = perm[i * bs:(i + 1) * bs]
            t, mag, err, y, pad, la = make_batch(
                tr, idx, L, gen, random_crop=True, obs_dropout=cfg["obs_dropout"])
            with amp():
                logits = net(t, mag, err, pad_mask=pad, logamp=la)
            loss = net.loss(logits, y)
            if w_harm > 0.0:
                r = min(1.0, step / max(1, harm_warm))
                h = net.harmonic_loss(logits, y, margin=cfg["harm_margin"])
                loss = loss + w_harm * r * h
                hl_acc += float(h)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if ema is not None:
                ema.update(net)
            tl += loss.item()
            step += 1
        tl /= steps_per_epoch
        hl_acc /= steps_per_epoch

        if ep % cfg["eval_every"] == 0 or ep == cfg["epochs"]:
            if ema is not None:
                ema.store(net)
                ema.copy_to(net)
            lg, yv = forward_all(splits["val"], max_n=cfg["val_subset"])
            vm = score(lg, yv)
            hist.append(dict(epoch=ep, train_loss=tl,
                             **{f"val_{k}": v for k, v in vm.items()}))
            flag = ""
            if vm["within_10pct"] > best:
                best = vm["within_10pct"]
                torch.save({"model": net.state_dict(), "cfg": cfg},
                           os.path.join(out_dir, "best.pt"))
                flag = "  *"
            hstr = f"  harm {hl_acc:.4f}" if w_harm > 0.0 else ""
            print(f"  [regress] ep {ep:03d}/{cfg['epochs']}  train {tl:.4f}{hstr}  | "
                  f"val mae_log {vm['mae_log']:.4f}  w10 {vm['within_10pct']:.3f}  "
                  f"w20 {vm['within_20pct']:.3f}  | {time.time()-t0:.1f}s{flag}",
                  flush=True)
            if ema is not None:
                ema.restore(net)
        else:
            hist.append(dict(epoch=ep, train_loss=tl))
            hstr = f"  harm {hl_acc:.4f}" if w_harm > 0.0 else ""
            print(f"  [regress] ep {ep:03d}/{cfg['epochs']}  train {tl:.4f}{hstr}  "
                  f"| {time.time()-t0:.1f}s", flush=True)

    sd = torch.load(os.path.join(out_dir, "best.pt"), map_location=device,
                    weights_only=False)
    net.load_state_dict(sd["model"])
    lgv, yv = forward_all(splits["val"])
    grid = [(tau, mode) for tau in (0.0, 0.25, 0.5, 0.75, 1.0)
            for mode in ("local", "mean")]
    sel = max(grid, key=lambda g: score(lgv, yv, *g)["within_10pct"])
    tau, mode = sel
    print(f"\n  inference tuned on val: tau {tau}  predict {mode}  "
          f"(val w10 {score(lgv, yv, tau, mode)['within_10pct']:.3f})")

    lgt, yt = forward_all(splits["test"])
    tm = score(lgt, yt, tau, mode)
    pred = net.predict(logit_adjust(lgt, log_prior, tau), mode).float().cpu().numpy()
    rr = regime_report(pred, yt.cpu().numpy())

    print("\n  === TEST (best-val checkpoint, template-disjoint split) ===")
    print(f"  LagFormer           : mae_log {tm['mae_log']:.4f}  mre {tm['mre']:.4f}  "
          f"w10 {tm['within_10pct']:.3f}  w20 {tm['within_20pct']:.3f}")
    print("  by regime:  " + "   ".join(
        f"{k} n={v['n']} w10={v['w10']:.3f}" for k, v in rr["regimes"].items()))
    print("  aliases:    " + "   ".join(f"{k} {v:.3f}" for k, v in rr["aliases"].items()))
    g = torch.softmax(net.pool.gamma.detach(), 0).cpu().numpy()
    print("  gamma (input, block1..M): " + "  ".join(f"{x:.3f}" for x in g))

    with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
        json.dump({"test": tm, "gamma": g.tolist(),
                   "inference": {"tau": tau, "predict_mode": mode},
                   **rr,
                   "baseline_constant_median_P": base_m,
                   "baseline_marginal_loss_floor": ce_floor},
                  f, indent=2)
    np.save(os.path.join(out_dir, "test_pred.npy"),
            np.stack([pred, yt.cpu().numpy()]))
    return hist
