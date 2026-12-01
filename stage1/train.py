"""Train the LagFormer first stage (period regression) and score it on the test split.

    python train.py --config configs/lagformer.yaml --name lagformer_s42 --seed 42

Writes runs/<name>/{best.pt, config.yaml, history.csv, test_metrics.json,
test_pred.npy}. Any integer/float key of the config can be overridden on the
command line, e.g. --n-harm 54 or --comb-cnn-width 0 (the ablations of the paper).
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
import yaml

from datasets import load_splits
from paths import DEFAULT_CONFIG, resolve, run_dir
from processor import run_regress, shrink_splits

INT_KEYS = ("epochs", "batch_size", "seed", "seq_len", "d_model", "n_blocks",
            "n_heads", "ffn_hidden", "eval_every", "cnn_width", "cnn_layers",
            "lag_channels", "n_harm", "comb_width", "lag_chunk", "lag_refine",
            "val_subset", "comb_cnn_width", "comb_cnn_layers", "comb_cnn_kp")
FLOAT_KEYS = ("lr", "dropout", "weight_decay", "balance_alpha", "obs_dropout",
              "enc_lr_mult", "lag_kappa", "time_budget_h", "harm_weight",
              "harm_margin", "harm_warmup_frac", "ema")
STR_KEYS = ("device", "h5_path")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--name", default=None)
    ap.add_argument("--smoke-n", type=int, default=None,
                    help="cap every split at N rows (smoke tests only)")
    for k in INT_KEYS:
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=None)
    for k in FLOAT_KEYS:
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=None)
    for k in STR_KEYS:
        ap.add_argument(f"--{k.replace('_', '-')}", default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        raw = yaml.safe_load(f)
    cfg = {**raw["model"], **raw["data"], **raw["regress"]}
    for k in INT_KEYS + FLOAT_KEYS + STR_KEYS:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    cfg.setdefault("freeze_encoder", False)

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])

    name = args.name or f"lagformer_s{cfg['seed']}"
    out_dir = run_dir(name)
    os.makedirs(out_dir, exist_ok=True)
    h5 = resolve(cfg["h5_path"])

    print(f"=== LagFormer | {name} | {device} ===")
    t0 = time.time()
    splits = load_splits(h5, cfg["train_frac"], cfg["val_frac"], cfg["split_seed"],
                         device=str(device),
                         split_from_file=cfg.get("split_from_file", False))
    if args.smoke_n:
        splits = shrink_splits(splits, args.smoke_n)
        cfg["smoke_n"] = args.smoke_n
        print(f"  ** SMOKE: splits capped at {args.smoke_n} rows each **")
    print(f"  {h5}")
    print(f"  train {splits['train']['n']:,} | val {splits['val']['n']:,} | "
          f"test {splits['test']['n']:,}  (template-disjoint)  "
          f"[{time.time()-t0:.1f}s to GPU]", flush=True)

    hist = run_regress(cfg, splits, out_dir, device, gen)

    with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
        keys = sorted({k for r in hist for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(hist)
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"\n  total {time.time()-t0:.1f}s  ->  {out_dir}")


if __name__ == "__main__":
    main()
