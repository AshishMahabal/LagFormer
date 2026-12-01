#!/usr/bin/env bash
# First stage: train the three reported seeds, then predict on the real held-out store.
# Data: $LAGFORMER_DATA/synthetic.h5 and $LAGFORMER_DATA/real.h5 (see README).
set -euo pipefail
cd "$(dirname "$0")/stage1"
for seed in 42 43 44; do
  python train.py --config configs/lagformer.yaml --name "lagformer_s${seed}" --seed "${seed}"
  python predict.py --ckpt "runs/lagformer_s${seed}/best.pt" --h5 data/real.h5 \
      --out "runs/lagformer_s${seed}/real_pred.npz"
done
