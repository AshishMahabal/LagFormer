#!/usr/bin/env bash
# Second stage: train the contraction network, refine + polish every first-stage
# estimate on the real held-out set, and build the fold-quality table (Table 2).
# Needs run_stage1.sh first, and the files listed in the README under $LAGFORMER_DATA.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DATA="${LAGFORMER_DATA:-$ROOT/data}"
cd "$ROOT/stage2"
export REFINER_TABLE_H5="${REFINER_TABLE_H5:-$DATA/refiner_table.h5}"
export REFINER_LC_H5="${REFINER_LC_H5:-$DATA/refiner_lc.h5}"

python -m refiner.ladder.train --config refiner/configs/refiner.yaml --out runs/refiner

S1="$ROOT/stage1/runs"
python refine.py --h5 "$DATA/real.h5" --mask held_out --span0 0.0125 \
    --ckpt runs/refiner/best.pt \
    --arm lagformer_s42="$S1/lagformer_s42/real_pred.npz" \
    --arm lagformer_s43="$S1/lagformer_s43/real_pred.npz" \
    --arm lagformer_s44="$S1/lagformer_s44/real_pred.npz" \
    --arm catalogue=CATALOGUE \
    --out runs/real
python polish.py --refined runs/real --h5 "$DATA/real.h5" --out runs/real
python fold_table.py --refined runs/real --polished runs/real --h5 "$DATA/real.h5" \
    --seeds lagformer_s42 lagformer_s43 lagformer_s44
