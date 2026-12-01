# LagFormer: code for the two-stage period estimator

This repository contains the code for the model reported in *LagFormer: regressing periods from sparse, irregularly sampled series* (Tejas Lohia, Matthew Graham, Andrew Drake, Ashish Mahabal; under review at ICLR 2027):

- **Stage 1 (`stage1/`), LagFormer.** A transformer encoder feeds a lag-domain correlogram, which feeds a harmonic comb and a period-axis decoder. The output is a posterior over log10 P. No periodogram or trial-frequency grid is used.
- **Stage 2 (`stage2/`), local refinement.**
  1. A learned contraction ladder (8 rungs, beam 1) runs inside a ±1.25% frequency band around the stage-1 estimate.
  2. A grid-free Gauss–Newton polish follows (K = 8 harmonics, 30 steps).
  3. The fold-quality evaluation against the catalogue produces Table 2.

The configuration files here contain the settings of every reported run. The three seeds differ only in `--seed`.

```
requirements.txt
run_stage1.sh                 train seeds 42/43/44 + predict on the real held-out set
run_stage2.sh                 train the refiner, refine + polish, fold-quality table
splits/heldout_real_ztf.csv   the 17,129 real held-out series (public ZTF light-curve ids)
stage1/
  train.py                    training + validation-based selection + test evaluation
  predict.py                  inference on any store (e.g. the real held-out set)
  configs/lagformer.yaml      the reported configuration (and the ablation switches)
  model/                      encoder, lag correlogram (+ Triton kernels), comb, decoder, HL-Gauss head
  datasets/, processor/       data loading/batching, training loop, metrics
stage2/
  refine.py                   step 1: learned contraction ladder
  polish.py                   step 2: Gauss-Newton polish
  fold_table.py               step 3: fold quality vs. the catalogue (Table 2)
  theta.py                    alignment-averaged Stellingwerf theta
  refiner/                    contraction network (ladder/) and chunk-phasor observable (phasors/)
  refiner/configs/refiner.yaml
```

## Environment

```bash
pip install -r requirements.txt     # Python 3.9, PyTorch 2.5.1 (CUDA 12.1), Triton 3.1
```

Training and evaluation expect one CUDA GPU with 48 GB. Stage 1 keeps the whole synthetic store on the GPU, about 15 GB for 600k series of length 1536. The correlogram runs as Triton kernels on CUDA and falls back to a pure-PyTorch path elsewhere.

## Data

The data files are not part of this repository because of their size: the synthetic store alone is 7.7 GB. All paths resolve under `$LAGFORMER_DATA`, which defaults to `./data`.

| File | Used by | Contents |
|---|---|---|
| `synthetic.h5` | stage 1 (train/val/test) | the synthetic corpus: 600,002 series, 479,747 train / 60,028 val / 60,227 test, template-disjoint |
| `real.h5` | stage 1 `predict.py`, stage 2 | real ZTF r-band series with catalogue periods; bool column `held_out` marks the 17,129 evaluation series |
| `refiner_table.h5`, `refiner_lc.h5` | stage 2 training only | stage-1 start periods and light curves for training the contraction network |

Every light-curve store is an HDF5 file with one row per series, padded to 1536 columns:

- `t` (N, 1536) float64: observation times in days.
- `mag`, `magerr` (N, 1536) float32: magnitudes and their errors.
- `n_valid` (N,) int: number of real observations in each row.
- `log_period` (N,) float32: log10 of the period in days. For `real.h5` this is the catalogue period.
- `oid_source` (N,) int: id of the source template.
- `split` (N,) str, values `train`/`val`/`test`: required by `synthetic.h5`.
- `held_out` (N,) bool: in `real.h5`.
- `snr` and `class`: required by `refiner_lc.h5`.

`refiner_table.h5` has one row per training series with these columns:

- `obj_idx`: row in `refiner_lc.h5`.
- `P_true`: the true period.
- `P_pred_corrected`: the stage-1 start period, kept only when it is within 10% of `P_true`.
- `rel_err_pre`, `harmonic_factor`.
- `split`: 0, 1 or 2.

The real held-out series are listed by public ZTF light-curve id in `splits/heldout_real_ztf.csv`, together with the catalogue period used as the reference.

## Stage 1

Train the three reported seeds. Each run takes about 8.7 h on one RTX 6000 Ada:

```bash
cd stage1
python train.py --config configs/lagformer.yaml --name lagformer_s42 --seed 42
python train.py --config configs/lagformer.yaml --name lagformer_s43 --seed 43
python train.py --config configs/lagformer.yaml --name lagformer_s44 --seed 44
```

Each run writes `runs/<name>/` containing `best.pt`, `config.yaml`, `history.csv`, `test_metrics.json` and `test_pred.npy`:

- Validation Acc10 is scored every second epoch with EMA weights, and the best checkpoint is kept.
- The logit adjustment τ and the decoding rule are then chosen on validation only.
- The test split is scored once, with the chosen checkpoint and settings.

Predict on the real held-out set:

```bash
python predict.py --ckpt runs/lagformer_s42/best.pt --h5 data/real.h5 --out runs/lagformer_s42/real_pred.npz
```

The reported results (Table 1) are:

| Seed | Synthetic test Acc10 | MAE_log | Real held-out Agr10 |
|---|---|---|---|
| 42 | 90.20 | 0.0358 | 80.64 |
| 43 | 90.09 | 0.0362 | 80.76 |
| 44 | 90.24 | 0.0361 | 80.52 |
| mean ± sd | 90.17 ± 0.08 | 0.0360 | 80.64 ± 0.12 |

Each ablation is the same command with one override:

| Ablation | Override |
|---|---|
| no per-candidate CNN | `--comb-cnn-width 0` |
| raw channel only (C = 1) | `--lag-channels 1` |
| K = 54 comb multiples | `--n-harm 54` |
| harmonic hinge off | `--harm-weight 0` |

## Stage 2

1. Train the contraction network on the synthetic training table, selecting on validation. It has 5,018,396 parameters and trains in about 2.1 h:

   ```bash
   cd stage2
   python -m refiner.ladder.train --config refiner/configs/refiner.yaml --out runs/refiner
   ```

2. Refine every estimate with the learned ladder, starting from a band of ±1.25% (`--span0 0.0125`) around the stage-1 period. `catalogue=CATALOGUE` adds the catalogue period itself, which gives the ceiling row:

   ```bash
   DATA=${LAGFORMER_DATA:-../data}
   python refine.py --h5 $DATA/real.h5 --mask held_out --span0 0.0125 --ckpt runs/refiner/best.pt \
       --arm lagformer_s42=../stage1/runs/lagformer_s42/real_pred.npz \
       --arm lagformer_s43=../stage1/runs/lagformer_s43/real_pred.npz \
       --arm lagformer_s44=../stage1/runs/lagformer_s44/real_pred.npz \
       --arm catalogue=CATALOGUE --out runs/real
   ```

3. Apply the Gauss–Newton polish (K = 8, 30 steps):

   ```bash
   python polish.py --refined runs/real --h5 $DATA/real.h5 --out runs/real
   ```

4. Build the fold-quality table (Table 2): θ with 18 bins averaged over 80 bin origins, the gate θ_catalogue < 0.7, and a same-harmonic subset:

   ```bash
   python fold_table.py --refined runs/real --polished runs/real --h5 $DATA/real.h5 \
       --seeds lagformer_s42 lagformer_s43 lagformer_s44
   ```

`refine.py` and `polish.py` also run on the synthetic test split with `--h5 $DATA/synthetic.h5 --split test`, with `--arm lagformer_s42=../stage1/runs/lagformer_s42/test_pred.npy` and `--arm truth=TRUTH`. There the precision can be measured against the true period. Any other period estimate can be added as an extra `--arm name=file.npz`, where the file has a `pred` field holding log10 P. With `--control name`, `fold_table.py` scores that arm on its own same-harmonic subset; this is how the periodogram row of Table 2 is produced.

The reported results (Table 2) are:

| Row | Result |
|---|---|
| Common subset | n = 12,827 |
| First stage only | 0.1% tighter than the catalogue |
| Full (seeds 42/43/44) | 52.8 / 52.6 / 52.9%, [52.0, 53.6] for seed 42 |
| Catalogue through the second stage (ceiling) | 53.7% [52.8, 54.6] |

`run_stage1.sh` and `run_stage2.sh` run all of the above in order.

## Determinism

The correlogram kernels use atomic additions, and the encoder runs in bf16. As a result, repeated runs are not bit-identical:

- Re-evaluating a checkpoint on the same machine reproduces all reported metrics exactly. About 0.5% of individual predictions move by up to about 1e-4 dex.
- Retraining from the same seed gives a different trajectory within the seed-to-seed spread.
