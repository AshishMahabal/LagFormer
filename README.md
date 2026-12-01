# LagFormer

**Regressing periods from sparse, irregularly sampled series**

Tejas Lohia, Matthew Graham, Andrew Drake, Ashish Mahabal · *under review at ICLR 2027*

LagFormer estimates the period of a sparse, irregularly sampled series **without searching a grid of trial frequencies**. A transformer encodes every observation, an exact correlogram measures self-similarity on a logarithmic lag axis, and a harmonic comb reads all multiples of each candidate period at once. The output is a distribution over log-period. A light second stage then sharpens the estimate inside the selected harmonic.

![Raw and folded light curves](assets/lagformer_folds.png)

*Four held-out ZTF light curves. **Top:** the raw series, 749 to 1,536 sparse, irregular observations spread over 4.4 to 6 years. **Bottom:** the same points folded at LagFormer's period $\hat P$ (two cycles shown). Colour is observation time, so a wrong period would smear the fold into a colour gradient. θ is the fold dispersion at $\hat P$ (lower is tighter), and θ\* is the same at the published catalogue period.*

---

## Highlights

- **No frequency grid.** A periodogram's grid must get finer as the record gets longer, and its tallest peak can be a harmonic of the true period. LagFormer works on a log-lag axis instead, where a fixed relative resolution covers lags from minutes to years.
- **Exact correlogram, no interpolation.** Every pair of observations is binned by its time difference, so arbitrary sampling is handled as is. Raw values are compared alongside 23 channels learned by the encoder, which makes the readout robust to outliers and corrupted nights.
- **Harmonic comb.** Each period bin spans a whole number of lag bins, so the multiples *P, 2P, …, 218P* of every candidate period sit at fixed offsets. A shared per-candidate CNN gathers them, and a decoder outputs a posterior over 512 log-period bins.
- **Grid-free refinement.** A learned contraction ladder and a Gauss–Newton Fourier polish refine the period within the chosen multiple. Neither runs a periodogram or PDM search.

## Results

### Synthetic series (true period known)

Test split, 60,227 series with waveforms unseen in training. Acc₁₀ is the share of estimates within 10% of the true period; MAE_log is the mean absolute error in log₁₀ P. LagFormer is the mean ± sd over three seeds.

| Method | Acc₁₀ (%) ↑ | MAE_log ↓ |
|---|---:|---:|
| Lomb–Scargle periodogram | 69.27 | 0.1093 |
| PDM | 85.04 | 0.0617 |
| Conditional entropy | 82.16 | 0.0834 |
| Windowed-periodogram CNN (retrained) | 25.72 | 0.1945 |
| Irregular-sampling encoder (retrained) | 16.43 | 0.3981 |
| FAN encoder (retrained) | 17.07 | 0.3792 |
| ACF-input network (LagFormer, raw values only) | 89.51 | 0.0379 |
| **LagFormer** | **90.17 ± 0.08** | **0.0360** |

The learned channels matter most under corruption. With 10% outliers, the full model reaches 56.25% Acc₁₀, compared with 47.01% for raw values only (+9.2 points).

### Real survey series (17,129 held-out ZTF light curves)

On real data the true period is unknown, so the complete estimator is judged by **fold quality**: Stellingwerf PDM θ of the series folded at each method's own final period (18 phase bins averaged over 80 bin origins; lower is tighter). θ prefers harmonics, so "tighter" and "worse" are counted only on series where both periods pick the same multiple. "Too short" counts series where a label-free odd-harmonic F-test shows the data repeat only at twice the period.

| Period source (seed 42) | Tighter than catalogue | Worse than catalogue | Too short | θ < 0.4, not too short |
|---|---:|---:|---:|---:|
| Published catalogue | — | — | 1,553 | 10,435 |
| PDM | — | — | 2,228 | 9,583 |
| **LagFormer** | **7,167** | 6,588 | **1,154** | **10,502** |

On synthetic series, 3.5% of LagFormer's periods with θ < 0.4 are wrong, against 9.5% for PDM, so a tight fold from LagFormer is more often a correct period. On the real set, LagFormer's first stage also agrees with the catalogue period on 80.64 ± 0.12% of series (within 10%).

### Cost

Processor time per series on one CPU thread, median over 96 real series:

| Estimator | ms / series |
|---|---:|
| Lomb–Scargle (~10⁶ trial frequencies) | 3,586 |
| PDM | 10,811 |
| Conditional entropy | 21,020 |
| **LagFormer, stage 1** | **1,339** |
| Stage 2: learned contraction (8 rungs) | 80 |
| Stage 2: Gauss–Newton polish (30 steps) | 6 |

---

## Repository layout

```
run_stage1.sh                 train seeds 42/43/44 and predict on the real held-out set
run_stage2.sh                 train the refiner, refine + polish, fold-quality table
requirements.txt
splits/heldout_real_ztf.csv   the 17,129 real held-out series (public ZTF ids + catalogue period)
stage1/                       LagFormer
  train.py                    training, validation-based selection, test evaluation
  predict.py                  inference on any HDF5 store
  configs/lagformer.yaml      the reported configuration (and ablation switches)
  model/                      encoder, lag correlogram (+ Triton kernels), comb, decoder, HL-Gauss head
  datasets/, processor/       data loading, training loop, metrics
stage2/                       local refinement
  refine.py                   learned contraction ladder
  polish.py                   Gauss–Newton Fourier polish
  fold_table.py               fold quality against the catalogue
  theta.py                    alignment-averaged Stellingwerf θ (GPU)
  refiner/                    contraction network (ladder/) and chunk-phasor observable (phasors/)
assets/                       figures for this README
```

## Installation

```bash
git clone https://github.com/AshishMahabal/LagFormer.git
cd LagFormer
pip install -r requirements.txt   # Python 3.9, PyTorch 2.5.1 (CUDA 12.1), Triton 3.1
```

Training expects one CUDA GPU with 48 GB, because stage 1 keeps the whole synthetic store on the GPU (about 15 GB for 600k series of length 1536). The correlogram runs as Triton kernels on CUDA and falls back to pure PyTorch elsewhere.

## Data

Data files and checkpoints are not in this repository because of their size (the synthetic store alone is 7.7 GB). All paths resolve under `$LAGFORMER_DATA`, which defaults to `./data`.

| File | Used by | Contents |
|---|---|---|
| `synthetic.h5` | stage 1 train/val/test | 600,002 synthetic series: 479,747 train / 60,028 val / 60,227 test, split by waveform template |
| `real.h5` | stage 1 `predict.py`, stage 2 | real ZTF r-band series with catalogue periods; bool column `held_out` marks the 17,129 evaluation series |
| `refiner_table.h5`, `refiner_lc.h5` | stage 2 training only | stage-1 start periods and light curves for training the contraction network |

Each light-curve store is an HDF5 file with one row per series, padded to 1536 observations:

| Key | Shape / type | Meaning |
|---|---|---|
| `t` | (N, 1536) float64 | observation times (days) |
| `mag`, `magerr` | (N, 1536) float32 | values and their reported errors |
| `n_valid` | (N,) int | number of real observations per row |
| `log_period` | (N,) float32 | log₁₀ period in days (catalogue period for `real.h5`) |
| `oid_source` | (N,) int | source-template id |
| `split` | (N,) str | `train` / `val` / `test` (`synthetic.h5`) |
| `held_out` | (N,) bool | evaluation series (`real.h5`) |
| `snr`, `class` | (N,) | required by `refiner_lc.h5` |

`refiner_table.h5` has one row per training series: `obj_idx` (row in `refiner_lc.h5`), `P_true`, `P_pred_corrected` (stage-1 start period, kept only within 10% of `P_true`), `rel_err_pre`, `harmonic_factor`, and `split` (0/1/2).

The real held-out series are listed by public ZTF light-curve id in `splits/heldout_real_ztf.csv`, with the catalogue period used as reference.

## Quick start

Run everything in order:

```bash
export LAGFORMER_DATA=/path/to/data
bash run_stage1.sh   # three seeds + predictions on the real held-out set
bash run_stage2.sh   # refiner training, refine + polish, fold-quality table
```

Predict with a trained checkpoint on any store in the format above:

```bash
cd stage1
python predict.py --ckpt runs/lagformer_s42/best.pt --h5 data/real.h5 --out runs/lagformer_s42/real_pred.npz
```

The output `.npz` holds `pred`, the estimated log₁₀ P per row.

## Stage 1: LagFormer

Train the three reported seeds (about 8.7 h each on one RTX 6000 Ada):

```bash
cd stage1
python train.py --config configs/lagformer.yaml --name lagformer_s42 --seed 42
python train.py --config configs/lagformer.yaml --name lagformer_s43 --seed 43
python train.py --config configs/lagformer.yaml --name lagformer_s44 --seed 44
```

Each run writes `runs/<name>/` with `best.pt`, `config.yaml`, `history.csv`, `test_metrics.json` and `test_pred.npy`. Selection uses validation only: validation Acc₁₀ is scored every second epoch with EMA weights, the best checkpoint is kept, and the logit adjustment τ and decoding rule are chosen on validation. The test split is scored once.

Expected results:

| Seed | Synthetic Acc₁₀ | MAE_log | Real held-out Agr₁₀ |
|---|---:|---:|---:|
| 42 | 90.20 | 0.0358 | 80.64 |
| 43 | 90.09 | 0.0362 | 80.76 |
| 44 | 90.24 | 0.0361 | 80.52 |
| mean ± sd | 90.17 ± 0.08 | 0.0360 | 80.64 ± 0.12 |

Ablations are the same command with one override:

| Ablation | Override |
|---|---|
| no per-candidate CNN | `--comb-cnn-width 0` |
| raw values only (C = 1) | `--lag-channels 1` |
| K = 54 comb multiples | `--n-harm 54` |
| harmonic hinge off | `--harm-weight 0` |

## Stage 2: local refinement

1. **Train the contraction network** (5.0M parameters, about 2.1 h), selecting on validation:

   ```bash
   cd stage2
   python -m refiner.ladder.train --config refiner/configs/refiner.yaml --out runs/refiner
   ```

2. **Refine** every estimate with the learned ladder inside a ±1.25% band around the stage-1 period. `catalogue=CATALOGUE` also refines the catalogue period itself (the ceiling row):

   ```bash
   DATA=${LAGFORMER_DATA:-../data}
   python refine.py --h5 $DATA/real.h5 --mask held_out --span0 0.0125 --ckpt runs/refiner/best.pt \
       --arm lagformer_s42=../stage1/runs/lagformer_s42/real_pred.npz \
       --arm lagformer_s43=../stage1/runs/lagformer_s43/real_pred.npz \
       --arm lagformer_s44=../stage1/runs/lagformer_s44/real_pred.npz \
       --arm catalogue=CATALOGUE --out runs/real
   ```

3. **Polish** with Gauss–Newton (K = 8 harmonics, 30 steps):

   ```bash
   python polish.py --refined runs/real --h5 $DATA/real.h5 --out runs/real
   ```

4. **Fold quality** against the catalogue (θ with 18 bins averaged over 80 origins; series enter if the catalogue period folds with θ < 0.7; same-harmonic comparison):

   ```bash
   python fold_table.py --refined runs/real --polished runs/real --h5 $DATA/real.h5 \
       --seeds lagformer_s42 lagformer_s43 lagformer_s44
   ```

   On the common subset where all three seeds pick the catalogue's multiple (n = 12,827), the polished LagFormer period folds more tightly than the catalogue period on 52.8 / 52.6 / 52.9% of series (seeds 42/43/44; 95% CI [52.0, 53.6] for seed 42). The first-stage estimate alone is tighter on 0.1%, and the catalogue period passed through the same second stage reaches 53.7% [52.8, 54.6].

`refine.py` and `polish.py` also run on the synthetic test split (`--h5 $DATA/synthetic.h5 --split test`, with `--arm lagformer_s42=../stage1/runs/lagformer_s42/test_pred.npy --arm truth=TRUTH`), where precision is measured against the true period. Any other estimator can be added as `--arm name=file.npz`, with log₁₀ P in a `pred` field. With `--control name`, `fold_table.py` scores that arm on its own same-harmonic subset; this is how the periodogram row is produced.

> **Note.** `fold_table.py` reproduces the fold-quality comparison of the original submission. The per-method counts in the [real-data table above](#real-survey-series-17129-held-out-ztf-light-curves) (too-short F-test, θ < 0.4 among periods not too short, PDM at its own period) come from the revised paper and are computed on the same stage-2 outputs with additional evaluation scripts not included here.

## Reproducibility

- Every reported configuration is in `stage1/configs/lagformer.yaml` and `stage2/refiner/configs/refiner.yaml`; the three seeds differ only in `--seed`.
- Re-evaluating a checkpoint on the same machine reproduces all reported metrics exactly; about 0.5% of individual predictions move by up to ~1e-4 dex.
- Training is not bit-identical: the correlogram kernels use atomic additions and the encoder runs in bf16. Retraining from the same seed gives a different trajectory within the seed-to-seed spread.

## Citation

```bibtex
@misc{lohia2026lagformer,
  title  = {LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series},
  author = {Lohia, Tejas and Graham, Matthew and Drake, Andrew and Mahabal, Ashish},
  year   = {2026},
  note   = {Under review at ICLR 2027}
}
```

## Contact

Tejas Lohia — tejas.lohia@iitgn.ac.in
