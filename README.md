<div align="center">

# LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series

**Tejas Lohia**<sup>1</sup> · **Matthew Graham**<sup>2</sup> · **Andrew Drake** · **Ashish Mahabal**<sup>2</sup>

<sup>1</sup>Indian Institute of Technology Gandhinagar · <sup>2</sup>California Institute of Technology

*Under review at ICLR 2027*

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)

<img src="assets/hero.png" width="100%" alt="Sparse input, harmonic-comb evidence and fold at the predicted period for three real series">

*Three real held-out series with **fewer than two observations per cycle** (down to 0.06). No single
cycle is ever sampled, yet across all 218 multiples of the period the values agree at lags k·P̂ and
disagree halfway between. LagFormer reads this evidence directly and returns the period, which folds
the series as tightly as the published reference (θ: fold dispersion, lower is tighter).*

</div>

---

## TL;DR

Period estimation is almost always a **search**: score a grid of trial frequencies and keep the best.
For sparse series the grid must be extremely fine (about 10⁶ trial frequencies per series here), and
its tallest peak is often a harmonic. Learned estimators built for dense or regular data do not
transfer. **LagFormer predicts the period directly** from an exact correlogram on a logarithmic lag
axis, with no trial-frequency grid. Trained only on synthetic series, it beats classical searches and
retrained learned models, stays accurate with a few hundred observations, and picks the right
multiple more often.

## Why sparse series are hard

- **Fewer points than cycles.** In our real test set the median series has 1,066 observations spread
  over 8,702 cycles, and **93% of series have fewer observations than cycles**. Interpolating,
  resampling to a grid, or reading a waveform window by window is not possible.
- **Grids get huge.** Resolving a period P over a record of length T needs frequency steps finer
  than P/T. Over years of data that means about 10⁶ trial frequencies per series.
- **Harmonics win searches.** The best-scoring trial is often P/2, so a search can be "confident"
  and still wrong.

## Highlights

- **Most accurate.** **90.2%** of periods within 10% of the truth on 60,227 unseen synthetic series,
  against 85.0% for PDM and 69.3% for Lomb–Scargle. Published learned estimators, retrained on the
  same data, reach only **16–26%**.
- **Strong when data is scarce.** With only 300–600 observations, **87.8%** against 68.4% for the
  periodogram.
- **Picks the right multiple.** It chooses the right member of {P/2, P, 2P} **95.3%** of the time
  (PDM 89.3%), with **2,030** half-period errors against 5,348 for PDM and 14,942 for Lomb–Scargle.
- **Fewer false confident answers.** Among periods that fold tightly (θ < 0.4), **3.5%** of
  LagFormer's are wrong, against 9.5% of PDM's.
- **Tighter folds on real data.** On 17,129 held-out real series, where both choose the same
  multiple, LagFormer's period folds more tightly than the published reference on **7,167** series
  and less tightly on 6,588.
- **Robust to corrupted points.** With 10% outliers, the learned channels add **+9.2 points** over a
  raw-value correlogram.
- **Fast.** About **1.3 s** per series on one CPU thread (PDM 10.8 s, conditional entropy 21.0 s).
  The second stage adds 86 ms.

## Method

1. **Encoder.** A transformer turns each observation (time, value, error) into a 24-channel feature:
   the normalised value plus 23 learned channels.
2. **Exact log-lag correlogram.** Every pair of observations is binned by its time difference on a
   logarithmic lag axis, and channel products are averaged per bin. Arbitrary sampling is handled
   as is, with no interpolation.
3. **Harmonic comb.** Each period bin spans a whole number of lag bins, so the multiples P, 2P, …,
   218P of every candidate sit at fixed offsets. A shared per-candidate CNN gathers them.
4. **Decoder.** A convolutional decoder outputs a distribution over 512 log-period bins.
5. **Second stage.** A learned contraction and a Gauss–Newton Fourier polish sharpen the period
   within the chosen multiple. No stage scores a grid of trial periods.

## Results

### Accuracy (synthetic, true period known)

60,227 test series whose waveforms were never seen in training. Acc₁₀: within 10% of the true
period. Acc₁₀ʰ also accepts P/2 and 2P. LagFormer: mean ± s.d. over three seeds.

| Method | Acc₁₀ ↑ | Acc₁₀ʰ ↑ | MAE log P ↓ |
|---|:---:|:---:|:---:|
| Lomb–Scargle periodogram | 69.27 | 94.25 | 0.1093 |
| PDM | 85.04 | **95.22** | 0.0617 |
| Conditional entropy | 82.16 | 93.34 | 0.0834 |
| Windowed-periodogram CNN, retrained | 25.72 | 34.86 | 0.1945 |
| Irregular-sampling encoder, retrained | 16.43 | 24.87 | 0.3981 |
| FAN encoder, retrained | 17.07 | 25.59 | 0.3792 |
| Raw-value correlogram (LagFormer, C = 1) | 89.51 | 94.69 | 0.0379 |
| **LagFormer** | **90.17 ± 0.08** | 94.65 ± 0.07 | **0.0360** |

Controls: shuffling the time order drops LagFormer to 6.3%, and predicting from the period prior
alone gives 22.5%.

### Accuracy by number of observations

| Observations per series | Synthetic: LagFormer | Synthetic: periodogram | Real: LagFormer | Real: periodogram |
|---|:---:|:---:|:---:|:---:|
| < 300 | **73.5** | 63.5 | 48.4 | **53.9** |
| 300–600 | **87.8** | 68.4 | **76.4** | 70.4 |
| 600–1,000 | **92.0** | 70.3 | **82.0** | 73.6 |
| 1,000–1,536 | **92.8** | 70.5 | **81.8** | 72.8 |

Real columns measure agreement with the published reference period, which was itself found by a
grid search, so they are not accuracy.

### Fold quality on real data

17,129 held-out real series. θ is the phase dispersion of the series folded at each method's own
final period (18 bins averaged over 80 bin origins, lower is tighter). "Too short" means a label-free
odd-harmonic F-test shows the data repeat only at twice the period.

| Period source | Tighter than reference | Worse than reference | Too short ↓ | θ < 0.4, not too short ↑ |
|---|:---:|:---:|:---:|:---:|
| Published reference | – | – | 1,553 | 10,435 |
| PDM | – | – | 2,228 | 9,583 |
| **LagFormer** | **7,167** | 6,588 | **1,154** | **10,502** |

### Robustness to corruption

Same 6,601 synthetic series, three seeds. Learned channels (C = 24) against raw values only (C = 1).

| Perturbation | LagFormer (C = 24) | Raw values (C = 1) | Δ |
|---|:---:|:---:|:---:|
| None | 88.72 | 88.23 | +0.49 |
| 5% outliers | 70.85 | 64.74 | **+6.11** |
| 10% outliers | 56.25 | 47.01 | **+9.24** |
| Offsets on 10% of days | 64.33 | 60.27 | +4.05 |

## Gallery

<details open>
<summary><b>Four real held-out series, raw (top) and folded at the predicted period (bottom)</b> (colour: observation time)</summary>
<br>
<img src="assets/lagformer_folds.png" width="100%" alt="Raw and folded series">
</details>

## Installation

```bash
git clone https://github.com/AshishMahabal/LagFormer.git
cd LagFormer
pip install -r requirements.txt
```

Requires Python ≥ 3.9 and PyTorch 2.5. The correlogram runs as Triton kernels on CUDA and falls back to
pure PyTorch elsewhere. Training uses one 48 GB GPU (stage 1 about 8.7 h per seed, stage 2 about 2.1 h).

## Data

Data and checkpoints are not stored in the repository (the synthetic corpus is 7.7 GB). All paths
resolve under `$LAGFORMER_DATA` (default `./data`).

| File | Contents |
|---|---|
| `synthetic.h5` | 600,002 synthetic series with exact periods: 479,747 train / 60,028 val / 60,227 test, split by waveform template |
| `real.h5` | real series with published reference periods; `held_out` marks the 17,129 evaluation series |
| `refiner_table.h5`, `refiner_lc.h5` | stage-2 training data |

<details>
<summary><b>HDF5 layout</b></summary>

One row per series, padded to 1,536 observations: `t`, `mag`, `magerr` (N, 1536), `n_valid`,
`log_period` (log₁₀ P in days), `oid_source`, plus `split` (synthetic), `held_out` (real) and `snr`,
`class` (stage-2 training). The real held-out ids and reference periods are listed in
[`splits/heldout_real_ztf.csv`](splits/heldout_real_ztf.csv).
</details>

## Reproducing the paper

Each script documents its arguments with `--help`.

```bash
export LAGFORMER_DATA=/path/to/data

# Stage 1: train the three reported seeds, then predict on the real held-out set
bash run_stage1.sh

# Stage 2: train the refiner, refine + polish, fold-quality table
bash run_stage2.sh

# Or predict with any checkpoint on any store in the format above (pred = log10 P)
python stage1/predict.py --ckpt stage1/runs/lagformer_s42/best.pt --h5 $LAGFORMER_DATA/real.h5 --out pred.npz
```

| Experiment | Command | Paper |
|---|---|---|
| Main model, 3 seeds | `cd stage1 && python train.py --config configs/lagformer.yaml --name lagformer_s42 --seed 42` (also 43, 44) | Sec. 5–6, Table 1 |
| Ablation: no comb CNN | `--comb-cnn-width 0` | Sec. 6 |
| Ablation: raw values only | `--lag-channels 1` | Sec. 6, App. G |
| Ablation: K = 54 multiples | `--n-harm 54` | Sec. 6 |
| Ablation: harmonic hinge off | `--harm-weight 0` | Sec. 6 |
| Second stage | `stage2/refine.py`, `stage2/polish.py` | Sec. 3.8, App. C |
| Fold quality | `stage2/fold_table.py` | Table 2, App. F |

`fold_table.py` reproduces the fold comparison of the original submission. The "too short" and
θ < 0.4 counts come from additional evaluation scripts that are not included here. Re-evaluating a
checkpoint reproduces the reported metrics exactly. Retraining is not bit-identical (atomic adds in
the correlogram kernels, bf16 encoder) but stays within the seed-to-seed spread.

## Repository structure

```
LagFormer/
├── stage1/
│   ├── model/          # encoder, log-lag correlogram (+ Triton kernels), harmonic comb, decoder, head
│   ├── datasets/       # data loading and batching
│   ├── processor/      # training loop, evaluation, metrics
│   ├── configs/        # reported configuration and ablation switches
│   ├── train.py        # training, validation-based selection, test evaluation
│   └── predict.py      # inference on any HDF5 store
├── stage2/
│   ├── refiner/        # learned contraction (ladder/) and chunk-phasor observable (phasors/)
│   ├── refine.py       # learned contraction around the stage-1 period
│   ├── polish.py       # Gauss–Newton Fourier polish
│   ├── fold_table.py   # fold quality against the reference period
│   └── theta.py        # phase dispersion θ, averaged over bin origins
├── splits/             # real held-out ids and reference periods
├── run_stage1.sh, run_stage2.sh
└── assets/             # README images
```

| Path | Paper |
|---|---|
| `stage1/model/` | Sec. 3.2–3.7, App. A, App. B |
| `stage2/` | Sec. 3.8, App. C |
| `stage2/theta.py`, `stage2/fold_table.py` | Sec. 5, App. F |

## Citation

If you find this work useful, please cite:

```bibtex
@article{lohia2026lagformer,
  title   = {LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series},
  author  = {Lohia, Tejas and Graham, Matthew and Drake, Andrew and Mahabal, Ashish},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE).
