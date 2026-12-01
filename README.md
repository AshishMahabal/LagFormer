# LagFormer

### Period regression for sparse, irregularly sampled time series, without a frequency grid

**Tejas Lohia**<sup>1,\*</sup> · Matthew Graham<sup>2</sup> · Andrew Drake · **Ashish Mahabal**<sup>2,\*</sup><br>
<sup>1</sup>IIT Gandhinagar · <sup>2</sup>Caltech · <sup>\*</sup>Equal contribution · *under review at ICLR 2027*

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-e76f51.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License](https://img.shields.io/badge/License-Apache_2.0-2f3e46.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.9%2B-2f3e46.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-2f3e46.svg)

![Sparse record, a 10-cycle zoom and the fold at LagFormer's period](assets/hero.png)

**Three real held-out series with only 225–271 points spread over 2,800–16,300 cycles** (0.02–0.10
points per cycle). Any 10 cycles hold one to four points (orange). LagFormer still recovers the period
from the whole record: folding all points at its estimate P̂ gives the clean shape on the right
(θ = fold dispersion, lower is tighter; the reference is a published period for the same series).
Examples are chosen by a fixed rule: held-out, at most 300 points, LagFormer within 0.1% of the
reference and folding at least as tightly, lowest θ per shape.

---

## The problem: fewer points than cycles

In sparse real-world records you rarely see a cycle. In our real test set the median series has
**1,066 observations spread over 8,702 cycles**, and **93% of series have fewer observations than
cycles**. This rules out the usual tools:

| Approach | Why it struggles on sparse series |
|---|---|
| Frequency search (Lomb–Scargle, PDM, conditional entropy) | The grid must be finer than P/T, about 10⁶ trial frequencies per series here, and the best score is often a harmonic (P/2). |
| Learned models on resampled or windowed input | There is nothing to interpolate between: windows contain almost no points. |
| Learned models on periodograms | They inherit the frequency grid and its harmonic confusions. |

## The idea: read every multiple of the period at once

![Correlation at lags k·P̂ against (k+½)·P̂ for k = 1..218](assets/comb.png)

A series that repeats every P resembles itself at lags P, 2P, 3P, … even when no single cycle is
sampled. Above, for the three series of the first figure, the values agree far more at lags k·P̂
(orange) than halfway between (grey), across the 218 multiples, from only a few hundred points. LagFormer is built to read exactly this:

1. **Encode** each observation (time, value, error) with a transformer into 24 channels: the
   normalised value plus 23 learned channels.
2. **Correlate** every pair of observations, binned by time difference on a **logarithmic lag axis**.
   This is exact for any sampling, with no interpolation.
3. **Comb.** Each period bin spans a whole number of lag bins, so the 218 multiples of every candidate
   period sit at fixed offsets. A shared CNN gathers them, and a decoder outputs a distribution over
   512 log-period bins.
4. **Refine** within the chosen multiple with a learned contraction and a Gauss–Newton polish. No step
   scores a grid of trial periods.

## How much better

**Sparse data.** Share of periods within 10% of the truth on synthetic test series, by number of
observations:

| Observations per series | < 300 | 300–600 | 600–1,000 | 1,000–1,536 |
|---|:---:|:---:|:---:|:---:|
| Lomb–Scargle periodogram | 63.5 | 68.4 | 70.3 | 70.5 |
| **LagFormer** | **73.5** | **87.8** | **92.0** | **92.8** |

**All methods.** 60,227 synthetic test series with waveforms never seen in training (LagFormer: mean ±
s.d. over 3 seeds). Acc₁₀ʰ also accepts P/2 and 2P.

| Method | Acc₁₀ ↑ | Acc₁₀ʰ ↑ | MAE log P ↓ |
|---|:---:|:---:|:---:|
| Lomb–Scargle periodogram | 69.27 | 94.25 | 0.1093 |
| PDM | 85.04 | **95.22** | 0.0617 |
| Conditional entropy | 82.16 | 93.34 | 0.0834 |
| Windowed-periodogram CNN, retrained | 25.72 | 34.86 | 0.1945 |
| Irregular-sampling encoder, retrained | 16.43 | 24.87 | 0.3981 |
| FAN encoder, retrained | 17.07 | 25.59 | 0.3792 |
| **LagFormer** | **90.17 ± 0.08** | 94.65 ± 0.07 | **0.0360** |

**The right multiple, not a harmonic.** LagFormer picks the right member of {P/2, P, 2P} **95.3%** of
the time (PDM 89.3%), with **2,030** half-period errors against 5,348 for PDM and 14,942 for
Lomb–Scargle. Among periods that fold tightly (θ < 0.4), **3.5%** of LagFormer's are wrong, against
9.5% of PDM's.

**Real data.** On 17,129 held-out real series, where LagFormer and the published reference choose the
same multiple, LagFormer's period folds more tightly on **7,167** series and less tightly on 6,588.

| Period source | Tighter than reference | Worse than reference | Too short ↓ | θ < 0.4, not too short ↑ |
|---|:---:|:---:|:---:|:---:|
| Published reference | – | – | 1,553 | 10,435 |
| PDM | – | – | 2,228 | 9,583 |
| **LagFormer** | **7,167** | 6,588 | **1,154** | **10,502** |

θ: phase dispersion at each method's own period (18 bins averaged over 80 bin origins). "Too short": a
label-free odd-harmonic F-test shows the data repeat only at twice the period.

**Corrupted points.** With 10% outliers the learned channels add **+9.2 points** over a raw-value
correlogram (56.25 vs 47.01), and +6.1 with 5% outliers.

**Speed.** About **1.3 s** per series on one CPU thread for stage 1, against 10.8 s for PDM and
21.0 s for conditional entropy. Stage 2 adds 86 ms.

<details>
<summary><b>Gallery: four more held-out series with 205–283 points, raw and folded at P̂</b></summary>
<br>
<img src="assets/gallery.png" width="100%" alt="Raw and folded real series">
</details>

## Get started

```bash
git clone https://github.com/AshishMahabal/LagFormer.git
cd LagFormer
pip install -r requirements.txt     # Python 3.9+, PyTorch 2.5, Triton 3.1

export LAGFORMER_DATA=/path/to/data
python stage1/predict.py --ckpt stage1/runs/lagformer_s42/best.pt \
    --h5 $LAGFORMER_DATA/real.h5 --out pred.npz          # pred = log10 P per series
```

The correlogram runs as Triton kernels on CUDA and falls back to pure PyTorch elsewhere. Data and
checkpoints are not stored in the repository (the synthetic corpus is 7.7 GB).

<details>
<summary><b>Data layout</b></summary>

| File | Contents |
|---|---|
| `synthetic.h5` | 600,002 synthetic series with exact periods: 479,747 train / 60,028 val / 60,227 test, split by waveform template |
| `real.h5` | real series with published reference periods; `held_out` marks the 17,129 evaluation series |
| `refiner_table.h5`, `refiner_lc.h5` | stage-2 training data |

One row per series, padded to 1,536 observations: `t`, `mag` (value), `magerr` (error) of shape
(N, 1536), `n_valid`, `log_period` (log₁₀ P in days), `oid_source`, plus `split` (synthetic),
`held_out` (real) and `snr`, `class` (stage-2 training). Held-out ids and reference periods:
[`splits/heldout_real_ztf.csv`](splits/heldout_real_ztf.csv).
</details>

## Reproduce the paper

```bash
bash run_stage1.sh   # train seeds 42/43/44 (~8.7 h each, one 48 GB GPU), predict on the real held-out set
bash run_stage2.sh   # train the refiner (~2.1 h), refine + polish, fold-quality table
```

| Experiment | How | Paper |
|---|---|---|
| Main model | `cd stage1 && python train.py --config configs/lagformer.yaml --name lagformer_s42 --seed 42` (also 43, 44) | Sec. 5–6 |
| No comb CNN | add `--comb-cnn-width 0` | Sec. 6 |
| Raw values only (C = 1) | add `--lag-channels 1` | Sec. 6, App. G |
| K = 54 multiples | add `--n-harm 54` | Sec. 6 |
| No harmonic hinge | add `--harm-weight 0` | Sec. 6 |
| Second stage | `stage2/refine.py`, `stage2/polish.py` | Sec. 3.8, App. C |
| Fold quality | `stage2/fold_table.py` | App. F |

Re-evaluating a checkpoint reproduces the reported metrics exactly. Retraining is not bit-identical
(atomic adds in the correlogram kernels, bf16 encoder) but stays within the seed-to-seed spread.
`fold_table.py` reproduces the fold comparison of the original submission. The "too short" and
θ < 0.4 counts come from additional evaluation scripts that are not included here.

## Code map

| Path | What | Paper |
|---|---|---|
| `stage1/model/` | encoder, log-lag correlogram (+ Triton kernels), harmonic comb, decoder, distributional head | Sec. 3.2–3.7, App. A–B |
| `stage1/train.py`, `stage1/predict.py` | training with validation-only selection; inference on any HDF5 store | Sec. 5 |
| `stage1/configs/lagformer.yaml` | reported configuration and ablation switches | App. A |
| `stage2/refiner/`, `refine.py`, `polish.py` | learned contraction and Gauss–Newton polish | Sec. 3.8, App. C |
| `stage2/theta.py`, `fold_table.py` | phase dispersion θ averaged over bin origins; fold comparison | Sec. 5, App. F |
| `splits/` | real held-out ids and reference periods | Sec. 4 |

## Cite

```bibtex
@article{lohia2026lagformer,
  title   = {LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series},
  author  = {Lohia, Tejas and Graham, Matthew and Drake, Andrew and Mahabal, Ashish},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

Released under the [Apache License 2.0](LICENSE).
