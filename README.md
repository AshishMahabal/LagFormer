<div align="center">

# LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series

**Tejas Lohia**<sup>1,\*</sup> · **Matthew Graham**<sup>2</sup> · **Andrew Drake**<sup>2</sup> · **Ashish Mahabal**<sup>2,\*</sup>

<sup>1</sup>Indian Institute of Technology Gandhinagar · <sup>2</sup>California Institute of Technology
<br><sup>\*</sup>Equal contribution · *Under review at ICLR 2027*

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-e76f51.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License](https://img.shields.io/badge/License-Apache_2.0-4f7c99.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.9%2B-4f7c99.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-4f7c99.svg)

<img src="assets/hero.png" width="100%" alt="Sparse record, a 10-cycle zoom and the fold at LagFormer's period">

*Real held-out series with 225–271 points spread over thousands of cycles. Any 10 cycles hold only
1–4 points, yet folding all points at LagFormer's period P̂ recovers the shape.
θ is the fold dispersion (lower is tighter).*

</div>

---

## Why

In sparse records you almost never see a full cycle. In our real test set, **93% of series have fewer
observations than cycles**. Frequency searches need about 10⁶ trial frequencies per series and often
return a harmonic. Learned models built for dense or regular data have nothing to interpolate.

## How

<div align="center">
<img src="assets/comb.png" width="100%" alt="Correlation at lags k·P̂ vs (k+½)·P̂">

*Correlation at lags k·P̂ (orange) vs. halfway between (grey), k = 1…218, for the three series above.*

</div>

A periodic series resembles itself at lags P, 2P, 3P, … even when no cycle is sampled. LagFormer reads
this directly: **transformer encoder → exact log-lag correlogram → harmonic comb over 218 multiples →
distribution over log-period**, then a short grid-free refinement.

## Results

| 60,227 synthetic test series | Within 10% of true period ↑ |
|---|:---:|
| Lomb–Scargle | 69.3 |
| PDM | 85.0 |
| Retrained learned baselines | 16–26 |
| **LagFormer** | **90.2** |

- **Sparse:** 87.8% with only 300–600 points (periodogram 68.4%).
- **Right multiple:** 95.3% (PDM 89.3%). Only 3.5% of its tight folds are wrong (PDM 9.5%).
- **Real data:** a tighter fold than the published period on **7,167** series, looser on 6,588.
- **Fast:** 1.3 s per series on one CPU thread (PDM 10.8 s).

<details>
<summary><b>More results</b></summary>

| Observations | < 300 | 300–600 | 600–1,000 | 1,000–1,536 |
|---|:---:|:---:|:---:|:---:|
| Lomb–Scargle | 63.5 | 68.4 | 70.3 | 70.5 |
| **LagFormer** | **73.5** | **87.8** | **92.0** | **92.8** |

| Real data (17,129 series) | Tighter | Worse | Too short ↓ | θ < 0.4, not too short ↑ |
|---|:---:|:---:|:---:|:---:|
| Published reference | – | – | 1,553 | 10,435 |
| PDM | – | – | 2,228 | 9,583 |
| **LagFormer** | **7,167** | 6,588 | **1,154** | **10,502** |

With 10% outliers, the learned channels add +9.2 points over a raw-value correlogram (56.3 vs 47.0).
</details>

<details>
<summary><b>Gallery: four more sparse series (205–283 points)</b></summary>
<br>
<img src="assets/gallery.png" width="100%" alt="Raw and folded sparse series">
</details>

## Usage

```bash
git clone https://github.com/AshishMahabal/LagFormer.git && cd LagFormer
pip install -r requirements.txt

export LAGFORMER_DATA=/path/to/data
bash run_stage1.sh   # train 3 seeds, predict on the real held-out set
bash run_stage2.sh   # refine + polish, fold-quality table
```

<details>
<summary><b>Data, ablations and code map</b></summary>

Data and checkpoints are not included. Each store is an HDF5 file with one row per series, padded to
1,536 observations (`t`, `mag`, `magerr`, `n_valid`, `log_period`). Held-out ids are in `splits/`.

Ablations add one flag to `stage1/train.py`: `--comb-cnn-width 0`, `--lag-channels 1`,
`--n-harm 54`, `--harm-weight 0`.

| Path | Paper |
|---|---|
| `stage1/model/` (encoder, correlogram, comb, decoder) | Sec. 3, App. A–B |
| `stage2/` (contraction, Gauss–Newton polish, θ) | Sec. 3.8, App. C, F |
</details>

## Cite

```bibtex
@article{lohia2026lagformer,
  title   = {LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series},
  author  = {Lohia, Tejas and Graham, Matthew and Drake, Andrew and Mahabal, Ashish},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

Apache License 2.0.
