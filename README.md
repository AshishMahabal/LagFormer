# LagFormer

**Regressing periods from sparse, irregularly sampled series**

Tejas Lohia, Matthew Graham, Andrew Drake, Ashish Mahabal · *under review at ICLR 2027*

LagFormer predicts the period of an irregularly sampled time series directly, **without searching a grid of trial frequencies**.

![Raw and folded light curves](assets/lagformer_folds.png)

<sub>Four held-out real series. Top: raw observations. Bottom: the same points folded at LagFormer's period P̂. Colour is observation time. θ is fold dispersion at P̂ (lower = tighter); θ\* is the same at the published period.</sub>

## How it works

1. **Encoder.** A transformer turns each observation (time, value, error) into a small multi-channel feature.
2. **Log-lag correlogram.** Every pair of observations is binned by time difference on a logarithmic lag axis. This is exact, with no interpolation or resampling.
3. **Harmonic comb + decoder.** All multiples of each candidate period sit at fixed lag offsets, so a shared CNN reads them at once and outputs a distribution over log-period.
4. **Refinement.** A learned contraction and a Gauss–Newton polish sharpen the period within the chosen multiple, again with no grid search.

## Results

| Synthetic test set (60,227 series) | Acc within 10% ↑ |
|---|---:|
| Lomb–Scargle periodogram | 69.3 |
| PDM | 85.0 |
| Conditional entropy | 82.2 |
| Best retrained learned baseline | 25.7 |
| **LagFormer** | **90.2** |

On **17,129 held-out real series** where LagFormer and the published period pick the same multiple, LagFormer's period folds more tightly on **7,167** series and less tightly on 6,588. Stage 1 takes about 1.3 s per series on one CPU thread, against 10.8 s for PDM.

## Install

```bash
git clone https://github.com/AshishMahabal/LagFormer.git && cd LagFormer
pip install -r requirements.txt   # Python 3.9, PyTorch 2.5.1, Triton 3.1
```

## Usage

```bash
export LAGFORMER_DATA=/path/to/data
bash run_stage1.sh   # train 3 seeds, predict on the real held-out set
bash run_stage2.sh   # train the refiner, refine + polish, fold-quality table
```

Predict on your own data (HDF5 format below):

```bash
cd stage1
python predict.py --ckpt runs/lagformer_s42/best.pt --h5 data/real.h5 --out pred.npz   # pred = log10 P
```

<details>
<summary><b>Data format</b></summary>

Data and checkpoints are not included (the synthetic store is 7.7 GB). Files live under `$LAGFORMER_DATA` (default `./data`):

| File | Contents |
|---|---|
| `synthetic.h5` | 600,002 synthetic series, split by waveform template (train / val / test) |
| `real.h5` | real series with published periods; `held_out` marks the 17,129 evaluation series |
| `refiner_table.h5`, `refiner_lc.h5` | stage-2 training data |

Each store has one row per series, padded to 1536 observations: `t`, `mag`, `magerr` (N, 1536), `n_valid`, `log_period`, `oid_source`, plus `split` (synthetic), `held_out` (real) and `snr`, `class` (refiner). The held-out ids are in `splits/heldout_real_ztf.csv`.
</details>

<details>
<summary><b>Stage 1 details and ablations</b></summary>

```bash
cd stage1
python train.py --config configs/lagformer.yaml --name lagformer_s42 --seed 42   # ~8.7 h, one 48 GB GPU
```

Model selection uses the validation split only. The test split is scored once.

| Seed | Synthetic Acc₁₀ | MAE log P | Real agreement |
|---|---:|---:|---:|
| 42 / 43 / 44 | 90.20 / 90.09 / 90.24 | 0.0358 / 0.0362 / 0.0361 | 80.64 / 80.76 / 80.52 |

Ablations: `--comb-cnn-width 0` (no comb CNN), `--lag-channels 1` (raw values only), `--n-harm 54`, `--harm-weight 0`.
</details>

<details>
<summary><b>Stage 2 details</b></summary>

```bash
cd stage2
python -m refiner.ladder.train --config refiner/configs/refiner.yaml --out runs/refiner
python refine.py --h5 $LAGFORMER_DATA/real.h5 --mask held_out --span0 0.0125 --ckpt runs/refiner/best.pt \
    --arm lagformer_s42=../stage1/runs/lagformer_s42/real_pred.npz --arm catalogue=CATALOGUE --out runs/real
python polish.py --refined runs/real --h5 $LAGFORMER_DATA/real.h5 --out runs/real   # K = 8, 30 steps
python fold_table.py --refined runs/real --polished runs/real --h5 $LAGFORMER_DATA/real.h5 --seeds lagformer_s42
```

θ uses 18 phase bins averaged over 80 bin origins. `fold_table.py` reproduces the fold comparison of the original submission. The "too short" and θ < 0.4 counts in the revised paper come from extra evaluation scripts that are not included here.
</details>

<details>
<summary><b>Reproducibility</b></summary>

Re-evaluating a checkpoint reproduces the reported metrics exactly. Retraining is not bit-identical, because of atomic adds in the correlogram kernels and bf16 in the encoder, but stays within the seed-to-seed spread.
</details>

## Citation

```bibtex
@misc{lohia2026lagformer,
  title  = {LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series},
  author = {Lohia, Tejas and Graham, Matthew and Drake, Andrew and Mahabal, Ashish},
  year   = {2026},
  note   = {Under review at ICLR 2027}
}
```
