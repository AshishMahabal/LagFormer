"""Training data of the contraction network.

Two HDF5 files (paths from $REFINER_TABLE_H5 / $REFINER_LC_H5, default data/):
  table: obj_idx (row into the light-curve file), P_true, P_pred_corrected (the
         first-stage start P0), rel_err_pre, harmonic_factor, split (0/1/2)
  light curves: t, mag, magerr, n_valid, snr, class (same layout as stage 1)
"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

_HERE = Path(__file__).resolve().parent
_DATA = Path(os.environ.get("LAGFORMER_DATA", _HERE.parents[2] / "data"))
REFINER_H5 = Path(os.environ.get("REFINER_TABLE_H5", _DATA / "refiner_table.h5"))
LC_H5 = Path(os.environ.get("REFINER_LC_H5", _DATA / "refiner_lc.h5"))

SPLITS = {"train": 0, "val": 1, "test": 2}


def split_indices(split: str, table_h5: str | Path = REFINER_H5) -> np.ndarray:
    with h5py.File(str(table_h5), "r") as f:
        sp = f["split"][:]
    if split == "all":
        return np.arange(len(sp))
    if split not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)} or 'all', got {split!r}")
    return np.flatnonzero(sp == SPLITS[split])


class RefinerDataset(Dataset):

    def __init__(
        self,
        split: str = "test",
        rows: np.ndarray | None = None,
        table_h5: str | Path = REFINER_H5,
        lc_h5: str | Path = LC_H5,
        limit: int | None = None,
        seed: int = 0,
        preload: bool = True,
        block: int = 8192,
    ) -> None:
        self.table_h5 = str(table_h5)
        self.lc_h5 = str(lc_h5)
        for p in (self.table_h5, self.lc_h5):
            if not os.path.exists(p):
                raise FileNotFoundError(p)

        rows = split_indices(split, self.table_h5) if rows is None else np.asarray(rows)
        if limit is not None and limit < len(rows):
            rng = np.random.default_rng(seed)
            rows = np.sort(rng.choice(rows, limit, replace=False))
        self.rows = rows

        with h5py.File(self.table_h5, "r") as f:
            self.obj_idx = f["obj_idx"][:][rows]
            self.P_true = f["P_true"][:][rows].astype(np.float64)
            self.P_pred = f["P_pred_corrected"][:][rows].astype(np.float64)
            self.pre_err = f["rel_err_pre"][:][rows].astype(np.float64)
            self.harmonic_factor = f["harmonic_factor"][:][rows].astype(np.float64)
        with h5py.File(self.lc_h5, "r") as f:
            o = self.obj_idx
            self.n_valid = f["n_valid"][:][o].astype(np.int64)
            self.snr = f["snr"][:][o].astype(np.float64)
            cls = f["class"][:][o]
            self.cls = np.array([c.decode() if isinstance(c, bytes) else c for c in cls])
        self._lc: h5py.File | None = None
        self._cache: dict[str, np.ndarray] | None = None
        if preload:
            self._preload(block)

    def _preload(self, block: int) -> None:
        order = np.argsort(self.obj_idx, kind="stable")
        want = self.obj_idx[order]
        L = int(self.n_valid.max())
        t = np.zeros((len(want), L), np.float64)
        mag = np.zeros((len(want), L), np.float32)
        err = np.ones((len(want), L), np.float32)
        with h5py.File(self.lc_h5, "r") as f:
            total = f["t"].shape[0]
            for lo in range(0, total, block):
                hi = min(lo + block, total)
                k = np.searchsorted(want, [lo, hi])
                if k[0] == k[1]:
                    continue
                rows = want[k[0]:k[1]] - lo
                t[k[0]:k[1]] = f["t"][lo:hi][rows, :L]
                mag[k[0]:k[1]] = f["mag"][lo:hi][rows, :L]
                err[k[0]:k[1]] = f["magerr"][lo:hi][rows, :L]
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        self._cache = {"t": t[inv], "mag": mag[inv], "magerr": err[inv]}

    def __len__(self) -> int:
        return len(self.rows)

    def _handle(self) -> h5py.File:
        if self._lc is None:
            self._lc = h5py.File(self.lc_h5, "r")
        return self._lc

    def __getitem__(self, i: int) -> dict:
        n = int(self.n_valid[i])
        if self._cache is not None:
            t = self._cache["t"][i, :n]
            mag = self._cache["mag"][i, :n].astype(np.float64)
            err = self._cache["magerr"][i, :n].astype(np.float64)
        else:
            f = self._handle()
            row = int(self.obj_idx[i])
            t = f["t"][row, :n].astype(np.float64)
            mag = f["mag"][row, :n].astype(np.float64)
            err = f["magerr"][row, :n].astype(np.float64)
        return {
            "t": torch.from_numpy(np.ascontiguousarray(t)),
            "mag": torch.from_numpy(np.ascontiguousarray(mag)),
            "magerr": torch.from_numpy(np.ascontiguousarray(err)),
            "P0": float(self.P_pred[i]),
            "P_true": float(self.P_true[i]),
            "pre_err": float(self.pre_err[i]),
            "n_valid": n,
            "index": i,
        }

    def covariates(self) -> dict[str, np.ndarray]:
        return {
            "P_true": self.P_true, "P0": self.P_pred, "pre_err": self.pre_err,
            "harmonic_factor": self.harmonic_factor, "n_valid": self.n_valid,
            "snr": self.snr, "cls": self.cls, "obj_idx": self.obj_idx,
            "row": self.rows,
        }

    def __getstate__(self) -> dict:
        s = self.__dict__.copy()
        s["_lc"] = None
        return s


def collate(batch: list[dict]) -> dict:
    B = len(batch)
    L = max(b["n_valid"] for b in batch)
    t = torch.zeros(B, L, dtype=torch.float64)
    mag = torch.zeros(B, L, dtype=torch.float64)
    err = torch.ones(B, L, dtype=torch.float64)
    mask = torch.zeros(B, L, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["n_valid"]
        t[i, :n] = b["t"]
        mag[i, :n] = b["mag"]
        err[i, :n] = b["magerr"]
        mask[i, :n] = True
    return {
        "t": t, "mag": mag, "magerr": err, "mask": mask,
        "P0": torch.tensor([b["P0"] for b in batch], dtype=torch.float64),
        "P_true": torch.tensor([b["P_true"] for b in batch], dtype=torch.float64),
        "pre_err": torch.tensor([b["pre_err"] for b in batch], dtype=torch.float64),
        "index": torch.tensor([b["index"] for b in batch], dtype=torch.long),
    }


def make_loader(
    ds: RefinerDataset,
    batch_size: int = 128,
    num_workers: int = 4,
    shuffle: bool = False,
) -> DataLoader:
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        collate_fn=collate, pin_memory=False,
        persistent_workers=bool(num_workers),
    )
