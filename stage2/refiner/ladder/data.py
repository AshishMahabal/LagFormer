from __future__ import annotations

from ..phasors.data import REFINER_H5, RefinerDataset, collate, make_loader, split_indices

TABLE_H5 = REFINER_H5


def dataset(split: str, limit: int | None = None, seed: int = 0, **kw) -> RefinerDataset:
    return RefinerDataset(split=split, limit=limit, seed=seed, **kw)


__all__ = ["dataset", "collate", "make_loader", "split_indices", "TABLE_H5"]
