"""Configuration of the second-stage contraction network (defaults: configs/refiner.yaml)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

_HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = _HERE.parent / "configs" / "refiner.yaml"


@dataclass
class LagConfig:
    span0: float = 0.02
    chunk_frac: float = 0.15
    n_lag: int = 32
    n_harm: int = 2
    n_bins: int = 32
    kappa_scale: float = 1.0
    var_shrink: float = 4.0
    var_weight: bool = False
    max_chunks: int = 512
    min_chunks: int = 24
    min_pts: int = 1
    err_weight: bool = True

    rungs: int = 6
    beam: int = 4
    n_comp: int = 16
    k_sigma: float = 4.0
    floor_cycles: float = 0.05
    gold_keep: bool = True

    d_model: int = 192
    depth: int = 4
    heads: int = 6
    ff_mult: int = 4
    dropout: float = 0.1
    sigma_min: float = 3e-4

    batch_size: int = 96
    lr: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 30
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    discount: float = 0.8
    w_contains: float = 0.3
    seed: int = 0
    num_workers: int = 6

    def __post_init__(self) -> None:
        if self.d_model % self.heads:
            raise ValueError(f"d_model {self.d_model} not divisible by heads {self.heads}")
        if not 0.0 < self.chunk_frac < 0.5:
            raise ValueError("chunk_frac must lie in (0, 0.5): it is a Nyquist bound")
        if self.n_lag < 2:
            raise ValueError("n_lag must be >= 2")
        if self.n_comp < 2 * self.reach:
            raise ValueError(
                f"n_comp {self.n_comp} < 2*reach {2 * self.reach:.1f}: the mixture "
                "cannot cover the modes its own lag window admits")
        if self.n_harm < 1 or 2 * self.n_harm > self.n_bins:
            raise ValueError("need 1 <= n_harm <= n_bins/2 (Nyquist on the profile)")
        if self.beam < 1 or self.rungs < 1:
            raise ValueError("beam and rungs must be >= 1")

    @property
    def reach(self) -> float:
        return self.n_lag * self.chunk_frac

    @property
    def max_nu(self) -> float:
        return 0.5 * self.n_comp

    @property
    def in_dim(self) -> int:
        return 4 * self.n_harm + 3

    @property
    def n_global(self) -> int:
        return 6

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LagConfig":
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown refiner config keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def replace(self, **kw: Any) -> "LagConfig":
        return LagConfig.from_dict({**self.to_dict(), **kw})


def load_config(path=None) -> LagConfig:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    if not path.exists():
        return LagConfig()
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    return LagConfig.from_dict(raw.get("lag_refiner", raw))


def save_config(cfg: LagConfig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump({"lag_refiner": cfg.to_dict()}, fh, sort_keys=False)
