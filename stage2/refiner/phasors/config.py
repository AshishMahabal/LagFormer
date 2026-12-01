"""Settings of the chunked phasor observable shared with the contraction ladder."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

_HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = _HERE / "phase_posterior.yaml"


@dataclass
class PosteriorConfig:

    span0: float = 0.020
    spans: tuple = (0.008, 0.025)
    select: str = "theta"
    chunk_frac: float = 0.4
    zooms: int = 3
    zoom_k: float = 4.0
    span_floor: float = 0.25
    grid: int = 2049
    grid_tile: int = 64
    decode_window: int = 8
    temperature: float = 0.25
    floor: float = 1e-6
    min_pts: int = 1
    min_chunks: int = 4
    max_chunks: int = 1024
    err_weight: bool = True

    estimator: str = "softbin"
    n_bins: int = 32
    kappa_scale: float = 1.0
    var_shrink: float = 4.0
    var_scope: str = "object"
    chunk_norm: str = "none"
    dc_remove: bool = False
    n_harm: int = 2
    harm_decay: float = 0.5

    def __post_init__(self) -> None:
        self.spans = tuple(float(x) for x in self.spans)
        if not self.spans:
            raise ValueError("spans must not be empty")
        if self.select not in ("theta", "none"):
            raise ValueError(f"select must be 'theta' or 'none', got {self.select!r}")
        if self.estimator not in ("softbin", "phasor"):
            raise ValueError(f"estimator must be 'softbin' or 'phasor', got {self.estimator!r}")
        if self.var_scope not in ("object", "chunk"):
            raise ValueError(f"var_scope must be 'object' or 'chunk', got {self.var_scope!r}")
        if self.chunk_norm not in ("none", "sqrt_g"):
            raise ValueError(f"chunk_norm must be 'none' or 'sqrt_g', got {self.chunk_norm!r}")
        if self.n_harm < 1 or 2 * self.n_harm > self.n_bins:
            raise ValueError("need 1 <= n_harm <= n_bins/2 (Nyquist on the profile)")
        if self.n_bins < 2:
            raise ValueError(f"n_bins must be >= 2, got {self.n_bins}")
        if self.kappa_scale <= 0 or self.var_shrink < 0:
            raise ValueError("kappa_scale must be > 0 and var_shrink >= 0")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PosteriorConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown posterior config keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["spans"] = list(self.spans)
        return d

    def replace(self, **kw: Any) -> "PosteriorConfig":
        d = self.to_dict()
        d.update(kw)
        return PosteriorConfig.from_dict(d)


def load_config(path: str | Path | None = None) -> PosteriorConfig:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    if not path.exists():
        return PosteriorConfig()
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    return PosteriorConfig.from_dict(raw.get("posterior", raw))


def save_config(cfg: PosteriorConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump({"posterior": cfg.to_dict()}, fh, sort_keys=False)
