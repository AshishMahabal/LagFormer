"""Paths are resolved against this directory, so the code runs from any working directory.

Data files are looked up under $LAGFORMER_DATA (default: <release root>/data).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("LAGFORMER_DATA", ROOT.parent / "data"))
RUNS = ROOT / "runs"
CONFIGS = ROOT / "configs"
DEFAULT_CONFIG = CONFIGS / "lagformer.yaml"


def data_path(*parts: str) -> str:
    return str(DATA_ROOT.joinpath(*parts))


def run_dir(name: str) -> str:
    return str(RUNS / name)


def resolve(p: str) -> str:
    """Absolute paths are kept; `data/<file>` resolves under DATA_ROOT; others under ROOT."""
    if os.path.isabs(p):
        return p
    parts = Path(p).parts
    if parts and parts[0] == "data":
        return data_path(*parts[1:])
    return str(ROOT / p)
