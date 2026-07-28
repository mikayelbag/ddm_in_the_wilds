"""Filesystem layout. Override the repo root with DDM_ROOT if data lives elsewhere."""
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DDM_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
CACHE = ROOT / "cache"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"


def load_cache(key):
    """Cached inference for one benchmark: y, pred, conf, entropy, margin, emb, domain, split."""
    path = CACHE / f"{key}_cache.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run drift_detection.ipynb section 4 first")
    return np.load(path, allow_pickle=True)
