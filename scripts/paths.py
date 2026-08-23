import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DDM_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
CACHE = ROOT / "cache"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"


def load_cache(key):
    path = CACHE / f"{key}_cache.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - build the prediction caches first")
    return np.load(path, allow_pickle=True)
