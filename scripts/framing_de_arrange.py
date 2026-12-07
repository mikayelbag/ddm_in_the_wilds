"""m_T (effective block size a window of T sees) under each within-domain arrangement, from the cache's block labels
and batch_claim.py's arrangement function (same generator keys, seed 0). Pairs with icc_T100.csv's rho to give the
design effect per arrangement.   python scripts/framing_de_arrange.py -> results/framing_dec04/mT_arrange.csv"""
import ast
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq3_common import ROOT as CODE_ROOT, load_notebook

load_notebook(globals())
src = (CODE_ROOT / "scripts" / "batch_claim.py").read_text()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "arrangement")
exec(compile(ast.Module([fn], []), "arrangement", "exec"), globals())
T = 100
ARR = ["intact", "blocks", "piece5", "piece20", "piece50", "mix25", "mix50", "mix75", "shuffled"]
rows = []
for key in BENCHMARKS:
    with np.load(CACHE / f"{key}_cache.npz", allow_pickle=True) as z:
        units_all = z["unit"].astype(str)
    for arr in ARR:
        m, K = [], []
        for d in DOMAINS[key]:
            u = units_all[INDEX[key][d]]
            perm = arrangement(arr, u, key, d)
            u = u[perm]
            codes = np.unique(u, return_inverse=True)[1]
            for s in range(0, len(u) - T, 10):
                _, c = np.unique(u[s:s + T], return_counts=True)
                m.append((c ** 2).sum() / T)
                if s >= T:                       # reference [s-T, s) against current [s, s+T)
                    pa = np.bincount(codes[s - T:s], minlength=codes.max() + 1) / T
                    pb = np.bincount(codes[s:s + T], minlength=codes.max() + 1) / T
                    K.append(T / 2 * ((pa - pb) ** 2).sum())
        K = np.array(K)
        rows.append({"key": key, "benchmark": PRETTY[key], "arrangement": arr, "m_T": float(np.mean(m)),
                     "K_mean": float(K.mean()), "K_q99": float(np.quantile(K, 0.99)),
                     "K_q999": float(np.quantile(K, 0.999)), "share_K_gt_10": float((K > 10).mean())})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(CODE_ROOT / "results" / "framing_dec04" / "mT_arrange.csv", index=False)
