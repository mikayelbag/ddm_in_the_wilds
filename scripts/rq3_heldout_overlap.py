"""How much of a held-out fold the tuning folds have already seen, seed 0.

    python scripts/rq3_heldout_overlap.py

For each held-out change: does the same ordered pair of domains occur in the tuning folds, how many copies, and is the
stored UW trace from 100 samples before the boundary to the end of the detection window bit-identical to a tuning
copy's? UW's features are fixed per sample, so a window has one score wherever it occurs, and two presentations of a
pair can differ only in where the ten-sample update falls: a trace that is not identical to a copy has no copy at the
same boundary position modulo ten. Reads the stored signals (one window pair per benchmark, the largest T with R = T);
single process, under a minute.

Writes results/rq3/heldout_overlap.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "rq3"
SIG = RES / "signals"
PRETTY = {"camelyon17": "Camelyon17", "terra": "Terra Incognita", "civil": "CivilComments", "iwildcam": "iWildCam",
          "fmow": "fMoW"}
PAIR = {k: (200, 200) for k in PRETTY}
N_FOLDS, STEP, BEFORE, AFTER = 4, 10, 100, 500


def orders_and_folds(n_domains):
    """The notebook's enumeration of orders and its seed-0 folds, over domain positions."""
    import itertools
    orders = list(itertools.permutations(range(n_domains)))
    shuffled = np.random.default_rng(1).permutation(len(orders))
    return orders, [sorted(shuffled[k::N_FOLDS].tolist()) for k in range(N_FOLDS)]


rows = []
for key, name in PRETTY.items():
    n_domains = {"camelyon17": 5}.get(key, 4)
    orders, folds = orders_and_folds(n_domains)
    R, T = PAIR[key]
    trace, position = {}, {}
    for o, order in enumerate(orders):
        path = SIG / "paper" / f"{key}_{o:03d}.npz"
        with np.load(path) as z:
            boundaries = z["boundaries"]
        with np.load(SIG / "uw" / f"{key}_{o:03d}.npz") as z:
            score = z[f"uw|{R}|{T}"]
        for j, b in enumerate(boundaries):
            trace[(o, j)] = score[b - BEFORE:b + AFTER].tobytes()
            position[(o, j)] = int(b) % STEP
    copies = same = identical = phase_explains = total = 0
    for f in range(N_FOLDS):
        tuning = [o for g in range(N_FOLDS) if g != f for o in folds[g]]
        seen = {}
        for o in tuning:
            for j in range(n_domains - 1):
                seen.setdefault((orders[o][j], orders[o][j + 1]), []).append((o, j))
        for o in folds[f]:
            for j in range(n_domains - 1):
                total += 1
                twins = seen.get((orders[o][j], orders[o][j + 1]), [])
                copies += len(twins)
                same += bool(twins)
                hit = any(trace[t] == trace[(o, j)] for t in twins)
                identical += hit
                phase_explains += hit == any(position[t] == position[(o, j)] for t in twins)
    rows.append({"benchmark": name, "window pair": f"{R},{T}", "held-out changes": total, "pair in tuning folds": same,
                 "mean copies": copies / total, "trace identical": identical, "phase agrees with identity": phase_explains})
table = pd.DataFrame(rows)
table.to_csv(RES / "heldout_overlap.csv", index=False)
print(table.round(2).to_string(index=False))
