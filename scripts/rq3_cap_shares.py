"""Share of quiet positions at the ceiling of the capped score, every channel that reads the p-value map.

    python scripts/rq3_cap_shares.py

Read from the saved signals: positions outside the detection windows, after the window pair is full, on every stream of
each benchmark. C2ST and UW, whose scores are bounded and take no p-value, are listed beside them, as the share at 1.
Writes results/rq3/cap_shares.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "rq3"
NAMES = {"camelyon17": "Camelyon17", "rxrx1": "RxRx1", "terra": "Terra Incognita", "civil": "CivilComments", "iwildcam": "iWildCam",
         "fmow": "fMoW"}
SHIFT = RES / "signals" / "shift_features"
SOURCES = {"ks": RES / "signals" / "ks", "mmd": RES / "signals" / "mmd", "bbsd": RES / "signals" / "bbsd", "uw": RES / "signals" / "uw",
           "ks_uw": SHIFT / "ks_uw", "mmd_uw": SHIFT / "mmd_uw"}
inventory = pd.read_csv(RES / "inventory.csv").set_index("benchmark")

rows = []
for key, name in NAMES.items():
    delta_max = int(inventory.loc[name, "delta_max"])
    tally = {}
    for paper in sorted((RES / "signals" / "paper").glob(f"{key}_*.npz")):
        with np.load(paper) as z:
            boundaries = z["boundaries"]
            series = {("c2st",) + tuple(int(x) for x in v.split("|")[1:]): z[v] for v in z.files if v.startswith("c2st|")}
        for channel, folder in SOURCES.items():
            with np.load(folder / paper.name) as z:
                series.update({(channel,) + tuple(int(x) for x in v.split("|")[1:]): z[v] for v in z.files if v.startswith(channel + "|")})
        for (channel, R, T), s in series.items():
            quiet = np.ones(len(s), bool)
            quiet[:R + T] = False
            for b in boundaries:
                quiet[b:b + delta_max] = False
            count = tally.setdefault((channel, R, T), np.zeros(2))
            count += ((s[quiet] >= 1.0).sum(), quiet.sum())
    rows += [{"benchmark": name, "channel": c, "R": R, "T": T, "share at ceiling": v[0] / v[1]} for (c, R, T), v in tally.items()]
    print(name, flush=True)
pd.DataFrame(rows).to_csv(RES / "cap_shares.csv", index=False)
