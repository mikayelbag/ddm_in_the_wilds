"""Night Dec 4 analysis: block-size dose (piece<m>) and label-free UW, paired stream bootstrap at the strict budgets.

    python scripts/framing_analyse.py   -> results/framing_dec04/{dose.csv, labelfree.csv, labelfree_contrasts.csv}

Reads results/batch_claim/full/<b>/arrange/{intact,blocks,shuffled} and superbatch/B22 (random super-batches, uw_rb*,
ks_rb*), and results/framing_dec04/<b>/arrange/piece*/ and labelfree/. Detector ANY, strict budgets 2000, 5000, 10000
pooled; 2000 draws over streams, paired across runs.
"""
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "results"
FULL, NIGHT = ROOT / "batch_claim" / "full", ROOT / "framing_dec04"
DATA = ROOT.parent / "notebooks" / "results" / "framing_dec04"   # the runner's relative RQ3_OUT landed here
STRICT = (2000, 5000, 10000)
BENCH = ["camelyon17", "rxrx1", "terra", "civil", "iwildcam", "fmow"]
DRAWS = 2000


def cells(path):
    with np.load(path) as z:
        return {tuple(n.split("|")[1:3]) + (int(n.split("|")[3]),): z[n] for n in z.files}


def rec(c, ch, idx=None):
    keys = [(ch, "ANY", t) for t in STRICT]
    if not all(k in c for k in keys):
        return None
    if idx is None:
        return sum(c[k][:, 2].sum() for k in keys) / sum(c[k][:, 1].sum() for k in keys)
    return sum(c[k][:, 2][idx].sum(1) for k in keys) / sum(c[k][:, 1][idx].sum(1) for k in keys)


def ci(d):
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


dose, lf, con = [], [], []
for b in BENCH:
    runs = {}
    for arr in ("intact", "blocks", "shuffled"):
        p = FULL / b / "arrange" / arr / "per_stream.npz"
        if p.exists():
            runs[arr] = cells(p)
    for p in sorted((DATA / b / "arrange").glob("piece*")) if (DATA / b / "arrange").exists() else []:
        if (p / "per_stream.npz").exists():
            runs[p.name] = cells(p / "per_stream.npz")
    extra = {}
    if (DATA / b / "labelfree" / "per_stream.npz").exists():
        extra.update(cells(DATA / b / "labelfree" / "per_stream.npz"))
    sbp = FULL / b / "superbatch" / "B22" / "per_stream.npz"
    if sbp.exists():
        extra.update({k: v for k, v in cells(sbp).items() if "_rb" in k[0]})
    if "intact" not in runs:
        continue
    any_key = next(iter(runs["intact"]))
    n = len(runs["intact"][any_key])
    ref = runs["intact"][any_key][:, :2]
    rng = np.random.default_rng([4244, zlib.crc32(b.encode())])
    idx = rng.integers(0, n, size=(DRAWS, n))
    chans = sorted({k[0] for k in runs["intact"]})
    for arr, c in runs.items():
        for ch in chans:
            p = rec(c, ch)
            if p is None:
                continue
            d = rec(c, ch, idx) - rec(runs["intact"], ch, idx)
            lo, hi = ci(d)
            m = {"intact": "natural", "blocks": "natural", "shuffled": 1}.get(arr, arr[5:] if arr.startswith("piece") else arr)
            dose.append({"benchmark": b, "arrangement": arr, "piece": m, "channel": ch, "recall": p,
                         "gain over intact": p - rec(runs["intact"], ch), "gain lo": lo, "gain hi": hi})
    if extra:
        allc = dict(runs["intact"]); allc.update(extra)
        for ch in sorted({k[0] for k in allc}):
            if not (ch in ("uw", "ks_uw", "ks_pre") or "_lf" in ch or "_rb" in ch):
                continue
            p = rec(allc, ch)
            if p is None:
                continue
            lf.append({"benchmark": b, "channel": ch, "recall": p})
        for test, real in (("uw", "uw"), ("ks", "ks_uw")):
            for ch in sorted({k[0] for k in extra if k[0].startswith(test + "_lf")}):
                for vs in (real, "ks_pre") if test == "ks" else (real,):
                    d = rec(allc, ch, idx) - rec(allc, vs, idx)
                    lo, hi = ci(d)
                    con.append({"benchmark": b, "channel": ch, "vs": vs, "diff": rec(allc, ch) - rec(allc, vs),
                                "lo": lo, "hi": hi})
                rb = [c for c in {k[0] for k in allc} if c.startswith(test + "_rb")]
                if rb:
                    d = rec(allc, ch, idx) - np.mean([rec(allc, c, idx) for c in rb], 0)
                    lo, hi = ci(d)
                    con.append({"benchmark": b, "channel": ch, "vs": f"{test}_rb mean",
                                "diff": rec(allc, ch) - np.mean([rec(allc, c) for c in rb]), "lo": lo, "hi": hi})
pd.DataFrame(dose).to_csv(NIGHT / "dose.csv", index=False)
pd.DataFrame(lf).to_csv(NIGHT / "labelfree.csv", index=False)
pd.DataFrame(con).to_csv(NIGHT / "labelfree_contrasts.csv", index=False)
pd.set_option("display.width", 220)
if dose:
    D = pd.DataFrame(dose)
    print(D.pivot_table(index=["benchmark", "channel"], columns="arrangement", values="recall").round(3).to_string())
if lf:
    print(pd.DataFrame(lf).pivot_table(index="channel", columns="benchmark", values="recall").round(3).to_string())
if con:
    print(pd.DataFrame(con).round(3).to_string())
