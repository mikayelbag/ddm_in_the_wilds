"""Label-free UW across seeds and the random-chunk control: strict recall (ANY, 2000/5000/10000 pooled), paired stream
bootstrap.   python scripts/framing_lf_seeds.py -> results/framing_dec04/labelfree_seeds.csv"""
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent.parent / "results"
FULL = R / "batch_claim" / "full"
DATA = R.parent / "notebooks" / "results" / "framing_dec04"
STRICT = (2000, 5000, 10000)


def cells(p):
    with np.load(p) as z:
        return {tuple(n.split("|")[1:3]) + (int(n.split("|")[3]),): z[n] for n in z.files}


def rec(c, ch, idx=None):
    ks = [(ch, "ANY", t) for t in STRICT]
    if not all(k in c for k in ks):
        return None
    if idx is None:
        return sum(c[k][:, 2].sum() for k in ks) / sum(c[k][:, 1].sum() for k in ks)
    return sum(c[k][:, 2][idx].sum(1) for k in ks) / sum(c[k][:, 1][idx].sum(1) for k in ks)


rows = []
for b in ["camelyon17", "rxrx1", "terra", "civil", "iwildcam", "fmow"]:
    for v in ["", "seed1", "seed2", "fullgrid"]:
        c = {}
        paths = [DATA / "fullgrid" / b / "labelfree", DATA / "fullgrid" / b / "labelfree_random"] if v == "fullgrid" else \
            [FULL / b / v / "superbatch" / "B22", DATA / b / v / "labelfree", DATA / b / v / "labelfree_random"]
        for p in paths:
            if (p / "per_stream.npz").exists():
                c.update(cells(p / "per_stream.npz"))
        if not any(k[0].startswith("uw_lf") for k in c):
            continue
        n = len(next(iter(c.values())))
        idx = np.random.default_rng([4245, zlib.crc32(f"{b}{v}".encode())]).integers(0, n, size=(2000, n))
        rb = sorted({k[0] for k in c if k[0].startswith("uw_rb")})
        for ch in sorted({k[0] for k in c if k[0].startswith(("uw_lf", "uw_lr", "ks_lf", "ks_lr"))}):
            ref = "uw" if ch.startswith("uw") else "ks_uw"
            d = rec(c, ch, idx) - rec(c, ref, idx)
            row = {"benchmark": b, "seed": v or "seed0", "channel": ch, "recall": rec(c, ch), "ref": ref,
                   "ref recall": rec(c, ref), "diff": rec(c, ch) - rec(c, ref),
                   "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)}
            if ch.startswith(("uw_lf", "uw_lr")):                     # contiguity: lf against lr of the same size
                twin = ch.replace("_lf", "_lr") if "_lf" in ch else None
                if twin and rec(c, twin) is not None:
                    d2 = rec(c, ch, idx) - rec(c, twin, idx)
                    row.update({"lf - lr": rec(c, ch) - rec(c, twin), "lf-lr lo": np.percentile(d2, 2.5),
                                "lf-lr hi": np.percentile(d2, 97.5)})
            rows.append(row)
D = pd.DataFrame(rows)
D.to_csv(R / "framing_dec04" / "labelfree_seeds.csv", index=False)
pd.set_option("display.width", 220)
print(D.round(3).to_string())
print(D.pivot_table(index=["channel"], columns=["seed"], values="diff", aggfunc="mean").round(3))
