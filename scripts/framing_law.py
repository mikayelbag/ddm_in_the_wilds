"""Does the design effect of the window pair predict strict recall across arrangements?

DE = 1 + rho / (1 - rho) * K_q99, rho = mean per-feature block ICC of the features a channel reads (icc_T100.csv,
intact stream, so a property of the data, not of the arrangement), K = T/2 * sum_b (p_ref,b - p_cur,b)^2 the block
contrast of the window pair (mT_arrange.csv; 1 when windows hold independent draws of one block mix, T when they hold
two different whole blocks), its 99th percentile over positions. Outcome: strict recall, detector ANY, from
results/batch_claim/full/all_e1_strict.csv (seed 0; intact, blocks, mix*, shuffled) and results/framing_dec04/dose.csv
(piece*).   python scripts/framing_law.py -> results/framing_dec04/law.csv and printed checks
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parent.parent / "results"
N = R / "framing_dec04"
icc = pd.read_csv(N / "icc_T100.csv")[["key", "channel", "rho_mean", "rho_max"]]
K = pd.read_csv(N / "mT_arrange.csv")
e1 = pd.read_csv(R / "batch_claim" / "full" / "all_e1_strict.csv")
e1 = e1[(e1.detector == "ANY") & (e1.seed == 0) & (e1.backbone == "rn50")]
key = {"Camelyon17": "camelyon17", "RxRx1": "rxrx1", "Terra Incognita": "terra", "CivilComments": "civil",
       "iWildCam": "iwildcam", "fMoW": "fmow"}
e1 = e1.assign(key=e1.benchmark.map(key))[["key", "channel", "arrangement", "recall"]]
if (N / "dose.csv").exists():
    d = pd.read_csv(N / "dose.csv")
    d = d[d.arrangement.str.startswith("piece")].rename(columns={"benchmark": "key"})[["key", "channel", "arrangement", "recall"]]
    e1 = pd.concat([e1, d])
m = e1.merge(K, on=["key", "arrangement"]).merge(icc, on=["key", "channel"])
for q in ("K_q99", "K_mean"):
    m[f"DE_{q}"] = 1 + m.rho_mean / (1 - m.rho_mean) * m[q]
m["lDE"] = np.log(m.DE_K_q99)
m.to_csv(N / "law.csv", index=False)
reps = m[m.channel != "error"]
print("rows", len(m), "arrangements", sorted(m.arrangement.unique()))
for name, sub in (("all", m), ("representation", reps)):
    print(name, "pooled spearman recall ~ DE_q99 %.2f (p %.2g)" % spearmanr(sub.DE_K_q99, sub.recall),
          " ~ DE_mean %.2f" % spearmanr(sub.DE_K_mean, sub.recall)[0], " ~ K_q99 alone %.2f" % spearmanr(sub.K_q99, sub.recall)[0])
print("\nwithin (benchmark, channel), across arrangements: spearman recall ~ DE_q99")
rs = []
for (k, ch), g in m.groupby(["key", "channel"]):
    if g.DE_K_q99.nunique() > 3:
        r = spearmanr(g.DE_K_q99, g.recall)[0]
        rs.append({"key": k, "channel": ch, "n arrangements": len(g), "spearman": r})
rs = pd.DataFrame(rs)
print(rs.pivot_table(index="channel", columns="key", values="spearman").round(2).to_string())
print("median within-cell spearman, representation channels: %.2f; share negative %.2f" % (
    rs[rs.channel != "error"].spearman.median(), (rs[rs.channel != "error"].spearman < 0).mean()))
# one curve: recall against DE, all benchmarks and channels, binned
reps = reps.assign(bin=pd.cut(reps.DE_K_q99, [0.99, 1.5, 2, 3, 5, 8, 13, 25, 1000]))
print(reps.groupby("bin", observed=True).recall.agg(["count", "mean", "median"]).round(3).to_string())
