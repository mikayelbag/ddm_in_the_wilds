"""Block intraclass correlation of the features each RQ3 channel reads, and the design effect of a window of T samples.

    python scripts/framing_icc.py            -> results/framing_dec04/icc.csv

For each benchmark, on the stream of the first domain order (every order holds the same samples per domain), each
channel's features are standardised over the stream and an ANOVA intraclass correlation is taken per feature, blocks
nested in domains: rho_mean (mean over features) and rho_max (the direction of largest between-block to within-block
ratio, generalised eigenproblem, shrunk). m_T is the mean over window positions (stride 10, windows inside one domain) of
sum_b n_b^2 / T, the effective block size a window of T sees; DE = 1 + (m_T - 1) rho. Shuffled streams have m_T near 1.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq3_common import ROOT as CODE_ROOT, load_notebook

load_notebook(globals())
OUT = CODE_ROOT / "results" / "framing_dec04"
OUT.mkdir(parents=True, exist_ok=True)
T = int(os.environ.get("ICC_T", 100))
FEATS = {"error": "error", "c2st": "ks", "c2stfg": "ks", "ks": "ks", "px": "px", "uw": "uw", "ks_uw": "uw",
         "ks_pre": "pre"}


def anova_icc(z, block, domain):
    """Per-feature ICC(1) with blocks nested in domains: (MSB - MSW) / (MSB + (n0 - 1) MSW)."""
    z = z - np.array([z[domain == d].mean(0) for d in domain])  # remove domain means
    keys = np.char.add(domain.astype(str), np.char.add("|", block.astype(str)))
    ub, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    means = np.zeros((len(ub), z.shape[1]))
    np.add.at(means, inv, z)
    means /= cnt[:, None]
    n, k, nd = len(z), len(ub), len(np.unique(domain))
    ssb = (cnt[:, None] * means ** 2).sum(0)
    ssw = ((z - means[inv]) ** 2).sum(0)
    msb, msw = ssb / max(k - nd, 1), ssw / max(n - k, 1)
    n0 = (n - (cnt ** 2).sum() / n) / max(k - nd, 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    var_block = np.clip((msb - msw) / n0, 0, None)            # between-block variance within domain, per feature
    # largest-ratio direction
    B = (means * cnt[:, None]).T @ means / max(k - nd, 1)
    W = (z - means[inv]).T @ (z - means[inv]) / max(n - k, 1)
    W += 1e-3 * np.trace(W) / W.shape[0] * np.eye(W.shape[0])
    lam = eigh(B, W, eigvals_only=True)[-1]
    icc_max = (lam - 1) / (lam + n0 - 1)
    return float(np.clip(icc, -1, 1).mean()), float(np.clip(icc_max, 0, 1)), n0, k, var_block


rows = []
for key in BENCHMARKS:
    load_extra(key)
    ix = stream_index(key, 0)
    with np.load(CACHE / f"{key}_cache.npz", allow_pickle=True) as zc:
        unit = zc["unit"].astype(str)[ix]
        dom = zc["domain"].astype(str)[ix]
    n0w = WARMUP[key]
    sl = slice(n0w, None)
    # effective block size seen by a window of T (intact arrangement)
    m = []
    for s in range(n0w, len(ix) - T, 10):
        if dom[s] != dom[s + T - 1]:
            continue
        _, c = np.unique(unit[s:s + T], return_counts=True)
        m.append((c ** 2).sum() / T)
    m_T = float(np.mean(m))
    runs = np.diff(np.flatnonzero(np.r_[True, unit[1:] != unit[:-1], True]))
    for ch, f in FEATS.items():
        if f == "error":
            z = SIGNALS[(key, 0)]["error"].astype(np.float64)[:, None]
        else:
            z = np.asarray(features(key, 0, f), dtype=np.float64)
        z = z[sl]
        z = (z - z.mean(0)) / (z.std(0) + 1e-12)
        r_mean, r_max, n0, k, vb = anova_icc(z, unit[sl], dom[sl])
        dmeans = np.array([z[dom[sl] == d].mean(0) for d in np.unique(dom[sl])])
        vd = dmeans.var(0, ddof=1)                         # between-domain variance per feature
        top = np.argsort(vd)[::-1][:max(1, len(vd) // 4)]  # the features that carry the domains
        rows.append({"benchmark": PRETTY[key], "key": key, "channel": ch, "features": f, "dims": z.shape[1],
                     "blocks": k, "mean run": float(runs.mean()), "n0": n0, "m_T": m_T, "T": T,
                     "rho_mean": r_mean, "rho_max": r_max,
                     "dom_over_block": float(vd.sum() / max(vb.sum(), 1e-12)),
                     "dom_over_block_top": float(vd[top].sum() / max(vb[top].sum(), 1e-12)),
                     "DE_mean": 1 + (m_T - 1) * r_mean, "DE_max": 1 + (m_T - 1) * r_max})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / f"icc_T{T}.csv", index=False)
print("wrote", OUT / f"icc_T{T}.csv")
