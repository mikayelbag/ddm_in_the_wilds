"""How much the classifier's error rate moves between blocks within a domain, against between domains.

    PAPER_DIR=<paper folder> python scripts/review_dec14_f5_error_variance.py

For each benchmark, on the stream rows of every domain (the error bits the detectors read, ERRORS of notebooks/rq3.ipynb,
in recorded order; on Camelyon17 and RxRx1 the thinned row samples) and their block labels (cache `unit`), a nested
one-way random-effects decomposition of the error bit by method of moments (unbalanced nested ANOVA):
  within blocks   MSW = sum n_b p_b (1 - p_b) / (N - B)                    (the binomial term)
  blocks | domain MSB = sum n_b (p_b - p_d)^2 / (B - D),  s2_block = (MSB - MSW) / n0
  domains         MSD = sum N_d (p_d - p)^2 / (D - 1),    s2_dom = (MSD - MSW - n0' s2_block) / n0''
with the coefficients n0 = (N - sum n_b^2 / N_d) / (B - D), n0' = (sum n_b^2 / N_d - sum n_b^2 / N) / (D - 1),
n0'' = (N - sum N_d^2 / N) / (D - 1); negative estimates are set to 0. Reported as standard deviations of the error
rate. With four or five domains (RxRx1: 34) the between-domain term rests on few degrees of freedom and is descriptive.

Each benchmark is loaded in its own process (RQ3_BENCH=<benchmark>); outputs in
results/review_dec14/f5_error_variance/: <benchmark>.json, variance.csv, MANIFEST.json; PAPER_DIR/review_dec14_f5.tex.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
OUT = CODE / "results" / "review_dec14" / "f5_error_variance"
BENCH = ["camelyon17", "rxrx1", "terra", "civil", "iwildcam", "fmow"]


def components(groups):
    """groups: {domain: [(n_b, errors_b), ...]} -> dict of the decomposition."""
    nb = np.array([n for g in groups.values() for n, _ in g], float)
    eb = np.array([e for g in groups.values() for _, e in g], float)
    dom = np.array([i for i, g in enumerate(groups.values()) for _ in g])
    D, B, N = len(groups), len(nb), nb.sum()
    Nd = np.bincount(dom, nb)
    pd_ = np.bincount(dom, eb) / Nd
    pb = eb / nb
    p = eb.sum() / N
    msw = (nb * pb * (1 - pb)).sum() / (N - B)
    msb = (nb * (pb - pd_[dom]) ** 2).sum() / (B - D)
    s_nb2_Nd = (nb ** 2 / Nd[dom]).sum()
    n0 = (N - s_nb2_Nd) / (B - D)
    s2_block = max(0.0, (msb - msw) / n0)
    msd = (Nd * (pd_ - p) ** 2).sum() / (D - 1)
    n0p = (s_nb2_Nd - (nb ** 2).sum() / N) / (D - 1)
    n0pp = (N - (Nd ** 2).sum() / N) / (D - 1)
    s2_dom = max(0.0, (msd - msw - n0p * s2_block) / n0pp)
    raw_block = np.sqrt(np.average((pb - pd_[dom]) ** 2, weights=nb))
    return {"domains": D, "blocks": B, "rows": int(N), "mean block size": N / B, "error rate": p,
            "domain error rates": [float(x) for x in pd_], "MSW": msw, "MSB": msb, "MSD": msd, "n0": n0, "n0'": n0p,
            "n0''": n0pp, "sd block": float(np.sqrt(s2_block)), "sd domain": float(np.sqrt(s2_dom)),
            "sd block raw": float(raw_block)}


def one(k):
    sys.path.insert(0, str(HERE))
    from rq3_common import load_notebook
    ns = {}
    load_notebook(ns)
    with np.load(ns["CACHE"] / f"{k}_cache.npz", allow_pickle=True) as z:
        unit = z["unit"].astype(str)
    groups = {}
    for d in ns["DOMAINS"][k]:
        e = np.asarray(ns["ERRORS"][k][d]).astype(float)
        u = unit[np.asarray(ns["INDEX"][k][d])]
        assert len(u) == len(e)
        names, inv = np.unique(u, return_inverse=True)
        groups[str(d)] = list(zip(np.bincount(inv).tolist(), np.bincount(inv, e).tolist()))
    r = components(groups)
    r.update({"benchmark": k, "pretty": ns["PRETTY"][k], "domain names": [str(d) for d in ns["DOMAINS"][k]]})
    (OUT / f"{k}.json").write_text(json.dumps(r, indent=1))


def f2(x):
    return f"{x:.3f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if os.environ.get("RQ3_BENCH"):
        one(os.environ["RQ3_BENCH"])
        return
    for k in BENCH:
        subprocess.run([sys.executable, __file__], env={**os.environ, "RQ3_BENCH": k, "CHECK_WORKERS": "1"},
                       check=True, stdout=subprocess.DEVNULL)
    rows = [json.loads((OUT / f"{k}.json").read_text()) for k in BENCH]
    import pandas as pd
    t = pd.DataFrame([{c: r[c] for c in ("pretty", "domains", "blocks", "rows", "mean block size", "error rate",
                                         "sd block", "sd domain", "sd block raw")} for r in rows])
    t["block / domain"] = t["sd block"] / t["sd domain"].replace(0, np.nan)
    t.to_csv(OUT / "variance.csv", index=False)
    print(t.round(4).to_string())
    name = {"Camelyon17": "Camelyon17", "RxRx1": "RxRx1", "Terra Incognita": "Terra Inc.", "CivilComments": "CivilCom.",
            "iWildCam": "iWildCam", "fMoW": "fMoW"}
    lines = ["\\begin{table}[h]", "\\centering\\footnotesize",
             "\\caption{How much the deployed classifier's error rate moves between blocks within a domain and between "
             "domains, on the stream rows (Camelyon17 and RxRx1: the thinned row samples). Standard deviations of the "
             "error rate from a nested random-effects decomposition of the error bit by method of moments, with the "
             "binomial variation within blocks removed; ratio: blocks over domains. Between domains rests on four or five "
             "domains (RxRx1: 34) and is descriptive. fMoW: the estimate between domains is 0 (its domains err at "
             "0.52 to 0.56), so there is no ratio}"
             "\\label{tab:f5errorvar}",
             "\\begin{tabular}{@{}lrrrcccc@{}}", "\\toprule",
             "benchmark & domains & blocks & rows & error rate & SD, blocks & SD, domains & ratio \\\\", "\\midrule"]
    for _, r in t.iterrows():
        ratio = "--" if pd.isna(r["block / domain"]) else f"{r['block / domain']:.2f}"
        lines.append(f"{name.get(r['pretty'], r['pretty'])} & {r['domains']} & {r['blocks']} & "
                     + f"{r['rows']:,}".replace(",", "\\,") + f" & {f2(r['error rate'])} & {f2(r['sd block'])} & "
                     f"{f2(r['sd domain'])} & {ratio} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    paper = Path(os.environ["PAPER_DIR"])
    (paper / "review_dec14_f5.tex").write_text("\n".join(lines) + "\n")
    (OUT / "MANIFEST.json").write_text(json.dumps({
        "script": "scripts/review_dec14_f5_error_variance.py", "seed": "none (deterministic); orders and blocks of rq3.ipynb, RQ3_SEED 0",
        "inputs": ["cache/<benchmark>_cache.npz (unit)", "notebooks/rq3.ipynb ERRORS, INDEX, DOMAINS"],
        "method": "nested random effects, method of moments, unbalanced coefficients; negative components set to 0",
        "outputs": ["<benchmark>.json", "variance.csv", "PAPER_DIR/review_dec14_f5.tex"]}, indent=1))


if __name__ == "__main__":
    main()
