"""Leave-domain-out selection across runs: seed 0, seeds 1 and 2, DINOv2, on the five benchmarks every run holds.

Reads the saved held-out streams of each run (lod_streams.csv.gz of rq3_domain_checks.py) and repeats the stream
bootstrap of rq3_domain_checks.paired_intervals with the run's own generator (seed + 7002) and benchmark order, so each
benchmark gets the same draws as in the run. It first checks that the run's own strict-mean rows of lod_paired.csv are
reproduced exactly, then gives the strict means over the five shared benchmarks (Camelyon17, RxRx1, Terra Incognita,
CivilComments, iWildCam; fMoW is held by seed 0 and DINOv2 only). Pooled tail map, as every leave-domain-out run; where
rq3_domain_checks.py has been run with LOD_MAP=group (<run>/domain_checks_shift_groupmap/), the same rows again under the
tail map per fold and withheld group, run "<run>, group map", over five benchmarks and, with fMoW, six.

Writes results/rq3_v2/lod_runs.csv: per run and channel the strict out-of-sample recall and false alarms per 1 000, and
per run UW's paired differences with 95% intervals. Takes seconds; reads RQ3_RESULTS (default results/rq3_v2).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("RQ3_RESULTS", ROOT / "results" / "rq3_v2"))
N_DRAWS = 2000
STRICT = (2000, 5000, 10000)
FIVE = ["Camelyon17", "RxRx1", "Terra Incognita", "CivilComments", "iWildCam"]
CHANNELS = ["uw", "pu", "px", "ks_uw", "ks_pre"]
REFS = ["pu", "px", "ks_uw", "ks_pre"]
# run name, generator seed, folders: the seed-0 run is split in two (main channels, then the KS tests on UW's features)
RUNS = [("seed 0", 0, ["domain_checks", "domain_checks_shift"]),
        ("seed 1", 1, ["seed1/domain_checks_shift"]),
        ("seed 2", 2, ["seed2/domain_checks_shift"]),
        ("DINOv2", 0, ["dinov2/domain_checks_shift"])]
# the same selection with the KS tests' tail map built per fold and withheld group (rq3_domain_checks.py LOD_MAP=group), when
# run: rows named "<run>, group map", over the five benchmarks and, where the run holds fMoW, over six as well
SIX = FIVE + ["fMoW"]
GROUP_RUNS = [(f"{run}, group map", seed, [folders[-1] + "_groupmap"]) for run, seed, folders in RUNS
              if (RES / (folders[-1] + "_groupmap") / "lod_paired.csv").exists()]


class Folder:
    def __init__(self, path, seed):
        streams = pd.read_csv(path / "lod_streams.csv.gz")
        self.paired = pd.read_csv(path / "lod_paired.csv")
        self.lod = pd.read_csv(path / "leave_domain_out.csv")
        sums = streams.groupby(["benchmark", "channel", "target", "stream"])[["changes", "caught", "false alarms",
                                                                               "exposed"]].sum()
        self.cells = {key: g.droplevel([0, 1, 2]) for key, g in sums.groupby(level=[0, 1, 2])}
        self.ids = {b: np.sort(streams.loc[streams["benchmark"] == b, "stream"].unique()) for b in streams["benchmark"].unique()}
        rng = np.random.default_rng(seed + 7002)          # as rq3_domain_checks.paired_intervals, same order of benchmarks
        self.draws = {b: rng.integers(0, len(s), size=(N_DRAWS, len(s))) for b, s in self.ids.items()}
        self.benchmarks = list(self.ids)

    def replicate(self, b, ch, A):
        t = self.cells[(b, ch, A)].reindex(self.ids[b], fill_value=0).to_numpy(float)
        pick = lambda x: x[self.draws[b]].sum(1)
        point = (t[:, 1].sum() / t[:, 0].sum(), 1000 * t[:, 2].sum() / t[:, 3].sum())
        return point, pick(t[:, 1]) / np.maximum(pick(t[:, 0]), 1), 1000 * pick(t[:, 2]) / np.maximum(pick(t[:, 3]), 1)

    def has(self, ch, ref):
        return any(k[1] == ch for k in self.cells) and any(k[1] == ref for k in self.cells)

    def strict_pair(self, ch, ref, benchmarks):
        shared = [(b, A) for (b, c, A) in self.cells if c == ch and b in benchmarks and A in STRICT
                  and (b, ref, A) in self.cells]
        parts = [(self.replicate(b, ch, A), self.replicate(b, ref, A)) for b, A in shared]
        a, r = np.mean([p[0][1] for p in parts], 0), np.mean([p[1][1] for p in parts], 0)
        fa, fr = np.mean([p[0][2] for p in parts], 0), np.mean([p[1][2] for p in parts], 0)
        pa = np.mean([p[0][0] for p in parts], 0)
        pr = np.mean([p[1][0] for p in parts], 0)
        d, dfa = a - r, fa - fr
        return {"cells": len(shared), "recall": pa[0], "ref recall": pr[0], "recall diff": pa[0] - pr[0],
                "recall lo": np.percentile(d, 2.5), "recall hi": np.percentile(d, 97.5),
                "fa per 1000": pa[1], "ref fa per 1000": pr[1], "fa diff": pa[1] - pr[1],
                "fa lo": np.percentile(dfa, 2.5), "fa hi": np.percentile(dfa, 97.5)}


rows = []
for run, seed, folders in RUNS + GROUP_RUNS:
    loaded = [Folder(RES / f, seed) for f in folders]
    # validation: every saved strict-mean row of UW against the references is reproduced over the run's own benchmarks
    for f in loaded:
        saved = f.paired[(f.paired["scope"] == "strict mean") & (f.paired["channel"] == "uw")]
        for _, x in saved[saved["vs"].isin(REFS)].iterrows():
            y = f.strict_pair("uw", x["vs"], f.benchmarks)
            for c in ("recall diff", "recall lo", "recall hi", "fa diff", "fa lo", "fa hi"):
                assert abs(y[c] - x[c]) < 1e-12, (run, x["vs"], c, y[c], x[c])
            print(f"VALIDATION {run}: UW against {x['vs']} over {len(f.benchmarks)} benchmarks reproduces lod_paired.csv")
    # strict out-of-sample means over the five shared benchmarks, from leave_domain_out.csv
    every = pd.concat([f.lod for f in loaded]).drop_duplicates(["benchmark", "channel", "target"])
    scopes = [FIVE] + ([SIX] if run.endswith("group map") and set(SIX) <= set(every["benchmark"]) else [])
    for bench in scopes:
        lod = every[every["benchmark"].isin(bench) & every["target"].isin(STRICT)]
        for ch in CHANNELS:
            x = lod[lod["channel"] == ch]
            assert len(x) == 3 * len(bench), (run, ch, len(x))
            rows.append({"run": run, "benchmarks": len(bench), "channel": ch, "vs": "", "recall": x["recall unseen"].mean(),
                         "fa per 1000": x["fa per 1000 unseen"].mean(),
                         "recall shared": x["recall shared"].mean(), "fa per 1000 shared": x["fa per 1000 shared"].mean()})
        for ref in REFS:
            f = next(f for f in loaded if f.has("uw", ref))
            y = f.strict_pair("uw", ref, bench)
            assert y["cells"] == 3 * len(bench), (run, ref, y["cells"])
            u = [r for r in rows if r["run"] == run and r["channel"] == "uw" and r["benchmarks"] == len(bench)][0]
            assert abs(y["recall"] - u["recall"]) < 1e-12 and abs(y["fa per 1000"] - u["fa per 1000"]) < 1e-12, (run, ref)
            rows.append({"run": run, "benchmarks": len(bench), "channel": "uw", "vs": ref, **y})

out = pd.DataFrame(rows)
out.to_csv(RES / "lod_runs.csv", index=False)
print(out.to_string(float_format=lambda v: f"{v:.3f}"))
