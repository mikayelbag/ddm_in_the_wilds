"""Cost of one score update per channel, one core, features already computed.

    python scripts/rq3_latency.py

Times the statistic on a reference and a current window of synthetic Gaussian rows, at the feature widths
the channels use, at every window pair of UW's strict picks and the two shorter ones. Run on an idle machine. Writes
results/rq3/latency.csv; RQ3_OUT writes latency.csv there instead and LATENCY_REPS shortens a smoke run.

LATENCY_ROWS=pipeline times KS and MMD on the pipeline's 99 features instead, the tests behind whitened KS and whitened
MMD, and writes latency_pipeline.csv, which paper_rq3_tables.py adds to the latency table. It refuses to replace one.
"""
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT / "notebooks")
os.environ.setdefault("RQ3_BENCH", "terra")
REPS = int(os.environ.get("LATENCY_REPS", 200))

for i, cell in enumerate(json.loads((ROOT / "notebooks" / "rq3.ipynb").read_text())["cells"]):
    source = "".join(cell["source"])
    if cell["cell_type"] != "code" or source.startswith("started = time.time()\ncompute_signals"):
        continue
    if source.startswith("RES, PAIRED = evaluate"):
        break
    exec(compile(source, f"rq3_cell_{i}", "exec"), globals())

from time import perf_counter


def timed(fn):
    fn()
    out = []
    for _ in range(REPS):
        t = perf_counter()
        fn()
        out.append(perf_counter() - t)
    return 1000 * float(np.median(out)), 1000 * float(np.percentile(out, 95))


PIPELINE = os.environ.get("LATENCY_ROWS") == "pipeline"
target = Path(os.environ.get("RQ3_OUT", ROOT / "results" / "rq3")) / ("latency_pipeline.csv" if PIPELINE else "latency.csv")
assert not (PIPELINE and target.exists()), f"{target} exists"
rows = []
rng = np.random.default_rng(0)
for R, T in ((100, 100), (200, 100), (400, 200), (800, 200)):
    def pair(d):
        return rng.normal(size=(R, d)), rng.normal(0.2, 1, size=(T, d))

    timed_rows = (("KS, whitened", 99, ks_logp),
                  ("MMD, whitened", 99, lambda A, B: mmd_logp(A, B, 0.01, np.random.default_rng(1)))) if PIPELINE else (
                  ("CF", 39, lambda A, B: c2st_cv_blocked(A, B, CV_FOLDS)),
                  ("UW", 99, lambda A, B: c2st_cv_blocked(A, B, CV_FOLDS)),
                  ("KS", 32, ks_logp),
                  ("MMD", 32, lambda A, B: mmd_logp(A, B, 0.01, np.random.default_rng(1))))
    for name, d, fn in timed_rows:
        A, B = pair(d)
        median, p95 = timed(lambda: fn(A, B))
        rows.append({"channel": name, "reference": R, "window": T, "features": d, "median ms": median, "p95 ms": p95})
table = pd.DataFrame(rows)
table.to_csv(target, index=False)
print(table.round(2).to_string(index=False))
