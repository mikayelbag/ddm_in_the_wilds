"""Detector ANY's paired stream bootstrap again, with more replicates. Bootstrap only: no selection, no signals.

    RQ3_BENCH=<benchmarks> RQ3_V2=1 python scripts/rq3_paired_bootstrap.py
    RQ3_SEED=1 | RQ3_BACKBONE=dinov2 for the other runs

With M = 2 000 the smallest two-sided p-value is about 0.001, and with families of 30 to 36 Holm then asks for the
floor itself. Each pick of chosen_configs.csv is rescored on its held-out fold, with no rotation null, and each pair of
channels is resampled M = BOOTSTRAP_M times, 20 000 unless set. A row's generator depends on the row alone.

Writes paired_m20000.csv next to chosen_configs.csv, with the keys and columns of paired.csv that the tables read; when
the file exists paper_rq3_tables.py takes the p-values from it for that run.

PAIRED_SUITE=shift_features (with RQ3_V2=1) does the same for that suite's picks, with its signals, and adds the shift
tests on PRE's features, whitened and not, to the references, so that each whitened test meets its unwhitened twin.
It writes <run>/shift_features/paired_m20000.csv, with the point differences, and never replaces a finished file.
"""
import json
import os
import zlib
from pathlib import Path

from rq3_common import V2_ROOT, link_signals, load_notebook

M = int(os.environ.get("BOOTSTRAP_M", 20000))
load_notebook(globals())
MAIN_RUN = RESULTS
V2 = bool(os.environ.get("RQ3_V2"))
if V2:
    RUN = V2_ROOT / VARIANT if VARIANT else V2_ROOT
    link_signals(RUN / "signals", SIGNAL_DIR, ["px", "uw"])
    SIGNAL_DIR = RUN / "signals"
else:
    RUN = RESULTS
OUT = RUN if V2 or not os.environ.get("RQ3_OUT") else Path(os.environ["RQ3_OUT"])
SUITE = os.environ.get("PAIRED_SUITE", "")
SHIFT = ("ks_uw", "ks_pre", "mmd_uw", "mmd_pre")
if SUITE:
    assert V2 and SUITE == "shift_features", SUITE
    from rq3_common import ROOT as CODE_ROOT
    SOURCE = (CODE_ROOT / "results" / "rq3_v2" / VARIANT) if VARIANT else CODE_ROOT / "results" / "rq3_v2"
    RUN, SIGNAL_DIR = SOURCE / SUITE, SOURCE / "signals" / SUITE    # finished picks and signals, read only
    OUT = V2_ROOT / VARIANT / SUITE if VARIANT else V2_ROOT / SUITE
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "paired_m20000.csv").exists(), f"{OUT} holds a finished run"
    NEW_CHANNELS += [c for c in SHIFT if c not in NEW_CHANNELS]
    if not (RUN / "chosen_configs.csv").exists():
        import gzip, shutil
        with gzip.open(RUN / "chosen_configs.csv.gz") as f, open(OUT / "chosen_configs.csv", "wb") as g:
            shutil.copyfileobj(f, g)
        RUN = OUT
N_ROTATIONS = 1                   # the null is not read here
started = time.time()
picks = pd.read_csv(RUN / "chosen_configs.csv")
picks = picks[(picks["detector"] == "ANY") & picks["benchmark"].isin([PRETTY[k] for k in BENCHMARKS])]
channels = sorted(picks["channel"].unique())
build_series([c for c in channels if c != "error"])
KEY = {PRETTY[k]: k for k in BENCHMARKS}
REFS = ("c2st", "c2stfg", "px", "uw") + tuple(BASELINES) + (SHIFT if SUITE else ())

jobs = sorted({(KEY[r["benchmark"]], r["pick detector"], r["variant"], int(r["config index"]), int(r["fold"])) for _, r in picks.iterrows()})
print(f"{len(jobs)} held-out fold runs ...", flush=True)
with Pool(NJ) as pool:
    reports = dict(zip(jobs, pool.map(p_report_job, jobs, chunksize=4)))
cells = {}
for (bench, channel, mode, target), cell in picks.groupby(["benchmark", "channel", "mode", "target"]):
    cell = cell.sort_values("fold")
    stats = np.vstack([reports[(KEY[bench], r["pick detector"], r["variant"], int(r["config index"]), int(r["fold"]))]
                       for _, r in cell.iterrows()])
    cells[(bench, channel, mode, target)] = stats[np.argsort(stats[:, 0], kind="stable")]

rows = []
for (bench, channel, mode, target), stats in cells.items():
    for ref in REFS:
        base = cells.get((bench, ref, mode, target))
        if channel in (ref, "error") or base is None:
            continue
        assert np.array_equal(stats[:, :2], base[:, :2])
        rng = np.random.default_rng([SEED, zlib.crc32(repr((bench, channel, ref, mode, float(target))).encode())])
        idx = rng.integers(0, len(stats), size=(M, len(stats)))
        dr = (stats[:, 2][idx].sum(1) - base[:, 2][idx].sum(1)) / stats[:, 1][idx].sum(1)
        dfa = 1000.0 * (stats[:, 6][idx].sum(1) - base[:, 6][idx].sum(1)) / stats[:, 7][idx].sum(1)
        two_sided = lambda d: min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (M + 1))
        rows.append({"benchmark": bench, "channel": channel, "vs": ref, "detector": "ANY", "mode": mode, "target": target,
                     "recall p": two_sided(dr), "fa p": two_sided(dfa), "replicates": M,
                     **({"recall diff": (stats[:, 2].sum() - base[:, 2].sum()) / stats[:, 1].sum(),
                         "fa diff": 1000.0 * (stats[:, 6].sum() - base[:, 6].sum()) / stats[:, 7].sum()} if SUITE else {})})
pd.DataFrame(rows).to_csv(OUT / "paired_m20000.csv", index=False)
print(f"{len(rows):,} pairs, {time.time() - started:.0f}s", flush=True)
