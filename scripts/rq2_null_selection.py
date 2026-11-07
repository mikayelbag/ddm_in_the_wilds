"""RQ2 selection with no change positions, helped by a shuffled copy of the tuning streams.

    python scripts/rq2_null_selection.py

The rule in results/rq2/label_free.csv takes the configuration whose total alarm rate on the tuning folds
sits nearest the lower edge of the band, which rewards noise. This one keeps the same band and takes the
configuration with the largest excess: alarm rate on the tuning streams minus alarm rate on those streams
with every row after the warm-up shuffled. A shuffled stream has no change and no order, and shuffling
needs no change position, so a deployment can compute it.

A band on the total alarm rate counts caught changes against the budget, so with domains of L samples recall
at a budget of A cannot pass L/A. The third rule removes that cap: its band is the alarm rate on the shuffled
copy, which holds no change, and it takes the configuration with the most alarms on the tuning streams.

Two streams per fold are shuffled, and a fold's selection uses only streams from its tuning folds. Held
feed, seed from RQ2_SEED. Reads the signals RQ2 cached. Writes results/rq2/null_selection.csv, which also
repeats the lower-edge rule as a check against label_free.csv.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT / "notebooks")
WORKERS = 6
PER_FOLD = 2

for cell in json.loads((ROOT / "notebooks" / "rq2_transfer.ipynb").read_text())["cells"]:
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    if source.lstrip().startswith("N_DOMAIN_GROUPS"):
        break
    exec(compile(source, "rq2_cell", "exec"), globals())

CHANNELS = ["error", "c2st"]


def shuffled_job(job):
    """One stream with every row after the warm-up shuffled: the error bit and every window pair."""
    key, o = job
    errors, acts, _ = build_stream(key, o)
    n0 = WARMUP[key]
    rows = np.r_[np.arange(n0), n0 + np.random.default_rng((SEED, 7927, o)).permutation(len(errors) - n0)]
    errors, acts = errors[rows], acts[rows]
    sc = StandardScaler().fit(acts[:n0])
    pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED).fit(sc.transform(acts[:n0]))
    z = pca.transform(sc.transform(acts)).astype(np.float32)
    out = {"error": errors, "boundaries": np.array([n0])}
    for R, T in GRID[key]:
        out[f"c2st|{R}|{T}"] = c2st_stream(z, R, T)
    return out


shuffled_orders = {key: [FOLDS[key][k][:PER_FOLD] for k in range(N_FOLDS)] for key in BENCHMARKS}
jobs = [(key, o) for key in BENCHMARKS for fold in shuffled_orders[key] for o in fold]
started = time.time()
print(f"{len(jobs)} shuffled streams on {WORKERS} cores", flush=True)
with Pool(WORKERS) as pool:
    for job, signal in zip(jobs, pool.map(shuffled_job, jobs, chunksize=1)):
        SIGNALS[(job[0], ("shuffled", job[1]))] = signal
print(f"  {time.time() - started:.0f}s", flush=True)


def sweep_job(job):
    """Per configuration: six counts per order, and alarms and exposure per shuffled stream."""
    key, variant, det = job
    delta_max, n0 = DELTA_MAX[key], WARMUP[key]
    configs = CONFIGS[("held", key, det)]
    intact = np.zeros((len(configs), len(ORDERS[key]), 6))
    for o in range(len(ORDERS[key])):
        values, scale = detector_input(key, o, variant, det, "held")
        b = SIGNALS[(key, o)]["boundaries"] - n0
        for c, config in enumerate(configs):
            r = score_alarms(run_detector(det, values, config, stream=o) * scale, b, delta_max, len(values))
            finite = np.isfinite(r["delay"])
            intact[c, o] = (r["n_drifts"], r["n_caught"], r["delay"][finite].sum(), finite.sum(),
                            r["false_alarms"], r["exposed"])
    null = np.zeros((len(configs), N_FOLDS, 2))
    for k in range(N_FOLDS):
        for o in shuffled_orders[key][k]:
            values, scale = detector_input(key, ("shuffled", o), variant, det, "held")
            for c, config in enumerate(configs):
                null[c, k] += (len(run_detector(det, values, config, stream=o)), len(values))
    return intact, null


rows = []
for key in BENCHMARKS:
    jobs = [(key, v, d) for v in VARIANTS[key] for d in DETECTORS]
    started = time.time()
    with Pool(WORKERS) as pool:
        done = dict(zip(jobs, pool.map(sweep_job, jobs, chunksize=1)))
    print(f"{PRETTY[key]}: {time.time() - started:.0f}s", flush=True)
    for channel in CHANNELS:
        variants = ["error"] if channel == "error" else VARIANTS[key][1:]
        for det in DETECTORS:
            S = np.concatenate([done[(key, v, det)][0] for v in variants])
            N = np.concatenate([done[(key, v, det)][1] for v in variants])
            for A in ARL0_TARGETS:
                totals, complete = {"lower edge": np.zeros(6), "excess": np.zeros(6)}, True
                band, band_complete = np.zeros(6), True
                for f in range(N_FOLDS):
                    agg = S[:, TUNING_ORDERS[(key, f)], :].sum(axis=1)
                    alarms = agg[:, 4] + agg[:, 1]
                    arl = np.where(alarms > 0, agg[:, 5] / np.maximum(alarms, 1), np.inf)
                    other = [k for k in range(N_FOLDS) if k != f]
                    null = N[:, other, :].sum(axis=1)
                    null_arl = np.where(null[:, 0] > 0, null[:, 1] / np.maximum(null[:, 0], 1), np.inf)
                    quiet = np.flatnonzero((null_arl >= A) & (null_arl <= BAND_WIDTH * A))
                    if len(quiet):
                        band += S[quiet[np.argmin(arl[quiet])], FOLDS[key][f], :].sum(axis=0)
                    else:
                        band_complete = False
                    ok = np.flatnonzero((arl >= A) & (arl <= BAND_WIDTH * A))
                    if not len(ok):
                        complete = False
                        continue
                    excess = alarms / agg[:, 5] - null[:, 0] / null[:, 1]
                    totals["lower edge"] += S[ok[np.argmin(arl[ok])], FOLDS[key][f], :].sum(axis=0)
                    totals["excess"] += S[ok[np.argmax(excess[ok])], FOLDS[key][f], :].sum(axis=0)
                if band_complete:
                    rows.append({"benchmark": PRETTY[key], "channel": channel, "detector": det, "target": A,
                                 "rule": "null band", "recall": band[1] / band[0],
                                 "fa per 1000": 1000.0 * band[4] / band[5]})
                if complete:
                    for rule, total in totals.items():
                        rows.append({"benchmark": PRETTY[key], "channel": channel, "detector": det, "target": A,
                                     "rule": rule, "recall": total[1] / total[0],
                                     "fa per 1000": 1000.0 * total[4] / total[5]})
    del done
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "null_selection.csv", index=False)
print(table.groupby(["channel", "rule"])[["recall", "fa per 1000"]].mean().round(3).to_string())
