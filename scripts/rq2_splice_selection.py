"""RQ2 selection with no change positions, helped by joins made on purpose.

    python scripts/rq2_splice_selection.py

Selection needs something to detect. Here each tuning stream's rows after the warm-up are cut into chunks
of twice the detection window and the chunks reordered, so every join is at a known place, without knowing
where the real changes are. Most joins cross a domain, some do not. The rule keeps the band of
label_free.csv, measured on the tuning streams, and takes the configuration that catches the most joins.

Two streams per fold, and a fold's selection uses only streams from its tuning folds. Held feed. Reads the
signals RQ2 cached. Writes results/rq2/splice_selection.csv.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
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
    """One stream with its chunks reordered: the error bit and every window pair."""
    key, o = job
    errors, acts, _ = build_stream(key, o)
    n0 = WARMUP[key]
    size = 2 * DELTA_MAX[key]
    edges = np.arange(n0, len(errors), size)
    order = np.random.default_rng((SEED, 7927, o)).permutation(len(edges))
    chunks = [np.arange(edges[c], min(edges[c] + size, len(errors))) for c in order]
    rows = np.r_[np.arange(n0), np.concatenate(chunks)]
    errors, acts = errors[rows], acts[rows]
    joins = n0 + np.cumsum([len(c) for c in chunks])[:-1]
    sc = StandardScaler().fit(acts[:n0])
    pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED).fit(sc.transform(acts[:n0]))
    z = pca.transform(sc.transform(acts)).astype(np.float32)
    out = {"error": errors, "boundaries": joins}
    for R, T in GRID[key]:
        out[f"c2st|{R}|{T}"] = c2st_stream(z, R, T)
    return out


shuffled_orders = {key: [FOLDS[key][k][:PER_FOLD] for k in range(N_FOLDS)] for key in BENCHMARKS}
jobs = [(key, o) for key in BENCHMARKS for fold in shuffled_orders[key] for o in fold]
started = time.time()
print(f"{len(jobs)} shuffled streams on {WORKERS} cores", flush=True)
with ProcessPoolExecutor(WORKERS) as pool:
    for job, signal in zip(jobs, pool.map(shuffled_job, jobs)):
        SIGNALS[(job[0], ("shuffled", job[1]))] = signal
print(f"  {time.time() - started:.0f}s", flush=True)


def sweep_job(job):
    """Per configuration: six counts per order, and joins caught and joins per spliced stream."""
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
            b = SIGNALS[(key, ("shuffled", o))]["boundaries"] - n0
            for c, config in enumerate(configs):
                r = score_alarms(run_detector(det, values, config, stream=o) * scale, b, delta_max, len(values))
                null[c, k] += (r["n_caught"], r["n_drifts"])
    return intact, null


rows = []
for key in BENCHMARKS:
    jobs = [(key, v, d) for v in VARIANTS[key] for d in DETECTORS]
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        done = dict(zip(jobs, pool.map(sweep_job, jobs)))
    print(f"{PRETTY[key]}: {time.time() - started:.0f}s", flush=True)
    for channel in CHANNELS:
        variants = ["error"] if channel == "error" else VARIANTS[key][1:]
        for det in DETECTORS:
            S = np.concatenate([done[(key, v, det)][0] for v in variants])
            N = np.concatenate([done[(key, v, det)][1] for v in variants])
            for A in ARL0_TARGETS:
                totals, complete = {"joins": np.zeros(6)}, True
                for f in range(N_FOLDS):
                    agg = S[:, TUNING_ORDERS[(key, f)], :].sum(axis=1)
                    alarms = agg[:, 4] + agg[:, 1]
                    arl = np.where(alarms > 0, agg[:, 5] / np.maximum(alarms, 1), np.inf)
                    ok = np.flatnonzero((arl >= A) & (arl <= BAND_WIDTH * A))
                    if not len(ok):
                        complete = False
                        break
                    other = [k for k in range(N_FOLDS) if k != f]
                    null = N[:, other, :].sum(axis=1)
                    caught = null[:, 0] / np.maximum(null[:, 1], 1)
                    totals["joins"] += S[ok[np.argmax(caught[ok])], FOLDS[key][f], :].sum(axis=0)
                if complete:
                    for rule, total in totals.items():
                        rows.append({"benchmark": PRETTY[key], "channel": channel, "detector": det, "target": A,
                                     "rule": rule, "recall": total[1] / total[0],
                                     "fa per 1000": 1000.0 * total[4] / total[5]})
    del done
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "splice_selection.csv", index=False)
print(table.groupby(["channel", "rule"])[["recall", "fa per 1000"]].mean().round(3).to_string())
