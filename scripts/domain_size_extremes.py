"""RQ1 with domain sizes from 200 to 200,000, and a periodic alarm that does not know them.

    python scripts/domain_size_extremes.py

Each domain of each order gets a length drawn log-uniformly from [200, 200000]: rows removed at random
below its own size, the domain tiled from a random offset above it. A change is scored inside
min(detection window, length of the next domain), so one alarm cannot be credited to two changes.

The periodic and memoryless alarms are configurations like any detector's: their period is chosen on
the tuning folds and scored on the held-out fold, and "no tuning" sets the period to the budget itself.
Three readouts per detector and budget:

    equal -> equal   chosen and scored on the paper's streams (checks this script against the paper)
    wide -> wide     chosen on some wide layouts, scored on others
    equal -> wide    chosen on equal domains, scored on wide ones, so sizes are unknown at selection

Intact arm, error bit, seed 0. RxRx1 uses its first 12 orders to bound the stream length.
Writes results/rq1/wide/.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT / "notebooks")
LOW, HIGH, RXRX1_ORDERS = 200, 200_000, 12
WORKERS = 6
ONLY = os.environ.get("WIDE_BENCH")

for cell in json.loads((ROOT / "notebooks" / "rq1.ipynb").read_text())["cells"]:
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    if source.startswith("SELECTION_COLUMNS"):
        break
    if source.startswith(("def calibration_job", "FLOORS = save_table")):
        continue
    source = source.replace('VARIANT = f"seed{SEED}" if SEED else ""', 'VARIANT = "wide"')
    exec(compile(source, "rq1_cell", "exec"), globals())

if ONLY:
    BENCHMARKS = ONLY.split(",")
ORDERS["rxrx1"] = ORDERS["rxrx1"][:RXRX1_ORDERS]
shuffled = np.random.default_rng(SEED + 1).permutation(RXRX1_ORDERS)
FOLDS["rxrx1"] = [sorted(shuffled[k::N_FOLDS].tolist()) for k in range(N_FOLDS)]
for fold in range(N_FOLDS):
    TUNING_ORDERS[("rxrx1", fold)] = [o for k in range(N_FOLDS) if k != fold for o in FOLDS["rxrx1"][k]]

equal_stream = build_stream


def kswin_draws(window_size, stat_size, n_tests, seed):
    """The notebook's draws in 16 bits and uncached: the longest streams would need gigabytes per worker."""
    return np.random.default_rng(seed).integers(0, window_size - stat_size, size=(n_tests, stat_size), dtype=np.int16)


def wide_stream(benchmark, order_index):
    rng = np.random.default_rng((SEED, 4243, BENCHMARKS.index(benchmark), order_index))
    parts = []
    for domain in ORDERS[benchmark][order_index]:
        errors = SEGMENTS[benchmark][domain]
        n = int(round(LOW * (HIGH / LOW) ** rng.random()))
        if n <= len(errors):
            parts.append(errors[np.sort(rng.choice(len(errors), n, replace=False))])
        else:
            parts.append(np.resize(np.roll(errors, -int(rng.integers(len(errors)))), n))
    return np.concatenate(parts), np.cumsum([len(p) for p in parts])[:-1]


STREAMS = {"equal": {}, "wide": {}}
for key in BENCHMARKS:
    for i in range(len(ORDERS[key])):
        STREAMS["equal"][(key, i)] = equal_stream(key, i, "intact", 0)
        STREAMS["wide"][(key, i)] = wide_stream(key, i)


def windows(boundaries, delta_max, n):
    return np.minimum(boundaries + delta_max, np.r_[boundaries[1:], n])


def score(alarms, boundaries, delta_max, n):
    j = np.searchsorted(alarms, boundaries, side="left")
    inside = j < len(alarms)
    caught = np.zeros(len(boundaries), dtype=bool)
    caught[inside] = alarms[j[inside]] < windows(boundaries, delta_max, n)[inside]
    delay = np.where(caught, alarms[np.minimum(j, max(len(alarms) - 1, 0))] - boundaries if len(alarms) else 0, 0)
    return caught, delay


PERIODS = np.unique(np.r_[np.round(np.logspace(np.log10(20), np.log10(40_000), 80)).astype(int), ARL0_TARGETS])
BLIND = ("periodic", "memoryless")
ALL = DETECTORS + list(BLIND)


def n_configs(key, det):
    return len(PERIODS) if det in BLIND else len(CONFIGS[(key, det)])


def alarms_of(layout, key, det, c, i):
    errors, _ = STREAMS[layout][(key, i)]
    if det in BLIND:
        L = int(PERIODS[c])
        rng = np.random.default_rng((SEED, 613, ALL.index(det), L, i))
        if det == "periodic":
            return np.arange(rng.integers(L), len(errors), L)
        return np.flatnonzero(rng.random(len(errors)) < 1.0 / L)
    return run_detector(errors, make_detector(det, CONFIGS[(key, det)][c]), stream=i)


def stats_job(job):
    layout, key, det, c = job
    out = np.zeros((len(ORDERS[key]), 6))
    for i in range(len(ORDERS[key])):
        errors, boundaries = STREAMS[layout][(key, i)]
        alarms = alarms_of(layout, key, det, c, i)
        caught, delay = score(alarms, boundaries, DELTA_MAX[key], len(errors))
        out[i] = (len(boundaries), caught.sum(), delay.sum(), caught.sum(), len(alarms) - caught.sum(), len(errors))
    return out


started = time.time()
jobs = [(layout, key, det, c) for layout in STREAMS for det in ALL for key in BENCHMARKS for c in range(n_configs(key, det))]
jobs.sort(key=lambda j: j[0] != "wide" or j[2] != "KSWIN")
print(f"{len(jobs):,} jobs on {WORKERS} cores", flush=True)
with ProcessPoolExecutor(WORKERS) as pool:   # raises if a worker dies, where Pool would hang
    done = list(pool.map(stats_job, jobs))
print(f"  {time.time() - started:.0f}s", flush=True)
S = {}
for job, stats in zip(jobs, done):
    S.setdefault(job[:3], {})[job[3]] = stats
S = {k: np.stack([v[i] for i in range(len(v))]) for k, v in S.items()}


def pick(stats, orders, target):
    """choose_budget on these orders: highest recall inside the band."""
    drifts, caught, delay_sum, delay_n, fa, exposed = stats[:, orders, :].sum(axis=1).T
    recall = caught / np.maximum(drifts, 1)
    delay = np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf)
    arl0 = np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf)
    ok = np.flatnonzero((arl0 >= target) & (arl0 <= BAND_WIDTH * target))
    if not len(ok):
        return None
    distance = np.abs(arl0[ok] / target - 1.0)
    return int(ok[np.lexsort((distance, delay[ok], -recall[ok]))[0]])


rows, chosen = [], {}
for key in BENCHMARKS:
    for det in ALL:
        for target in ARL0_TARGETS:
            for tune, test in (("equal", "equal"), ("wide", "wide"), ("equal", "wide")):
                picks = [pick(S[(tune, key, det)], TUNING_ORDERS[(key, f)], target) for f in range(N_FOLDS)]
                if None in picks:
                    continue
                total = sum(S[(test, key, det)][c, FOLDS[key][f], :].sum(axis=0) for f, c in enumerate(picks))
                chosen[(tune, test, key, det, target)] = picks
                rows.append({"readout": f"{tune} -> {test}", "benchmark": PRETTY[key], "detector": det,
                             "target": target, "recall": total[1] / total[0], "changes": total[0],
                             "fa per 1000": 1000 * total[4] / total[5],
                             "false alarms per stream": total[4] / len(ORDERS[key])})
            if det in BLIND:
                c = int(np.flatnonzero(PERIODS == target)[0])
                for layout in STREAMS:
                    total = S[(layout, key, det)][c].sum(axis=0)
                    rows.append({"readout": f"no tuning -> {layout}", "benchmark": PRETTY[key], "detector": det,
                                 "target": target, "recall": total[1] / total[0], "changes": total[0],
                                 "fa per 1000": 1000 * total[4] / total[5],
                                 "false alarms per stream": total[4] / len(ORDERS[key])})
save_table(pd.DataFrame(rows), "extremes")

EDGES = [0, 1000, 10_000, np.inf]
LABELS = ["under 1,000", "1,000 to 10,000", "over 10,000"]


def by_length_job(job):
    key, det, c, f, target = job
    out = []
    for i in FOLDS[key][f]:
        errors, boundaries = STREAMS["wide"][(key, i)]
        alarms = alarms_of("wide", key, det, c, i)
        caught, _ = score(alarms, boundaries, DELTA_MAX[key], len(errors))
        sizes = np.diff(np.r_[0, boundaries, len(errors)])
        out.append(np.c_[caught, sizes[:-1], sizes[1:]])
    return key, det, target, np.concatenate(out)


jobs = [(key, det, c, f, target) for (tune, test, key, det, target), picks in chosen.items()
        if (tune, test) == ("wide", "wide") and target in (1000, 2000, 5000) for f, c in enumerate(picks)]
with ProcessPoolExecutor(WORKERS) as pool:
    done = list(pool.map(by_length_job, jobs))
rows = []
for key, det, target, x in done:
    for side, column in (("before", 1), ("after", 2)):
        bins = np.digitize(x[:, column], EDGES) - 1
        for b, label in enumerate(LABELS):
            rows.append({"benchmark": PRETTY[key], "detector": det, "target": target, "domain": side, "size": label,
                         "changes": int((bins == b).sum()), "caught": int(x[bins == b, 0].sum())})
frame = pd.DataFrame(rows).groupby(["benchmark", "detector", "target", "domain", "size"], as_index=False).sum()
save_table(frame, "extremes_by_size")
print(f"done {time.time() - started:.0f}s")
