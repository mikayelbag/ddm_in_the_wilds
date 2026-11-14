"""Paired comparison of RQ3's channels with the published online detectors.

    python scripts/rq3_online_paired.py

rq3_online_baselines.py stores whether each held-out change was caught under each method's pick. This
script does the same for UW, UA and UA+R, chosen as in the main run (detector ANY, seed 0), and compares
them change by change on the same streams: a bootstrap over streams, Holm-adjusted across the benchmarks
and budgets of one channel against one method, and a bootstrap over domains as in rq3_domain_checks.py.
A budget a method cannot reach on every fold has no row.

Writes results/rq3/online/paired.csv. RQ3_V2=1 reads and writes results/rq3_v2/online/.
ONLINE_LOW=1 reads Cobb's and Jang's events from online_low/ (rq3_online_baselines.py with ONLINE_LOW=1), the other two
methods from online/, and writes online_low/paired.csv.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT / "notebooks")
WORKERS = int(os.environ.get("CHECK_WORKERS", 6))
N_DRAWS = 2000

for i, cell in enumerate(json.loads((ROOT / "notebooks" / "rq3.ipynb").read_text())["cells"]):
    source = "".join(cell["source"])
    if cell["cell_type"] != "code" or source.startswith("started = time.time()\ncompute_signals"):
        continue
    if source.startswith("RES, PAIRED = evaluate"):
        break
    exec(compile(source, f"rq3_cell_{i}", "exec"), globals())

OUT_DIR = ROOT / "results" / "rq3" / "online"
if os.environ.get("RQ3_V2"):
    sys.path.insert(0, str(ROOT / "scripts"))
    from rq3_common import V2_ROOT
    OUT_DIR = V2_ROOT / "online"
CHANNELS = ["uw", "pu", "cpu"]
ONLINE = ["jang", "scanb", "mmd", "conformal"]
build_series(["px"] + CHANNELS)      # UA and UA+R are means that read CF


def sweep_job(job):
    """Per configuration, six counts per fold."""
    k, v, det = job
    delta_max, n0 = DELTA_MAX[k], WARMUP[k]
    configs = CONFIGS[("held", k, det)]
    out = np.zeros((len(configs), N_FOLDS, 6))
    fold_of_order = {o: f for f in range(N_FOLDS) for o in FOLDS[k][f]}
    for o in range(len(ORDERS[k])):
        f = fold_of_order[o]
        values, scale = p_input(k, o, v, det)
        b = SIGNALS[(k, o)]["boundaries"] - n0
        b = b[b >= 0]
        for c, config in enumerate(configs):
            r = score_alarms(run_det(det, values, config, stream=o) * scale, b, delta_max, len(values) * scale)
            finite = np.isfinite(r["delay"])
            out[c, f] += (r["n_drifts"], r["n_caught"], r["delay"][finite].sum(), finite.sum(), r["false_alarms"], r["exposed"])
    return out


def table(agg, index):
    drifts, caught, delay_sum, delay_n, fa, exposed = agg.T
    return (index, caught / np.maximum(drifts, 1), np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf),
            np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf))


def event_job(job):
    """One configuration on one held-out fold: per change (order, from, to, caught)."""
    k, det, v, c, f = job
    config = CONFIGS[("held", k, det)][c]
    n0 = WARMUP[k]
    index = {d: i for i, d in enumerate(DOMAINS[k])}
    rows = []
    for o in FOLDS[k][f]:
        values, scale = p_input(k, o, v, det)
        full = SIGNALS[(k, o)]["boundaries"] - n0
        keep = np.flatnonzero(full >= 0)
        r = score_alarms(run_det(det, values, config, stream=o) * scale, full[keep], DELTA_MAX[k], len(values) * scale)
        order = ORDERS[k][o]
        for j, hit in zip(keep, r["caught"]):
            rows.append((o, index[order[j]], index[order[j + 1]], int(hit)))
    return np.array(rows, dtype=np.int64).reshape(-1, 4)


def two_sided(d):
    return min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


LOW_DIR = OUT_DIR.parent / "online_low"
assert not (os.environ.get("ONLINE_LOW") and (LOW_DIR / "paired.csv").exists()), f"{LOW_DIR} holds a finished run"
EVENTS = {m: (LOW_DIR if os.environ.get("ONLINE_LOW") and m in ("mmd", "jang") else OUT_DIR) for m in ONLINE}
stored = {m: np.load(EVENTS[m] / f"{m}_events.npz") for m in ONLINE}
rng = np.random.default_rng(SEED + 7002)
rows = []
for k in BENCHMARKS:
    started = time.time()
    jobs = sorted({(k, v, det) for ch in CHANNELS for det in DETS for v in p_variants(k, ch, det)})
    with ProcessPoolExecutor(WORKERS) as pool:
        sweep = dict(zip(jobs, pool.map(sweep_job, jobs, chunksize=4)))
    print(f"{PRETTY[k]}: {len(jobs)} sweeps, {time.time() - started:.0f}s", flush=True)
    picks = {}
    for ch in CHANNELS:
        members = [(det, v) for det in DETS for v in p_variants(k, ch, det)]
        index = [(det, v, c) for det, v in members for c in range(len(CONFIGS[("held", k, det)]))]
        P = np.concatenate([sweep[(k, v, det)] for det, v in members])
        for A in ARL0_TARGETS:
            chosen = [p_choose(table(P[:, [j for j in range(N_FOLDS) if j != f]].sum(axis=1), index), "budget", A)
                      for f in range(N_FOLDS)]
            if all(c is not None for c in chosen):
                picks[(ch, A)] = chosen
    del sweep
    unique = sorted({(k, p[0], p[1], p[2], f) for fp in picks.values() for f, p in enumerate(fp)})
    with ProcessPoolExecutor(WORKERS) as pool:
        events = dict(zip(unique, pool.map(event_job, unique, chunksize=2)))
    n_dom = len(DOMAINS[k])
    sort = lambda a: a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))]
    for (ch, A), fp in picks.items():
        a = sort(np.vstack([events[(k,) + fp[f] + (f,)] for f in range(N_FOLDS)]))
        for m in ONLINE:
            name = f"{k}|{int(A)}"
            if name not in stored[m].files:
                continue
            r = sort(stored[m][name])
            assert np.array_equal(a[:, :3], r[:, :3])
            diff = (a[:, 3] - r[:, 3]).astype(float)
            ids, cluster = np.unique(a[:, 0], return_inverse=True)
            sums, counts = np.bincount(cluster, diff), np.bincount(cluster)
            draw = rng.integers(0, len(ids), size=(N_DRAWS, len(ids)))
            by_stream = sums[draw].sum(1) / counts[draw].sum(1)
            w = rng.multinomial(n_dom, np.full(n_dom, 1 / n_dom), size=N_DRAWS).astype(float)
            weight = w[:, a[:, 1]] * w[:, a[:, 2]]
            total = weight.sum(1)
            by_domain = (weight @ diff)[total > 0] / total[total > 0]
            rows.append({"benchmark": PRETTY[k], "channel": ch, "vs": m, "target": A, "changes": len(diff),
                         "recall": a[:, 3].mean(), "ref recall": r[:, 3].mean(), "diff": diff.mean(),
                         "stream lo": np.percentile(by_stream, 2.5), "stream hi": np.percentile(by_stream, 97.5),
                         "stream p": two_sided(by_stream), "domain lo": np.percentile(by_domain, 2.5),
                         "domain hi": np.percentile(by_domain, 97.5), "domain p": two_sided(by_domain)})
    print(f"  {len(unique)} event runs, {time.time() - started:.0f}s", flush=True)

out = pd.DataFrame(rows)
out["stream p holm"] = 1.0
out["domain p holm"] = 1.0
for _, group in out.groupby(["channel", "vs"]):
    out.loc[group.index, "stream p holm"] = holm(group["stream p"])
    out.loc[group.index, "domain p holm"] = holm(group["domain p"])
out.to_csv((LOW_DIR if os.environ.get("ONLINE_LOW") else OUT_DIR) / "paired.csv", index=False)
strict = out[out["target"] >= 2000]
print(strict.groupby(["channel", "vs"]).agg(cells=("diff", "size"), diff=("diff", "mean"),
                                            ahead=("stream p holm", lambda s: int((s < 0.05).sum()))).round(3).to_string())
