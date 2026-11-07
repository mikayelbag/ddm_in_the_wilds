"""RQ3 selection and inference at the level of domains.

    python scripts/rq3_domain_checks.py

Two checks the main run does not make, on seed 0 and detector ANY:

Leave-domain-out selection. Domains are dealt into at most six groups. For each group the detector, input
and configuration are chosen on the tuning folds from the changes and stretches that do not touch the
group, and scored on the held-out fold's changes and stretches that do. The main run's own pick is scored
on the same events. As in RQ1 and RQ2.

Domain-level inference. Every change is a pair of domains, and the changes of a benchmark repeat a few
pairs across orders, so a bootstrap over streams overstates the sample. Paired differences in recall
against each reference are bootstrapped over ordered domain pairs and over domains, the weight of a change
then being the product of its two domains' weights.

Writes results/rq3/domain_checks/.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT / "notebooks")
WORKERS = int(os.environ.get("CHECK_WORKERS", 8))
N_GROUPS = 6
N_DRAWS = 2000

for i, cell in enumerate(json.loads((ROOT / "notebooks" / "rq3.ipynb").read_text())["cells"]):
    source = "".join(cell["source"])
    if cell["cell_type"] != "code" or source.startswith("started = time.time()\ncompute_signals"):
        continue
    if source.startswith("RES, PAIRED = evaluate"):
        break
    exec(compile(source, f"rq3_cell_{i}", "exec"), globals())

OUT_DIR = ROOT / "results" / "rq3" / "domain_checks"
OUT_DIR.mkdir(exist_ok=True)
CHANNELS = [c for c in ALL_CHANNELS if c in ("error", "c2st", "c2stfg", "px", "uw", "pu", "cpu") or c in BASELINES]
REFERENCES = ["c2st", "c2stfg", "px"] + BASELINES
METHODS = ["cpu", "pu", "uw"]
build_series(CHANNELS)


def groups_of(k):
    return {d: i % N_GROUPS for i, d in enumerate(DOMAINS[k])}


def sweep_job(job):
    """Per configuration: six counts per fold, and per fold, group and side (0 away, 1 touching)."""
    k, v, det = job
    delta_max, n0 = DELTA_MAX[k], WARMUP[k]
    configs = CONFIGS[("held", k, det)]
    gmap = groups_of(k)
    G = max(gmap.values()) + 1
    plain = np.zeros((len(configs), N_FOLDS, 6))
    grouped = np.zeros((len(configs), N_FOLDS, G, 2, 6), dtype=np.float32)
    fold_of_order = {o: f for f in range(N_FOLDS) for o in FOLDS[k][f]}
    for o, order in enumerate(ORDERS[k]):
        f = fold_of_order[o]
        values, scale = p_input(k, o, v, det)
        full = SIGNALS[(k, o)]["boundaries"] - n0
        keep = full >= 0
        b = full[keep]
        groups = np.array([gmap[d] for d in order])
        inside_all = [groups == g for g in range(G)]
        touch_all = [(x[:-1] | x[1:])[keep] for x in inside_all]
        first = len(order) - 1 - len(b)                     # domains before the first scored change
        lengths = np.diff(np.r_[0, b, len(values) * scale])
        seg_groups = groups[first:]
        for c, config in enumerate(configs):
            alarms = run_det(det, values, config, stream=o) * scale
            r = score_alarms(alarms, b, delta_max, len(values) * scale)
            caught = r["caught"]
            finite = np.isfinite(r["delay"])
            plain[c, f] += (r["n_drifts"], r["n_caught"], r["delay"][finite].sum(), finite.sum(), r["false_alarms"], r["exposed"])
            false_alarms = np.delete(alarms, np.searchsorted(alarms, b[caught], side="left"))
            fa = np.bincount(np.searchsorted(b, false_alarms, side="right"), minlength=len(b) + 1)
            delay = np.where(caught, r["delay"], 0.0)
            for g in range(G):
                seg = seg_groups == g
                for side, bm, sm in ((0, ~touch_all[g], ~seg), (1, touch_all[g], seg)):
                    grouped[c, f, g, side] += (bm.sum(), caught[bm].sum(), delay[bm].sum(), (caught & bm).sum(), fa[sm].sum(), lengths[sm].sum())
    return plain, grouped


def table(aggs, index):
    drifts, caught, delay_sum, delay_n, fa, exposed = np.concatenate(aggs).T
    return (index, caught / np.maximum(drifts, 1), np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf),
            np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf))


def event_job(job):
    """One configuration on one held-out fold: per change (order, from, to, caught)."""
    k, det, v, c, f = job
    config = CONFIGS[("held", k, det)][c]
    n0 = WARMUP[k]
    rows = []
    for o in FOLDS[k][f]:
        values, scale = p_input(k, o, v, det)
        full = SIGNALS[(k, o)]["boundaries"] - n0
        keep = np.flatnonzero(full >= 0)
        b = full[keep]
        r = score_alarms(run_det(det, values, config, stream=o) * scale, b, DELTA_MAX[k], len(values) * scale)
        order = ORDERS[k][o]
        index = {d: i for i, d in enumerate(DOMAINS[k])}
        for j, hit in zip(keep, r["caught"]):
            rows.append((o, index[order[j]], index[order[j + 1]], int(hit)))
    return np.array(rows, dtype=np.int64).reshape(-1, 4)


lod_rows, inference_rows = [], []
rng = np.random.default_rng(SEED + 7001)
for k in BENCHMARKS:
    started = time.time()
    jobs = sorted({(k, v, det) for ch in CHANNELS for det in DETS for v in p_variants(k, ch, det)})
    with ProcessPoolExecutor(WORKERS) as pool:
        sweep = dict(zip(jobs, pool.map(sweep_job, jobs, chunksize=4)))
    print(f"{PRETTY[k]}: {len(jobs)} sweeps, {time.time() - started:.0f}s", flush=True)
    G = max(groups_of(k).values()) + 1
    picks = {}
    for ch in CHANNELS:
        members = [(det, v) for det in DETS for v in p_variants(k, ch, det)]
        index = [(det, v, c) for det, v in members for c in range(len(CONFIGS[("held", k, det)]))]
        P = np.concatenate([sweep[(k, v, det)][0] for det, v in members])
        Q = np.concatenate([sweep[(k, v, det)][1] for det, v in members]).astype(np.float64)
        for A in ARL0_TARGETS:
            own, same, complete, fold_picks = np.zeros(6), np.zeros(6), True, []
            for f in range(N_FOLDS):
                other = [j for j in range(N_FOLDS) if j != f]
                shared = p_choose(table([P[:, other].sum(axis=1)], index), "budget", A)
                if shared is None:
                    complete = False
                    break
                fold_picks.append(shared)
                s = index.index(shared)
                for g in range(G):
                    c = p_choose(table([Q[:, other, g, 0, :].sum(axis=1)], index), "budget", A)
                    if c is None:
                        complete = False
                        continue
                    own += Q[index.index(c), f, g, 1, :]
                    same += Q[s, f, g, 1, :]
            if complete and own[0]:
                picks[(ch, A)] = fold_picks
                lod_rows.append({"benchmark": PRETTY[k], "channel": ch, "target": A, "recall shared": same[1] / same[0],
                                 "recall unseen": own[1] / own[0], "fa per 1000 shared": 1000 * same[4] / same[5],
                                 "fa per 1000 unseen": 1000 * own[4] / own[5]})
            elif not complete and len(fold_picks) == N_FOLDS:
                picks[(ch, A)] = fold_picks
    del sweep
    unique = sorted({(k, p[0], p[1], p[2], f) for fp in picks.values() for f, p in enumerate(fp)})
    with ProcessPoolExecutor(WORKERS) as pool:
        events = dict(zip(unique, pool.map(event_job, unique, chunksize=2)))
    print(f"  {len(unique)} event runs, {time.time() - started:.0f}s", flush=True)
    n_dom = len(DOMAINS[k])
    for (ch, A), fp in picks.items():
        if ch not in METHODS:
            continue
        for ref in REFERENCES:
            if (ref, A) not in picks:
                continue
            take = lambda c: np.vstack([events[(k,) + picks[(c, A)][f] + (f,)] for f in range(N_FOLDS)])
            a, r = take(ch), take(ref)
            a, r = a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))], r[np.lexsort((r[:, 2], r[:, 1], r[:, 0]))]
            assert np.array_equal(a[:, :3], r[:, :3])
            diff = (a[:, 3] - r[:, 3]).astype(float)
            pair = a[:, 1] * n_dom + a[:, 2]
            ids, cluster = np.unique(pair, return_inverse=True)
            sums, counts = np.bincount(cluster, diff), np.bincount(cluster)
            draw = rng.integers(0, len(ids), size=(N_DRAWS, len(ids)))
            by_pair = sums[draw].sum(1) / counts[draw].sum(1)
            w = rng.multinomial(n_dom, np.full(n_dom, 1 / n_dom), size=N_DRAWS).astype(float)
            weight = w[:, a[:, 1]] * w[:, a[:, 2]]
            total = weight.sum(1)
            by_domain = (weight @ diff)[total > 0] / total[total > 0]
            p = lambda d: min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
            inference_rows.append({"benchmark": PRETTY[k], "channel": ch, "vs": ref, "target": A, "changes": len(diff),
                                   "pairs": len(ids), "recall": a[:, 3].mean(), "ref recall": r[:, 3].mean(),
                                   "diff": diff.mean(), "pair lo": np.percentile(by_pair, 2.5), "pair hi": np.percentile(by_pair, 97.5),
                                   "pair p": p(by_pair), "domain lo": np.percentile(by_domain, 2.5),
                                   "domain hi": np.percentile(by_domain, 97.5), "domain p": p(by_domain)})
    pd.DataFrame(lod_rows).to_csv(OUT_DIR / "leave_domain_out.csv", index=False)
    pd.DataFrame(inference_rows).to_csv(OUT_DIR / "domain_inference.csv", index=False)
print(pd.DataFrame(lod_rows).groupby("channel")[["recall shared", "recall unseen"]].mean().round(3).to_string())
