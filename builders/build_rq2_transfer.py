"""Builds ddm_in_the_wilds/notebooks/rq2_transfer.ipynb.

RQ2's channels under selection that never saw the scored domain, and under selection that never saw a
change position, held feed. The notebook reuses the RQ2 notebook's code cells (taken from
build_rq2_representation.py at build time) and reads the signals RQ2 cached, so rq2.ipynb runs first.

Outputs: results/rq2/leave_domain_out.csv, results/rq2/label_free.csv.
"""
import sys
import types
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
RQ2_BUILDER = HERE / "build_rq2_representation.py"


def rq2_cells():
    made = lambda kind: (lambda text: types.SimpleNamespace(cell_type=kind, source=text))
    stub = types.ModuleType("nbformat")
    stub.v4 = types.SimpleNamespace(new_markdown_cell=made("markdown"), new_code_cell=made("code"),
                                    new_notebook=lambda cells: types.SimpleNamespace(metadata={}))
    stub.write = lambda *a, **k: None
    real = sys.modules.get("nbformat")
    sys.modules["nbformat"] = stub
    ns = {"__name__": "rq2_builder", "__file__": str(RQ2_BUILDER)}
    exec(compile(RQ2_BUILDER.read_text(), str(RQ2_BUILDER), "exec"), ns)
    sys.modules["nbformat"] = real
    return [c.source for c in ns["cells"] if c.cell_type == "code"]


RQ2 = rq2_cells()
cells = [nbf.v4.new_markdown_cell(
    "# RQ2 under stricter selection\n\nThe RQ2 cells for data, detectors, streams and signals, then selection "
    "that never saw the scored domain and selection that never saw a change position.")]
for head in ("import os", "BENCHMARKS = [", "INF = 1e300", "N_SAMPLED_ORDERS", "from sklearn.decomposition import PCA",
             "def signal_job(job):", "ARL0_TARGETS"):
    cells.append(nbf.v4.new_code_cell(next(s for s in RQ2 if s.strip().startswith(head))))

cells.append(nbf.v4.new_code_cell(r'''
N_DOMAIN_GROUPS = 6
CHANNELS = ["error", "c2st"]


def group_of(benchmark):
    return {d: i % N_DOMAIN_GROUPS for i, d in enumerate(DOMAINS[benchmark])}


def group_job(job):
    """One (variant, detector): six counts per configuration, order, group and side (0 away, 1 touching)."""
    benchmark, variant, detector = job
    delta_max, n0 = DELTA_MAX[benchmark], WARMUP[benchmark]
    configs = CONFIGS[("held", benchmark, detector)]
    groups_of = group_of(benchmark)
    G = max(groups_of.values()) + 1
    out = np.zeros((len(configs), len(ORDERS[benchmark]), G, 2, 6), dtype=np.float32)
    for oi, order in enumerate(ORDERS[benchmark]):
        values, scale = detector_input(benchmark, oi, variant, detector, "held")
        b = SIGNALS[(benchmark, oi)]["boundaries"] - n0
        assert (b >= 0).all()
        groups = np.array([groups_of[d] for d in order])
        lengths = np.diff(np.r_[0, b, len(values)])
        masks = []
        for g in range(G):
            inside = groups == g
            touch = inside[:-1] | inside[1:]
            masks.append(((~touch, ~inside), (touch, inside)))
        for ci, config in enumerate(configs):
            alarms = run_detector(detector, values, config, stream=oi) * scale
            r = score_alarms(alarms, b, delta_max, len(values))
            caught = r["caught"]
            false_alarms = np.delete(alarms, np.searchsorted(alarms, b[caught], side="left"))
            fa = np.bincount(np.searchsorted(b, false_alarms, side="right"), minlength=len(order))
            delay = np.where(caught, r["delay"], 0.0)
            for g in range(G):
                for side in (0, 1):
                    bm, seg = masks[g][side]
                    out[ci, oi, g, side] = (bm.sum(), caught[bm].sum(), delay[bm].sum(), (caught & bm).sum(),
                                            fa[seg].sum(), lengths[seg].sum())
    return out


def rates(agg):
    drifts, caught, delay_sum, delay_n, fa, exposed = agg.T
    return (caught / np.maximum(drifts, 1),
            np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf),
            np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf))


def pick(agg, mode, target):
    recall, delay, arl0 = rates(agg)
    if mode == "budget":
        ok = np.flatnonzero((arl0 >= target) & (arl0 <= BAND_WIDTH * target))
        if not len(ok):
            return None
        return int(ok[np.lexsort((np.abs(arl0[ok] / target - 1.0), delay[ok], -recall[ok]))[0]])
    ok = np.flatnonzero(recall >= target)
    if not len(ok):
        return None
    return int(ok[np.lexsort((delay[ok], -arl0[ok]))[0]])


rows_out, free_out = [], []
for key in BENCHMARKS:
    jobs = [(key, v, d) for v in VARIANTS[key] for d in DETECTORS]
    started = time.time()
    with Pool(N_JOBS) as pool:
        done = dict(zip(jobs, pool.map(group_job, jobs, chunksize=1)))
    print(f"{PRETTY[key]}: {len(jobs)} sweeps by domain group, {time.time() - started:.0f}s", flush=True)
    for channel in CHANNELS:
        variants = ["error"] if channel == "error" else VARIANTS[key][1:]
        for det in DETECTORS:
            S = np.concatenate([done[(key, v, det)] for v in variants]).astype(np.float64)
            for mode, targets in (("budget", ARL0_TARGETS), ("recall", RECALL_TARGETS)):
                for target in targets:
                    own, same, complete = np.zeros(6), np.zeros(6), True
                    for f in range(N_FOLDS):
                        tune, score = TUNING_ORDERS[(key, f)], FOLDS[key][f]
                        shared = pick(S[:, tune, 0, :, :].sum(axis=(1, 2)), mode, target)
                        if shared is None:
                            complete = False
                            break
                        for g in range(S.shape[2]):
                            c = pick(S[:, tune, g, 0, :].sum(axis=1), mode, target)
                            if c is None:
                                complete = False
                                continue
                            own += S[c, score, g, 1, :].sum(axis=0)
                            same += S[shared, score, g, 1, :].sum(axis=0)
                    if complete:
                        rows_out.append({"benchmark": PRETTY[key], "channel": channel, "detector": det, "mode": mode,
                                         "target": target, "recall shared": same[1] / same[0],
                                         "recall unseen": own[1] / own[0],
                                         "fa per 1000 shared": 1000.0 * same[4] / same[5],
                                         "fa per 1000 unseen": 1000.0 * own[4] / own[5]})
            for A in ARL0_TARGETS:
                total, complete = np.zeros(6), True
                for f in range(N_FOLDS):
                    agg = S[:, TUNING_ORDERS[(key, f)], 0, :, :].sum(axis=(1, 2))
                    alarms = agg[:, 4] + agg[:, 1]
                    arl = np.where(alarms > 0, agg[:, 5] / np.maximum(alarms, 1), np.inf)
                    ok = np.flatnonzero((arl >= A) & (arl <= BAND_WIDTH * A))
                    if not len(ok):
                        complete = False
                        break
                    total += S[ok[np.argmin(arl[ok])], FOLDS[key][f], 0, :, :].sum(axis=(0, 1))
                if complete:
                    free_out.append({"benchmark": PRETTY[key], "channel": channel, "detector": det, "target": A,
                                     "recall": total[1] / total[0], "fa per 1000": 1000.0 * total[4] / total[5]})
    del done

LEAVE_DOMAIN_OUT = save_table(pd.DataFrame(rows_out), "leave_domain_out")
LABEL_FREE = save_table(pd.DataFrame(free_out), "label_free")
print(LEAVE_DOMAIN_OUT.groupby(["benchmark", "channel", "mode"])[
    ["recall shared", "recall unseen", "fa per 1000 shared", "fa per 1000 unseen"]].mean().round(3).to_string())
print(LABEL_FREE.groupby(["benchmark", "channel"])[["recall", "fa per 1000"]].mean().round(3).to_string())
'''.strip("\n")))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python", "pygments_lexer": "ipython3"}}
out = HERE.parent / "notebooks" / "rq2_transfer.ipynb"
nbf.write(nb, str(out))
print(f"wrote {out} ({len(cells)} cells)")
