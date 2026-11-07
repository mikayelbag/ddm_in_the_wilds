"""RQ3's joint selection under other rules, detector ANY, seed 0.

    python scripts/rq3_selection_checks.py

normal      the main run's rule: tuning alarm-rate band [A, 3A] on false alarms, highest tuning recall
band 2, 5   the same with a band of [A, 2A] and [A, 5A]
lower edge  no change positions: the configuration whose total alarm rate on the tuning folds is inside
            the band and nearest its lower edge, as in RQ1 and RQ2

Writes results/rq3/selection_checks.csv, whose normal rows must match results/rq3/results.csv, and selection_picks.csv,
the pick of every rule, budget and fold. RQ3_V2=1 reads the uncapped shift tests and writes both to results/rq3_v2/.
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

for i, cell in enumerate(json.loads((ROOT / "notebooks" / "rq3.ipynb").read_text())["cells"]):
    source = "".join(cell["source"])
    if cell["cell_type"] != "code" or source.startswith("started = time.time()\ncompute_signals"):
        continue
    if source.startswith("RES, PAIRED = evaluate"):
        break
    exec(compile(source, f"rq3_cell_{i}", "exec"), globals())

OUT_DIR = ROOT / "results" / "rq3"
if os.environ.get("RQ3_V2"):
    sys.path.insert(0, str(ROOT / "scripts"))
    from rq3_common import V2_ROOT, link_signals
    link_signals(V2_ROOT / "signals", SIGNAL_DIR, ["px", "uw"])
    SIGNAL_DIR, OUT_DIR = V2_ROOT / "signals", V2_ROOT
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHANNELS = [c for c in ALL_CHANNELS if c in ("error", "c2st", "c2stfg", "px", "uw", "pu", "cpu") or c in BASELINES]
build_series(CHANNELS)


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


def pick(agg, rule, A):
    drifts, caught, delay_sum, delay_n, fa, exposed = agg.T
    if rule == "lower edge":
        alarms = fa + caught
        arl = np.where(alarms > 0, exposed / np.maximum(alarms, 1), np.inf)
        ok = np.flatnonzero((arl >= A) & (arl <= BAND_WIDTH * A))
        return int(ok[np.argmin(arl[ok])]) if len(ok) else None
    width = {"normal": BAND_WIDTH, "band 2": 2.0, "band 5": 5.0}[rule]
    recall = caught / np.maximum(drifts, 1)
    delay = np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf)
    arl = np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf)
    ok = np.flatnonzero((arl >= A) & (arl <= width * A))
    if not len(ok):
        return None
    return int(ok[np.lexsort((np.abs(arl[ok] / A - 1.0), delay[ok], -recall[ok]))[0]])


rows, pick_rows = [], []
for k in BENCHMARKS:
    started = time.time()
    jobs = sorted({(k, v, det) for ch in CHANNELS for det in DETS for v in p_variants(k, ch, det)})
    with ProcessPoolExecutor(WORKERS) as pool:
        sweep = dict(zip(jobs, pool.map(sweep_job, jobs, chunksize=4)))
    print(f"{PRETTY[k]}: {len(jobs)} sweeps, {time.time() - started:.0f}s", flush=True)
    for ch in CHANNELS:
        members = [(det, v) for det in DETS for v in p_variants(k, ch, det)]
        P = np.concatenate([sweep[(k, v, det)] for det, v in members])
        index = [(det, v, c) for det, v in members for c in range(len(CONFIGS[("held", k, det)]))]
        for A in ARL0_TARGETS:
            for rule in ("normal", "band 2", "band 5", "lower edge"):
                total, complete = np.zeros(6), True
                for f in range(N_FOLDS):
                    c = pick(P[:, [j for j in range(N_FOLDS) if j != f]].sum(axis=1), rule, A)
                    if c is None:
                        complete = False
                        break
                    total += P[c, f]
                    pick_rows.append({"benchmark": PRETTY[k], "channel": ch, "target": A, "rule": rule, "fold": f,
                                      "pick detector": index[c][0], "variant": index[c][1], "config index": index[c][2]})
                if complete and total[0]:
                    rows.append({"benchmark": PRETTY[k], "channel": ch, "target": A, "rule": rule,
                                 "recall": total[1] / total[0], "fa per 1000": 1000 * total[4] / total[5]})
    del sweep
    pd.DataFrame(rows).to_csv(OUT_DIR / "selection_checks.csv", index=False)
    pd.DataFrame(pick_rows).to_csv(OUT_DIR / "selection_picks.csv", index=False)
print(pd.DataFrame(rows).pivot_table(index="channel", columns="rule", values="recall").round(3).to_string())
