"""How much UW depends on its own settings: the PRE pool, the ridge and the refresh interval.

    python scripts/rq3_uw_sensitivity.py

Each variant changes one setting and reruns the ablation protocol (the three window pairs of the ablation,
detector ANY, seed 0), so it compares with the uw row of the same run.

    s_p25, s_p50   PRE cut to 25% and 50% of its blocks: whole blocks drawn at random, at least two per domain
                   drawn, and every fit that reads PRE (scaling, components, covariance) uses only those
    s_e01, s_e10   the ridge of Eq. (uw) times 0.1 and 10
    s_k5, s_k20    the test recomputed every 5 and every 20 samples, against 10

Writes results/rq3/sensitivity/{chosen_configs,results,paired}.csv and manifest.json (seed, settings, blocks kept).

SENS_T=200 runs the same variants on the pairs (200, 200), (400, 200) and (800, 200), where most of UW's headline picks
sit, and writes results/rq3/sensitivity_t200/; RxRx1 has no such pair and is left out. Its signals share
results/rq3/signals/ablation_t200/. SENS_ONLY=s_e01 keeps one variant and RQ3_OUT redirects everything, for a smoke run.
"""
import json
import os
from pathlib import Path

from rq3_common import ExecutorPool, link_signals

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT / "notebooks")
EPS_SCALE, POOL_FRACTION, POOL_LOG = 1.0, 1.0, {}


def fit_blocks(unit, domain, pre):
    """Rows of the PRE blocks kept at POOL_FRACTION."""
    if POOL_FRACTION >= 1.0:
        return pre
    rng = np.random.default_rng(SEED + 3302 + int(100 * POOL_FRACTION))
    by_domain = {d: np.unique(unit[pre & (domain == d)]) for d in np.unique(domain[pre])}
    total = sum(len(u) for u in by_domain.values())
    goal = max(2, int(round(POOL_FRACTION * total)))
    kept = []
    for d in rng.permutation(sorted(by_domain)):
        units = by_domain[d]
        take = min(len(units), max(2, int(round(POOL_FRACTION * len(units)))), max(goal - len(kept), 0))
        kept.extend(rng.permutation(units)[:take].tolist())
    return pre & np.isin(unit, kept)


for i, cell in enumerate(json.loads((ROOT / "notebooks" / "rq3.ipynb").read_text())["cells"]):
    source = "".join(cell["source"])
    if cell["cell_type"] != "code" or source.startswith("started = time.time()\ncompute_signals"):
        continue
    if source.startswith("RES, PAIRED = evaluate"):
        break
    if "def pre_features" in source:
        for old, new in (("    # feature groups standardised and reduced on PRE\n",
                          "    fit = fit_blocks(unit, domain, pre)\n    POOL_LOG[benchmark] = (int(fit.sum()), len(np.unique(unit[fit])))\n"),
                         ("X = d[g][pre].astype(np.float64)", "X = d[g][fit].astype(np.float64)"),
                         ("Zp, dp, up = Z[pre], domain[pre], unit[pre]", "Zp, dp, up = Z[fit], domain[fit], unit[fit]"),
                         ('c["cell_type"][o][pre] if "cell_type" in c else np.zeros(pre.sum(), int)',
                          'c["cell_type"][o][fit] if "cell_type" in c else np.zeros(fit.sum(), int)'),
                         ("S = S + 1e-3 * np.trace(S)", "S = S + EPS_SCALE * 1e-3 * np.trace(S)")):
            assert old in source, old
            source = source.replace(old, new)
    exec(compile(source, f"rq3_cell_{i}", "exec"), globals())

POOLS = {"s_p25": 0.25, "s_p50": 0.5}
RIDGES = {"s_e01": 0.1, "s_e10": 10.0}
REFRESH = {"s_k5": 5, "s_k20": 20}
NAMES = [*POOLS, *RIDGES, *REFRESH]
NJ = int(os.environ.get("SENS_WORKERS", 6))
Pool = ExecutorPool


def save_table(frame, name):
    frame.to_csv(RESULTS / f"{name}.csv", index=False)
    return frame


SAVED_STEP = STEP
ALL_CHANNELS += NAMES
NEW_CHANNELS += NAMES
ORDER_FREE |= set(NAMES)
T200 = os.environ.get("SENS_T") == "200"
SENS_PAIRS = [(200, 200), (400, 200), (800, 200)] if T200 else ABLATION_PAIRS
GRID = {k: [p for p in GRID[k] if p in SENS_PAIRS] for k in GRID}
BENCHMARKS = [k for k in BENCHMARKS if GRID[k]]
if os.environ.get("SENS_ONLY"):
    NAMES = os.environ["SENS_ONLY"].split(",")
RESULTS = Path(os.environ.get("RQ3_OUT", RESULTS / ("sensitivity_t200" if T200 else "sensitivity")))
RESULTS.mkdir(parents=True, exist_ok=True)
if T200 or os.environ.get("RQ3_OUT"):
    MAIN_SIGNALS = SIGNAL_DIR
    SIGNAL_DIR = RESULTS / "signals" if os.environ.get("RQ3_OUT") else MAIN_SIGNALS / "ablation_t200"
    link_signals(SIGNAL_DIR, MAIN_SIGNALS, ["uw"])

notebook_memo_ok, notebook_features = memo_ok, features


def memo_ok(channel):
    return channel in NAMES or notebook_memo_ok(channel)


def features(benchmark, order_index, channel):
    if channel in NAMES:
        ix = stream_index(benchmark, order_index)
        return PREPPED[benchmark][channel][ix].astype(np.float64)
    return notebook_features(benchmark, order_index, channel)


for k in BENCHMARKS:
    load_extra(k)
    assert np.array_equal(pre_features(k)["uw"], PREPPED[k]["uw"]), k     # the patched fit changes nothing at defaults
    PREPPED[k]["s_k5"] = PREPPED[k]["s_k20"] = PREPPED[k]["uw"]

pool_log = {}
for name, fraction in POOLS.items():
    if name not in NAMES:
        continue
    POOL_FRACTION = fraction
    for k in BENCHMARKS:
        PREPPED[k][name] = pre_features(k)["uw"]
    pool_log[name] = dict(POOL_LOG)
POOL_FRACTION = 1.0
for name, scale in RIDGES.items():
    if name not in NAMES:
        continue
    EPS_SCALE = scale
    for k in BENCHMARKS:
        PREPPED[k][name] = pre_features(k)["uw"]
EPS_SCALE = 1.0

started = time.time()
for name in NAMES:
    STEP = REFRESH.get(name, SAVED_STEP)
    for k in BENCHMARKS:
        compute_signals_memo(name, k)
    print(f"{name}: {time.time() - started:.0f}s", flush=True)
STEP = SAVED_STEP

(RESULTS / "manifest.json").write_text(json.dumps({
    "seed": SEED, "window pairs": [list(p) for p in SENS_PAIRS], "pool fractions": POOLS,
    "ridge scales": RIDGES, "refresh": REFRESH, "rows and blocks kept": pool_log}, indent=1, default=int))
RES_S, PAIRED_S = evaluate(["uw"] + NAMES)
strict = RES_S[(RES_S["detector"] == "ANY") & (RES_S["mode"] == "budget") & (RES_S["target"] >= 2000)]
print(strict.pivot_table(index="benchmark", columns="channel", values="recall").round(3).to_string())
print(strict.groupby("channel")["recall"].mean().round(3).to_string())
