"""Write the picks of a finished RQ3 run: the selection stage from the cached signals, nothing rescored.

    PICKS_RUN=main python scripts/rq3_save_picks.py
    RQ3_SEED=1 RQ3_BENCH=camelyon17,rxrx1,terra,civil,iwildcam python scripts/rq3_save_picks.py
    RQ3_BACKBONE=dinov2 python scripts/rq3_save_picks.py
    PICKS_RUN=ablation | sensitivity | random python scripts/rq3_save_picks.py

The notebook's evaluate() now writes chosen_configs.csv itself; this fills it in for runs made before that, without
touching their tables. Benchmarks go one at a time, which bounds memory. Each cell's detector and variant sets must
equal the strings in that run's results.csv, and the UW cells at the strict budgets are rescored against its recall.

Writes <run>/chosen_configs.csv (one row per cell and fold) and <run>/picks_manifest.json.
PICKS_SMOKE=1 keeps UW alone, compared with results.csv like the rest.
"""
import json
import os

from rq3_common import load_notebook, out_dir

RUN = os.environ.get("PICKS_RUN", "main")
SMOKE = bool(os.environ.get("PICKS_SMOKE"))
load_notebook(globals())
STRICT = (2000, 5000, 10000)

channels = ["px", "uw", "pu", "cpu"] + BASELINES
if RUN == "ablation":
    channels = ["px", "uw"] + ABLATIONS
    RESULTS = RESULTS / "ablation"
    GRID = {k: [p for p in GRID[k] if p in ABLATION_PAIRS] for k in GRID}
elif RUN == "sensitivity":
    names = ["s_p25", "s_p50", "s_e01", "s_e10", "s_k5", "s_k20"]
    ALL_CHANNELS += names
    NEW_CHANNELS += names
    channels = ["uw"] + names
    RESULTS = RESULTS / "sensitivity"
    GRID = {k: [p for p in GRID[k] if p in ABLATION_PAIRS] for k in GRID}
elif RUN == "random":
    channels = ["px", "uw", "pu", "cpu"]
    SIGNAL_DIR, RESULTS = RESULTS / "signals" / "random", RESULTS / "random"
    BENCHMARKS = [k for k in BENCHMARKS if k != "fmow"]
elif RUN != "main":
    raise ValueError(RUN)
reference = RESULTS / "results.csv"
RESULTS = out_dir(RESULTS)
channels = ["uw"] if SMOKE else [c for c in ALL_CHANNELS if c in ("error", "c2st", "c2stfg") or c in channels]

started = time.time()
every, tables = list(BENCHMARKS), []
for key in every:
    BENCHMARKS = [key]
    SERIES.clear()
    chosen = select_configs(channels)
    tables.append(chosen_table(chosen))
    print(f"{PRETTY[key]}: {len(chosen):,} cells, {time.time() - started:.0f}s", flush=True)
    res = pd.read_csv(reference)
    res = res[(res["benchmark"] == PRETTY[key]) & res["channel"].isin(channels)]
    for _, r in res.iterrows():
        picks = chosen[(key, r["channel"], r["detector"], r["mode"], r["target"] if r["mode"] == "recall" else int(r["target"]))]
        assert " ".join(sorted({p[0] for p in picks})) == r["detectors"], r
        assert " ".join(sorted({p[1] for p in picks})) == r["variants"], r
    for _, r in res[(res["channel"] == "uw") & (res["detector"] == "ANY") & (res["mode"] == "budget")
                    & res["target"].isin(STRICT)].iterrows():
        picks = chosen[(key, "uw", "ANY", "budget", int(r["target"]))]
        stats = np.vstack([p_report_job((key, *picks[f], f)) for f in range(N_FOLDS)])
        assert abs(stats[:, 2].sum() / stats[:, 1].sum() - r["recall"]) < 1e-9, r
    print(f"  matches {reference.parent.name}/results.csv", flush=True)

save_table(pd.concat(tables, ignore_index=True), "chosen_configs")
(RESULTS / "picks_manifest.json").write_text(json.dumps({
    "run": RUN, "seed": SEED, "backbone": BACKBONE, "benchmarks": every, "channels": channels,
    "grid": {k: [list(p) for p in GRID[k]] for k in every}, "seconds": round(time.time() - started)}, indent=1))
