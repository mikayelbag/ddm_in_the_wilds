"""KS, MMD and BBSD without the p-value cap, through RQ3's protocol. Nothing else is touched.

    RQ3_BENCH=<benchmarks> python scripts/rq3_uncapped.py signals
    RQ3_BENCH=<benchmarks> python scripts/rq3_uncapped.py evaluate
    RQ3_SEED=1 | RQ3_BACKBONE=dinov2 for the other runs

The first version mapped every test through Eq. pscore, whose ceiling at p = 1e-10 most quiet windows reach on the
block-structured benchmarks, so no flag level or threshold above it existed. Here a window stores the test's own
statistic, D or z, which is the same score with the ceiling off (checked below the cap against the old signals), and
rq3_common.tail_score maps it to [0.5, 1] by its tail share on the benchmark's streams. FLAG_LEVELS and THETAS then fall
on the test's own quantiles, in the same number as every other channel's, so the search size does not change.

signals   statistics to <root>/signals_raw/, tail scores to <root>/signals/, map statistics to <root>/map_<benchmark>.csv
evaluate  selection for the three tests alone. Every other channel keeps the picks of the main run's chosen_configs.csv
          and its rows of results.csv and paired.csv, byte for byte, after a check that they rescore to the same counts.
          Rows that hold a test are new.

<root> is results/rq3_v2/, or results/rq3_v2/<variant>/. RQ3_OUT moves it; UNCAPPED_PAIRS=200|200,800|200 shrinks a smoke.
Writes results.csv, paired.csv, chosen_configs.csv, summary.txt and manifest.json there. scripts/rq3_v2_tree.py fills in
the rest of the tree, after which RQ3_RESULTS=results/rq3_v2 scripts/paper_rq3_tables.py builds the tables from it.
"""
import json
import os
import sys

from rq3_common import TESTED_CHANNELS, V2_ROOT, link_signals, load_notebook, map_signals, uncap

STAGE = sys.argv[1]
load_notebook(globals())
uncap(globals())
OLD_RESULTS, OLD_SIGNALS = RESULTS, SIGNAL_DIR
ROOT_V2 = V2_ROOT / VARIANT if VARIANT else V2_ROOT
ROOT_V2.mkdir(parents=True, exist_ok=True)
RAW, MAPPED = ROOT_V2 / "signals_raw", ROOT_V2 / "signals"
TESTS = list(TESTED_CHANNELS)
COLUMNS = {"ks": 32, "mmd": 0, "bbsd": 3}
KEY_OF = {PRETTY[k]: k for k in BENCHMARKS}
FULL_GRID = GRID
if os.environ.get("UNCAPPED_PAIRS"):
    wanted = [tuple(int(x) for x in p.split("|")) for p in os.environ["UNCAPPED_PAIRS"].split(",")]
    GRID = {k: [p for p in GRID[k] if p in wanted] for k in GRID}
started = time.time()

if STAGE == "signals":
    SIGNAL_DIR = RAW
    compute_signals(TESTS, BENCHMARKS)
    for key in BENCHMARKS:
        rows = []
        for channel in TESTS:
            rows += map_signals(globals(), channel, key, RAW, MAPPED, OLD_SIGNALS, COLUMNS[channel])
        pd.DataFrame(rows).to_csv(ROOT_V2 / f"map_{key}.csv", index=False)
    print(f"signals: {time.time() - started:.0f}s", flush=True)
    sys.exit()

assert STAGE == "evaluate", STAGE
SIGNAL_DIR, RESULTS = MAPPED, ROOT_V2
link_signals(SIGNAL_DIR, OLD_SIGNALS, ["px", "uw"])
notebook_select = select_configs
saved = pd.read_csv(OLD_RESULTS / "chosen_configs.csv")
saved = saved[saved["benchmark"].isin(KEY_OF)]


def select_configs(channels):
    """The tests chosen afresh; the other channels read the main run's picks."""
    global GRID
    chosen = notebook_select(TESTS)
    GRID = FULL_GRID
    build_series(channels)
    for (bench, channel, detector, mode, target), cell in saved[~saved["channel"].isin(TESTS)].groupby(
            ["benchmark", "channel", "detector", "mode", "target"]):
        cell = cell.sort_values("fold")
        target = target if mode == "recall" else int(target)
        chosen[(KEY_OF[bench], channel, detector, mode, target)] = [
            (r["pick detector"], r["variant"], int(r["config index"])) for _, r in cell.iterrows()]
    return chosen


evaluate(["px", "uw", "pu", "cpu"] + TESTS)

new_res, new_paired = pd.read_csv(ROOT_V2 / "results.csv"), pd.read_csv(ROOT_V2 / "paired.csv")
old_res, old_paired = pd.read_csv(OLD_RESULTS / "results.csv"), pd.read_csv(OLD_RESULTS / "paired.csv")
old_res = old_res[old_res["benchmark"].isin(KEY_OF)]
old_paired = old_paired[old_paired["benchmark"].isin(KEY_OF)]
same = ["benchmark", "channel", "detector", "mode", "target", "drifts", "caught", "false alarms", "detectors", "variants"]
keep_new = new_res[~new_res["channel"].isin(TESTS)][same].sort_values(same[:5]).reset_index(drop=True)
keep_old = old_res[~old_res["channel"].isin(TESTS)][same].sort_values(same[:5]).reset_index(drop=True)
pd.testing.assert_frame_equal(keep_new, keep_old)
print(f"{len(keep_old):,} rows of the other channels rescore to the main run's counts", flush=True)
res = pd.concat([old_res[~old_res["channel"].isin(TESTS)], new_res[new_res["channel"].isin(TESTS)]], ignore_index=True)
touches = lambda t: t["channel"].isin(TESTS) | t["vs"].isin(TESTS)
paired = pd.concat([old_paired[~touches(old_paired)], new_paired[touches(new_paired)]], ignore_index=True)
res.to_csv(ROOT_V2 / "results.csv", index=False)
paired.to_csv(ROOT_V2 / "paired.csv", index=False)

strict = res[(res["detector"] == "ANY") & (res["mode"] == "budget") & (res["target"] >= 2000)]
print(strict.pivot_table(index="benchmark", columns="channel", values="recall").round(3).to_string())
cells = strict.groupby("channel")["recall"].agg(["mean", "count"]).round(3)
print(cells.to_string())
print(res[(res["detector"] == "THR") & (res["mode"] == "budget") & (res["target"] >= 2000)]
      .groupby("channel")["recall"].agg(["mean", "count"]).round(3).to_string())
(ROOT_V2 / "manifest.json").write_text(json.dumps({
    "seed": SEED, "backbone": BACKBONE, "benchmarks": BENCHMARKS, "new": TESTS, "flag levels": FLAG_LEVELS,
    "thresholds": [THETAS[0], THETAS[1], THETAS[-1], len(THETAS)], "grid": {k: [list(p) for p in GRID[k]] for k in BENCHMARKS},
    "map": "rq3_common.tail_score; pool: every scored position of the window pair on every stream of the benchmark",
    "picks of the other channels": "chosen_configs.csv of the main run", "seconds": round(time.time() - started)}, indent=1))
