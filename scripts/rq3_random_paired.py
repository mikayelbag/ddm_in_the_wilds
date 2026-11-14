"""UW of the main run against CF with random folds, paired over streams. Bootstrap only: no selection.

    RQ3_V2=1 python scripts/rq3_random_paired.py

CF with random folds is the channel closest to D3 (out-of-fold logistic AUC between two windows, shuffled folds, no
source blocks). Its picks are those of the random-fold ablation (results/rq3_v2/random/chosen_configs.csv, signals in
results/rq3/signals/random/), UW's those of the main run (results/rq3_v2/chosen_configs.csv), both detector ANY, seed 0,
on the five benchmarks of the random-fold run. The two runs share streams, orders and folds, so each pick is rescored
on its held-out fold stream by stream, as rq3_paired_bootstrap.py does, and the two channels are resampled with the same
draws, M = BOOTSTRAP_M times (20 000 unless set). The p-values of one mode (budget or recall) over every benchmark and
target form one Holm family, as in the paper's counts.

Writes results/rq3_v2/random/paired_uw_main.csv: per benchmark, mode and target, UW's and CF's recall and false alarms
per 1 000, the differences (UW minus CF) with 95% percentile intervals, the two-sided p-values and the Holm-adjusted
ones; then rows "strict mean" (budget mode, strict budgets of the five benchmarks) and "recall mean" (every recall
target). Before writing it checks that the point recall of both channels equals results.csv of each run.
"""
import os
import zlib

from rq3_common import ROOT as CODE_ROOT, V2_ROOT, load_notebook

M = int(os.environ.get("BOOTSTRAP_M", 20000))
load_notebook(globals())
assert os.environ.get("RQ3_V2"), "reads the main picks of results/rq3_v2/"
assert not VARIANT, "seed 0 only: the random-fold run exists at seed 0"
SOURCE = CODE_ROOT / "results" / "rq3_v2"                 # finished picks and results, read only
OUT = V2_ROOT / "random" / "paired_uw_main.csv"           # RQ3_OUT moves it, for a smoke run
assert not OUT.exists(), f"{OUT} holds a finished run"
OUT.parent.mkdir(parents=True, exist_ok=True)
N_ROTATIONS = 1                                   # the null is not read here
BENCHMARKS = [k for k in ("camelyon17", "rxrx1", "terra", "civil", "iwildcam") if k in BENCHMARKS]   # RQ3_BENCH narrows
KEY = {PRETTY[k]: k for k in BENCHMARKS}
STRICT = (2000.0, 5000.0, 10000.0)
started = time.time()


def rescore(picks):
    """Per (benchmark, mode, target): the stacked per-stream rows of the held-out folds, sorted by stream."""
    jobs = sorted({(KEY[r["benchmark"]], r["pick detector"], r["variant"], int(r["config index"]), int(r["fold"]))
                   for _, r in picks.iterrows()})
    with Pool(NJ) as pool:
        reports = dict(zip(jobs, pool.map(p_report_job, jobs, chunksize=4)))
    cells = {}
    for (bench, mode, target), cell in picks.groupby(["benchmark", "mode", "target"]):
        stats = np.vstack([reports[(KEY[bench], r["pick detector"], r["variant"], int(r["config index"]), int(r["fold"]))]
                           for _, r in cell.sort_values("fold").iterrows()])
        cells[(bench, mode, float(target))] = stats[np.argsort(stats[:, 0], kind="stable")]
    return cells


def picks_of(path, channel):
    p = pd.read_csv(path)
    return p[(p["channel"] == channel) & (p["detector"] == "ANY") & p["benchmark"].isin(KEY)]


def check(cells, path, channel):
    """Point recall of every rescored cell against the run's results.csv."""
    res = pd.read_csv(path)
    res = res[(res["channel"] == channel) & (res["detector"] == "ANY")].set_index(["benchmark", "mode", "target"])
    for (bench, mode, target), stats in cells.items():
        want = float(res.loc[(bench, mode, target), "recall"])
        assert np.isclose(stats[:, 2].sum() / stats[:, 1].sum(), want), (channel, bench, mode, target)
    print(f"VALIDATION {channel}: {len(cells)} cells reproduce {path.parent.name}/results.csv", flush=True)


# UW, main run
SERIES.clear()
build_series(["uw"])
uw = rescore(picks_of(SOURCE / "chosen_configs.csv", "uw"))
check(uw, SOURCE / "results.csv", "uw")
# CF, random folds: the notebook's own switch for its random-fold section
SERIES.clear()
SIGNAL_DIR = RESULTS / "signals" / "random"
CV_BLOCKED = False
build_series(["px"])
cf = rescore(picks_of(SOURCE / "random" / "chosen_configs.csv", "px"))
check(cf, SOURCE / "random" / "results.csv", "px")
print(f"rescored, {time.time() - started:.0f}s", flush=True)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


two_sided = lambda d: min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (M + 1))
rows, draws = [], {}
for key in sorted(set(uw) & set(cf)):
    a, b = uw[key], cf[key]
    assert np.array_equal(a[:, :2], b[:, :2]), key          # same streams, same changes
    rng = np.random.default_rng([SEED, zlib.crc32(repr(("uw-main", "px-random") + key).encode())])
    idx = rng.integers(0, len(a), size=(M, len(a)))
    rec = lambda s: s[:, 2][idx].sum(1) / np.maximum(s[:, 1][idx].sum(1), 1)
    fa = lambda s: 1000.0 * s[:, 6][idx].sum(1) / s[:, 7][idx].sum(1)
    dr, dfa = rec(a) - rec(b), fa(a) - fa(b)
    draws[key] = (dr, dfa)
    point = lambda s: (s[:, 2].sum() / s[:, 1].sum(), 1000.0 * s[:, 6].sum() / s[:, 7].sum())
    (ra, fa_a), (rb, fa_b) = point(a), point(b)
    rows.append({"benchmark": key[0], "mode": key[1], "target": key[2], "recall": ra, "ref recall": rb,
                 "recall diff": ra - rb, "recall lo": np.percentile(dr, 2.5), "recall hi": np.percentile(dr, 97.5),
                 "recall p": two_sided(dr), "fa per 1000": fa_a, "ref fa per 1000": fa_b, "fa diff": fa_a - fa_b,
                 "fa lo": np.percentile(dfa, 2.5), "fa hi": np.percentile(dfa, 97.5), "fa p": two_sided(dfa)})
out = pd.DataFrame(rows)
out["recall p holm"] = np.nan
out["fa p holm"] = np.nan
for mode, col in (("budget", "recall p"), ("recall", "fa p")):
    m = out["mode"] == mode
    out.loc[m, col + " holm"] = holm(out.loc[m, col])
for scope, mode, keep in (("strict mean", "budget", lambda t: t in STRICT), ("recall mean", "recall", lambda t: True)):
    keys = [k for k in draws if k[1] == mode and keep(k[2])]
    sub = out[(out["mode"] == mode) & out["target"].map(keep)]
    dr = np.mean([draws[k][0] for k in keys], axis=0)
    dfa = np.mean([draws[k][1] for k in keys], axis=0)
    rows.append({"benchmark": scope, "mode": mode, "target": len(keys), "recall": sub["recall"].mean(),
                 "ref recall": sub["ref recall"].mean(), "recall diff": sub["recall diff"].mean(),
                 "recall lo": np.percentile(dr, 2.5), "recall hi": np.percentile(dr, 97.5), "recall p": two_sided(dr),
                 "fa per 1000": sub["fa per 1000"].mean(), "ref fa per 1000": sub["ref fa per 1000"].mean(),
                 "fa diff": sub["fa diff"].mean(), "fa lo": np.percentile(dfa, 2.5), "fa hi": np.percentile(dfa, 97.5),
                 "fa p": two_sided(dfa)})
final = pd.concat([out, pd.DataFrame(rows[len(out):])], ignore_index=True)
final.to_csv(OUT, index=False)
strict = out[(out["mode"] == "budget") & out["target"].isin(STRICT)]
ahead = ((strict["recall p holm"] < 0.05) & (strict["recall diff"] > 0)).sum()
behind = ((strict["recall p holm"] < 0.05) & (strict["recall diff"] < 0)).sum()
print(f"strict budgets: UW ahead of CF with random folds at {ahead}, behind at {behind}, of {len(strict)}", flush=True)
print(final[final["benchmark"].isin(["strict mean", "recall mean"])].round(3).to_string(index=False))
print(f"wrote {OUT}, {time.time() - started:.0f}s", flush=True)
