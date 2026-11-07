"""Further RQ3 channels and window pairs, through the main protocol, seed 0, detector ANY.

    python scripts/rq3_extra_channels.py ablation_t200
    python scripts/rq3_extra_channels.py c2st_ax
    python scripts/rq3_extra_channels.py shift_features
    python scripts/rq3_extra_channels.py statistic_split
    python scripts/rq3_extra_channels.py uw_scale
    RQ3_V2=1 python scripts/rq3_extra_channels.py shift_controls
    RQ3_V2=1 python scripts/rq3_extra_channels.py shift_groups

ablation_t200   UW, CF and the four controls of the ablation (pre, tw, sh, ax) on the pairs (200, 200), (400, 200) and
                (800, 200), the T that most of UW's headline picks use. RxRx1 has no such pair and is left out.
c2st_ax         axacc: C2ST's held-out accuracy, with its thinning, on the 64 components of ax, on the pairs with
                T = 100, against ax and C2ST-G. Separates the statistic from the dimension.
shift_features  ks_uw, ks_pre, mmd_uw, mmd_pre: the KS and MMD tests on UW's whitened features and on the same features
                unwhitened, every window pair, against ks, mmd and uw. Asks whether the whitening needs the cross-fitted AUC.
statistic_split axauc1: AUC on C2ST's held-out fifth, with its thinning; axcfa: accuracy of the three contiguous folds, no
                thinning. With axacc and ax they fill the two-by-two of accuracy or AUC against one split or cross-fitting,
                on AX's 64 components and the pairs with T = 100.
shift_controls  ks_sh, ks_tw, mmd_sh, mmd_tw: KS and MMD on PRE's features whitened by the placebo and by the total
                covariance of the ablation, every window pair, against the same tests on UW's whitening and unwhitened.
                Asks whether the whitening's gain for a plain test needs real blocks. V2 only.
shift_groups    ks_ax, ks_act, ks_hand: KS on AX's 64 warm-up components, on the 64 PRE-fitted activation components
                alone and on the other PRE features alone (colour or text, acquisition and early-layer statistics), all
                unwhitened, every window pair. Asks which part of PRE's features carries KS's gain. V2 only.
uw_scale        uws: UW's features divided by one number, so that their mean variance on PRE is 1, as PRE's and total's are.
                The logistic penalty is fixed, so this separates the whitening's direction from its scale. T = 100 and
                T = 200 pairs, against uw.

Writes results/rq3/<suite>/{chosen_configs,results,paired}.csv, summary.txt and manifest.json. Signals go to
results/rq3/signals/<suite>/ (not committed), finished ones are linked there, and a stopped run resumes per stream.
RQ3_OUT redirects both; EXTRA_PAIRS=200|100 and EXTRA_ONLY=<channel> shrink a smoke run.

RQ3_V2=1 with shift_features runs the four tests without the p-value cap, as rq3_uncapped.py does for ks and mmd, whose
tail scores it reads: raw statistics to results/rq3_v2/signals_raw/shift_features/, tail scores to
results/rq3_v2/signals/shift_features/, tables to results/rq3_v2/shift_features/. shift_controls and shift_groups write
the same way under their own names, and read the finished channels they are compared with from results/rq3_v2/ (of the
seed or backbone run) even when RQ3_OUT sends their output elsewhere; their picks of those channels must reproduce
shift_features/results.csv. EXTRA_READ=<channels> shrinks what a smoke run reads.
"""
import json
import os
import sys
import zlib

from rq3_common import V2_ROOT, link_signals, load_notebook, map_signals, out_dir, uncap

SUITE = sys.argv[1]
V2 = bool(os.environ.get("RQ3_V2"))
V2_SUITES = ("shift_features", "shift_controls", "shift_groups")
assert not V2 or SUITE in V2_SUITES, SUITE
assert V2 or SUITE not in V2_SUITES[1:], f"{SUITE} runs with RQ3_V2=1"
load_notebook(globals())
if V2:
    uncap(globals())
MAIN_SIGNALS = SIGNAL_DIR
T200_PAIRS = [(200, 200), (400, 200), (800, 200)]
SUITES = {
    "ablation_t200": dict(new=ABLATIONS, read=["px", "uw"], pairs=T200_PAIRS, refs=()),
    "c2st_ax": dict(new=["axacc"], read=["ax", "px", "uw"], pairs=ABLATION_PAIRS, refs=("ax",)),
    "shift_features": dict(new=["ks_uw", "ks_pre", "mmd_uw", "mmd_pre"], read=["ks", "mmd", "uw"], pairs=None, refs=()),
    "statistic_split": dict(new=["axauc1", "axcfa"], read=["ax", "px", "uw"], pairs=ABLATION_PAIRS, refs=("ax",)),
    "uw_scale": dict(new=["uws"], read=["px", "uw"], pairs=ABLATION_PAIRS + T200_PAIRS, refs=()),
    "shift_controls": dict(new=["ks_sh", "ks_tw", "mmd_sh", "mmd_tw"],
                           read=["ks", "mmd", "uw", "ks_uw", "ks_pre", "mmd_uw", "mmd_pre"], pairs=None,
                           refs=("ks_uw", "mmd_uw", "ks_pre", "mmd_pre")),
    "shift_groups": dict(new=["ks_ax", "ks_act", "ks_hand"], read=["ks", "uw", "ks_uw", "ks_pre"], pairs=None,
                         refs=("ks_uw", "ks_pre")),
}
SHIFT_READ = ("ks_uw", "ks_pre", "mmd_uw", "mmd_pre")   # finished in shift_features
spec = SUITES[SUITE]
if os.environ.get("EXTRA_ONLY"):
    spec["new"] = os.environ["EXTRA_ONLY"].split(",")
if os.environ.get("EXTRA_PAIRS"):
    spec["pairs"] = [tuple(int(x) for x in os.environ["EXTRA_PAIRS"].split("|"))]
if os.environ.get("EXTRA_READ"):
    spec["read"] = os.environ["EXTRA_READ"].split(",")
    spec["refs"] = tuple(c for c in spec["refs"] if c in spec["read"])
if V2 and SUITE != "shift_features":
    from rq3_common import ROOT as CODE_ROOT
    ROOT_V2 = V2_ROOT / VARIANT if VARIANT else V2_ROOT
    SOURCE_V2 = CODE_ROOT / "results" / "rq3_v2" / VARIANT if VARIANT else CODE_ROOT / "results" / "rq3_v2"
    RESULTS = ROOT_V2 / SUITE
    assert not (RESULTS / "results.csv").exists(), f"{RESULTS} holds a finished run"
    RESULTS.mkdir(parents=True, exist_ok=True)
    SIGNAL_DIR, MAPPED = ROOT_V2 / "signals_raw" / SUITE, ROOT_V2 / "signals" / SUITE
    link_signals(MAPPED, SOURCE_V2 / "signals", [c for c in ("ks", "mmd") if c in spec["read"]])
    link_signals(MAPPED, SOURCE_V2 / "signals" / "shift_features", [c for c in SHIFT_READ if c in spec["read"]])
    link_signals(MAPPED, MAIN_SIGNALS, [c for c in ("uw",) if c in spec["read"]])
    NEW_CHANNELS += [c for c in spec["read"] if c in SHIFT_READ and c not in NEW_CHANNELS]
    ALL_CHANNELS += [c for c in spec["read"] if c in SHIFT_READ and c not in ALL_CHANNELS]
elif V2:
    ROOT_V2 = V2_ROOT / VARIANT if VARIANT else V2_ROOT   # seed 1, seed 2, DINOv2 go in their own folders
    RESULTS = ROOT_V2 / SUITE
    RESULTS.mkdir(parents=True, exist_ok=True)
    SIGNAL_DIR, MAPPED = ROOT_V2 / "signals_raw" / SUITE, ROOT_V2 / "signals" / SUITE
    link_signals(MAPPED, ROOT_V2 / "signals", ["ks", "mmd"])
    link_signals(MAPPED, MAIN_SIGNALS, ["uw"])
else:
    RESULTS = out_dir(RESULTS / SUITE)
    SIGNAL_DIR = (RESULTS / "signals") if os.environ.get("RQ3_OUT") else MAIN_SIGNALS / SUITE
    link_signals(SIGNAL_DIR, MAIN_SIGNALS, spec["read"])
EXTRA_REFS = spec["refs"]

if spec["pairs"]:
    GRID = {k: [p for p in GRID[k] if p in spec["pairs"]] for k in GRID}
BENCHMARKS = [k for k in BENCHMARKS if GRID[k]]
new_channels = list(spec["new"])
ALL_CHANNELS += [c for c in new_channels if c not in ALL_CHANNELS]
NEW_CHANNELS += [c for c in new_channels if c not in NEW_CHANNELS]
ORDER_FREE |= {"ks_uw", "ks_pre", "uws", "ks_sh", "ks_tw", "ks_act", "ks_hand"}   # mmd_* keep the opening domain: their
# kernel width comes from its warm-up; ks_ax its components
BASE = {"axacc": "ax", "axauc1": "ax", "axcfa": "ax", "ks_uw": "uw", "ks_pre": "pre", "mmd_uw": "uw", "mmd_pre": "pre", "uws": "uw",
        "ks_sh": "sh", "ks_tw": "tw", "mmd_sh": "sh", "mmd_tw": "tw", "ks_ax": "ax", "ks_act": "pre", "ks_hand": "pre"}
ACT_COLUMNS = GROUPS["rn50"]                      # PRE's features begin with the 64 activation components
notebook_features, notebook_memo_ok, notebook_window_job = features, memo_ok, window_job


def memo_ok(channel):
    return channel in BASE or notebook_memo_ok(channel)


def features(benchmark, order_index, channel):
    z = notebook_features(benchmark, order_index, BASE.get(channel, channel))
    if channel == "uws":
        return z / np.sqrt(PREPPED[benchmark]["uw"][PREPPED[benchmark]["pre"]].astype(np.float64).var(0).mean())
    if channel == "ks_act":
        return z[:, :ACT_COLUMNS]
    if channel == "ks_hand":
        return z[:, ACT_COLUMNS:]
    return z


def held_out_scores(z, end, R, T, key):
    """Decision values of c2st_stream's held-out rows for the window pair ending at `end`, thinned as there."""
    n_hold = int(round(T * TEST_FRACTION))
    n_fit = T - n_hold
    rng = np.random.default_rng([SEED, zlib.crc32(repr((R, T) + key).encode())])
    cur = z[end - T:end].astype(np.float64)
    ref = z[end - T - R:end - T].astype(np.float64)
    ref_fit, ref_test = ref[:R - n_hold], ref[R - n_hold:]
    if R > T:
        ref_fit = ref_fit[rng.choice(R - n_hold, n_fit, replace=False)]
    w, b = fit_logistic(np.vstack([ref_fit, cur[:n_fit]]), np.r_[np.zeros(n_fit), np.ones(n_fit)])
    return ref_test @ w + b, cur[n_fit:] @ w + b


def held_out_accuracy(z, end, R, T, key):
    ref, cur = held_out_scores(z, end, R, T, key)
    return ((ref <= 0).sum() + (cur > 0).sum()) / (len(ref) + len(cur))


def held_out_auc(z, end, R, T, key):
    ref, cur = held_out_scores(z, end, R, T, key)
    return roc_auc_score(np.r_[np.zeros(len(ref)), np.ones(len(cur))], np.r_[ref, cur])


def cross_fitted_accuracy(A, B, folds):
    """c2st_cv_blocked's folds and fits, read as the balanced accuracy of the out-of-fold predictions."""
    X = np.vstack([A, B]).astype(np.float64)
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    fold = np.r_[np.arange(len(A)) * folds // len(A), np.arange(len(B)) * folds // len(B)]
    p = np.empty(len(X))
    for f in range(folds):
        te = fold == f
        tr_y = y[~te]
        weight = np.where(tr_y == 1, len(tr_y) / (2 * tr_y.sum()), len(tr_y) / (2 * (len(tr_y) - tr_y.sum())))
        w, b = fit_logistic(X[~te], tr_y, weight)
        p[te] = X[te] @ w + b
    return 0.5 * ((p[y == 0] <= 0).mean() + (p[y == 1] > 0).mean())


def window_job(job):
    benchmark, order_index, channel, R, T, ends, keys = job
    if channel not in BASE:
        return notebook_window_job(job)
    z = features(benchmark, order_index, channel)
    gamma = mmd_gamma(z[:WARMUP[benchmark]]) if channel.startswith("mmd") else None
    out = np.empty(len(ends), np.float32)
    for i, (end, key) in enumerate(zip(ends, keys)):
        A, B = z[end - T - R:end - T], z[end - T:end]
        if channel == "axacc":
            out[i] = held_out_accuracy(z, end, R, T, key[1:])
        elif channel == "axauc1":
            out[i] = held_out_auc(z, end, R, T, key[1:])
        elif channel == "axcfa":
            out[i] = cross_fitted_accuracy(A, B, CV_FOLDS)
        elif channel == "uws":
            out[i] = c2st_cv_blocked(A, B, CV_FOLDS)
        elif gamma is not None:
            out[i] = p_score(mmd_logp(A, B, gamma, np.random.default_rng([SEED, zlib.crc32(repr((R, T) + key).encode())])))
        else:
            out[i] = p_score(ks_logp(A, B))
    return out


for key in BENCHMARKS:
    load_extra(key)
started = time.time()
for channel in new_channels:
    for key in BENCHMARKS:
        compute_signals_memo(channel, key)
    print(f"{channel}: {time.time() - started:.0f}s", flush=True)
if V2:
    for key in BENCHMARKS:
        for channel in new_channels:
            map_signals(globals(), channel, key, SIGNAL_DIR, MAPPED, MAIN_SIGNALS / SUITE, PREPPED[key]["uw"].shape[1])
    SIGNAL_DIR = MAPPED
if SUITE == "statistic_split":
    link_signals(SIGNAL_DIR, MAIN_SIGNALS / "c2st_ax", ["axacc"])
    ALL_CHANNELS.append("axacc")
    NEW_CHANNELS.append("axacc")
    new_channels.append("axacc")
RES_X, PAIRED_X = evaluate(spec["read"] + new_channels)
if V2 and SUITE != "shift_features" and not os.environ.get("EXTRA_PAIRS"):
    # the channels read from shift_features must be chosen and scored as there
    import pandas as pd
    old = pd.read_csv(SOURCE_V2 / "shift_features" / "results.csv")
    keys = ["benchmark", "channel", "detector", "mode", "target"]
    both = RES_X.merge(old, on=keys, suffixes=("", " old"))
    both = both[both["channel"].isin(spec["read"])]
    assert len(both) and np.allclose(both["recall"], both["recall old"]) and np.allclose(both["fa per 1000"], both["fa per 1000 old"])
    print(f"{len(both)} rows of the channels read rescore as in shift_features", flush=True)
strict = RES_X[(RES_X["detector"] == "ANY") & (RES_X["mode"] == "budget") & (RES_X["target"] >= 2000)]
print(strict.pivot_table(index="benchmark", columns="channel", values="recall").round(3).to_string())
print(strict.groupby("channel")["recall"].mean().round(3).to_string())
(RESULTS / "manifest.json").write_text(json.dumps({
    "suite": SUITE, "seed": SEED, "benchmarks": BENCHMARKS, "channels": new_channels, "read": spec["read"],
    "grid": {k: [list(p) for p in GRID[k]] for k in BENCHMARKS}, "flag levels": FLAG_LEVELS,
    "seconds": round(time.time() - started)}, indent=1))
