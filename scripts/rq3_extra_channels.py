"""Further RQ3 channels and window pairs, through the main protocol, seed 0, detector ANY.

    python scripts/rq3_extra_channels.py ablation_t200
    python scripts/rq3_extra_channels.py c2st_ax
    python scripts/rq3_extra_channels.py shift_features

ablation_t200   UW, CF and the four controls of the ablation (pre, tw, sh, ax) on the pairs (200, 200), (400, 200) and
                (800, 200), the T that most of UW's headline picks use. RxRx1 has no such pair and is left out.
c2st_ax         axacc: C2ST's held-out accuracy, with its thinning, on the 64 components of ax, on the pairs with
                T = 100, against ax and C2ST-G. Separates the statistic from the dimension.
shift_features  ks_uw, ks_pre, mmd_uw, mmd_pre: the KS and MMD tests on UW's whitened features and on the same features
                unwhitened, every window pair, against ks, mmd and uw. Asks whether the whitening needs the cross-fitted AUC.

Writes results/rq3/<suite>/{chosen_configs,results,paired}.csv, summary.txt and manifest.json. Signals go to
results/rq3/signals/<suite>/ (not committed), finished ones are linked there, and a stopped run resumes per stream.
RQ3_OUT redirects both; EXTRA_PAIRS=200|100 and EXTRA_ONLY=<channel> shrink a smoke run.
"""
import json
import os
import sys
import zlib

from rq3_common import link_signals, load_notebook, out_dir

SUITE = sys.argv[1]
load_notebook(globals())
MAIN_SIGNALS = SIGNAL_DIR
T200_PAIRS = [(200, 200), (400, 200), (800, 200)]
SUITES = {
    "ablation_t200": dict(new=ABLATIONS, read=["px", "uw"], pairs=T200_PAIRS, refs=()),
    "c2st_ax": dict(new=["axacc"], read=["ax", "px", "uw"], pairs=ABLATION_PAIRS, refs=("ax",)),
    "shift_features": dict(new=["ks_uw", "ks_pre", "mmd_uw", "mmd_pre"], read=["ks", "mmd", "uw"], pairs=None, refs=()),
}
spec = SUITES[SUITE]
if os.environ.get("EXTRA_ONLY"):
    spec["new"] = os.environ["EXTRA_ONLY"].split(",")
if os.environ.get("EXTRA_PAIRS"):
    spec["pairs"] = [tuple(int(x) for x in os.environ["EXTRA_PAIRS"].split("|"))]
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
ORDER_FREE |= {"ks_uw", "ks_pre"}                 # mmd_* keep the opening domain: their kernel width comes from its warm-up
BASE = {"axacc": "ax", "ks_uw": "uw", "ks_pre": "pre", "mmd_uw": "uw", "mmd_pre": "pre"}
notebook_features, notebook_memo_ok, notebook_window_job = features, memo_ok, window_job


def memo_ok(channel):
    return channel in BASE or notebook_memo_ok(channel)


def features(benchmark, order_index, channel):
    return notebook_features(benchmark, order_index, BASE.get(channel, channel))


def held_out_accuracy(z, end, R, T, key):
    """c2st_stream's score for the window pair ending at `end`, thinned as there for the same window."""
    n_hold = int(round(T * TEST_FRACTION))
    n_fit = T - n_hold
    rng = np.random.default_rng([SEED, zlib.crc32(repr((R, T) + key).encode())])
    cur = z[end - T:end].astype(np.float64)
    ref = z[end - T - R:end - T].astype(np.float64)
    ref_fit, ref_test = ref[:R - n_hold], ref[R - n_hold:]
    if R > T:
        ref_fit = ref_fit[rng.choice(R - n_hold, n_fit, replace=False)]
    w, b = fit_logistic(np.vstack([ref_fit, cur[:n_fit]]), np.r_[np.zeros(n_fit), np.ones(n_fit)])
    return ((ref_test @ w + b <= 0).sum() + (cur[n_fit:] @ w + b > 0).sum()) / (2 * n_hold)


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
RES_X, PAIRED_X = evaluate(spec["read"] + new_channels)
strict = RES_X[(RES_X["detector"] == "ANY") & (RES_X["mode"] == "budget") & (RES_X["target"] >= 2000)]
print(strict.pivot_table(index="benchmark", columns="channel", values="recall").round(3).to_string())
print(strict.groupby("channel")["recall"].mean().round(3).to_string())
(RESULTS / "manifest.json").write_text(json.dumps({
    "suite": SUITE, "seed": SEED, "benchmarks": BENCHMARKS, "channels": new_channels, "read": spec["read"],
    "grid": {k: [list(p) for p in GRID[k]] for k in BENCHMARKS}, "flag levels": FLAG_LEVELS,
    "seconds": round(time.time() - started)}, indent=1))
