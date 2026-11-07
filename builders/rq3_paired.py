"""RQ3 paired run: the fuzzy consensus of nuisance hypotheses through the paper's RQ2 pipeline.

The paper's RQ2 code cells (builders/build_rq2_representation.py) are executed unchanged
for loading, streams, folds, detectors, configuration grids and scoring. Three changes, applied
to every channel alike:

1. PRE units removed from the streams. The labelled source units that H2 and H3 learn from
   (dup.pre_split: the smaller slides of the three Camelyon17 id_val hospitals, every other
   camera-day of Terra location 38, every other RxRx1 id_test experiment) never enter a stream.
   The paper's channels (error, c2st) are recomputed on these streams with the paper's code, so
   every comparison is paired. RxRx1 keeps 34 of 51 experiments.
2. Flag level chosen on the tuning folds. Binary detectors (DDM, EDDM, RDDM) read score >= f with
   f in FLAG_LEVELS, chosen jointly with the detector configuration on the tuning folds. The
   paper's c2st keeps its own Binomial flag; c2stfg is the same c2st score with the flag grid.
3. THR detector: alarm when the score reaches theta, then a refractory period of delta_max
   (the alarm rule of the RQ3 stage-2 harness); theta chosen on the tuning folds.

Channels (score in [0, 1], computed every STEP = 10 samples, causal like the paper's):
  error, c2st   the paper's (recomputed on the PRE-free streams)
  c2stfg        c2st score, flag level from the grid
  px            cross-fitted AUC, RN50 PCA32 + 7 colour statistics fitted on the warm-up (= px_cv, H1)
  uw            cross-fitted AUC on PRE features whitened by the between-unit covariance (H2)
  ssg4          cross-fitted AUC on the top-4 domain-vs-unit directions: GEP of the long-lag
                variogram of the tuning-fold streams vs mid-lag + PRE unit scatter (H3, recurring)
  fps           mean of px, uw, ssg4 per (R, T)                      (consensus, recurring)
  mmsps         mean of px, uw, ssg4 over every (R, T)               (multi-scale consensus)
  t2pu          interval type-2 [min, max] of px, uw, type-reduced with lambda in {0,.25,.5,.75,1}
                chosen on the tuning folds                           (inductive consensus)

Selection as the paper's, per detector, plus detector ANY (detector, variant and configuration
chosen jointly on the tuning folds; nothing is chosen on the held-out fold). Two modes:
  budget  recall at a fixed false-alarm budget (tuning ARL0 in [A, 3A]), A in ARL0_TARGETS
  recall  false alarms at a fixed recall (tuning recall >= r, quietest), r in RECALL_TARGETS

Inputs: the benchmark caches, cache/<key>_phys.npz (colour statistics) and
runs/rq3prep/<key>_rq3feat.npz (PRE mask and PRE-fitted features, from rq3_prep.py).
Outputs: runs/rq3paired/ (signals/<channel>/, results.csv, paired.csv, summary.txt).

    python rq3_paired.py smoke
    python rq3_paired.py check                  # recomputed paper signals == stored ones (no PRE removal)
    python rq3_paired.py signals px,uw,ssg4     # the paper's channels are computed first, on import
    python rq3_paired.py evaluate
"""
import json
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import re
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_DIR = Path(os.environ.get("DDM_ROOT", HERE.parent))
os.environ.setdefault("DDM_ROOT", str(ROOT_DIR))
BUILDER = HERE / "build_rq2_representation.py"
PREP = Path(os.environ.get("RQ3_PREP", HERE / "runs" / "rq3prep"))
OUT = Path(os.environ.get("RQ3_OUT", HERE / "runs" / "rq3paired"))
CMD = sys.argv[1] if len(sys.argv) > 1 else ""
SMOKE, CHECK = CMD == "smoke", CMD == "check"
if SMOKE:
    OUT = OUT.parent / "rq3paired_smoke"
if CHECK:
    OUT = OUT / "check"
CHECK_ORDERS = 2
BACKBONE = os.environ.get("RQ3_BACKBONE", "rn50")
SMOKE_POSITIONS = 6


# ------------------------------------------------- the builder's code cells, run unchanged
def _builder_cells():
    made = lambda kind: (lambda text: types.SimpleNamespace(cell_type=kind, source=text))
    stub = types.ModuleType("nbformat")
    stub.v4 = types.SimpleNamespace(new_markdown_cell=made("markdown"), new_code_cell=made("code"),
                                    new_notebook=lambda cells: types.SimpleNamespace(metadata={}))
    stub.write = lambda *a, **k: None                     # never touch rq2.ipynb
    real = sys.modules.get("nbformat")
    sys.modules["nbformat"] = stub
    ns = {"__name__": "rq2_builder", "__file__": str(BUILDER)}
    exec(compile(BUILDER.read_text(), str(BUILDER), "exec"), ns)
    if real is not None:
        sys.modules["nbformat"] = real
    return [c.source for c in ns["cells"] if c.cell_type == "code"]


def load_without_pre(benchmark, drop):
    """load_benchmark of the paper with the rows in `drop` removed first; also returns the
    cache-order indices of each domain's samples."""
    with np.load(CACHE / f"{benchmark}_cache.npz", allow_pickle=True) as z:
        cache = {k: z[k] for k in ("split", "domain", "unit", "row", "pred", "y")}
    with np.load(CACHE / f"{benchmark}_feat.npz", allow_pickle=True) as z:
        rn50 = z[BACKBONE]
    keep = np.flatnonzero(stream_rows(benchmark, cache["split"]) & ~drop)
    error = (cache["pred"] != cache["y"]).astype(np.int8)[keep]
    domain, block, row = cache["domain"].astype(str)[keep], cache["unit"].astype(str)[keep], cache["row"][keep]
    cap = SAMPLES_PER_DOMAIN[benchmark]
    rng = np.random.default_rng(SEED)
    errors, acts, index = {}, {}, {}
    for label in sorted(np.unique(domain)):
        inside = np.flatnonzero(domain == label)
        inside = inside[np.lexsort((row[inside], block[inside]))]
        if len(inside) > cap:
            inside = inside[choose_blocks(block[inside], cap, rng)]
        errors[label] = np.ascontiguousarray(error[inside])
        acts[label] = np.ascontiguousarray(rn50[keep[inside]].astype(np.float32))
        index[label] = keep[inside]
    return errors, acts, index


INDEX, PREPPED = {}, {}


def remove_pre():
    """Replace ERRORS / ACTS by the PRE-free benchmark and re-derive what the load cell derives."""
    global DOMAINS, SEGMENT_LENGTH, DELTA_MAX, INVENTORY
    for key in BENCHMARKS:
        p = np.load(PREP / f"{key}_rq3feat.npz")
        with np.load(CACHE / f"{key}_cache.npz", allow_pickle=True) as z:
            assert np.array_equal(p["row"], z["row"]), "rq3feat rows differ from the cache"
        PREPPED[key] = {k: p[k] for k in p.files}
        e0, a0, i0 = load_without_pre(key, np.zeros(len(p["pre"]), bool))
        assert all(np.array_equal(e0[d], ERRORS[key][d]) and np.array_equal(a0[d], ACTS[key][d])
                   for d in ERRORS[key]), "loader differs from the paper's load_benchmark"
        drop = p["pre"] if not CHECK else np.zeros(len(p["pre"]), bool)
        ERRORS[key], ACTS[key], INDEX[key] = load_without_pre(key, drop)
    DOMAINS = {k: sorted(ERRORS[k]) for k in BENCHMARKS}
    SEGMENT_LENGTH = {k: int(min(len(v) for v in ERRORS[k].values())) for k in BENCHMARKS}
    DELTA_MAX = {k: int(min(SEGMENT_LENGTH[k] // 2, MAX_DETECTION_WINDOW)) for k in BENCHMARKS}
    INVENTORY = save_table(pd.DataFrame([{
        "benchmark": PRETTY[k], "domains": len(DOMAINS[k]), "segment": SEGMENT_LENGTH[k],
        "delta_max": DELTA_MAX[k], "dimensions": ACTS[k][DOMAINS[k][0]].shape[1],
        "samples": sum(len(v) for v in ERRORS[k].values()),
        "PRE rows removed": int(PREPPED[k]["pre"].sum()) if not CHECK else 0,
        "error rate": float(np.mean(np.concatenate([ERRORS[k][d] for d in DOMAINS[k]]))),
    } for k in BENCHMARKS]), "inventory")
    print(INVENTORY.to_string(index=False), flush=True)


WANTED = ["import os", "BENCHMARKS = [", "INF = 1e300", "from collections import deque",
          "N_SAMPLED_ORDERS", "from sklearn.decomposition import PCA", "def signal_job(job):",
          "ARL0_TARGETS"]
_cells = _builder_cells()
for head in WANTED:
    src = next(s for s in _cells if s.strip().startswith(head))
    if BACKBONE != "rn50" and 'feat["rn50"]' in src:     # second-backbone run: same code, other features
        src = src.replace('feat["rn50"]', f'feat["{BACKBONE}"]')
    if head == "BENCHMARKS = [":   # the builder lists every benchmark; RQ3_BENCH picks the ones run here
        _keys = os.environ.get("RQ3_BENCH", "camelyon17,rxrx1,terra").split(",")
        src = re.sub(r"^BENCHMARKS = \[[^\]]*\]", f"BENCHMARKS = {_keys}", src, count=1, flags=re.M)
    exec(compile(src, f"rq2_builder:{head}", "exec"), globals())
    if head == "import os":                               # keep the repo's rq2 results untouched
        SEED = int(os.environ.get("RQ3_SEED", SEED))      # robustness runs: block sample, orders, folds
        RESULTS = FIGURES = OUT / "builder"
        SIGNAL_CACHE = OUT / "signals" / "paper"
        for _d in (RESULTS, SIGNAL_CACHE):
            _d.mkdir(parents=True, exist_ok=True)
    if head == "BENCHMARKS = [":
        remove_pre()
    if head == "N_SAMPLED_ORDERS":
        if SMOKE:                                         # smoke: two streams per benchmark
            for _k in BENCHMARKS:
                ORDERS[_k] = ORDERS[_k][:2]
                FOLDS[_k] = [[0], [1], [], []]
        if CHECK:
            for _k in BENCHMARKS:
                ORDERS[_k] = ORDERS[_k][:CHECK_ORDERS]
        TUNING_ORDERS = {(k, f): [o for j in range(N_FOLDS) if j != f for o in FOLDS[k][j]]
                         for k in BENCHMARKS for f in range(N_FOLDS)}
    if head == "from sklearn.decomposition import PCA" and SMOKE:
        _c2st_full = c2st_stream

        def c2st_stream(z, R, T, step=STEP, seed=SEED):   # smoke: the first positions only
            m = R + T + SMOKE_POSITIONS * step
            out = np.full(len(z), 0.5, dtype=np.float32)
            out[:m] = _c2st_full(z[:m], R, T, step, seed)
            return out

sys.path.insert(0, str(HERE))
import methods as M                                       # noqa: E402
from scipy.linalg import eigh                             # noqa: E402
from numba import njit                                    # noqa: E402

SIGNAL_DIR = OUT / "signals"
BASELINES = ["ks", "mmd", "bbsd"]
NEW_CHANNELS = ["px", "uw", "ssg4"] + BASELINES
FUSED = {"fps": ("mean", ["px", "uw", "ssg4"]), "mmsps": ("meanms", ["px", "uw", "ssg4"]),
         "t2pu": ("t2", ["px", "uw"]), "pu": ("mean", ["px", "uw"]),
         "cpu": ("mean", ["c2st", "px", "uw"]), "cu": ("mean", ["c2st", "uw"])}
ALL_CHANNELS = ["error", "c2st", "c2stfg"] + NEW_CHANNELS + list(FUSED)
FLAG_LEVELS = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
LAMBDAS = [0, 25, 50, 75, 100]
THETAS = [float(t) for t in np.round(np.arange(0.50, 1.0001, 0.005), 3)]
DETS = DETECTORS + ["THR"]
RECALL_TARGETS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
CV_FOLDS = 3
H3_K = 4
H3_LAGS = {"camelyon17": (50, 400, 2000), "terra": (50, 400, 2000), "rxrx1": (20, 100, 400)}  # vgep.LAGS
SWEEP_COLUMNS = ["n_drifts", "n_caught", "delay_sum", "delay_n", "false_alarms", "exposed"]
NJ = int(os.environ.get("NJ", N_JOBS))
for key in BENCHMARKS:
    CONFIGS[("held", key, "THR")] = [{"theta": t, "refractory": DELTA_MAX[key]} for t in THETAS]


@njit
def thr_run(x, theta, refractory):
    out = np.empty(len(x), np.int64); k = 0; last = -(1 << 40)
    for t in range(len(x)):
        if x[t] >= theta and t - last >= refractory:
            out[k] = t; k += 1; last = t
    return out[:k]


thr_run(np.zeros(10), 0.5, 2)                             # compile in the parent


def run_det(detector, values, config, stream=0):
    if detector == "THR":
        return thr_run(values, config["theta"], config["refractory"])
    return run_detector(detector, values, config, stream=stream)


# ------------------------------------------------- streams and features
COL, OUTPUTS = {}, {}


def load_extra(benchmark):
    with np.load(CACHE / f"{benchmark}_cache.npz", allow_pickle=True) as z:
        row = z["row"]
    p = np.load(HERE / "cache" / f"{benchmark}_phys.npz", allow_pickle=True)
    assert np.array_equal(p["row"], row)
    proc = np.array([n.startswith("proc") for n in p["names"]])
    COL[benchmark] = np.nan_to_num(p["X"][:, proc]).astype(np.float32)
    with np.load(CACHE / f"{benchmark}_cache.npz", allow_pickle=True) as z:
        OUTPUTS[benchmark] = np.c_[z["conf"], z["margin"], z["entropy"]].astype(np.float64)


def stream_index(benchmark, order_index):
    return np.concatenate([INDEX[benchmark][d] for d in ORDERS[benchmark][order_index]])


def fold_of(benchmark, order_index):
    return next(f for f in range(N_FOLDS) if order_index in FOLDS[benchmark][f])


def variogram_cov(seqs, L, h):
    """vgep.variogram_cov: 1/2 Cov of lag-h differences of chunk means (chunks of L samples)."""
    D = []
    for F in seqs:
        n = len(F) // L
        m = F[:n * L].reshape(n, L, -1).mean(1)
        s = h // L
        if n > s:
            D.append(m[s:] - m[:-s])
    D = np.vstack(D)
    return D.T @ D / (2 * len(D))


H3_W = {}


def fit_h3(benchmark):
    """dup_vg.py ssg: per fold, GEP(G_long, G_mid + S_unit scaled to tr G_mid) on the tuning-fold
    streams' PRE features; the held-out fold is scored with its fold's projection."""
    Z, Su = PREPPED[benchmark]["preall"], PREPPED[benchmark]["Su"]
    L, hm, hl = H3_LAGS[benchmark]
    for f in range(N_FOLDS):
        rows = TUNING_ORDERS[(benchmark, f)]
        if not FOLDS[benchmark][f] or not rows:
            continue
        Fs = [Z[stream_index(benchmark, o)].astype(np.float64) for o in rows]
        Gm = variogram_cov(Fs, L, hm)
        Gl = np.mean([variogram_cov(Fs, L, h) for h in (hl, int(1.5 * hl), 2 * hl)], 0)
        S = Gm + Su * np.trace(Gm) / np.trace(Su)
        eps = 1e-6 * np.trace(Gm) / len(Gm) * np.eye(len(Gm))
        H3_W[(benchmark, f)] = eigh(Gl, S + eps)[1][:, ::-1][:, :H3_K]


def positions(n, R, T, step):
    ends = np.arange(R + T, n + 1, step)
    return ends[:SMOKE_POSITIONS] if SMOKE else ends


CV_BLOCKED = os.environ.get("CV_BLOCKED") == "1"


def c2st_cv_blocked(A, B, folds):
    """Cross-fitted AUC with contiguous folds: fold f holds the f-th contiguous part of each window, so
    near-duplicate neighbours (camera-trap bursts, adjacent patches) stay on one side of every split."""
    from sklearn.metrics import roc_auc_score
    X = np.vstack([A, B]).astype(np.float64); y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    fold = np.r_[np.arange(len(A)) * folds // len(A), np.arange(len(B)) * folds // len(B)]
    p = np.empty(len(X))
    for f in range(folds):
        te = fold == f
        tr_y = y[~te]
        weight = np.where(tr_y == 1, len(tr_y) / (2 * tr_y.sum()), len(tr_y) / (2 * (len(tr_y) - tr_y.sum())))
        w, b = fit_logistic(X[~te], tr_y, weight)
        p[te] = X[te] @ w + b
    return roc_auc_score(y, p)


def cv_stream(z, R, T, step=STEP, seed=SEED):
    """Cross-fitted AUC of a two-window C2ST; value at `end` covers [end, end + step)."""
    n = len(z)
    score = np.full(n, 0.5, dtype=np.float32)
    rng = np.random.default_rng(seed)
    for end in positions(n, R, T, step):
        A, B = z[end - T - R:end - T], z[end - T:end]
        score[end:min(end + step, n)] = (c2st_cv_blocked(A, B, CV_FOLDS) if CV_BLOCKED
                                         else M.c2st_cv(A, B, rng, folds=CV_FOLDS))
    return score


LOGP_CAP = 10.0
MMD_PERMS = 100


def p_score(logp10):
    """-log10 p on the channels' [0.5, 1] scale: 0.5 at p = 1, 1 at p <= 10^-LOGP_CAP. Fixed and
    monotone, so the flag and threshold grids of the other channels apply unchanged."""
    return np.float32(0.5 + 0.5 * min(1.0, max(0.0, float(logp10)) / LOGP_CAP))


def ks_logp(A, B):
    """Two-sample KS on every column, Bonferroni over the columns (Rabanser et al. 2019); -log10 p."""
    from scipy.stats import kstwo
    n, m = len(A), len(B)
    X = np.vstack([A, B])
    D = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        a, b = np.sort(A[:, j]), np.sort(B[:, j])
        D[j] = np.abs(np.searchsorted(a, X[:, j], "right") / n - np.searchsorted(b, X[:, j], "right") / m).max()
    p = kstwo.sf(D.max(), int(round(n * m / (n + m))))
    return -np.log10(max(min(1.0, X.shape[1] * p), 1e-300))


def mmd_gamma(Z, cap=500):
    """Gaussian kernel width by the median heuristic on the warm-up prefix."""
    Z = Z[:cap]
    sq = (Z * Z).sum(1)
    d = np.maximum(sq[:, None] + sq[None] - 2 * Z @ Z.T, 0)[np.triu_indices(len(Z), 1)]
    return 1.0 / max(np.median(d), 1e-12)


def mmd_logp(A, B, gamma, rng):
    """Biased MMD^2 with a Gaussian kernel, standardised against MMD_PERMS label permutations;
    -log10 of the normal tail of the standardised statistic."""
    from scipy.stats import norm
    X = np.vstack([A, B]); n, N = len(A), len(A) + len(B)
    sq = (X * X).sum(1)
    K = np.exp(-gamma * np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
    w = np.r_[np.full(n, 1.0 / n), np.full(N - n, -1.0 / (N - n))]
    W = np.column_stack([w] + [rng.permutation(w) for _ in range(MMD_PERMS)])
    stats = np.einsum("ij,ij->j", W, K @ W)
    z = (stats[0] - stats[1:].mean()) / (stats[1:].std() + 1e-12)
    return -norm.logsf(z) / np.log(10)


def features(benchmark, order_index, channel):
    ix = stream_index(benchmark, order_index)
    n0 = WARMUP[benchmark]
    if channel in ("ks", "mmd"):
        _, acts, _ = build_stream(benchmark, order_index)
        return M.rep_pca(acts, n0, 32)
    if channel == "bbsd":
        return OUTPUTS[benchmark][ix]
    if channel == "px":
        _, acts, _ = build_stream(benchmark, order_index)
        return np.hstack([M.rep_pca(acts, n0, 32), M._std(COL[benchmark][ix], n0)])
    if channel in ("uw", "pre", "tw", "sh"):
        return PREPPED[benchmark]["preall" if channel == "pre" else channel][ix].astype(np.float64)
    if channel == "ax":
        _, acts, _ = build_stream(benchmark, order_index)
        return M.rep_pca(acts, n0, AX_COMPONENTS)
    if channel == "ssg4":
        W = H3_W[(benchmark, fold_of(benchmark, order_index))]
        return PREPPED[benchmark]["preall"][ix].astype(np.float64) @ W
    raise ValueError(channel)


def new_signal_job(job):
    benchmark, order_index, channel = job
    path = SIGNAL_DIR / channel / f"{benchmark}_{order_index:03d}.npz"
    if path.exists() and not SMOKE:
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    started = time.time()
    z = features(benchmark, order_index, channel)
    out = {f"{channel}|{R}|{T}": cv_stream(z, R, T) for R, T in GRID[benchmark]}
    out["seconds"] = np.array([time.time() - started])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


# ------------------------------------------------- window cache
# Streams of one benchmark are orders of the same domains, so most windows recur: a window inside a
# domain is the same samples in every order, and a window across a change is fixed by the two
# domains. A score that depends only on the window's samples (and, for features fitted on the
# warm-up prefix, on the first domain) is computed once per distinct window and copied into every
# stream. Contiguous folds and the KS and BBSD tests are deterministic, so the copied signals are
# identical to stream-by-stream computation; MMD draws its permutations from a seed fixed by the
# window. Random cross-fitting folds draw from one generator along the stream and are not cached.
ORDER_FREE = {"uw", "pre", "tw", "sh", "bbsd"}          # features fixed per sample; px, ks, mmd are fitted on the warm-up
MEMO_CHUNK = 300                     # window positions per job


def memo_ok(channel):
    return channel in BASELINES or (CV_BLOCKED and channel in ("px", "uw", "pre", "tw", "sh", "ax"))


def window_keys(benchmark, order_index, R, T, channel):
    """Window ends of one stream and their keys: (first domain, start domain, offset, end domain)."""
    order = ORDERS[benchmark][order_index]
    starts = np.r_[0, np.cumsum([len(ERRORS[benchmark][d]) for d in order])]
    ends = positions(int(starts[-1]), R, T, STEP)
    s = ends - R - T
    i0 = np.searchsorted(starts, s, "right") - 1
    i1 = np.searchsorted(starts, ends - 1, "right") - 1
    assert (i1 - i0 <= 1).all(), "a window spans three domains"
    first = "" if channel in ORDER_FREE else str(order[0])
    keys = [(first, str(order[a]), int(off), str(order[b]) if b != a else "")
            for a, off, b in zip(i0, s - starts[i0], i1)]
    return ends, keys


def window_job(job):
    import zlib
    benchmark, order_index, channel, R, T, ends, keys = job
    z = features(benchmark, order_index, channel)
    gamma = mmd_gamma(z[:WARMUP[benchmark]]) if channel == "mmd" else None
    out = np.empty(len(ends), np.float32)
    for i, (end, key) in enumerate(zip(ends, keys)):
        A, B = z[end - T - R:end - T], z[end - T:end]
        if channel == "mmd":
            rng = np.random.default_rng([SEED, zlib.crc32(repr((R, T) + key).encode())])
            out[i] = p_score(mmd_logp(A, B, gamma, rng))
        elif channel in BASELINES:
            out[i] = p_score(ks_logp(A, B))
        else:
            out[i] = c2st_cv_blocked(A, B, CV_FOLDS)
    return out


def compute_signals_memo(channel, benchmark):
    todo = [o for o in range(len(ORDERS[benchmark]))
            if not (SIGNAL_DIR / channel / f"{benchmark}_{o:03d}.npz").exists()]
    if not todo:
        return
    layout, seen, jobs, total = {}, set(), [], 0
    for R, T in GRID[benchmark]:
        for o in todo:
            ends, keys = window_keys(benchmark, o, R, T, channel)
            layout[(o, R, T)] = (ends, keys)
            total += len(keys)
            new = [(e, k) for e, k in zip(ends, keys) if (R, T) + k not in seen]
            seen.update((R, T) + k for _, k in new)
            for c in range(0, len(new), MEMO_CHUNK):
                part = new[c:c + MEMO_CHUNK]
                jobs.append((benchmark, o, channel, R, T, np.array([e for e, _ in part]), [k for _, k in part]))
    print(f"{channel} {benchmark}: {len(todo)} streams, {total:,} windows, {len(seen):,} distinct, "
          f"{len(jobs)} jobs on {NJ} workers ...", flush=True)
    started, values = time.time(), {}
    with Pool(NJ) as pool:
        for i, (job, out) in enumerate(zip(jobs, pool.imap(window_job, jobs, chunksize=1))):
            values.update({(job[3], job[4]) + k: v for k, v in zip(job[6], out)})
            if (i + 1) % max(1, len(jobs) // 10) == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)}  {time.time() - started:.0f}s", flush=True)
    (SIGNAL_DIR / channel).mkdir(parents=True, exist_ok=True)
    for o in todo:
        n = len(stream_index(benchmark, o))
        out = {}
        for R, T in GRID[benchmark]:
            ends, keys = layout[(o, R, T)]
            score = np.full(n, 0.5, dtype=np.float32)
            v = np.repeat(np.array([values[(R, T) + k] for k in keys], np.float32), STEP)
            score[ends[0]:ends[0] + len(v)] = v[:n - ends[0]]
            out[f"{channel}|{R}|{T}"] = score
        out["seconds"] = np.array([time.time() - started])
        np.savez(SIGNAL_DIR / channel / f"{benchmark}_{o:03d}.npz", **out)


def compute_signals(channels, benchmarks):
    for key in benchmarks:
        load_extra(key)
        if "ssg4" in channels:
            fit_h3(key)
    for ch in [c for c in channels if memo_ok(c)]:
        for key in benchmarks:
            compute_signals_memo(ch, key)
    channels = [c for c in channels if not memo_ok(c)]
    if not channels:
        return
    jobs = [(k, o, ch) for ch in channels for k in benchmarks for o in range(len(ORDERS[k]))]
    print(f"{len(jobs)} stream jobs {channels} on {benchmarks}, {NJ} workers ...", flush=True)
    started = time.time()
    with Pool(NJ) as pool:
        done = 0
        for r in pool.imap_unordered(new_signal_job, jobs, chunksize=1):
            done += 1
            if done % max(1, len(jobs) // 20) == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)}  {time.time() - started:.0f}s  "
                      f"(last stream {float(r['seconds'][0]):.0f}s)", flush=True)


# ------------------------------------------------- series, detector input, sweep, selection
SERIES = {}
EXTRA_REFS = ()


def build_series(channels):
    """SERIES[(benchmark, order)][base] for every channel: the paper's c2st, the new channels'
    signals and the fusions (no refitting)."""
    for k in BENCHMARKS:
        for o in range(len(ORDERS[k])):
            s = {v: SIGNALS[(k, o)][v] for v in VARIANTS[k][1:]}
            for ch in [c for c in channels if c in NEW_CHANNELS]:
                with np.load(SIGNAL_DIR / ch / f"{k}_{o:03d}.npz") as z:
                    s.update({v: z[v] for v in z.files if v.startswith(ch + "|")})
            pairs = [f"{R}|{T}" for R, T in GRID[k]]
            for name, (rule, parts) in FUSED.items():
                if name not in channels:
                    continue
                if rule == "mean":
                    for p in pairs:
                        s[f"{name}|{p}"] = np.mean([s[f"{c}|{p}"] for c in parts], 0, dtype=np.float32)
                elif rule == "meanms":
                    s[f"{name}|ms"] = np.mean([s[f"{c}|{p}"] for c in parts for p in pairs], 0,
                                              dtype=np.float32)
                elif rule == "t2":
                    for p in pairs:
                        A = np.vstack([s[f"{c}|{p}"] for c in parts])
                        lo, hi = A.min(0), A.max(0)
                        for lam in LAMBDAS:
                            s[f"{name}|{p}|l{lam}"] = ((lam * lo + (100 - lam) * hi) / 100).astype(np.float32)
            SERIES[(k, o)] = s


def bases(benchmark, channel):
    src = "c2st" if channel == "c2stfg" else channel
    pairs = {f"{R}|{T}" for R, T in GRID[benchmark]}
    return sorted(v for v in SERIES[(benchmark, 0)]
                  if v.split("|")[0] == src and v.split("|", 1)[1] in pairs)


def p_variants(benchmark, channel, detector):
    """Variants a detector may use for a channel. Binary detectors of every channel but the
    paper's error and c2st read a flag 'base#f<level>'."""
    if channel == "error":
        return [] if detector == "THR" else ["error"]
    if channel == "c2st" and detector in BINARY_ONLY:
        return VARIANTS[benchmark][1:]
    if detector in BINARY_ONLY:
        return [f"{b}#f{int(round(100 * f))}" for b in bases(benchmark, channel) for f in FLAG_LEVELS]
    return bases(benchmark, channel)


def p_input(benchmark, order_index, variant, detector):
    if variant == "error" or (variant.startswith("c2st|") and "#f" not in variant and detector != "THR"):
        return detector_input(benchmark, order_index, variant, detector, "held")     # the paper's input
    base, _, flag = variant.partition("#f")
    series = SERIES[(benchmark, order_index)][base][WARMUP[benchmark]:].astype(np.float64)
    if detector in BINARY_ONLY:
        return (series >= int(flag) / 100.0).astype(np.int64), 1
    if detector == "KSWIN":
        return np.clip(np.round(series * (N_BINS - 1)), 0, N_BINS - 1).astype(np.int64), 1
    return series, 1


def p_sweep_job(job):
    benchmark, variant, detector = job
    delta_max, n0 = DELTA_MAX[benchmark], WARMUP[benchmark]
    configs = CONFIGS[("held", benchmark, detector)]
    out = np.zeros((len(configs), len(ORDERS[benchmark]), len(SWEEP_COLUMNS)), dtype=np.float32)
    inputs = []
    for o in range(len(ORDERS[benchmark])):
        values, scale = p_input(benchmark, o, variant, detector)
        b = SIGNALS[(benchmark, o)]["boundaries"] - n0
        inputs.append((values, scale, b[b >= 0]))
    for ci, config in enumerate(configs):
        for oi, (values, scale, b) in enumerate(inputs):
            r = score_alarms(run_det(detector, values, config, stream=oi) * scale, b, delta_max,
                             len(values) * scale)
            finite = np.isfinite(r["delay"])
            out[ci, oi] = (r["n_drifts"], r["n_caught"], float(r["delay"][finite].sum()),
                           int(finite.sum()), r["false_alarms"], r["exposed"])
    return out


def tuning_table(sweep, benchmark, channel, detector, fold):
    """Index (detector, variant, config) and tuning recall / delay / ARL0; detector ANY pools
    every detector of the channel."""
    rows = TUNING_ORDERS[(benchmark, fold)]
    dets = DETS if detector == "ANY" else [detector]
    aggs, index = [], []
    for det in dets:
        for v in p_variants(benchmark, channel, det):
            aggs.append(sweep[(benchmark, v, det)][:, rows, :].astype(np.float64).sum(axis=1))
            index += [(det, v, ci) for ci in range(len(CONFIGS[("held", benchmark, det)]))]
    if not aggs:
        return None
    drifts, caught, delay_sum, delay_n, fa, exposed = np.concatenate(aggs).T
    recall = caught / np.maximum(drifts, 1)
    delay = np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf)
    arl0 = np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf)
    return index, recall, delay, arl0


def p_choose(table, mode, target):
    """budget: choose_budget of the paper (tuning ARL0 in [A, 3A]; nearest to A, then fastest,
    then most sensitive). recall: choose_recall of the paper (tuning recall >= r; quietest,
    then fastest)."""
    if table is None:
        return None
    index, recall, delay, arl0 = table
    if mode == "budget":
        ok = np.flatnonzero((arl0 >= target) & (arl0 <= BAND_WIDTH * target))
        if not len(ok):
            return None
        return index[ok[np.lexsort((np.abs(arl0[ok] / target - 1.0), delay[ok], -recall[ok]))[0]]]
    ok = np.flatnonzero(recall >= target)
    if not len(ok):
        return None
    quiet = np.where(np.isfinite(arl0[ok]), arl0[ok], np.inf)
    return index[ok[np.lexsort((delay[ok], -quiet))[0]]]


def p_report_job(job):
    """report_job of the paper, held feed; per-stream rows of one held-out fold."""
    benchmark, detector, variant, config_index, fold = job
    config = CONFIGS[("held", benchmark, detector)][config_index]
    delta_max, n0 = DELTA_MAX[benchmark], WARMUP[benchmark]
    rng = np.random.default_rng(SEED + 991 + 13 * fold + config_index)
    per_stream = []
    for o in FOLDS[benchmark][fold]:
        values, scale = p_input(benchmark, o, variant, detector)
        b = SIGNALS[(benchmark, o)]["boundaries"] - n0
        b = b[b >= 0]
        n_scored = len(values) * scale
        alarms = run_det(detector, values, config, stream=o) * scale
        r = score_alarms(alarms, b, delta_max, n_scored)
        finite = np.isfinite(r["delay"])
        null_caught = 0
        if len(alarms):
            for shift in rng.integers(0, n_scored, N_ROTATIONS):
                null_caught += count_caught(rotate_alarms(alarms, int(shift), n_scored), b, delta_max)
        per_stream.append((o, r["n_drifts"], r["n_caught"], float(r["delay"][finite].sum()),
                           int(finite.sum()), r["n_alarms"], r["false_alarms"], r["exposed"],
                           null_caught / N_ROTATIONS))
    return np.array(per_stream, dtype=float).reshape(-1, 9)


def stream_bootstrap(stats, rng):
    """95% intervals over whole streams: recall, delay, false alarms per 1000 samples."""
    idx = rng.integers(0, len(stats), size=(N_BOOTSTRAP, len(stats)))
    r = stats[:, 2][idx].sum(1) / np.maximum(stats[:, 1][idx].sum(1), 1)
    dn = stats[:, 4][idx].sum(1)
    d = stats[:, 3][idx].sum(1) / np.where(dn > 0, dn, np.nan)
    fa = 1000.0 * stats[:, 6][idx].sum(1) / stats[:, 7][idx].sum(1)
    return (np.nanpercentile(r, [2.5, 97.5]), np.nanpercentile(d, [2.5, 97.5]),
            np.percentile(fa, [2.5, 97.5]))


def select_configs(channels):
    """Sweep every variant and configuration of `channels` and choose on the tuning folds. Returns
    {(benchmark, channel, detector, mode, target): one (detector, variant, config index) per fold}."""
    build_series(channels)
    jobs = sorted({(k, v, det) for k in BENCHMARKS for ch in channels for det in DETS
                   for v in p_variants(k, ch, det)})
    print(f"[sweep] {len(jobs)} variant x detector sweeps on {NJ} workers ...", flush=True)
    started = time.time()
    with Pool(NJ) as pool:
        sweep = dict(zip(jobs, pool.map(p_sweep_job, jobs, chunksize=4)))
    print(f"  {time.time() - started:.0f}s", flush=True)

    chosen = {}
    for k in BENCHMARKS:
        for ch in channels:
            for det in DETS + ["ANY"]:
                tables = [tuning_table(sweep, k, ch, det, f) for f in range(N_FOLDS)]
                for mode, targets in (("budget", ARL0_TARGETS), ("recall", RECALL_TARGETS)):
                    for target in targets:
                        picks = [p_choose(t, mode, target) for t in tables]
                        if all(p is not None for p in picks):
                            chosen[(k, ch, det, mode, target)] = picks
    return chosen


def chosen_table(chosen):
    """One row per cell and fold, so a cell can be rescored without the sweep."""
    return pd.DataFrame([{"benchmark": PRETTY[k], "channel": ch, "detector": det, "mode": mode, "target": target,
                          "fold": f, "pick detector": p[0], "variant": p[1], "config index": p[2],
                          "config": json.dumps(CONFIGS[("held", k, p[0])][p[2]], sort_keys=True)}
                         for (k, ch, det, mode, target), picks in chosen.items() for f, p in enumerate(picks)])


def evaluate(channels):
    channels = [c for c in ALL_CHANNELS if c in ("error", "c2st", "c2stfg") or c in channels]
    chosen = select_configs(channels)
    save_table(chosen_table(chosen), "chosen_configs")
    unique = sorted({(k,) + picks[f] + (f,) for (k, ch, det, mode, target), picks in chosen.items()
                     for f in range(N_FOLDS)})
    print(f"[report] {len(unique)} held-out fold runs ...", flush=True)
    with Pool(NJ) as pool:
        reports = dict(zip(unique, pool.map(p_report_job, unique, chunksize=4)))

    import zlib                   # one generator per benchmark: its intervals do not depend on which others run
    gens = {k: (np.random.default_rng([SEED + 4242, zlib.crc32(k.encode())]),
                np.random.default_rng([SEED + 4243, zlib.crc32(k.encode())])) for k in BENCHMARKS}
    rows, per_stream = [], {}
    for (k, ch, det, mode, target), picks in chosen.items():
        stats = np.vstack([reports[(k,) + picks[f] + (f,)] for f in range(N_FOLDS)])
        stats = stats[np.argsort(stats[:, 0], kind="stable")]          # stream order, for pairing
        per_stream[(k, ch, det, mode, target)] = stats
        drifts, caught = stats[:, 1].sum(), stats[:, 2].sum()
        fa, exposed = stats[:, 6].sum(), stats[:, 7].sum()
        (rlo, rhi), (dlo, dhi), (flo, fhi) = stream_bootstrap(stats, gens[k][0])
        rows.append({"benchmark": PRETTY[k], "channel": ch, "detector": det, "mode": mode,
                     "target": target, "streams": len(stats), "drifts": int(drifts),
                     "caught": int(caught), "recall": caught / drifts, "recall lo": rlo,
                     "recall hi": rhi, "skill": (caught - stats[:, 8].sum()) / drifts,
                     "mean delay": stats[:, 3].sum() / stats[:, 4].sum() if stats[:, 4].sum() else np.nan,
                     "false alarms": int(fa), "fa per 1000": 1000.0 * fa / exposed,
                     "fa lo": flo, "fa hi": fhi,
                     "detectors": " ".join(sorted({p[0] for p in picks})),
                     "variants": " ".join(sorted({p[1] for p in picks}))})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False)

    # paired against c2st and px on the same streams and detector (ANY: each its own choice)
    prow = []
    for (k, ch, det, mode, target), stats in per_stream.items():
        for ref in ("c2st", "c2stfg", "px", "uw") + tuple(BASELINES) + EXTRA_REFS:
            base = per_stream.get((k, ref, det, mode, target))
            if ch in (ref, "error") or base is None:
                continue
            assert np.array_equal(stats[:, :2], base[:, :2])
            idx = gens[k][1].integers(0, len(stats), size=(N_BOOTSTRAP, len(stats)))
            dr = (stats[:, 2][idx].sum(1) - base[:, 2][idx].sum(1)) / stats[:, 1][idx].sum(1)
            dfa = 1000.0 * (stats[:, 6][idx].sum(1) - base[:, 6][idx].sum(1)) / stats[:, 7][idx].sum(1)
            prow.append({"benchmark": PRETTY[k], "channel": ch, "vs": ref, "detector": det,
                         "mode": mode, "target": target,
                         "recall": stats[:, 2].sum() / stats[:, 1].sum(),
                         "ref recall": base[:, 2].sum() / base[:, 1].sum(),
                         "recall diff": (stats[:, 2].sum() - base[:, 2].sum()) / stats[:, 1].sum(),
                         "recall diff lo": np.percentile(dr, 2.5), "recall diff hi": np.percentile(dr, 97.5),
                         "fa per 1000": 1000.0 * stats[:, 6].sum() / stats[:, 7].sum(),
                         "ref fa per 1000": 1000.0 * base[:, 6].sum() / base[:, 7].sum(),
                         "fa diff": 1000.0 * (stats[:, 6].sum() - base[:, 6].sum()) / stats[:, 7].sum(),
                         "fa diff lo": np.percentile(dfa, 2.5), "fa diff hi": np.percentile(dfa, 97.5),
                         # two-sided bootstrap p-values from the same draws, for a multiplicity correction
                         "recall p": min(1.0, 2 * (1 + min((dr <= 0).sum(), (dr >= 0).sum())) / (N_BOOTSTRAP + 1)),
                         "fa p": min(1.0, 2 * (1 + min((dfa <= 0).sum(), (dfa >= 0).sum())) / (N_BOOTSTRAP + 1))})
    paired = pd.DataFrame(prow)
    paired.to_csv(OUT / "paired.csv", index=False)
    summarise(res, paired, channels)


def summarise(res, paired, channels):
    desc = [f"{PRETTY[k]} {len(DOMAINS[k])} domains, {len(ORDERS[k])} orders, segment {SEGMENT_LENGTH[k]}"
            for k in BENCHMARKS]
    lines = ["streams: PRE units removed; " + "; ".join(desc), ""]
    star = lambda lo, hi: "*" if lo > 0 else ("!" if hi < 0 else " ")
    for k in BENCHMARKS:
        sub = res[(res["benchmark"] == PRETTY[k]) & (res["detector"] == "ANY")]
        pr = paired[(paired["benchmark"] == PRETTY[k]) & (paired["detector"] == "ANY")] if len(paired) else paired
        for mode, targets, what in (("budget", ARL0_TARGETS, "recall at a fixed false-alarm budget"),
                                    ("recall", RECALL_TARGETS, "false alarms / 1000 samples at a fixed recall")):
            lines.append(f"== {PRETTY[k]}: {what}; detector, variant and configuration chosen on the "
                         f"tuning folds; * / ! = paired CI vs c2st above / below 0")
            lines.append("target  " + " ".join(f"{ch:>14s}" for ch in channels))
            for target in targets:
                cells = []
                for ch in channels:
                    s = sub[(sub["channel"] == ch) & (sub["mode"] == mode) & (sub["target"] == target)]
                    if s.empty:
                        cells.append(f"{'--':>14s}")
                        continue
                    s = s.iloc[0]
                    p = pr[(pr["channel"] == ch) & (pr["vs"] == "c2st") & (pr["mode"] == mode) &
                           (pr["target"] == target)] if len(pr) else pr
                    mk = " "
                    if len(p):
                        p = p.iloc[0]
                        mk = (star(p["recall diff lo"], p["recall diff hi"]) if mode == "budget"
                              else star(-p["fa diff hi"], -p["fa diff lo"]))
                    cell = (f"{s['recall']:.3f}{mk}" if mode == "budget"
                            else f"{s['fa per 1000']:.3f}/{s['recall']:.2f}{mk}")
                    cells.append(cell.rjust(14))
                lines.append(f"{target:>6}  " + " ".join(cells))
            lines.append("")
    if len(paired):
        lines.append("== paired vs c2st, same streams, per detector (ANY included): cells whose 95% CI "
                     "excludes 0 (budget: recall; recall mode: false alarms, lower = better)")
        g0 = paired[paired["vs"] == "c2st"]
        for (b, ch), g in g0.groupby(["benchmark", "channel"], sort=False):
            gb, gr = g[g["mode"] == "budget"], g[g["mode"] == "recall"]
            lines.append(f"  {b:16s} {ch:7s} budget cells {len(gb):3d} better {(gb['recall diff lo'] > 0).sum():3d} "
                         f"worse {(gb['recall diff hi'] < 0).sum():3d} | recall cells {len(gr):3d} "
                         f"fewer FA {(gr['fa diff hi'] < 0).sum():3d} more FA {(gr['fa diff lo'] > 0).sum():3d}")
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


def check():
    """The paper's signals recomputed here (no PRE removal) must equal the stored ones."""
    ref_dir = ROOT / "results" / "rq2" / "signals"
    bad, first = [], 0
    for k in BENCHMARKS:
        for o in range(CHECK_ORDERS):
            with np.load(ref_dir / f"{k}_{o:03d}.npz") as z:
                ref = {v: z[v] for v in z.files}
            mine = SIGNALS[(k, o)]
            for v in ref:
                if v == "causal":
                    continue
                a, b = ref[v], mine[v]
                if v.startswith("c2st|"):        # stored signals hold 0.5 on the first window's step
                    R, T = map(int, v.split("|")[1:])
                    first += int(not np.array_equal(a[R + T:R + T + STEP], b[R + T:R + T + STEP]))
                    a, b = np.delete(a, np.s_[R + T:R + T + STEP]), np.delete(b, np.s_[R + T:R + T + STEP])
                if not np.array_equal(a, b):
                    bad.append(f"{k} {o} {v}")
    print(f"check OK: recomputed paper signals identical to the stored ones at every position but the "
          f"first window's step ({first} series differ there, stored 0.5)" if not bad
          else f"CHECK MISMATCH: {bad[:10]}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if CMD == "signals":
        compute_signals(sys.argv[2].split(","), sys.argv[3:] or BENCHMARKS)
    elif CMD == "evaluate":
        have = [c for c in NEW_CHANNELS if (SIGNAL_DIR / c).is_dir()]
        channels = sys.argv[2].split(",") if len(sys.argv) > 2 else \
            have + [f for f, (_, parts) in FUSED.items() if set(parts) <= set(have)]
        evaluate(channels)
    elif CMD == "check":
        check()
    elif CMD == "smoke":
        compute_signals(NEW_CHANNELS, BENCHMARKS)
        evaluate(ALL_CHANNELS)
        print("smoke ok")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
