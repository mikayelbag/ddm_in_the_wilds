"""Builds ddm_in_the_wilds/notebooks/rq2.ipynb.

RQ2: the five RQ1 detectors reading a per-sample classifier two-sample test on a
CNN's last-layer activations, against the same detectors reading the error bit.

The C2ST compares the last T samples against the R samples before them (Lopez-Paz &
Oquab): fit a logistic regression on 80% of each side, score the held-out 20%, and
emit the held-out accuracy every STEP samples. Under no change that accuracy is
Binomial(n_test, 0.5)/n_test, which gives a reference-free threshold. (R, T) is swept
and chosen jointly with the detector configuration on the tuning folds.

The five detectors are compiled with numba and verified against the reference
implementations on synthetic streams before anything is run.

Outputs go to results/rq2/ and figures/rq2/.
"""
from pathlib import Path

import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# RQ2 — the same detectors, reading the CNN instead of the error bit
""")

md("## 1. Setup")

code(r'''
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools
import json
import math
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import binom, spearmanr, binomtest

warnings.filterwarnings("ignore")

_here = Path.cwd()
ROOT = Path(os.environ.get(
    "DDM_ROOT",
    next((p for p in (_here, *_here.parents) if (p / "cache").is_dir()), _here.parent)))
CACHE = ROOT / "cache"
RESULTS = ROOT / "results" / "rq2"
FIGURES = ROOT / "figures" / "rq2"
SIGNAL_CACHE = RESULTS / "signals"            # step-10 signals, every (R, T) in the grid
SIGNAL_CACHE_1 = RESULTS / "signals_step1"    # step-1 signals, one (R, T) per benchmark
for d in (RESULTS, FIGURES, SIGNAL_CACHE, SIGNAL_CACHE_1):
    d.mkdir(parents=True, exist_ok=True)

N_JOBS = os.cpu_count() or 1
SEED = 0
pd.set_option("display.width", 210)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
print(f"root  {ROOT.name}/\ncores {N_JOBS}")
WRITTEN = {"tables": [], "figures": []}

if os.environ.get("RQ2_SEED"):                   # robustness runs: orders, block sample, folds
    SEED = int(os.environ["RQ2_SEED"])
    RESULTS, FIGURES = RESULTS / f"seed{SEED}", FIGURES / f"seed{SEED}"
    SIGNAL_CACHE, SIGNAL_CACHE_1 = RESULTS / "signals", RESULTS / "signals_step1"
    for d in (RESULTS, FIGURES, SIGNAL_CACHE, SIGNAL_CACHE_1):
        d.mkdir(parents=True, exist_ok=True)


def save_table(frame, name):
    frame.to_csv(RESULTS / f"{name}.csv", index=False)
    WRITTEN["tables"].append(name)
    print(f"wrote results/rq2/{name}.csv  ({len(frame):,} rows)")
    return frame


def save_figure(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    WRITTEN["figures"].append(name)
    print(f"wrote figures/rq2/{name}.pdf")


GREY_TEXT = "#52514e"
DETECTOR_COLOUR = {"DDM": "#2a78d6", "EDDM": "#eb6834", "RDDM": "#2e8b57",
                   "ADWIN": "#7b52ab", "KSWIN": "#8c6d4f"}
CHANNEL_COLOUR = {"error": "#52514e", "c2st": "#b5442f"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": GREY_TEXT, "axes.linewidth": 0.7,
    "xtick.color": GREY_TEXT, "ytick.color": GREY_TEXT, "pdf.fonttype": 42,
})


def tidy(ax, grid_axis="y"):
    getattr(ax, f"{grid_axis}axis").grid(True, color=GREY_TEXT, alpha=0.18, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
''')

md(r"""
## 2. Data
""")

code(r'''
BENCHMARKS = ["camelyon17", "rxrx1", "terra", "civil", "iwildcam"]
PRETTY = {"camelyon17": "Camelyon17", "rxrx1": "RxRx1", "terra": "Terra Incognita",
          "civil": "CivilComments", "iwildcam": "iWildCam", "fmow": "fMoW"}
SAMPLES_PER_DOMAIN = {"camelyon17": 4000, "rxrx1": 400, "terra": 3900, "civil": 3900, "iwildcam": 3000,
                      "fmow": 3000}
EVALUATION_SPLITS = ["id_val", "id_test", "val", "test"]
SELECTION_SPLIT = {"terra": "id_val"}      # chose our Terra checkpoint, so it never reaches a stream


def stream_rows(benchmark, split):
    return np.isin(split, EVALUATION_SPLITS) & (split != SELECTION_SPLIT.get(benchmark, ""))


def choose_blocks(block_ids, cap, rng):
    unique = np.unique(block_ids)
    keep = np.zeros(len(block_ids), dtype=bool)
    total = 0
    for b in unique[rng.permutation(len(unique))]:
        member = block_ids == b
        size = int(member.sum())
        if total + size > cap:
            continue
        keep |= member
        total += size
        if total == cap:
            break
    return keep


def load_benchmark(benchmark):
    with np.load(CACHE / f"{benchmark}_cache.npz", allow_pickle=True) as z:
        cache = {k: z[k] for k in z.files}
    with np.load(CACHE / f"{benchmark}_feat.npz", allow_pickle=True) as z:
        feat = {k: z[k] for k in z.files}
    assert np.array_equal(cache["row"], feat["row"]), "features are not row-aligned"
    keep = stream_rows(benchmark, cache["split"])
    error = (cache["pred"] != cache["y"]).astype(np.int8)[keep]
    domain = cache["domain"].astype(str)[keep]
    block = cache["unit"].astype(str)[keep]
    row = cache["row"][keep]
    activation = feat["rn50"][keep].astype(np.float32)
    cap = SAMPLES_PER_DOMAIN[benchmark]
    rng = np.random.default_rng(SEED)
    errors, acts = {}, {}
    for label in sorted(np.unique(domain)):
        inside = np.flatnonzero(domain == label)
        inside = inside[np.lexsort((row[inside], block[inside]))]
        if len(inside) > cap:
            inside = inside[choose_blocks(block[inside], cap, rng)]
        errors[label] = np.ascontiguousarray(error[inside])
        acts[label] = np.ascontiguousarray(activation[inside])
    return errors, acts


ERRORS, ACTS = {}, {}
for key in BENCHMARKS:
    ERRORS[key], ACTS[key] = load_benchmark(key)
DOMAINS = {k: sorted(ERRORS[k]) for k in BENCHMARKS}
SEGMENT_LENGTH = {k: int(min(len(v) for v in ERRORS[k].values())) for k in BENCHMARKS}
MAX_DETECTION_WINDOW = 500
DELTA_MAX = {k: int(min(SEGMENT_LENGTH[k] // 2, MAX_DETECTION_WINDOW)) for k in BENCHMARKS}

INVENTORY = save_table(pd.DataFrame([{
    "benchmark": PRETTY[k], "domains": len(DOMAINS[k]), "segment": SEGMENT_LENGTH[k],
    "delta_max": DELTA_MAX[k], "dimensions": ACTS[k][DOMAINS[k][0]].shape[1],
    "samples": sum(len(v) for v in ERRORS[k].values()),
    "error rate": float(np.mean(np.concatenate([ERRORS[k][d] for d in DOMAINS[k]]))),
} for k in BENCHMARKS]), "inventory")
INVENTORY
''')

md(r"""
## 3. The five detectors, compiled
""")

code(r'''
INF = 1e300


@njit
def ddm_run(x, drift_level, min_instances):
    """Gama et al. 2004, with an external reset after each alarm."""
    n = 0; p = 0.0; p_min = INF; s_min = INF
    out = np.empty(len(x), np.int64); k = 0
    for t in range(len(x)):
        n += 1
        p += (x[t] - p) / n
        q = p * (1.0 - p)
        s = math.sqrt(q / n) if q > 0.0 else 0.0
        if n < min_instances:
            continue
        if p + s < p_min + s_min:
            p_min = p; s_min = s
        if p + s >= p_min + drift_level * s_min:
            out[k] = t; k += 1
            n = 0; p = 0.0; p_min = INF; s_min = INF
    return out[:k]


@njit
def eddm_run(x, drift_level, min_errors):
    """Baena-Garcia et al. 2006, with an external reset after each alarm."""
    n = 0; n_err = 0; last = -1; mean = 0.0; m2 = 0.0; max_score = 0.0
    out = np.empty(len(x), np.int64); k = 0
    for t in range(len(x)):
        n += 1
        if x[t] == 0:
            continue
        n_err += 1
        if last < 0:
            last = n
            continue
        gap = n - last
        last = n
        kk = n_err - 1
        delta = gap - mean
        mean += delta / kk
        m2 += delta * (gap - mean)
        std = math.sqrt(m2 / kk) if kk > 1 else 0.0
        score = mean + 2.0 * std
        if score > max_score:
            max_score = score
        if n_err < min_errors or max_score == 0.0:
            continue
        if score / max_score < drift_level:
            out[k] = t; k += 1
            n = 0; n_err = 0; last = -1; mean = 0.0; m2 = 0.0; max_score = 0.0
    return out[:k]


@njit
def rddm_run(x, drift_level, warn_level, min_instances, max_concept, min_concept, warn_limit):
    """Barros et al. 2017, Algorithm 1. `buf` is a ring of the last min_concept bits; a warm
    restart replays it into a cleared reference."""
    buf = np.empty(min_concept, np.int64); blen = 0; bhead = 0
    n = 1; p = 1.0; s = 0.0; p_min = INF; s_min = INF; ps_min = INF
    n_warn = 0; n_in = 0; pending = False
    out = np.empty(len(x), np.int64); k = 0
    for t in range(len(x)):
        if pending:
            n = 1; p = 1.0; s = 0.0; p_min = INF; s_min = INF; ps_min = INF; n_in = 0
            for j in range(blen):
                v = buf[(bhead - blen + j) % min_concept]
                p += (v - p) / n
                q = p * (1.0 - p)
                s = math.sqrt(q / n) if q > 0.0 else 0.0
                n += 1; n_in += 1
                if n_in >= min_instances and p + s < ps_min:
                    p_min = p; s_min = s; ps_min = p + s
            n_in = 0; n_warn = 0; pending = False
        v = x[t]
        buf[bhead] = v; bhead = (bhead + 1) % min_concept
        if blen < min_concept:
            blen += 1
        p += (v - p) / n
        q = p * (1.0 - p)
        s = math.sqrt(q / n) if q > 0.0 else 0.0
        n += 1; n_in += 1
        if n_in >= min_instances and p + s < ps_min:
            p_min = p; s_min = s; ps_min = p + s
        drift = False; in_warning = False
        if p + s > p_min + drift_level * s_min:
            drift = True
            if n_warn == 0:
                buf[0] = v; blen = 1; bhead = 1
        elif p + s > p_min + warn_level * s_min:
            if n_warn >= warn_limit:
                drift = True
                buf[0] = v; blen = 1; bhead = 1
            else:
                in_warning = True; n_warn += 1
        else:
            n_warn = 0
        if drift:
            out[k] = t; k += 1
            pending = True
        elif n_in >= max_concept and not in_warning:
            pending = True
    return out[:k]


ADWIN_ROWS = 64


@njit
def adwin_run(x, delta, max_buckets, min_window, clock, phase=0):
    """Bifet and Gavalda 2007 (ADWIN2) with MOA's bound and clock. Row r holds buckets of
    2**r samples, slot 0 the oldest; each bucket carries sum, sum of squares and count.
    `phase` is how far through its first clock period the detector starts."""
    slots = max_buckets + 1
    bsum = np.zeros((ADWIN_ROWS, slots)); bsq = np.zeros((ADWIN_ROWS, slots))
    bcnt = np.zeros((ADWIN_ROWS, slots), np.int64); rlen = np.zeros(ADWIN_ROWS, np.int64)
    nrows = 0; total = 0.0; total_sq = 0.0; n = 0; since = phase
    out = np.empty(len(x), np.int64); k = 0
    for t in range(len(x)):
        v = x[t]
        n += 1; total += v; total_sq += v * v
        if nrows == 0:
            nrows = 1
        bsum[0, rlen[0]] = v; bsq[0, rlen[0]] = v * v; bcnt[0, rlen[0]] = 1; rlen[0] += 1
        i = 0
        while i < nrows:
            if rlen[i] > max_buckets:
                a_s = bsum[i, 0] + bsum[i, 1]; a_q = bsq[i, 0] + bsq[i, 1]
                a_c = bcnt[i, 0] + bcnt[i, 1]
                for j in range(2, rlen[i]):
                    bsum[i, j - 2] = bsum[i, j]; bsq[i, j - 2] = bsq[i, j]
                    bcnt[i, j - 2] = bcnt[i, j]
                rlen[i] -= 2
                if i + 1 == nrows:
                    nrows += 1
                bsum[i + 1, rlen[i + 1]] = a_s; bsq[i + 1, rlen[i + 1]] = a_q
                bcnt[i + 1, rlen[i + 1]] = a_c; rlen[i + 1] += 1
            i += 1
        since += 1
        if since < clock:
            continue
        since = 0
        detected = False
        while True:
            if n < 2 * min_window:
                break
            dd = math.log(2.0 * math.log(n) / delta) if n > 2 else 1.0
            mean = total / n
            variance = total_sq / n - mean * mean
            if variance < 0.0:
                variance = 0.0
            n_old = 0; total_old = 0.0; shrinking = False
            for row in range(nrows - 1, -1, -1):
                for j in range(rlen[row]):
                    n_old += bcnt[row, j]; total_old += bsum[row, j]
                    n_new = n - n_old
                    if n_old < min_window or n_new < min_window:
                        continue
                    m = 1.0 / (1.0 / n_old + 1.0 / n_new)
                    eps = math.sqrt(2.0 / m * variance * dd) + 2.0 / (3.0 * m) * dd
                    if abs(total_old / n_old - (total - total_old) / n_new) > eps:
                        detected = True; shrinking = True
                        for r in range(nrows - 1, -1, -1):
                            if rlen[r] > 0:
                                total -= bsum[r, 0]; total_sq -= bsq[r, 0]; n -= bcnt[r, 0]
                                for jj in range(1, rlen[r]):
                                    bsum[r, jj - 1] = bsum[r, jj]; bsq[r, jj - 1] = bsq[r, jj]
                                    bcnt[r, jj - 1] = bcnt[r, jj]
                                rlen[r] -= 1
                                while nrows > 0 and rlen[nrows - 1] == 0:
                                    nrows -= 1
                                break
                        break
                if shrinking:
                    break
            if not shrinking:
                break
        if detected:
            out[k] = t; k += 1
    return out[:k]


N_BINS = 64


@njit
def ks_pvalue(d, n1, n2):
    ne = math.sqrt(n1 * n2 / (n1 + n2))
    lam = (ne + 0.12 + 0.11 / ne) * d
    if lam < 1e-12:
        return 1.0
    total = 0.0; sign = 1.0
    for kk in range(1, 101):
        term = math.exp(-2.0 * kk * kk * lam * lam)
        total += sign * term
        sign = -sign
        if term < 1e-12:
            break
    p = 2.0 * total
    if p < 0.0:
        p = 0.0
    if p > 1.0:
        p = 1.0
    return p


@njit
def kswin_run(x, alpha, window_size, stat_size, sample_index):
    """Raab et al. 2020 on integer bin indices. `sample_index` supplies the random positions
    drawn from the older part of the window, one row per test."""
    buffer = np.zeros(window_size, np.int64); filled = 0; head = 0; tests = 0
    c1 = np.zeros(N_BINS); c2 = np.zeros(N_BINS)
    out = np.empty(len(x), np.int64); k = 0
    for t in range(len(x)):
        buffer[head] = x[t]; head = (head + 1) % window_size
        if filled < window_size:
            filled += 1
        if filled < window_size:
            continue
        for b in range(N_BINS):
            c1[b] = 0.0; c2[b] = 0.0
        for j in range(stat_size):
            c1[buffer[(head - stat_size + j) % window_size]] += 1.0
        for j in range(stat_size):
            pick = sample_index[tests % sample_index.shape[0], j]
            c2[buffer[(head + pick) % window_size]] += 1.0
        tests += 1
        acc1 = 0.0; acc2 = 0.0; d = 0.0
        for b in range(N_BINS):
            acc1 += c1[b]; acc2 += c2[b]
            diff = abs(acc1 - acc2) / stat_size
            if diff > d:
                d = diff
        if d > 0.1 and ks_pvalue(d, stat_size, stat_size) <= alpha:
            out[k] = t; k += 1
            recent = np.empty(stat_size, np.int64)
            for j in range(stat_size):
                recent[j] = buffer[(head - stat_size + j) % window_size]
            for j in range(window_size):
                buffer[j] = 0
            for j in range(stat_size):
                buffer[j] = recent[j]
            filled = stat_size; head = stat_size
    return out[:k]


def kswin_samples(window_size, stat_size, n_tests, seed):
    """KSWIN's random draws, precomputed from the generator the reference class uses."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, window_size - stat_size, size=(n_tests, stat_size))


DETECTORS = ["DDM", "EDDM", "RDDM", "ADWIN", "KSWIN"]
BINARY_ONLY = {"DDM", "EDDM", "RDDM"}


# ADWIN tests every `clock` samples. Domains are of nearly equal length, so a clock that starts at
# the same point on every stream can sit just after every boundary by arithmetic alone. Each stream
# therefore starts the clock at its own random phase.
PHASE = np.random.default_rng(SEED + 7717).random(100_000)


def run_detector(detector, values, config, seed=SEED, stream=0):
    """Alarm indices of one detector configuration on one stream."""
    if detector == "DDM":
        return ddm_run(values, config["drift_level"], config["min_instances"])
    if detector == "EDDM":
        return eddm_run(values, config["drift_level"], config["min_errors"])
    if detector == "RDDM":
        return rddm_run(values, config["drift_level"], config["warn_level"],
                        config["min_instances"], config["max_concept"],
                        config["min_concept"], config["warn_limit"])
    if detector == "ADWIN":
        return adwin_run(values, config["delta"], 5, config["min_window"], config["clock"],
                         int(PHASE[stream] * config["clock"]))
    if detector == "KSWIN":
        draws = kswin_samples(config["window_size"], config["stat_size"], 4096, seed)
        return kswin_run(values, config["alpha"], config["window_size"],
                         config["stat_size"], draws)
    raise ValueError(detector)


# compile once in the parent so forked workers inherit the machine code
_bits = (np.random.default_rng(0).random(3000) < 0.3).astype(np.int64)
_real = np.random.default_rng(0).random(3000)
started = time.time()
ddm_run(_bits, 3.0, 30); eddm_run(_bits, 0.9, 30)
rddm_run(_bits, 2.258, 1.773, 129, 2000, 350, 70)
adwin_run(_real, 0.002, 5, 10, 32, 0)
kswin_run(_bits, 0.005, 100, 30, kswin_samples(100, 30, 64, 0))
print(f"compiled five detectors in {time.time() - started:.1f}s")
''')

md(r"""
### 3.1 Check: the compiled detectors reproduce the reference implementations
""")

code(r'''
from collections import deque


class RefDDM:
    def __init__(s, drift_level=3.0, min_instances=30):
        s.dl, s.mi = drift_level, min_instances; s.reset()
    def reset(s):
        s.n, s.p, s.pm, s.sm = 0, 0.0, np.inf, np.inf
    def update(s, v):
        s.n += 1; s.p += (v - s.p) / s.n
        sd = math.sqrt(max(s.p * (1 - s.p), 0.0) / s.n)
        if s.n < s.mi: return False
        if s.p + sd < s.pm + s.sm: s.pm, s.sm = s.p, sd
        return s.p + sd >= s.pm + s.dl * s.sm


class RefEDDM:
    def __init__(s, drift_level=0.9, min_errors=30):
        s.dl, s.me = drift_level, min_errors; s.reset()
    def reset(s):
        s.n = s.ne = 0; s.last = None; s.mean = s.m2 = s.mx = 0.0
    def update(s, v):
        s.n += 1
        if not v: return False
        s.ne += 1
        if s.last is None: s.last = s.n; return False
        gap = s.n - s.last; s.last = s.n; k = s.ne - 1
        d = gap - s.mean; s.mean += d / k; s.m2 += d * (gap - s.mean)
        std = math.sqrt(s.m2 / k) if k > 1 else 0.0
        sc = s.mean + 2 * std; s.mx = max(s.mx, sc)
        if s.ne < s.me or s.mx == 0.0: return False
        return sc / s.mx < s.dl


class RefRDDM:
    def __init__(s, drift_level, warn_level, min_instances, max_concept, min_concept, warn_limit):
        s.dl, s.wl, s.mi, s.mc, s.mnc, s.wlim = (drift_level, warn_level, min_instances,
                                                   max_concept, min_concept, warn_limit)
        s.stored = deque(maxlen=min_concept); s.pending = False; s._clear()
    def _clear(s):
        s.n, s.p, s.s = 1, 1.0, 0.0; s.pm = s.sm = s.psm = np.inf; s.nw = s.nin = 0
    def _absorb(s, v):
        s.p += (v - s.p) / s.n; s.s = math.sqrt(max(s.p * (1 - s.p), 0.0) / s.n)
        s.n += 1; s.nin += 1
        if s.nin >= s.mi and s.p + s.s < s.psm: s.pm, s.sm, s.psm = s.p, s.s, s.p + s.s
    def reset(s):
        kept = list(s.stored); s._clear()
        for e in kept: s._absorb(e)
        s.nin = s.nw = 0; s.pending = False
    def update(s, v):
        if s.pending: s.reset()
        v = int(v); s.stored.append(v); s._absorb(v)
        drift = False; inw = False
        if s.p + s.s > s.pm + s.dl * s.sm:
            s.pending = True; drift = True
            if s.nw == 0: s.stored = deque([v], maxlen=s.mnc)
        elif s.p + s.s > s.pm + s.wl * s.sm:
            if s.nw >= s.wlim: s.pending = True; drift = True; s.stored = deque([v], maxlen=s.mnc)
            else: inw = True; s.nw += 1
        else: s.nw = 0
        if s.nin >= s.mc and not inw: s.pending = True
        return drift


class RefADWIN:
    def __init__(s, delta, max_buckets, min_window, clock):
        s.delta, s.mb, s.mw, s.clock = delta, max_buckets, min_window, clock
        s.b = []; s.total = s.tsq = 0.0; s.n = s.since = 0
    def _compress(s):
        i = 0
        while i < len(s.b):
            if len(s.b[i]) > s.mb:
                a, c = s.b[i].pop(0), s.b[i].pop(0)
                if i + 1 == len(s.b): s.b.append([])
                s.b[i + 1].append([a[0] + c[0], a[1] + c[1], a[2] + c[2]])
            i += 1
    def _drop(s):
        for i in range(len(s.b) - 1, -1, -1):
            if s.b[i]:
                t, q, c = s.b[i].pop(0); s.total -= t; s.tsq -= q; s.n -= c
                while s.b and not s.b[-1]: s.b.pop()
                return
    def _shrink(s):
        det = False
        while True:
            if s.n < 2 * s.mw: return det
            dd = math.log(2 * math.log(s.n) / s.delta) if s.n > 2 else 1.0
            mean = s.total / s.n; var = max(s.tsq / s.n - mean * mean, 0.0)
            no, to, shr = 0, 0.0, False
            for row in range(len(s.b) - 1, -1, -1):
                for bk in s.b[row]:
                    no += bk[2]; to += bk[0]; nn = s.n - no
                    if no < s.mw or nn < s.mw: continue
                    m = 1 / (1 / no + 1 / nn)
                    eps = math.sqrt(2 / m * var * dd) + 2 / (3 * m) * dd
                    if abs(to / no - (s.total - to) / nn) > eps:
                        det = shr = True; s._drop(); break
                if shr: break
            if not shr: return det
    def update(s, v):
        v = float(v); s.n += 1; s.total += v; s.tsq += v * v
        if not s.b: s.b.append([])
        s.b[0].append([v, v * v, 1]); s._compress(); s.since += 1
        if s.since < s.clock: return False
        s.since = 0
        return s._shrink()


class RefKSWIN:
    def __init__(s, alpha, window_size, stat_size, draws):
        s.a, s.w, s.st, s.draws, s.tests = alpha, window_size, stat_size, draws, 0
        s.buf = np.zeros(window_size, np.int64); s.filled = s.head = 0
    def _window(s):
        return s.buf[:s.filled] if s.filled < s.w else np.concatenate((s.buf[s.head:], s.buf[:s.head]))
    def update(s, v):
        s.buf[s.head] = int(v); s.head = (s.head + 1) % s.w; s.filled = min(s.filled + 1, s.w)
        if s.filled < s.w: return False
        win = s._window(); recent = win[-s.st:]; older = win[:-s.st]
        sample = older[s.draws[s.tests % len(s.draws)]]; s.tests += 1
        c1 = np.cumsum(np.bincount(recent, minlength=N_BINS)) / s.st
        c2 = np.cumsum(np.bincount(sample, minlength=N_BINS)) / s.st
        d = float(np.max(np.abs(c1 - c2)))
        if d > 0.1 and ks_pvalue(d, s.st, s.st) <= s.a:
            s.buf[:] = 0; s.buf[:s.st] = recent; s.filled = s.head = s.st
            return True
        return False


def ref_alarms(det, values, external_reset):
    out = []
    for t, v in enumerate(values):
        if det.update(v):
            out.append(t)
            if external_reset:
                det.reset()
    return np.array(out, np.int64)


rng = np.random.default_rng(11)
bits = (rng.random(8000) < np.repeat([0.1, 0.4, 0.2, 0.5], 2000)).astype(np.int64)
real = np.clip(np.repeat([0.5, 0.8, 0.5, 0.9], 2000) + rng.normal(0, 0.15, 8000), 0, 1)
bins = np.clip((real * 63).round().astype(np.int64), 0, 63)
checks = 0
for dl, mi in [(3.0, 30), (1.5, 100), (6.0, 300)]:
    assert np.array_equal(ddm_run(bits, dl, mi), ref_alarms(RefDDM(dl, mi), bits, True)); checks += 1
for dl, me in [(0.9, 30), (0.5, 100), (0.99, 30)]:
    assert np.array_equal(eddm_run(bits, dl, me), ref_alarms(RefEDDM(dl, me), bits, True)); checks += 1
for dl, mc in [(2.258, 2000), (1.5, 500), (5.0, 8000)]:
    args = (dl, dl * 1.773 / 2.258, 129, mc, max(129, int(mc * 7000 / 40000)),
            max(30, int(mc * 1400 / 40000)))
    assert np.array_equal(rddm_run(bits, *args), ref_alarms(RefRDDM(*args), bits, True)); checks += 1
for delta, mw, clock in [(0.002, 10, 32), (0.9, 32, 8), (1e-6, 100, 128)]:
    for stream in (bits.astype(np.float64), real):
        assert np.array_equal(adwin_run(stream, delta, 5, mw, clock),
                              ref_alarms(RefADWIN(delta, 5, mw, clock), stream, False)); checks += 1
for alpha, w, st in [(0.005, 100, 30), (0.05, 200, 60), (1e-4, 100, 50)]:
    for stream in (bits, bins):
        draws = kswin_samples(w, st, 4096, 0)
        assert np.array_equal(kswin_run(stream, alpha, w, st, draws),
                              ref_alarms(RefKSWIN(alpha, w, st, draws), stream, False)); checks += 1
print(f"{checks} configurations, five detectors, binary and continuous streams: "
      f"compiled alarms identical to the reference classes")

t0 = time.time(); ref_alarms(RefADWIN(0.002, 5, 10, 32), real, False); ref_t = time.time() - t0
t0 = time.time(); adwin_run(real, 0.002, 5, 10, 32); nb_t = time.time() - t0
print(f"ADWIN on 8,000 samples: reference {ref_t * 1000:.0f} ms, compiled {nb_t * 1000:.2f} ms, "
      f"{ref_t / nb_t:.0f}x")
''')

md(r"""
## 4. Streams and folds
""")

code(r'''
N_SAMPLED_ORDERS = 120
N_FOLDS = 4
ORDERS, EXHAUSTIVE, FOLDS = {}, {}, {}
for key in BENCHMARKS:
    domains = DOMAINS[key]
    if math.factorial(len(domains)) <= N_SAMPLED_ORDERS:
        ORDERS[key] = [list(p) for p in itertools.permutations(domains)]; EXHAUSTIVE[key] = True
    else:
        rng = np.random.default_rng(SEED)
        ORDERS[key] = [list(rng.permutation(domains)) for _ in range(N_SAMPLED_ORDERS)]
        EXHAUSTIVE[key] = False
    shuffled = np.random.default_rng(SEED + 1).permutation(len(ORDERS[key]))
    FOLDS[key] = [sorted(shuffled[k::N_FOLDS].tolist()) for k in range(N_FOLDS)]
TUNING_ORDERS = {(key, f): [o for k in range(N_FOLDS) if k != f for o in FOLDS[key][k]]
                 for key in BENCHMARKS for f in range(N_FOLDS)}


def build_stream(benchmark, order_index):
    order = ORDERS[benchmark][order_index]
    errors = np.concatenate([ERRORS[benchmark][d] for d in order])
    acts = np.concatenate([ACTS[benchmark][d] for d in order])
    boundaries = np.cumsum([len(ERRORS[benchmark][d]) for d in order])[:-1]
    return errors, acts, boundaries


def transition_sizes(benchmark, order):
    return np.abs(np.diff([float(ERRORS[benchmark][d].mean()) for d in order]))


for key in BENCHMARKS:
    print(f"{PRETTY[key]:16s} {len(ORDERS[key]):4d} orders "
          f"({'exhaustive' if EXHAUSTIVE[key] else 'sampled'}), "
          f"{len(DOMAINS[key]) - 1} drifts per stream")
''')

md(r"""
## 5. The signal: a two-window classifier two-sample test
### 5.1 The feasible `(R, T)` grid
""")

code(r'''
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
import zlib

PCA_VARIANCE = 0.95
TEST_FRACTION = 0.2
STEP = 10
T_VALUES = [50, 100, 200]
R_RATIOS = [1, 2, 4]


def feasible_pairs(benchmark):
    pairs = []
    for T in T_VALUES:
        if T > DELTA_MAX[benchmark] // 2:
            continue
        for ratio in R_RATIOS:
            R = T * ratio
            if R + T <= SEGMENT_LENGTH[benchmark]:
                pairs.append((R, T))
    return pairs


GRID = {k: feasible_pairs(k) for k in BENCHMARKS}
WARMUP = {k: max(R + T for R, T in GRID[k]) for k in BENCHMARKS}
rows = []
for key in BENCHMARKS:
    for R, T in GRID[key]:
        n_test = 2 * int(round(T * TEST_FRACTION))
        crit = int(binom.isf(0.05, n_test, 0.5)) + 1
        rows.append({"benchmark": PRETTY[key], "R": R, "T": T, "held-out samples": n_test,
                     "accuracy to reject at 5%": crit / n_test, "score values": n_test + 1})
GRID_TABLE = save_table(pd.DataFrame(rows), "window_grid")
print(GRID_TABLE.to_string(index=False))
print("\nwarm-up excluded from scoring on every channel:", WARMUP)


def fit_logistic(X, y, weight=None, max_iter=50, tol=1e-7):
    """L2-penalised logistic regression, C = 1, free intercept, by damped Newton steps: the
    objective of sklearn's LogisticRegression, solved to convergence without its per-call overhead
    (lbfgs stops at 200 iterations on some windows). Works on the Gram matrix when the rows are
    fewer than the columns. Returns (coefficients, intercept)."""
    n, d = X.shape
    c = np.ones(n) if weight is None else weight
    if d < n:
        A = np.hstack([X, np.ones((n, 1))])
        reg = np.r_[np.ones(d), 1e-10]
        beta = np.zeros(d + 1); f = np.zeros(n)
        J = c.sum() * math.log(2.0)
        for _ in range(max_iter):
            p = expit(f)
            H = (A.T * (c * p * (1.0 - p))) @ A
            H[np.diag_indices(d + 1)] += reg
            step = cho_solve(cho_factor(H, lower=True, check_finite=False),
                             A.T @ (c * (y - p)) - reg * beta, check_finite=False)
            t = 1.0
            while True:
                b2 = beta + t * step; f2 = A @ b2
                J2 = c @ (np.logaddexp(0.0, f2) - y * f2) + 0.5 * (reg * b2) @ b2
                if J2 <= J or t < 1e-3:
                    break
                t *= 0.5
            done = J - J2 < tol * max(1.0, abs(J))
            beta, f, J = b2, f2, J2
            if done:
                break
        return beta[:d], beta[d]
    K = X @ X.T
    a = np.zeros(n); b = 0.0; f = np.zeros(n)
    J = c.sum() * math.log(2.0)
    for _ in range(max_iter):
        p = expit(f)
        q = np.maximum(p * (1.0 - p), 1e-10)
        s = np.sqrt(c * q)
        M = (s[:, None] * K) * s[None, :]
        M[np.diag_indices(n)] += 1.0
        fac = cho_factor(M, lower=True, overwrite_a=True, check_finite=False)
        u = s * cho_solve(fac, s * (f + (y - p) / q), check_finite=False)
        v = s * cho_solve(fac, s, check_finite=False)
        b_new = u.sum() / v.sum()
        a_new = u - b_new * v
        t = 1.0
        while True:
            a2 = a + t * (a_new - a); b2 = b + t * (b_new - b)
            Ka = K @ a2; f2 = Ka + b2
            J2 = c @ (np.logaddexp(0.0, f2) - y * f2) + 0.5 * a2 @ Ka
            if J2 <= J or t < 1e-3:
                break
            t *= 0.5
        done = J - J2 < tol * max(1.0, abs(J))
        a, b, f, J = a2, b2, f2, J2
        if done:
            break
    return X.T @ a, b


def c2st_stream(z, R, T, step=STEP, seed=SEED, keys=None, memo=None):
    """Held-out accuracy of a two-window C2ST. The last fifth of each window is held out, so no
    test vector has a temporal neighbour in the fit set except across the one seam. When R > T the
    older part of the reference is thinned at random to the size of the current window's fit part.
    The value computed from the window ending at `end` is assigned to samples [end, end + step): no
    sample carries a score that used anything after it. 0.5 before the first value.

    With `keys` and `memo`, a window whose samples another stream has already scored is copied from
    `memo`, and the thinning is drawn from a generator fixed by the window, so a window has one score
    wherever it occurs."""
    n = len(z)
    score = np.full(n, 0.5, dtype=np.float32)
    n_hold = int(round(T * TEST_FRACTION))
    n_fit = T - n_hold
    fit_y = np.r_[np.zeros(n_fit), np.ones(n_fit)]
    rng = np.random.default_rng(seed)
    for i, end in enumerate(range(R + T, n + 1, step)):
        if memo is not None:
            hit = memo.get(keys[i])
            if hit is not None:
                score[end:min(end + step, n)] = hit
                continue
            rng = np.random.default_rng([seed, zlib.crc32(repr((R, T) + keys[i]).encode())])
        cur = z[end - T:end].astype(np.float64)
        ref = z[end - T - R:end - T].astype(np.float64)
        ref_fit, ref_test = ref[:R - n_hold], ref[R - n_hold:]
        if R > T:
            ref_fit = ref_fit[rng.choice(R - n_hold, n_fit, replace=False)]
        w, b = fit_logistic(np.vstack([ref_fit, cur[:n_fit]]), fit_y)
        correct = (ref_test @ w + b <= 0).sum() + (cur[n_fit:] @ w + b > 0).sum()
        score[end:min(end + step, n)] = correct / (2 * n_hold)
        if memo is not None:
            memo[keys[i]] = correct / (2 * n_hold)
    return score
''')

md(r"""
### 5.2 One stream, all pairs
""")

code(r'''
_key = "camelyon17"
_errors, _acts, _boundaries = build_stream(_key, 0)
_n0 = WARMUP[_key]
_sc = StandardScaler().fit(_acts[:_n0])
_pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED).fit(
    _sc.transform(_acts[:_n0]))
_z = _pca.transform(_sc.transform(_acts)).astype(np.float32)
print(f"PCA fitted on the first {_n0} samples: {_pca.n_components_} components")

fig, axes = plt.subplots(len(GRID[_key]) + 1, 1, figsize=(9.2, 1.05 * (len(GRID[_key]) + 1)),
                         sharex=True)
axes[0].plot(np.convolve(_errors.astype(float), np.ones(100) / 100, mode="same"), lw=0.9,
             color=CHANNEL_COLOUR["error"])
axes[0].set_ylabel("error", fontsize=7)
for ax, (R, T) in zip(axes[1:], GRID[_key]):
    t0 = time.time()
    s = c2st_stream(_z, R, T)
    ax.plot(s, lw=0.7, color=CHANNEL_COLOUR["c2st"])
    ax.axhline(0.5, color=GREY_TEXT, lw=0.5, ls=(0, (3, 3)))
    ax.set_ylabel(f"R={R}\nT={T}", fontsize=7)
    ax.set_ylim(0.3, 1.02)
    print(f"  R={R:3d} T={T:3d}: {time.time() - t0:5.1f}s per stream")
for ax in axes:
    for b in _boundaries:
        ax.axvline(b, color=GREY_TEXT, lw=0.7, ls=(0, (3, 3)))
    tidy(ax)
axes[-1].set_xlabel("sample index (dashed = domain change)")
save_figure(fig, "channel_traces")
plt.close(fig)
''')

md(r"""
## 6. Precomputing the signal
""")

code(r'''
def signal_job(job):
    benchmark, order_index = job
    path = SIGNAL_CACHE / f"{benchmark}_{order_index:03d}.npz"
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    assert "holdout" in out, f"{path.name} predates the contiguous hold-out; delete the cache"
    return out


def pair_keys(benchmark, order, R, T, step):
    """What fixes the samples of each window of a stream: the domain and offset it starts at, and the
    domain it ends in. The basis is fitted on the opening domain's prefix, so within one opening domain
    a window with the same key has the same vectors in every order."""
    starts = np.r_[0, np.cumsum([len(ERRORS[benchmark][d]) for d in order])]
    ends = np.arange(R + T, starts[-1] + 1, step)
    first = ends - R - T
    i0 = np.searchsorted(starts, first, "right") - 1
    i1 = np.searchsorted(starts, ends - 1, "right") - 1
    assert (i1 - i0 <= 1).all(), "a window spans three domains"
    return [(str(order[a]), int(off), str(order[b]) if b != a else "")
            for a, off, b in zip(i0, first - starts[i0], i1)]


def opening_job(job):
    """One window pair on every stream that opens with one domain."""
    benchmark, opening, R, T, step, orders = job
    n0 = WARMUP[benchmark]
    head = ACTS[benchmark][opening]
    assert len(head) >= n0, "the warm-up prefix runs past the opening domain"
    sc = StandardScaler().fit(head[:n0])
    pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED).fit(sc.transform(head[:n0]))
    Z = {d: pca.transform(sc.transform(ACTS[benchmark][d])).astype(np.float32) for d in DOMAINS[benchmark]}
    memo, out = {}, {}
    for o in orders:
        order = ORDERS[benchmark][o]
        out[o] = c2st_stream(np.concatenate([Z[d] for d in order]), R, T, step=step,
                             keys=pair_keys(benchmark, order, R, T, step), memo=memo)
    return (benchmark, R, T), out


def stream_groups(benchmark, orders):
    groups = {}
    for o in orders:
        groups.setdefault(ORDERS[benchmark][o][0], []).append(o)
    return groups


def pair_signals(wanted, step):
    """`wanted`: (benchmark, R, T, orders). Returns {(benchmark, order): {variant: score}}."""
    jobs = [(k, opening, R, T, step, os_) for k, R, T, orders in wanted
            for opening, os_ in stream_groups(k, orders).items()]
    jobs.sort(key=lambda j: -j[3] * len(j[5]))                 # longest first
    done = {}
    with Pool(N_JOBS) as pool:
        for (k, R, T), out in pool.imap_unordered(opening_job, jobs, chunksize=1):
            for o, score in out.items():
                done.setdefault((k, o), {})[f"c2st|{R}|{T}"] = score
    return done


signal_jobs = [(key, o) for key in BENCHMARKS for o in range(len(ORDERS[key]))]
missing = [(k, o) for k, o in signal_jobs if not (SIGNAL_CACHE / f"{k}_{o:03d}.npz").exists()]
print(f"{len(signal_jobs):,} streams, {len(signal_jobs) - len(missing):,} already cached, on {N_JOBS} cores ...",
      flush=True)
started = time.time()
if missing:
    wanted = [(k, R, T, [o for kk, o in missing if kk == k]) for k in BENCHMARKS for R, T in GRID[k]
              if any(kk == k for kk, _ in missing)]
    for (k, o), scores in pair_signals(wanted, STEP).items():
        errors, _, boundaries = build_stream(k, o)
        np.savez(SIGNAL_CACHE / f"{k}_{o:03d}.npz", error=errors.astype(np.int64), boundaries=boundaries,
                 delta_p=transition_sizes(k, ORDERS[k][o]), holdout=np.array([1]), **scores)
print(f"  {time.time() - started:.0f}s")
SIGNALS = {j: signal_job(j) for j in signal_jobs}
VARIANTS = {k: ["error"] + [f"c2st|{R}|{T}" for R, T in GRID[k]] for k in BENCHMARKS}
''')

code(r'''
def pca_size_job(job):
    """Components the 95% basis keeps on one stream's warm-up prefix."""
    benchmark, order_index = job
    _, acts, _ = build_stream(benchmark, order_index)
    x = StandardScaler().fit_transform(acts[:WARMUP[benchmark]])
    return PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED).fit(x).n_components_


with Pool(N_JOBS) as pool:
    sizes = pool.map(pca_size_job, signal_jobs, chunksize=1)
PCA_SIZES = save_table(pd.DataFrame({
    "benchmark": [PRETTY[k] for k, _ in signal_jobs],
    "order": [o for _, o in signal_jobs],
    "opening domain": [ORDERS[k][o][0] for k, o in signal_jobs],
    "components": sizes}), "pca_components")
print(PCA_SIZES.groupby("benchmark")["components"].agg(["min", "max"]).to_string())
''')

md(r"""
## 7. Scoring, calibration and three ways to feed the score
""")

code(r'''
ARL0_TARGETS = [250, 500, 1000, 2000, 5000, 10000]
RECALL_TARGETS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
BAND_WIDTH = 3.0
N_ROTATIONS = 100
N_BOOTSTRAP = 2000
FLAG_ALPHA = 0.05
FEEDS = os.environ.get("RQ2_FEEDS", "held,point,every").split(",")   # the seed variants skip the step-1 feed
FEED_SCALE = {"held": 1, "point": STEP, "every": 1}
SIGNALS_1 = {}                # step-1 signals, filled in Section 7.3


def flag_threshold(T):
    n_test = 2 * int(round(T * TEST_FRACTION))
    return (int(binom.isf(FLAG_ALPHA, n_test, 0.5)) + 1) / n_test


def detector_input(benchmark, order_index, variant, detector, feed):
    """The stream a detector sees under one feed, cut for its input type, plus the factor
    that maps its alarm indices back to samples."""
    n0 = WARMUP[benchmark]
    if variant == "error":
        series = SIGNALS[(benchmark, order_index)]["error"][n0:]
        return (series.astype(np.float64) if detector == "ADWIN" else series.astype(np.int64)), 1
    source = SIGNALS_1 if feed == "every" else SIGNALS
    series = source[(benchmark, order_index)][variant][n0:].astype(np.float64)
    if feed == "point":
        series = series[::STEP]
    _, R, T = variant.split("|")
    if detector in BINARY_ONLY:
        values = (series >= flag_threshold(int(T))).astype(np.int64)
    elif detector == "KSWIN":
        values = np.clip(np.round(series * (N_BINS - 1)), 0, N_BINS - 1).astype(np.int64)
    else:
        values = series
    return values, FEED_SCALE[feed]


def score_alarms(alarms, boundaries, delta_max, n_scored):
    caught = np.zeros(len(boundaries), dtype=bool)
    delay = np.full(len(boundaries), np.nan)
    first = np.searchsorted(alarms, boundaries, side="left")
    for i, b in enumerate(boundaries):
        j = first[i]
        if j < len(alarms) and alarms[j] < b + delta_max:
            caught[i], delay[i] = True, alarms[j] - b
    n_caught = int(caught.sum())
    return {"caught": caught, "delay": delay, "n_drifts": len(boundaries),
            "n_caught": n_caught, "n_alarms": int(len(alarms)),
            "false_alarms": int(len(alarms) - n_caught), "exposed": int(n_scored)}


def count_caught(alarms, boundaries, delta_max):
    j = np.searchsorted(alarms, boundaries, side="left")
    inside = j < len(alarms)
    if not inside.any():
        return 0
    hit = np.zeros(len(boundaries), dtype=bool)
    hit[inside] = alarms[j[inside]] < boundaries[inside] + delta_max
    return int(hit.sum())


def rotate_alarms(alarms, shift, n):
    cut = int(np.searchsorted(alarms, n - shift, side="left"))
    return np.concatenate((alarms[cut:] + shift - n, alarms[:cut] + shift))


def build_configs(detector, benchmark, scale=1):
    """The RQ1 grids. Parameters counted in samples are divided by `scale` for the point
    feed, so a warm-up of 300 samples stays 300 samples whether it is 300 updates or 30."""
    segment = SEGMENT_LENGTH[benchmark] // scale
    warm = [max(2, m // scale) for m in (30, 100, 300, 1000, 3000)]
    configs = []
    if detector == "DDM":
        for level in np.round(np.linspace(1.5, 20.0, 16), 3):
            for m in warm:
                configs.append({"drift_level": float(level), "min_instances": m})
    elif detector == "EDDM":
        for level in np.round(np.linspace(0.99, 0.10, 16), 3):
            for m in warm:
                configs.append({"drift_level": float(level), "min_errors": m})
    elif detector == "RDDM":
        for level in np.round(np.linspace(1.5, 20.0, 16), 3):
            for fraction in (0.25, 0.5, 1.0, 4.0, 16.0):
                mc = max(4, int(segment * fraction))
                configs.append({"drift_level": float(level),
                                "warn_level": float(level) * 1.773 / 2.258,
                                "min_instances": max(3, 129 // scale), "max_concept": mc,
                                "min_concept": max(3, int(mc * 7000 / 40000)),
                                "warn_limit": max(2, int(mc * 1400 / 40000))})
    elif detector == "ADWIN":
        for delta in np.logspace(np.log10(0.9), -12, 4):
            for mw in (10, 32, 100, 300, 1000):
                for clock in (8, 32, 128, 512, 2048):
                    configs.append({"delta": float(f"{delta:.4g}"), "min_window": max(2, mw // scale),
                                    "clock": max(1, clock // scale)})
    elif detector == "KSWIN":
        # a KS test needs tens of points per side, so the point feed cannot reproduce the
        # 100-400-sample windows of the sample feeds; it uses 300-2000 samples instead
        windows = (((100, 30), (100, 50), (200, 60), (400, 100)) if scale == 1
                   else ((30, 10), (50, 15), (100, 30), (200, 60)))
        for alpha in np.logspace(np.log10(0.5), -12, 10):
            for w, st in windows:
                configs.append({"alpha": float(f"{alpha:.4g}"), "window_size": w, "stat_size": st})
    return configs


CONFIGS = {(feed, key, det): build_configs(det, key, FEED_SCALE[feed])
           for feed in FEEDS for key in BENCHMARKS for det in DETECTORS}
print("configurations per detector, sample feeds:",
      {d: len(CONFIGS[("held", BENCHMARKS[0], d)]) for d in DETECTORS})
''')

md(r"""
### 7.1 The sweep, held and point feeds
""")

code(r'''
SWEEP_COLUMNS = ["n_drifts", "n_caught", "delay_sum", "delay_n", "false_alarms", "exposed"]


def sweep_job(job):
    feed, benchmark, variant, detector = job
    delta_max, n0 = DELTA_MAX[benchmark], WARMUP[benchmark]
    configs = CONFIGS[(feed, benchmark, detector)]
    n_orders = len(ORDERS[benchmark])
    out = np.zeros((len(configs), n_orders, len(SWEEP_COLUMNS)))
    inputs = []
    for o in range(n_orders):
        values, scale = detector_input(benchmark, o, variant, detector, feed)
        boundaries = SIGNALS[(benchmark, o)]["boundaries"] - n0
        inputs.append((values, scale, boundaries[boundaries >= 0]))
    for ci, config in enumerate(configs):
        for oi, (values, scale, b) in enumerate(inputs):
            alarms = run_detector(detector, values, config, stream=oi) * scale
            r = score_alarms(alarms, b, delta_max, len(values) * scale)
            finite = np.isfinite(r["delay"])
            out[ci, oi] = (r["n_drifts"], r["n_caught"], float(r["delay"][finite].sum()),
                           int(finite.sum()), r["false_alarms"], r["exposed"])
    return out


def run_sweep(feed, variants_of):
    jobs = [(feed, key, v, det) for key in BENCHMARKS for v in variants_of(key) for det in DETECTORS]
    n_runs = sum(len(CONFIGS[(feed, j[1], j[3])]) * len(ORDERS[j[1]]) for j in jobs)
    print(f"[{feed}] {len(jobs)} sweeps, {n_runs:,} stream runs ...", flush=True)
    started = time.time()
    with Pool(N_JOBS) as pool:
        swept = pool.map(sweep_job, jobs, chunksize=1)
    print(f"  {time.time() - started:.0f}s")
    return dict(zip(jobs, swept))


SWEEP = {}
SWEEP.update(run_sweep("held", lambda key: VARIANTS[key]))
SWEEP.update(run_sweep("point", lambda key: VARIANTS[key][1:]))   # error bit is feed-free
''')

md(r"""
### 7.2 Choosing a configuration, per feed and channel
""")

code(r'''
CHANNELS = ["error", "c2st"]
_TUNE = {}
EVERY_PAIR = {}                   # filled after the held sweep is selected


def channel_variants(feed, benchmark, channel):
    if channel == "error":
        return ["error"]
    if feed == "every":
        return [EVERY_PAIR[benchmark]]
    return VARIANTS[benchmark][1:]


def sweep_feed(feed, channel):
    """The error bit is one stream whatever the feed; its sweep and configs are the held ones."""
    return "held" if channel == "error" else feed


def tuning_stats(feed, benchmark, channel, detector, fold):
    key = (feed, benchmark, channel, detector, fold)
    if key in _TUNE:
        return _TUNE[key]
    rows = TUNING_ORDERS[(benchmark, fold)]
    variants = channel_variants(feed, benchmark, channel)
    sf = sweep_feed(feed, channel)
    agg = np.concatenate([SWEEP[(sf, benchmark, v, detector)][:, rows, :].sum(axis=1)
                          for v in variants])
    index = [(v, ci) for v in variants
             for ci in range(len(CONFIGS[(sf, benchmark, detector)]))]
    drifts, caught, delay_sum, delay_n, fa, exposed = agg.T
    recall = caught / np.maximum(drifts, 1)
    delay = np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf)
    arl0 = np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf)
    _TUNE[key] = (index, recall, delay, arl0)
    return _TUNE[key]


def choose_budget(feed, benchmark, channel, detector, fold, target):
    index, recall, delay, arl0 = tuning_stats(feed, benchmark, channel, detector, fold)
    ok = np.flatnonzero((arl0 >= target) & (arl0 <= BAND_WIDTH * target))
    if not len(ok):
        return None
    return index[ok[np.lexsort((np.abs(arl0[ok] / target - 1.0), delay[ok], -recall[ok]))[0]]]


def choose_recall(feed, benchmark, channel, detector, fold, target):
    index, recall, delay, arl0 = tuning_stats(feed, benchmark, channel, detector, fold)
    ok = np.flatnonzero(recall >= target)
    if not len(ok):
        return None
    quiet = np.where(np.isfinite(arl0[ok]), arl0[ok], np.inf)
    return index[ok[np.lexsort((delay[ok], -quiet))[0]]]


def select(feed):
    chosen, rows = {}, []
    for key in BENCHMARKS:
        for ch in CHANNELS:
            for det in DETECTORS:
                for mode, targets, picker in (("budget", ARL0_TARGETS, choose_budget),
                                              ("recall", RECALL_TARGETS, choose_recall)):
                    for target in targets:
                        picks = [picker(feed, key, ch, det, f, target) for f in range(N_FOLDS)]
                        usable = all(p is not None for p in picks)
                        chosen[(feed, key, ch, det, mode, target)] = picks if usable else None
                        row = {"feed": feed, "benchmark": PRETTY[key], "channel": ch,
                               "detector": det, "mode": mode, "target": target, "usable": usable}
                        if usable:
                            row["variants chosen"] = " ".join(sorted({p[0] for p in picks}))
                        rows.append(row)
    return chosen, pd.DataFrame(rows)


CHOSEN, PICKS = {}, []
for feed in ("held", "point"):
    c, p = select(feed)
    CHOSEN.update(c); PICKS.append(p)
PICKS = pd.concat(PICKS, ignore_index=True)
print(PICKS.groupby(["feed", "mode", "channel"])["usable"].agg(["sum", "size"]).to_string())

# the (R, T) the held feed selects most often, per benchmark, becomes the every-feed pair
held = PICKS[(PICKS["feed"] == "held") & (PICKS["channel"] == "c2st") & PICKS["usable"]]
for key in BENCHMARKS:
    picks = " ".join(held[held["benchmark"] == PRETTY[key]]["variants chosen"]).split()
    EVERY_PAIR[key] = pd.Series(picks).value_counts().index[0]
print("\nmodal (R, T) under the held feed, used for the every feed:",
      {PRETTY[k]: v.replace("c2st|", "R=").replace("|", " T=") for k, v in EVERY_PAIR.items()})
''')

md(r"""
### 7.3 The `every` feed: step-1 signals for the modal pair
""")

code(r'''
def has_step1(k, o):
    path = SIGNAL_CACHE_1 / f"{k}_{o:03d}.npz"
    if not path.exists():
        return False
    with np.load(path) as z:
        return EVERY_PAIR[k] in z.files


if "every" in FEEDS:
    missing = [(k, o) for k, o in signal_jobs if not has_step1(k, o)]
    print(f"{len(signal_jobs):,} step-1 streams, {len(signal_jobs) - len(missing):,} already cached, "
          f"on {N_JOBS} cores ...", flush=True)
    started = time.time()
    if missing:
        wanted = []
        for k in BENCHMARKS:
            orders = [o for kk, o in missing if kk == k]
            if orders:
                _, R, T = EVERY_PAIR[k].split("|")
                wanted.append((k, int(R), int(T), orders))
        for (k, o), scores in pair_signals(wanted, 1).items():
            np.savez(SIGNAL_CACHE_1 / f"{k}_{o:03d}.npz", **scores)
    print(f"  {time.time() - started:.0f}s")
    SIGNALS_1 = {}
    for k, o in signal_jobs:
        with np.load(SIGNAL_CACHE_1 / f"{k}_{o:03d}.npz") as z:
            SIGNALS_1[(k, o)] = {EVERY_PAIR[k]: z[EVERY_PAIR[k]]}

    SWEEP.update(run_sweep("every", lambda key: [EVERY_PAIR[key]]))
    c, p = select("every")
    CHOSEN.update(c)
    PICKS = pd.concat([PICKS, p], ignore_index=True)
    print(PICKS[PICKS["feed"] == "every"].groupby(["mode", "channel"])["usable"]
          .agg(["sum", "size"]).to_string())
save_table(PICKS, "chosen_configs")
''')

md("## 8. Scoring the held-out folds, all feeds")

code(r'''
REPORT_COLUMNS = ["n_drifts", "n_caught", "delay_sum", "delay_n", "n_alarms",
                  "false_alarms", "exposed", "null_caught"]


def report_job(job):
    feed, benchmark, variant, detector, config_index, fold = job
    config = CONFIGS[(feed, benchmark, detector)][config_index]
    delta_max, n0 = DELTA_MAX[benchmark], WARMUP[benchmark]
    rng = np.random.default_rng(SEED + 991 + 13 * fold + config_index)
    per_stream, caught, delay, delta_p = [], [], [], []
    for o in FOLDS[benchmark][fold]:
        values, scale = detector_input(benchmark, o, variant, detector, feed)
        signal = SIGNALS[(benchmark, o)]
        boundaries = signal["boundaries"] - n0
        keep = boundaries >= 0
        b = boundaries[keep]
        n_scored = len(values) * scale
        alarms = run_detector(detector, values, config, stream=o) * scale
        r = score_alarms(alarms, b, delta_max, n_scored)
        finite = np.isfinite(r["delay"])
        null_caught = 0
        if len(alarms):
            for shift in rng.integers(0, n_scored, N_ROTATIONS):
                null_caught += count_caught(rotate_alarms(alarms, int(shift), n_scored), b, delta_max)
        per_stream.append((r["n_drifts"], r["n_caught"], float(r["delay"][finite].sum()),
                           int(finite.sum()), r["n_alarms"], r["false_alarms"],
                           r["exposed"], null_caught / N_ROTATIONS))
        caught.append(r["caught"]); delay.append(r["delay"]); delta_p.append(signal["delta_p"][keep])
    return (np.array(per_stream, dtype=float), np.concatenate(caught),
            np.concatenate(delay), np.concatenate(delta_p))


report_meta = [(feed, key, ch, det, mode, target)
               for feed in FEEDS for key in BENCHMARKS for ch in CHANNELS for det in DETECTORS
               for mode, targets in (("budget", ARL0_TARGETS), ("recall", RECALL_TARGETS))
               for target in targets if CHOSEN.get((feed, key, ch, det, mode, target)) is not None]
unique_jobs = sorted({(sweep_feed(feed, ch), key, CHOSEN[(feed, key, ch, det, mode, target)][f][0], det,
                       CHOSEN[(feed, key, ch, det, mode, target)][f][1], f)
                      for feed, key, ch, det, mode, target in report_meta for f in range(N_FOLDS)})
print(f"{len(unique_jobs):,} distinct fold runs for {len(report_meta):,} operating points ...",
      flush=True)
started = time.time()
with Pool(N_JOBS) as pool:
    reported = pool.map(report_job, unique_jobs, chunksize=2)
print(f"  {time.time() - started:.0f}s")
REPORTS = dict(zip(unique_jobs, reported))
del reported
''')

code(r'''
rng = np.random.default_rng(SEED + 4242)


def bootstrap(stats):
    idx = rng.integers(0, len(stats), size=(N_BOOTSTRAP, len(stats)))
    drifts, caught = stats[:, 0][idx].sum(1), stats[:, 1][idx].sum(1)
    delay_sum, delay_n = stats[:, 2][idx].sum(1), stats[:, 3][idx].sum(1)
    r = caught / np.where(drifts > 0, drifts, np.nan)
    d = delay_sum / np.where(delay_n > 0, delay_n, np.nan)
    return np.nanpercentile(r, [2.5, 97.5]), np.nanpercentile(d, [2.5, 97.5])


rows = []
for feed, key, ch, det, mode, target in report_meta:
    picks = CHOSEN[(feed, key, ch, det, mode, target)]
    parts = [REPORTS[(sweep_feed(feed, ch), key, picks[f][0], det, picks[f][1], f)] for f in range(N_FOLDS)]
    stats = np.concatenate([p[0] for p in parts])
    caught = np.concatenate([p[1] for p in parts])
    delta_p = np.concatenate([p[3] for p in parts])
    moved = delta_p >= 0.02
    col = {n: stats[:, i] for i, n in enumerate(REPORT_COLUMNS)}
    n_drifts, n_caught = col["n_drifts"].sum(), col["n_caught"].sum()
    fa, exposed = col["false_alarms"].sum(), col["exposed"].sum()
    (rlo, rhi), (dlo, dhi) = bootstrap(stats)
    mean_delay = col["delay_sum"].sum() / col["delay_n"].sum() if col["delay_n"].sum() else np.nan
    rows.append({
        "feed": feed, "benchmark": PRETTY[key], "channel": ch, "detector": det, "mode": mode,
        "target": target, "streams": len(stats), "drifts": int(n_drifts),
        "caught": int(n_caught), "episode recall": n_caught / n_drifts,
        "recall lo": rlo, "recall hi": rhi,
        "null recall": col["null_caught"].sum() / n_drifts,
        "skill": n_caught / n_drifts - col["null_caught"].sum() / n_drifts,
        "mean delay": mean_delay, "delay lo": dlo, "delay hi": dhi,
        "alarms": int(col["n_alarms"].sum()), "false alarms": int(fa),
        "achieved arl0": (exposed / fa) if fa else np.inf,
        "achieved fa per 1000": 1000.0 * fa / exposed,
        "recall on small drifts": float(caught[~moved].mean()) if (~moved).any() else np.nan,
        "recall on large drifts": float(caught[moved].mean()) if moved.any() else np.nan,
        "small drift events": int((~moved).sum()),
        "variants": " ".join(sorted({p[0] for p in picks})),
    })
RESULTS_TABLE = save_table(pd.DataFrame(rows), "results")
BUDGET = RESULTS_TABLE[RESULTS_TABLE["mode"] == "budget"].copy()
BUDGET["arl0 target"] = BUDGET["target"].astype(int)
ISO = RESULTS_TABLE[RESULTS_TABLE["mode"] == "recall"].copy()
''')

md(r"""
## 9. A — last layer against error rate
""")

code(r'''
def paired(frame, value, higher_is_better=True):
    w = frame.pivot_table(index=["benchmark", "detector", "arl0 target"], columns="channel",
                          values=value).dropna()
    d = (w["c2st"] - w["error"]) if higher_is_better else (w["error"] - w["c2st"])
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else np.nan
    return w, d, wins, losses, p


def report_feed(feed):
    B = BUDGET[BUDGET["feed"] == feed]
    out = {}
    w, d, wins, losses, p = paired(B, "episode recall")
    out["recall"] = dict(cells=len(w), error=w["error"].mean(), c2st=w["c2st"].mean(),
                         diff=d.mean(), wins=wins, decided=wins + losses, p=p)
    out["by benchmark"] = {b: (g["error"].mean(), g["c2st"].mean(), int(((g["c2st"] - g["error"]) > 0).sum()), len(g))
                           for b, g in w.groupby(level=0)}
    out["by budget"] = {t: (g["error"].mean(), g["c2st"].mean()) for t, g in w.groupby(level=2)}
    wd, dd, wins, losses, p = paired(B, "mean delay", higher_is_better=False)
    out["delay"] = dict(cells=len(wd), error=wd["error"].mean(), c2st=wd["c2st"].mean(),
                        diff=dd.mean(), wins=wins, decided=wins + losses, p=p)
    ws, ds, wins, losses, p = paired(B, "skill")
    out["skill"] = dict(error=ws["error"].mean(), c2st=ws["c2st"].mean(), diff=ds.mean(),
                        wins=wins, decided=wins + losses, p=p)
    small = B[B["small drift events"] >= 30]
    if not small.empty:
        wsm, dsm, wins, losses, p = paired(small, "recall on small drifts")
        out["small"] = dict(cells=len(wsm), error=wsm["error"].mean(), c2st=wsm["c2st"].mean(),
                            ratio=wsm["c2st"].mean() / max(wsm["error"].mean(), 1e-9),
                            wins=wins, decided=wins + losses, p=p)
    return out, w


A = {}
for feed in FEEDS:
    A[feed], w = report_feed(feed)
    r = A[feed]["recall"]
    print(f"\n[{feed}]  recall  cells {r['cells']}  error {r['error']:.3f} -> c2st {r['c2st']:.3f}"
          f"  {r['diff']:+.3f}  wins {r['wins']}/{r['decided']}  p={r['p']:.2g}")
    for b, (e, c, wn, n) in A[feed]["by benchmark"].items():
        print(f"      {b:16s} {e:.3f} -> {c:.3f}   wins {wn}/{n}")
    d = A[feed]["delay"]
    print(f"      delay   {d['error']:.0f} -> {d['c2st']:.0f}  faster by {d['diff']:+.0f}  "
          f"wins {d['wins']}/{d['decided']}  p={d['p']:.2g}")
    s = A[feed]["skill"]
    print(f"      skill   {s['error']:.3f} -> {s['c2st']:.3f}  wins {s['wins']}/{s['decided']}  p={s['p']:.2g}")
    if "small" in A[feed]:
        sm = A[feed]["small"]
        print(f"      small   {sm['error']:.3f} -> {sm['c2st']:.3f}  {sm['ratio']:.2f}x  "
              f"wins {sm['wins']}/{sm['decided']}  p={sm['p']:.2g}")
    if feed == "held":
        save_table(w.assign(**{"c2st - error": w["c2st"] - w["error"]}).reset_index(), "channel_contrast")

FEED_TABLE = save_table(pd.DataFrame([{
    "feed": f, "cells": A[f]["recall"]["cells"],
    "recall error": A[f]["recall"]["error"], "recall c2st": A[f]["recall"]["c2st"],
    "recall diff": A[f]["recall"]["diff"], "recall wins": f"{A[f]['recall']['wins']}/{A[f]['recall']['decided']}",
    "recall p": A[f]["recall"]["p"],
    "delay error": A[f]["delay"]["error"], "delay c2st": A[f]["delay"]["c2st"],
    "delay p": A[f]["delay"]["p"],
    "small ratio": A[f].get("small", {}).get("ratio", np.nan),
} for f in FEEDS]), "feed_comparison")
print("\n" + FEED_TABLE.round(3).to_string(index=False))
''')

code(r'''
H = BUDGET[BUDGET["feed"] == "held"]
fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(9.8, 3.3), sharey=True)
for ax, key in zip(axes, BENCHMARKS):
    sub = H[H["benchmark"] == PRETTY[key]]
    for ch in CHANNELS:
        g = sub[sub["channel"] == ch].groupby("arl0 target")
        s = g["episode recall"].mean()
        ax.fill_between(s.index, g["recall lo"].mean(), g["recall hi"].mean(),
                        color=CHANNEL_COLOUR[ch], alpha=0.12, lw=0)
        ax.plot(s.index, s.values, marker="o", ms=3.8, lw=1.3, color=CHANNEL_COLOUR[ch], label=ch)
    ax.set_xscale("log"); ax.set_xticks(ARL0_TARGETS)
    ax.set_xticklabels([f"{t:,}" for t in ARL0_TARGETS], rotation=45)
    ax.set_xlabel("false-alarm budget"); ax.set_title(PRETTY[key]); ax.set_ylim(-0.03, 1.03)
    tidy(ax)
axes[0].set_ylabel("episode recall\n(mean over detectors)")
axes[0].legend(frameon=False)
save_figure(fig, "recall_by_channel")
plt.close(fig)

fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(9.8, 3.3), sharey=True)
feed_style = {"held": "-", "point": "--", "every": ":"}
for ax, key in zip(axes, BENCHMARKS):
    for feed in FEEDS:
        sub = BUDGET[(BUDGET["feed"] == feed) & (BUDGET["benchmark"] == PRETTY[key])
                     & (BUDGET["channel"] == "c2st")]
        s = sub.groupby("arl0 target")["episode recall"].mean()
        if s.empty:
            continue
        ax.plot(s.index, s.values, marker="o", ms=3.4, lw=1.2, ls=feed_style[feed],
                color=CHANNEL_COLOUR["c2st"], label=f"c2st, {feed}")
    e = H[(H["benchmark"] == PRETTY[key]) & (H["channel"] == "error")].groupby("arl0 target")["episode recall"].mean()
    ax.plot(e.index, e.values, marker="o", ms=3.4, lw=1.2, color=CHANNEL_COLOUR["error"], label="error")
    ax.set_xscale("log"); ax.set_xticks(ARL0_TARGETS)
    ax.set_xticklabels([f"{t:,}" for t in ARL0_TARGETS], rotation=45)
    ax.set_xlabel("false-alarm budget"); ax.set_title(PRETTY[key]); ax.set_ylim(-0.03, 1.03)
    tidy(ax)
axes[0].set_ylabel("episode recall\n(mean over detectors)")
axes[0].legend(frameon=False, fontsize=6.5)
save_figure(fig, "recall_by_feed")
plt.close(fig)

I = ISO[ISO["feed"] == "held"]
if not I.empty:
    cost = I.pivot_table(index=["benchmark", "target"], columns="channel",
                         values="achieved fa per 1000", aggfunc="median")
    save_table(cost.reset_index(), "iso_recall_cost")
    print("mode B, held feed: false alarms per 1,000 to reach a target recall (median over detectors)")
    print(cost.round(2).to_string())
''')

md(r"""
## 10. B — which detector wins, and does the channel change the answer?
""")

code(r'''
def rank_table(df):
    out = {}
    for (b, t), g in df.groupby(["benchmark", "arl0 target"]):
        if g["detector"].nunique() < len(DETECTORS):
            continue
        out[(b, t)] = g.set_index("detector")["episode recall"].rank(ascending=False)
    return pd.DataFrame(out).T


RANKS = {}
for feed in FEEDS:
    for ch in CHANNELS:
        R = rank_table(BUDGET[(BUDGET["feed"] == feed) & (BUDGET["channel"] == ch)])
        RANKS[(feed, ch)] = R
        if len(R):
            print(f"[{feed:5s}] {ch:6s} ({len(R):2d} cells)  mean rank: "
                  + "  ".join(f"{d} {R[d].mean():.2f}" for d in DETECTORS)
                  + "   wins: " + " ".join(f"{d} {int((R[d] == 1).sum())}" for d in DETECTORS))
for feed in FEEDS:
    e, c = RANKS[(feed, "error")], RANKS[(feed, "c2st")]
    if len(e) and len(c):
        rho, p = spearmanr(e[DETECTORS].mean(), c[DETECTORS].mean())
        print(f"[{feed:5s}] Spearman(error ranks, c2st ranks) = {rho:+.2f}  p={p:.2g}")
per_det = BUDGET[BUDGET["feed"] == "held"].pivot_table(index="detector", columns="channel",
                                                        values="episode recall").reindex(DETECTORS)
per_det["gain"] = per_det["c2st"] - per_det["error"]
print("\nheld feed, mean recall per detector:\n" + per_det.round(3).to_string())
save_table(pd.concat([RANKS[k].assign(feed=k[0], channel=k[1]) for k in RANKS if len(RANKS[k])])
           .reset_index().rename(columns={"level_0": "benchmark", "level_1": "arl0 target"}), "ranking")

rq1 = ROOT / "results" / "rq1" / "ranking.csv"
if rq1.exists():
    q1 = pd.read_csv(rq1)
    print("\nRQ1, error bit, its own protocol:  mean rank "
          + "  ".join(f"{d} {q1[q1.detector == d]['rank'].mean():.2f}" for d in DETECTORS))

fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
for ax, ch in zip(axes, CHANNELS):
    R = RANKS[("held", ch)]
    if R.empty:
        continue
    m = R[DETECTORS].mean()
    ax.bar(range(len(DETECTORS)), m.values, color=[DETECTOR_COLOUR[d] for d in DETECTORS])
    ax.set_xticks(range(len(DETECTORS))); ax.set_xticklabels(DETECTORS, rotation=30, ha="right")
    ax.set_title(f"{ch} channel, {len(R)} cells"); ax.set_ylim(0, 5)
    tidy(ax)
axes[0].set_ylabel("mean rank (1 = best)")
save_figure(fig, "detector_rank_by_channel")
plt.close(fig)
''')

md(r"""
## 11. C — does the score hold its nominal level between changes?
""")

code(r'''
N_NULL_STREAMS = 12


def in_domain_mask(n, boundaries, R, T, n0, step=STEP):
    """Positions whose window pair lies entirely inside one domain. score[p] comes from the pair
    ending at or before p, so the pairs across a boundary b sit at positions b to b + R + T + step."""
    ok = np.ones(n, dtype=bool)
    ok[:n0] = False
    for b in boundaries:
        ok[b:min(n, b + R + T + step)] = False
    return ok


def rejection_rate(score, boundaries, R, T, n0):
    ok = in_domain_mask(len(score), boundaries, R, T, n0)
    return (float((score[ok] >= flag_threshold(T)).mean()), int(ok.sum())) if ok.any() else (np.nan, 0)


def null_job(job):
    """One stream, samples shuffled inside each domain, every window pair of that benchmark."""
    benchmark, order_index = job
    order = ORDERS[benchmark][order_index]
    rng = np.random.default_rng(SEED + 7919 + order_index)
    parts = [ACTS[benchmark][d][rng.permutation(len(ACTS[benchmark][d]))] for d in order]
    acts = np.concatenate(parts)
    boundaries = np.cumsum([len(p) for p in parts])[:-1]
    n0 = WARMUP[benchmark]
    sc = StandardScaler().fit(acts[:n0])
    pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED).fit(
        sc.transform(acts[:n0]))
    z = pca.transform(sc.transform(acts)).astype(np.float32)
    return [(R, T) + rejection_rate(c2st_stream(z, R, T), boundaries, R, T, n0)
            for R, T in GRID[benchmark]]


rows = []
for (key, order_index), signal in SIGNALS.items():
    for R, T in GRID[key]:
        rate, positions = rejection_rate(signal[f"c2st|{R}|{T}"], signal["boundaries"], R, T,
                                         WARMUP[key])
        rows.append({"benchmark": PRETTY[key], "arrangement": "intact", "R": R, "T": T,
                     "rate": rate, "positions": positions})

null_jobs = [(key, o) for key in BENCHMARKS for o in range(min(N_NULL_STREAMS, len(ORDERS[key])))]
print(f"{len(null_jobs)} shuffled streams over every window pair, on {N_JOBS} cores ...",
      flush=True)
started = time.time()
with Pool(N_JOBS) as pool:
    shuffled = pool.map(null_job, null_jobs, chunksize=1)
print(f"  {time.time() - started:.0f}s")
for (key, _), out in zip(null_jobs, shuffled):
    for R, T, rate, positions in out:
        rows.append({"benchmark": PRETTY[key], "arrangement": "shuffled", "R": R, "T": T,
                     "rate": rate, "positions": positions})

NULL = pd.DataFrame(rows)
NULL["coverage"] = [(r.R + r.T) / SEGMENT_LENGTH[{v: k for k, v in PRETTY.items()}[r.benchmark]]
                    for r in NULL.itertuples()]
NULL_CHECK = save_table(
    NULL.groupby(["benchmark", "arrangement", "R", "T", "coverage"], as_index=False)
        .agg(**{"rejection rate": ("rate", "mean"), "streams": ("rate", "size"),
                "positions": ("positions", "mean")}),
    "null_check")

print(f"\nrealised rejection rate between domain changes, nominal {FLAG_ALPHA}")
wide = NULL_CHECK.pivot_table(index=["benchmark", "R", "T", "coverage"], columns="arrangement",
                              values="rejection rate").reset_index()
print(wide.round(3).to_string(index=False))
for key in BENCHMARKS:
    R, T = (int(x) for x in EVERY_PAIR[key].split("|")[1:])
    rows_at = NULL_CHECK[(NULL_CHECK["benchmark"] == PRETTY[key]) & (NULL_CHECK["R"] == R)
                         & (NULL_CHECK["T"] == T)]
    rate = rows_at.set_index("arrangement")["rejection rate"]
    print(f"  {PRETTY[key]:16s} selected pair R={R} T={T} covers "
          f"{rows_at['coverage'].iloc[0]:.0%} of a domain: "
          f"intact {rate['intact']:.3f}, shuffled {rate['shuffled']:.3f}")
print("\ncorrelation between window-pair coverage and the shuffled rejection rate: "
      f"{wide['coverage'].corr(wide['shuffled']):+.2f}")
''')

md(r"""
## 12. Appendix tables
""")

code(r'''
def latex_table(frame, caption, label, fmt):
    cols = list(frame.columns)
    head = " & ".join(c.replace("_", "\\_") for c in cols) + r" \\"
    body = []
    for _, r in frame.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt.get(c, lambda x: str(x))(v) if not (isinstance(v, float) and np.isnan(v)) else "--")
        body.append(" & ".join(cells) + r" \\")
    return ("\\begin{longtable}{" + "l" * len(cols) + "}\n"
            f"\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n" + head +
            "\n\\midrule\n\\endfirsthead\n\\toprule\n" + head + "\n\\midrule\n\\endhead\n"
            + "\n".join(body) + "\n\\bottomrule\n\\end{longtable}\n")


f3 = lambda x: f"{x:.3f}"; f0 = lambda x: f"{x:,.0f}"; f2 = lambda x: f"{x:.2f}"
H = BUDGET[BUDGET["feed"] == "held"].copy()
H["recall [95\\% CI]"] = [f"{r:.3f} [{a:.2f}, {b:.2f}]" for r, a, b in zip(H["episode recall"], H["recall lo"], H["recall hi"])]
t1 = H[["benchmark", "channel", "detector", "arl0 target", "recall [95\\% CI]", "mean delay",
        "achieved fa per 1000", "skill"]].sort_values(["benchmark", "detector", "arl0 target", "channel"])
t1 = t1.rename(columns={"arl0 target": "budget (ARL0)", "achieved fa per 1000": "FA / 1000"})
parts = [latex_table(t1, "RQ2, fixed budget, held feed: every benchmark, detector, budget and channel.",
                     "tab:rq2-modeA", {"mean delay": f0, "FA / 1000": f2, "skill": f3, "budget (ARL0)": f0})]
parts.append(latex_table(FEED_TABLE.round(3), "RQ2: the three feeds, paired against the error bit.",
                         "tab:rq2-feeds", {}))
if not I.empty:
    parts.append(latex_table(cost.round(2).reset_index(), "RQ2, fixed recall, held feed: false alarms per 1,000 to reach a target recall, median over detectors.",
                             "tab:rq2-modeB", {}))
rk = pd.DataFrame({f"{feed} / {ch}": RANKS[(feed, ch)][DETECTORS].mean() for feed in FEEDS for ch in CHANNELS
                   if len(RANKS[(feed, ch)])}).T.reset_index().rename(columns={"index": "feed / channel"})
parts.append(latex_table(rk.round(2), "RQ2: mean detector rank by feed and channel (1 = best), complete cells.",
                         "tab:rq2-ranks", {}))
tex = "% generated by rq2.ipynb -- do not edit\n" + "\n".join(parts)
(RESULTS / "rq2_tables.tex").write_text(tex)
print(f"wrote results/rq2/rq2_tables.tex ({len(t1)} fixed-budget rows)")
''')

md("## 13. Summary")

code(r'''
line = "=" * 82
print(line)
print("RQ2: five detectors on a two-window C2ST of CNN activations vs the error bit")
print(line)
print(f"\n1. {len(BENCHMARKS)} benchmarks, {len(DETECTORS)} detectors, {N_FOLDS} folds, {len(FEEDS)} feeds.")
print(f"   (R, T) grid {GRID}; step {STEP}; every-feed pair per benchmark "
      f"{ {PRETTY[k]: v for k, v in EVERY_PAIR.items()} }.")
print(f"   split {1 - TEST_FRACTION:.0%}/{TEST_FRACTION:.0%}; score = held-out accuracy, causal; "
      f"flag at Binomial {FLAG_ALPHA:.0%}; warm-up {WARMUP}.")
print("\n2. A, by feed:")
print(FEED_TABLE.round(3).to_string(index=False).replace("\n", "\n   "))
print("\n3. B, held feed, mean rank:")
for ch in CHANNELS:
    R = RANKS[("held", ch)]
    print(f"   {ch:6s} " + "  ".join(f"{d} {R[d].mean():.2f}" for d in DETECTORS))
print(line)
manifest = {"tables": sorted(set(WRITTEN["tables"])), "figures": sorted(set(WRITTEN["figures"])),
            "channels": CHANNELS, "detectors": DETECTORS, "feeds": FEEDS, "grid": GRID,
            "every_pair": EVERY_PAIR, "step": STEP, "test_fraction": TEST_FRACTION,
            "flag_alpha": FLAG_ALPHA, "pca_variance": PCA_VARIANCE, "warmup": WARMUP,
            "n_folds": N_FOLDS, "n_bins": N_BINS, "arl0_targets": ARL0_TARGETS,
            "recall_targets": RECALL_TARGETS, "seed": SEED}
(RESULTS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
print(f"{len(manifest['tables'])} tables, {len(manifest['figures'])} figures")
''')

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python", "pygments_lexer": "ipython3"}}
out = Path(__file__).resolve().parent.parent / "notebooks" / "rq2.ipynb"
nbf.write(nb, str(out))
print(f"wrote {out} ({len(cells)} cells, {sum(1 for c in cells if c.cell_type == 'code')} code)")
