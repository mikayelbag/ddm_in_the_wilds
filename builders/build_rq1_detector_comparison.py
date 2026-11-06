"""Builds ddm_in_the_wilds/notebooks/rq1.ipynb.

RQ1: on image benchmarks, reduced to a binary error stream, which drift detector catches
the most domain changes at a fixed false-alarm rate, and how fast.

Self-contained by construction: the notebook imports nothing from scripts/ and reads no
result from disk. It carries the five detectors, the stream construction, the scoring, the
calibration and every measurement.

Outputs go to results/rq1/ and figures/rq1/ with names owned by this notebook alone.
"""
from pathlib import Path

import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ----------------------------------------------------------------------------- title
md(r"""
# RQ1 — which drift detector catches a domain change
""")

# ----------------------------------------------------------------------------- setup
md("## 1. Setup")

code(r'''
import itertools
import json
import math
import os
import time
import warnings
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

warnings.filterwarnings("ignore", category=RuntimeWarning)

# repository root: first parent holding a cache/ folder
_here = Path.cwd()
ROOT = Path(os.environ.get(
    "DDM_ROOT",
    next((p for p in (_here, *_here.parents) if (p / "cache").is_dir()), _here.parent)))
CACHE = ROOT / "cache"
# results/rq1_*.csv at the top level belongs to an older RQ1 design; untouched here
SEED = int(os.environ.get("RQ1_SEED", 0))  # robustness runs: orders, block sample, folds
VARIANT = f"seed{SEED}" if SEED else ""    # seed 0 writes the paper's results/rq1/
RESULTS = ROOT / "results" / "rq1" / VARIANT
FIGURES = ROOT / "figures" / "rq1" / VARIANT
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

N_JOBS = os.cpu_count() or 1

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

print(f"root    {ROOT.name}/")
print(f"results {RESULTS.relative_to(ROOT)}")
print(f"cores   {N_JOBS}")

WRITTEN = {"tables": [], "figures": []}


def save_table(frame, name):
    """Write results/rq1/<name>.csv and return the frame unchanged."""
    frame.to_csv(RESULTS / f"{name}.csv", index=False)
    WRITTEN["tables"].append(name)
    print(f"wrote results/rq1/{name}.csv  ({len(frame):,} rows)")
    return frame


def save_figure(fig, name):
    """Write a figure to figures/rq1/<name>.{pdf,png}."""
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    WRITTEN["figures"].append(name)
    print(f"wrote figures/rq1/{name}.pdf")
''')

code(r'''
# one colour per detector, used everywhere
DETECTOR_COLOUR = {
    "DDM": "#2a78d6",
    "EDDM": "#eb6834",
    "RDDM": "#2e8b57",
    "ADWIN": "#7b52ab",
    "KSWIN": "#8c6d4f",
}
GREY_TEXT = "#52514e"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.edgecolor": GREY_TEXT,
    "axes.linewidth": 0.7,
    "xtick.color": GREY_TEXT,
    "ytick.color": GREY_TEXT,
    "pdf.fonttype": 42,
})


def tidy(ax, grid_axis="y"):
    """Light grid, no top/right spines."""
    getattr(ax, f"{grid_axis}axis").grid(True, color=GREY_TEXT, alpha=0.18, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
''')

# ----------------------------------------------------------------------------- data
md(r"""
## 2. Cached predictions to per-domain error streams
""")

code(r'''
BENCHMARKS = ["camelyon17", "rxrx1", "terra", "civil", "iwildcam"]

PRETTY = {"camelyon17": "Camelyon17", "rxrx1": "RxRx1", "terra": "Terra Incognita",
          "civil": "CivilComments", "iwildcam": "iWildCam"}
DOMAIN_NAME = {"camelyon17": "hospital", "rxrx1": "experiment", "terra": "camera",
               "civil": "publication", "iwildcam": "camera"}
BLOCK_NAME = {"camelyon17": "slide", "rxrx1": "plate", "terra": "camera-day",
              "civil": "article", "iwildcam": "camera-day"}

# Camelyon17 and RxRx1 were capped when the cache was built (4000, 400), so nothing is
# dropped. Terra's cameras hold 3,968-5,875, capped below the smallest. CivilComments publications
# hold 4,291-4,308 and iWildCam locations 3,020-3,300 (whole articles / camera-days), capped likewise.
SAMPLES_PER_DOMAIN = {"camelyon17": 4000, "rxrx1": 400, "terra": 3900, "civil": 3900, "iwildcam": 3000}

EVALUATION_SPLITS = ["id_val", "id_test", "val", "test"]
SELECTION_SPLIT = {"terra": "id_val"}      # chose our Terra checkpoint, so it never reaches a stream


def load_cache(benchmark):
    """The cached inference pass for one benchmark, as a dict of numpy arrays."""
    path = CACHE / f"{benchmark}_cache.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Rebuild it with:\n"
            f"    python scripts/cache_predictions.py {benchmark}")
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def choose_blocks(block_ids, cap, rng):
    """Mask keeping whole blocks up to `cap`. Applied to the acquisition-ordered index
    array, so surviving blocks keep their internal and relative order."""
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


def domain_segments(benchmark):
    """One error array per domain, in acquisition order."""
    cache = load_cache(benchmark)
    keep = (np.isin(cache["split"], EVALUATION_SPLITS)
            & (cache["split"] != SELECTION_SPLIT.get(benchmark, "")))

    error = (cache["pred"] != cache["y"]).astype(np.int8)[keep]
    domain = cache["domain"].astype(str)[keep]
    block = cache["unit"].astype(str)[keep]
    row = cache["row"][keep]

    cap = SAMPLES_PER_DOMAIN[benchmark]
    rng = np.random.default_rng(SEED)

    segments, blocks, rows = {}, {}, []
    for label in sorted(np.unique(domain)):
        inside = np.flatnonzero(domain == label)
        # blocks kept together, `row` inside a block
        inside = inside[np.lexsort((row[inside], block[inside]))]
        if len(inside) > cap:
            inside = inside[choose_blocks(block[inside], cap, rng)]
        segments[label] = np.ascontiguousarray(error[inside])
        blocks[label] = np.ascontiguousarray(block[inside])
        ids = blocks[label]
        runs = 1 + int((ids[1:] != ids[:-1]).sum())
        assert runs == len(np.unique(ids)), (
            f"{benchmark}/{label}: blocks are not contiguous ({runs} runs, "
            f"{len(np.unique(ids))} blocks)")
        rows.append({
            "benchmark": PRETTY[benchmark],
            "domain": label,
            "n": len(inside),
            "error rate": float(error[inside].mean()),
            "blocks": int(len(np.unique(ids))),
            "median block": float(np.median(np.diff(
                np.r_[np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]]), len(ids)]))),
        })
    return segments, blocks, pd.DataFrame(rows)


SEGMENTS, BLOCKS, DOMAIN_INFO = {}, {}, []
for key in BENCHMARKS:
    SEGMENTS[key], BLOCKS[key], info = domain_segments(key)
    DOMAIN_INFO.append(info)
DOMAIN_INFO = pd.concat(DOMAIN_INFO, ignore_index=True)

# whole-block dropping cannot land exactly on the cap, so use the shortest segment wherever
# one number per benchmark is needed
SEGMENT_LENGTH = {k: int(min(len(v) for v in SEGMENTS[k].values())) for k in BENCHMARKS}
DOMAINS = {k: sorted(SEGMENTS[k]) for k in BENCHMARKS}

for key in BENCHMARKS:
    lengths = np.array([len(v) for v in SEGMENTS[key].values()])
    spread = (lengths.max() - lengths.min()) / lengths.max()
    # whole-block capping cannot always fill a domain: seed 0 lands within 2%, other seeds within 10%
    assert spread < (0.02 if SEED == 0 else 0.10), f"{key}: segment lengths differ by {spread:.1%}"
    print(f"{PRETTY[key]:16s} {len(DOMAINS[key]):2d} domains, "
          f"segment {lengths.min():,}-{lengths.max():,} samples "
          f"(spread {spread:.2%})")

save_table(DOMAIN_INFO, "domains")
DOMAIN_INFO.head(12)
''')

md(r"""
### 2.1 Check: blocks intact after the cap
""")

code(r'''
print(DOMAIN_INFO.groupby("benchmark")
      .agg(domains=("domain", "size"), samples=("n", "sum"),
           blocks=("blocks", "sum"), median_block=("median block", "median"),
           min_error=("error rate", "min"), max_error=("error rate", "max"))
      .to_string())
''')

# ----------------------------------------------------------------------------- detectors
md(r"""
## 3. The five detectors
""")

code(r'''
class DDM:
    """Gama et al. 2004. Alarms when p + s rises drift_level standard errors above the
    smallest p + s seen."""

    SELF_RESETTING = False

    def __init__(self, drift_level=3.0, warn_level=2.0, min_instances=30):
        self.drift_level = drift_level
        self.warn_level = warn_level
        self.min_instances = min_instances
        self.reset()

    def reset(self):
        self.n = 0
        self.p = 0.0
        self.p_min = np.inf
        self.s_min = np.inf

    def update(self, error):
        self.n += 1
        self.p += (error - self.p) / self.n
        s = math.sqrt(self.p * (1.0 - self.p) / self.n)
        if self.n < self.min_instances:
            return "ok"
        if self.p + s < self.p_min + self.s_min:
            self.p_min, self.s_min = self.p, s
        if self.p + s >= self.p_min + self.drift_level * self.s_min:
            return "drift"
        if self.p + s >= self.p_min + self.warn_level * self.s_min:
            return "warn"
        return "ok"


class EDDM:
    """Baena-Garcia et al. 2006. Watches the distance between consecutive errors, not the
    error rate. min_errors is a warm-up counted in errors, not samples."""

    SELF_RESETTING = False

    def __init__(self, drift_level=0.90, warn_level=0.95, min_errors=30):
        self.drift_level = drift_level
        self.warn_level = warn_level
        self.min_errors = min_errors
        self.reset()

    def reset(self):
        self.n = 0
        self.n_errors = 0
        self.last_error = None
        self.mean = 0.0
        self.m2 = 0.0
        self.max_score = 0.0

    def update(self, error):
        self.n += 1
        if not error:
            return "ok"
        self.n_errors += 1
        if self.last_error is None:
            self.last_error = self.n
            return "ok"
        gap = self.n - self.last_error
        self.last_error = self.n
        # Welford on the gaps
        k = self.n_errors - 1
        delta = gap - self.mean
        self.mean += delta / k
        self.m2 += delta * (gap - self.mean)
        std = math.sqrt(self.m2 / k) if k > 1 else 0.0
        score = self.mean + 2.0 * std
        self.max_score = max(self.max_score, score)
        if self.n_errors < self.min_errors or self.max_score == 0.0:
            return "ok"
        ratio = score / self.max_score
        if ratio < self.drift_level:
            return "drift"
        if ratio < self.warn_level:
            return "warn"
        return "ok"


class RDDM:
    """Barros et al. 2017, Algorithm 1. DDM plus a warm restart from the last min_concept
    bits and a reactive rebuild every max_concept samples. The reactive step puts a floor
    under the false-alarm rate, so max_concept is swept."""

    SELF_RESETTING = False

    def __init__(self, drift_level=2.258, warn_level=1.773, min_instances=129,
                 max_concept=40000, min_concept=7000, warn_limit=1400):
        self.drift_level = drift_level
        self.warn_level = warn_level
        self.min_instances = min_instances
        self.max_concept = max_concept
        self.min_concept = min_concept
        self.warn_limit = warn_limit
        self.stored = deque(maxlen=min_concept)
        self.reactive_rebuilds = 0
        self._pending = False
        self._clear()

    def _clear(self):
        self.n = 1
        self.p = 1.0
        self.s = 0.0
        self.p_min = np.inf
        self.s_min = np.inf
        self.ps_min = np.inf
        self.n_warnings = 0
        self.n_in_concept = 0

    def _absorb(self, error):
        self.p += (error - self.p) / self.n
        self.s = math.sqrt(self.p * (1.0 - self.p) / self.n)
        self.n += 1
        self.n_in_concept += 1
        if self.n_in_concept >= self.min_instances and self.p + self.s < self.ps_min:
            self.p_min, self.s_min = self.p, self.s
            self.ps_min = self.p + self.s

    def reset(self):
        """Warm restart: replay the stored bits into a cleared reference."""
        kept = list(self.stored)
        self._clear()
        for e in kept:
            self._absorb(e)
        self.n_in_concept = 0
        self.n_warnings = 0
        self._pending = False

    def update(self, error):
        if self._pending:
            self.reset()
        error = int(error)
        self.stored.append(error)
        self._absorb(error)
        state = "ok"
        in_warning = False
        if self.p + self.s > self.p_min + self.drift_level * self.s_min:
            self._pending = True
            state = "drift"
            if self.n_warnings == 0:
                self.stored = deque([error], maxlen=self.min_concept)
        elif self.p + self.s > self.p_min + self.warn_level * self.s_min:
            if self.n_warnings >= self.warn_limit:
                self._pending = True
                state = "drift"
                self.stored = deque([error], maxlen=self.min_concept)
            else:
                in_warning = True
                state = "warn"
                self.n_warnings += 1
        else:
            self.n_warnings = 0
        if self.n_in_concept >= self.max_concept and not in_warning:
            self._pending = True
            self.reactive_rebuilds += 1
        return state


class ADWIN:
    """Bifet and Gavalda 2007 (ADWIN2), with MOA's epsilon and clock. Exponential-histogram
    window; every `clock` samples, tries every split and on a cut drops the oldest bucket
    rather than clearing the histogram. `clock` is one of the few parameters that moves the
    false-alarm rate."""

    SELF_RESETTING = True

    def __init__(self, delta=0.002, max_buckets=5, min_window=10, clock=32, phase=0):
        self.delta = delta
        self.max_buckets = max_buckets
        self.min_window = min_window
        self.clock = clock
        self.reset()
        self.since_test = phase          # how far through its first period the clock starts

    def reset(self):
        self.buckets = []       # buckets[i] holds 2**i samples; higher i is older
        self.total = 0.0
        self.n = 0
        self.since_test = 0

    def _compress(self):
        """Merge the two oldest buckets of a row once that row overflows."""
        i = 0
        while i < len(self.buckets):
            if len(self.buckets[i]) > self.max_buckets:
                a = self.buckets[i].pop(0)
                b = self.buckets[i].pop(0)
                if i + 1 == len(self.buckets):
                    self.buckets.append([])
                self.buckets[i + 1].append([a[0] + b[0], a[1] + b[1]])
            i += 1

    def _drop_oldest(self):
        """Remove the single oldest bucket, shrinking the window from the tail."""
        for i in range(len(self.buckets) - 1, -1, -1):
            if self.buckets[i]:
                total, count = self.buckets[i].pop(0)
                self.total -= total
                self.n -= count
                while self.buckets and not self.buckets[-1]:
                    self.buckets.pop()
                return True
        return False

    def _try_to_shrink(self):
        """Cut the window wherever the two halves separate. True if any cut was made."""
        detected = False
        while True:
            if self.n < 2 * self.min_window:
                return detected
            # dd and the variance do not depend on the split point
            dd = math.log(2.0 * math.log(self.n) / self.delta) if self.n > 2 else 1.0
            mean = self.total / self.n
            variance = mean * (1.0 - mean)      # binary stream
            n_old, total_old = 0, 0.0
            shrinking = False
            for row in range(len(self.buckets) - 1, -1, -1):        # oldest row first
                for bucket in self.buckets[row]:                    # oldest bucket first
                    n_old += bucket[1]
                    total_old += bucket[0]
                    n_new = self.n - n_old
                    if n_old < self.min_window or n_new < self.min_window:
                        continue
                    m = 1.0 / (1.0 / n_old + 1.0 / n_new)           # harmonic mean of sizes
                    eps = math.sqrt(2.0 / m * variance * dd) + 2.0 / (3.0 * m) * dd
                    mean_old = total_old / n_old
                    mean_new = (self.total - total_old) / n_new
                    if abs(mean_old - mean_new) > eps:
                        detected = shrinking = True
                        self._drop_oldest()
                        break
                if shrinking:
                    break
            if not shrinking:
                return detected

    def update(self, error):
        self.n += 1
        self.total += error
        if not self.buckets:
            self.buckets.append([])
        self.buckets[0].append([float(error), 1])
        self._compress()
        self.since_test += 1
        if self.since_test < self.clock:
            return "ok"
        self.since_test = 0
        return "drift" if self._try_to_shrink() else "ok"


def ks_pvalue_table(stat_size):
    """(statistic, p-value) for every outcome of a binary KS test: the statistic takes only
    stat_size + 1 values, so the exact p-values are tabulated once."""
    zeros = np.zeros(stat_size, dtype=np.int8)
    statistic = np.arange(stat_size + 1) / stat_size
    p_value = np.array([
        ks_2samp(np.r_[np.ones(k, dtype=np.int8), np.zeros(stat_size - k, dtype=np.int8)],
                 zeros).pvalue
        for k in range(stat_size + 1)])
    return statistic, p_value


_KS_TABLES = {}


class KSWIN:
    """Raab et al. 2020. KS test between the newest stat_size bits and stat_size bits
    sampled from the older part of a window_size ring buffer."""

    SELF_RESETTING = True

    def __init__(self, alpha=0.005, window_size=100, stat_size=30, seed=0):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if stat_size * 2 > window_size:
            raise ValueError("window_size must be at least twice stat_size")
        self.alpha = alpha
        self.window_size = window_size
        self.stat_size = stat_size
        self.seed = seed
        if stat_size not in _KS_TABLES:
            _KS_TABLES[stat_size] = ks_pvalue_table(stat_size)
        self.statistic_table, self.p_table = _KS_TABLES[stat_size]
        self.reset()

    def reset(self):
        self._clear_window()
        self.rng = np.random.default_rng(self.seed)

    def _clear_window(self):
        self.buffer = np.zeros(self.window_size, dtype=np.int8)
        self.filled = 0          # how many slots hold real data
        self.head = 0            # where the next bit goes

    def _window(self):
        """The window oldest-first."""
        if self.filled < self.window_size:
            return self.buffer[:self.filled]
        return np.concatenate((self.buffer[self.head:], self.buffer[:self.head]))

    def update(self, error):
        self.buffer[self.head] = error
        self.head = (self.head + 1) % self.window_size
        self.filled = min(self.filled + 1, self.window_size)
        if self.filled < self.window_size:
            return "ok"
        window = self._window()
        recent = window[-self.stat_size:]
        older = window[:-self.stat_size]
        sample = older[self.rng.integers(0, len(older), self.stat_size)]
        # binary, equal sizes: the statistic is set by the difference in ones
        k = abs(int(recent.sum()) - int(sample.sum()))
        if self.p_table[k] <= self.alpha and self.statistic_table[k] > 0.1:
            # keep the recent part; the rng is deliberately not re-seeded
            self._clear_window()
            for bit in recent:
                self.buffer[self.head] = bit
                self.head = (self.head + 1) % self.window_size
                self.filled += 1
            return "drift"
        return "ok"


DETECTORS = ["DDM", "EDDM", "RDDM", "ADWIN", "KSWIN"]
DETECTOR_CLASS = {"DDM": DDM, "EDDM": EDDM, "RDDM": RDDM, "ADWIN": ADWIN, "KSWIN": KSWIN}
''')

md(r"""
### 3.1 Check: tabulated KS against SciPy
""")

code(r'''
_rng = np.random.default_rng(7)
for _stat_size in (30, 50, 60, 100, 200):
    _stat_table, _p_table = ks_pvalue_table(_stat_size)
    _mismatch = 0
    for _ in range(400):
        a = _rng.integers(0, 2, _stat_size).astype(np.int8)
        b = _rng.integers(0, 2, _stat_size).astype(np.int8)
        exact = ks_2samp(a, b)
        k = abs(int(a.sum()) - int(b.sum()))
        if not (np.isclose(exact.statistic, _stat_table[k])
                and np.isclose(exact.pvalue, _p_table[k])):
            _mismatch += 1
    print(f"stat_size {_stat_size:3d}: tabulated KS disagrees with scipy on "
          f"{_mismatch} of 400 random binary pairs")
    assert _mismatch == 0
''')

code(r'''
def run_reference(errors, build_detector):
    """Sample indices at which a detector alarms. Detectors that do not clear their own
    state are reset by hand, as a deployment does when an alarm triggers retraining."""
    detector = build_detector()
    external_reset = not detector.SELF_RESETTING
    alarms = []
    for t in range(len(errors)):
        if detector.update(int(errors[t])) == "drift":
            alarms.append(t)
            if external_reset:
                detector.reset()
    return np.array(alarms, dtype=np.int64)
''')

md(r"""
### 3.2 The same detectors, compiled

The classes above are the readable definition. The sweeps run the compiled functions below, and
section 6.1 asserts that they raise the same alarms at the same samples as the classes. ADWIN tests
every `clock` samples. Domains are of nearly equal length, so a clock started at the same point on
every stream can sit just after every boundary by arithmetic alone: each stream therefore starts the
clock at its own random phase.
""")

code(r'''
from numba import njit

INF = 1e300
ADWIN_ROWS = 64
PHASE = np.random.default_rng(SEED + 7717).random(100_000)


@njit
def ddm_run(x, drift_level, min_instances):
    n = 0; p = 0.0; p_min = INF; s_min = INF
    out = np.empty(len(x), np.int64); k = 0
    for t in range(len(x)):
        n += 1
        p += (x[t] - p) / n
        s = math.sqrt(p * (1.0 - p) / n)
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
                s = math.sqrt(p * (1.0 - p) / n)
                n += 1; n_in += 1
                if n_in >= min_instances and p + s < ps_min:
                    p_min = p; s_min = s; ps_min = p + s
            n_in = 0; n_warn = 0; pending = False
        v = x[t]
        buf[bhead] = v; bhead = (bhead + 1) % min_concept
        if blen < min_concept:
            blen += 1
        p += (v - p) / n
        s = math.sqrt(p * (1.0 - p) / n)
        n += 1; n_in += 1
        if n_in >= min_instances and p + s < ps_min:
            p_min = p; s_min = s; ps_min = p + s
        in_warning = False
        if p + s > p_min + drift_level * s_min:
            out[k] = t; k += 1
            pending = True
            if n_warn == 0:
                buf[0] = v; blen = 1; bhead = 1 % min_concept
        elif p + s > p_min + warn_level * s_min:
            if n_warn >= warn_limit:
                out[k] = t; k += 1
                pending = True
                buf[0] = v; blen = 1; bhead = 1 % min_concept
            else:
                in_warning = True; n_warn += 1
        else:
            n_warn = 0
        if n_in >= max_concept and not in_warning:
            pending = True
    return out[:k]


@njit
def adwin_run(x, delta, max_buckets, min_window, clock, phase):
    slots = max_buckets + 1
    bsum = np.zeros((ADWIN_ROWS, slots)); bcnt = np.zeros((ADWIN_ROWS, slots), np.int64)
    rlen = np.zeros(ADWIN_ROWS, np.int64)
    nrows = 0; total = 0.0; n = 0; since = phase
    out = np.empty(len(x), np.int64); k = 0
    for t in range(len(x)):
        v = float(x[t])
        n += 1; total += v
        if nrows == 0:
            nrows = 1
        bsum[0, rlen[0]] = v; bcnt[0, rlen[0]] = 1; rlen[0] += 1
        i = 0
        while i < nrows:
            if rlen[i] > max_buckets:
                a_s = bsum[i, 0] + bsum[i, 1]; a_c = bcnt[i, 0] + bcnt[i, 1]
                for j in range(2, rlen[i]):
                    bsum[i, j - 2] = bsum[i, j]; bcnt[i, j - 2] = bcnt[i, j]
                rlen[i] -= 2
                if i + 1 == nrows:
                    nrows += 1
                bsum[i + 1, rlen[i + 1]] = a_s; bcnt[i + 1, rlen[i + 1]] = a_c; rlen[i + 1] += 1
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
            variance = mean * (1.0 - mean)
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
                                total -= bsum[r, 0]; n -= bcnt[r, 0]
                                for jj in range(1, rlen[r]):
                                    bsum[r, jj - 1] = bsum[r, jj]; bcnt[r, jj - 1] = bcnt[r, jj]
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


@njit
def kswin_run(x, reject, window_size, stat_size, draws):
    """`reject[k]`: the test rejects when the two samples differ by k ones. `draws` holds the
    positions drawn from the older part of the window, one row per test."""
    buffer = np.zeros(window_size, np.int64); filled = 0; head = 0; tests = 0
    recent_bits = np.empty(stat_size, np.int64)
    out = np.empty(len(x), np.int64); k = 0
    for t in range(len(x)):
        buffer[head] = x[t]; head = (head + 1) % window_size
        if filled < window_size:
            filled += 1
        if filled < window_size:
            continue
        recent = 0; sample = 0
        for j in range(stat_size):
            recent_bits[j] = buffer[(head + window_size - stat_size + j) % window_size]
            recent += recent_bits[j]
            sample += buffer[(head + draws[tests, j]) % window_size]
        tests += 1
        if reject[abs(recent - sample)]:
            out[k] = t; k += 1
            for j in range(window_size):
                buffer[j] = 0
            for j in range(stat_size):
                buffer[j] = recent_bits[j]
            filled = stat_size; head = stat_size % window_size
    return out[:k]


_DRAWS = {}


def kswin_draws(window_size, stat_size, n_tests, seed):
    """The class's generator, drawn in one call: the same sequence as one call per test."""
    key = (window_size, stat_size, seed)
    if key not in _DRAWS or len(_DRAWS[key]) < n_tests:
        _DRAWS[key] = np.random.default_rng(seed).integers(
            0, window_size - stat_size, size=(max(n_tests, 100_000), stat_size))
    return _DRAWS[key]


def run_detector(errors, spec, stream=0):
    """Alarm indices of one (detector, configuration) on one stream."""
    detector, c = spec
    x = np.ascontiguousarray(errors, dtype=np.int64)
    if detector == "DDM":
        return ddm_run(x, c["drift_level"], c["min_instances"])
    if detector == "EDDM":
        return eddm_run(x, c["drift_level"], c["min_errors"])
    if detector == "RDDM":
        return rddm_run(x, c["drift_level"], c["warn_level"], c["min_instances"], c["max_concept"],
                        c["min_concept"], c["warn_limit"])
    if detector == "ADWIN":
        return adwin_run(x, c["delta"], 5, c["min_window"], c["clock"], int(PHASE[stream] * c["clock"]))
    if detector == "KSWIN":
        w, st = c["window_size"], c["stat_size"]
        if st not in _KS_TABLES:
            _KS_TABLES[st] = ks_pvalue_table(st)
        statistic, p_value = _KS_TABLES[st]
        reject = (p_value <= c["alpha"]) & (statistic > 0.1)
        return kswin_run(x, reject, w, st, kswin_draws(w, st, len(x), c["seed"]))
    raise ValueError(detector)
''')

# ----------------------------------------------------------------------------- streams
md(r"""
## 4. Building the drift streams
""")

code(r'''
def split_into_blocks(errors, blocks):
    """Split one domain's samples into its acquisition blocks (slides, plates, days)."""
    edges = np.flatnonzero(np.r_[True, blocks[1:] != blocks[:-1]])
    return np.split(errors, edges[1:])


ARMS = ["intact", "blocks-permuted", "shuffled"]


def arrange_segment(errors, blocks, arm, rng):
    """One domain's samples, arranged according to the arm."""
    if arm == "intact":
        return errors
    if arm == "blocks-permuted":
        pieces = split_into_blocks(errors, blocks)
        return np.concatenate([pieces[i] for i in rng.permutation(len(pieces))])
    if arm == "shuffled":
        return rng.permutation(errors)
    raise ValueError(f"unknown arm {arm!r}")


def stream_seed(benchmark, arm, order_index, replicate):
    """Reproducible seed. hash() is salted per process; workers must build identical
    streams."""
    return (BENCHMARKS.index(benchmark) * 1_000_003
            + ARMS.index(arm) * 10_007
            + order_index * 101
            + replicate)


def build_stream(benchmark, order_index, arm, replicate):
    """(errors, boundaries), where boundaries[i] is where the i-th drift happens."""
    domain_order = ORDERS[benchmark][order_index]
    rng = np.random.default_rng(stream_seed(benchmark, arm, order_index, replicate))
    parts = [arrange_segment(SEGMENTS[benchmark][d], BLOCKS[benchmark][d], arm, rng)
             for d in domain_order]
    errors = np.concatenate(parts)
    boundaries = np.cumsum([len(p) for p in parts])[:-1]
    return errors, boundaries


def transition_sizes(benchmark, domain_order):
    """|change in error rate| across each join. Identical in all three arms."""
    rates = [float(SEGMENTS[benchmark][d].mean()) for d in domain_order]
    return np.abs(np.diff(rates))
''')

md(r"""
### 4.1 Orders and the fold split
""")

code(r'''
N_SAMPLED_ORDERS = 120       # for benchmarks with too many domains to enumerate
N_FOLDS = 4                  # orders are partitioned into this many scoring folds


def all_domain_orders(benchmark):
    """Every domain order to be run, exhaustive where that is possible."""
    domains = DOMAINS[benchmark]
    if math.factorial(len(domains)) <= N_SAMPLED_ORDERS:
        orders = [list(p) for p in itertools.permutations(domains)]
        exhaustive = True
    else:
        rng = np.random.default_rng(SEED)
        orders = [list(rng.permutation(domains)) for _ in range(N_SAMPLED_ORDERS)]
        exhaustive = False
    return orders, exhaustive


ORDERS, EXHAUSTIVE, FOLDS = {}, {}, {}
for key in BENCHMARKS:
    ORDERS[key], EXHAUSTIVE[key] = all_domain_orders(key)
    shuffled = np.random.default_rng(SEED + 1).permutation(len(ORDERS[key]))
    FOLDS[key] = [sorted(shuffled[k::N_FOLDS].tolist()) for k in range(N_FOLDS)]

# `intact` is deterministic given an order, so one replicate; the other arms are replicated
# to a comparable number of streams
REPLICATES = {}
for key in BENCHMARKS:
    per_order = max(1, round(180 / len(ORDERS[key])))
    REPLICATES[key] = {"intact": 1, "blocks-permuted": per_order, "shuffled": per_order}

TUNING_ORDERS = {(key, fold): [o for k in range(N_FOLDS) if k != fold for o in FOLDS[key][k]]
                 for key in BENCHMARKS for fold in range(N_FOLDS)}


def scoring_streams(benchmark, arm, fold):
    """(order index, replicate) pairs scored on one fold."""
    reps = REPLICATES[benchmark][arm]
    return [(o, r) for o in FOLDS[benchmark][fold] for r in range(reps)]


rows = []
for key in BENCHMARKS:
    for arm in ARMS:
        streams = sum(len(scoring_streams(key, arm, f)) for f in range(N_FOLDS))
        rows.append({
            "benchmark": PRETTY[key],
            "domains": len(DOMAINS[key]),
            "orders": len(ORDERS[key]),
            "orders exhaustive": EXHAUSTIVE[key],
            "folds": N_FOLDS,
            "arm": arm,
            "tuning orders per fold": len(TUNING_ORDERS[(key, 0)]),
            "scored streams": streams,
            "drifts per stream": len(DOMAINS[key]) - 1,
            "scored drift events": streams * (len(DOMAINS[key]) - 1),
            "stream length": int(sum(len(SEGMENTS[key][d]) for d in DOMAINS[key])),
        })
STREAM_PLAN = save_table(pd.DataFrame(rows), "stream_plan")
STREAM_PLAN
''')

md(r"""
### 4.2 Drift sizes
""")

code(r'''
rows = []
for key in BENCHMARKS:
    for order_index in range(len(ORDERS[key])):
        order = ORDERS[key][order_index]
        for i, size in enumerate(transition_sizes(key, order)):
            rows.append({"benchmark": PRETTY[key], "order": order_index,
                         "from": order[i], "to": order[i + 1],
                         "rate from": float(SEGMENTS[key][order[i]].mean()),
                         "rate to": float(SEGMENTS[key][order[i + 1]].mean()),
                         "delta p": float(size)})
TRANSITIONS = save_table(pd.DataFrame(rows), "transitions")
print("transitions realised across every scored order")
print(TRANSITIONS.groupby("benchmark")["delta p"]
      .describe()[["count", "min", "25%", "50%", "75%", "max"]].to_string())
print("\ndistinct ordered domain pairs realised, and the population of such pairs")
for key in BENCHMARKS:
    g = TRANSITIONS[TRANSITIONS["benchmark"] == PRETTY[key]]
    n_dom = len(DOMAINS[key])
    print(f"  {PRETTY[key]:16s} {len(set(zip(g['from'], g['to']))):5d} realised, "
          f"{n_dom * (n_dom - 1):5d} possible")
''')

# ----------------------------------------------------------------------------- scoring
md(r"""
## 5. Scoring
""")

code(r'''
MAX_DETECTION_WINDOW = 500
DELTA_MAX = {k: int(min(SEGMENT_LENGTH[k] // 2, MAX_DETECTION_WINDOW)) for k in BENCHMARKS}


def score_alarms(alarms, boundaries, delta_max, n_samples):
    """Per-boundary catch flags and delays plus the stream-level alarm accounting.
    `alarms` must be sorted ascending."""
    caught = np.zeros(len(boundaries), dtype=bool)
    delay = np.full(len(boundaries), np.nan)
    first = np.searchsorted(alarms, boundaries, side="left")
    for i, boundary in enumerate(boundaries):
        j = first[i]
        if j < len(alarms) and alarms[j] < boundary + delta_max:
            caught[i] = True
            delay[i] = alarms[j] - boundary
    n_caught = int(caught.sum())
    return {
        "caught": caught,
        "delay": delay,
        "n_drifts": len(boundaries),
        "n_caught": n_caught,
        "n_alarms": int(len(alarms)),
        # Every alarm except the one credited to each caught boundary.
        "false_alarms": int(len(alarms) - n_caught),
        "exposed": int(n_samples),
    }


def caught_flags(alarms, boundaries, delta_max):
    """Which boundaries are caught. Used by the rotation null, so it is hot."""
    j = np.searchsorted(alarms, boundaries, side="left")
    inside = j < len(alarms)
    hit = np.zeros(len(boundaries), dtype=bool)
    if inside.any():
        hit[inside] = alarms[j[inside]] < boundaries[inside] + delta_max
    return hit


def rotate_alarms(alarms, shift, n_samples):
    """`alarms` rotated by `shift` on the circle of length `n_samples`, still sorted. Keeps
    the alarm count and every gap; destroys only the alignment with the boundaries."""
    cut = int(np.searchsorted(alarms, n_samples - shift, side="left"))
    return np.concatenate((alarms[cut:] + shift - n_samples, alarms[:cut] + shift))


print(f"{'benchmark':16s}{'segment':>9s}{'delta_max':>11s}{'window share':>14s}")
for key in BENCHMARKS:
    n = int(sum(len(SEGMENTS[key][d]) for d in DOMAINS[key]))
    share = (len(DOMAINS[key]) - 1) * DELTA_MAX[key] / n
    print(f"{PRETTY[key]:16s}{SEGMENT_LENGTH[key]:>9,d}{DELTA_MAX[key]:>11,d}"
          f"{share:>13.1%}")
''')

md(r"""
### 5.1 Budgets
""")

code(r'''
ARL0_TARGETS = [250, 500, 1000, 2000, 5000, 10000]
BAND_WIDTH = 3.0      # a config is admissible if its rate is in [target, BAND_WIDTH*target]

print(f"{'ARL0 target':>12s}{'false alarms per 1,000':>26s}")
for t in ARL0_TARGETS:
    print(f"{t:>12,d}{1000 / t:>26.2f}")
print(f"\nadmissible band: measured ARL0 in [target, {BAND_WIDTH:.0f} x target]")
''')

# ----------------------------------------------------------------------------- calibration
md(r"""
## 6. In-control traffic
""")

code(r'''
CALIBRATION_LENGTH = 300_000     # in-control samples per benchmark per arm
MAX_CALIBRATION_DOMAINS = 8      # RxRx1 has 51; calibrating on all of them buys nothing


def calibration_domains(benchmark):
    """Up to 8 domains, spread evenly across the benchmark's range of error rates."""
    domains = sorted(DOMAINS[benchmark], key=lambda d: SEGMENTS[benchmark][d].mean())
    if len(domains) <= MAX_CALIBRATION_DOMAINS:
        return domains
    picked = np.linspace(0, len(domains) - 1, MAX_CALIBRATION_DOMAINS).round().astype(int)
    return [domains[i] for i in sorted(set(picked.tolist()))]


def in_control_stream(benchmark, domain, arm, length, rng):
    """One domain's traffic with this arm's texture and no drift. Block bootstrap for
    `intact` and `blocks-permuted`, independent resampling for `shuffled`."""
    errors = SEGMENTS[benchmark][domain]
    parts, total = [], 0
    if arm == "shuffled":
        while total < length:
            parts.append(rng.permutation(errors))
            total += len(errors)
    else:
        blocks = split_into_blocks(errors, BLOCKS[benchmark][domain])
        while total < length:
            piece = blocks[rng.integers(0, len(blocks))]
            parts.append(piece)
            total += len(piece)
    return np.concatenate(parts)[:length].astype(np.int8)


CALIBRATION_DOMAINS = {k: calibration_domains(k) for k in BENCHMARKS}
CALIBRATION_STREAMS = {}
for key in BENCHMARKS:
    per_domain = CALIBRATION_LENGTH // len(CALIBRATION_DOMAINS[key])
    for arm in ARMS:
        for i, domain in enumerate(CALIBRATION_DOMAINS[key]):
            rng = np.random.default_rng(SEED + 7000 + 13 * ARMS.index(arm) + i)
            CALIBRATION_STREAMS[(key, arm, domain)] = in_control_stream(
                key, domain, arm, per_domain, rng)

for key in BENCHMARKS:
    total = sum(len(CALIBRATION_STREAMS[(key, "intact", d)])
                for d in CALIBRATION_DOMAINS[key])
    rates = [SEGMENTS[key][d].mean() for d in CALIBRATION_DOMAINS[key]]
    print(f"{PRETTY[key]:16s} {len(CALIBRATION_DOMAINS[key])} calibration domains, "
          f"{total:,} in-control samples per arm, "
          f"error rates {min(rates):.3f} to {max(rates):.3f}")
''')

md(r"""
### 6.1 Parameter grids
""")

code(r'''
def rddm_reactive_parameters(max_concept):
    """RDDM's three reactive parameters, kept in the paper's 40000:7000:1400 proportion."""
    return {
        "max_concept": int(max_concept),
        "min_concept": max(129, int(max_concept * 7000 / 40000)),
        "warn_limit": max(30, int(max_concept * 1400 / 40000)),
    }


def build_configs(detector, benchmark):
    """Every configuration of one detector to be tried on one benchmark."""
    segment = SEGMENT_LENGTH[benchmark]
    configs = []

    if detector == "DDM":
        # only the "drift" state is counted here; warn_level keeps its published ratio
        for drift_level in np.round(np.linspace(1.5, 20.0, 20), 3):
            for min_instances in (30, 100, 300, 1000, 3000):
                configs.append({"drift_level": float(drift_level),
                                "warn_level": float(drift_level) * 2.0 / 3.0,
                                "min_instances": min_instances})

    elif detector == "EDDM":
        for drift_level in np.round(np.linspace(0.99, 0.10, 20), 3):
            for min_errors in (30, 100, 300, 1000, 3000):
                configs.append({"drift_level": float(drift_level),
                                "warn_level": min(0.995, float(drift_level) + 0.05),
                                "min_errors": min_errors})

    elif detector == "RDDM":
        # max_concept rebuilds the reference regardless of threshold: sweep it
        for drift_level in np.round(np.linspace(1.5, 20.0, 20), 3):
            for fraction in (0.25, 0.5, 1.0, 4.0, 16.0):
                configs.append({"drift_level": float(drift_level),
                                "warn_level": float(drift_level) * 1.773 / 2.258,
                                "min_instances": 129,
                                **rddm_reactive_parameters(segment * fraction)})

    elif detector == "ADWIN":
        for delta in np.logspace(np.log10(0.9), -12, 10):
            for min_window in (10, 32, 100, 300, 1000):
                for clock in (8, 32, 128, 512, 2048):
                    configs.append({"delta": float(f"{delta:.4g}"),
                                    "min_window": min_window,
                                    "clock": clock})

    elif detector == "KSWIN":
        for alpha in np.logspace(np.log10(0.5), -12, 12):
            for window_size, stat_size in ((100, 30), (100, 50), (200, 60),
                                           (400, 100), (800, 200)):
                configs.append({"alpha": float(f"{alpha:.4g}"),
                                "window_size": window_size,
                                "stat_size": stat_size,
                                "seed": SEED})
    else:
        raise ValueError(detector)
    return configs


CONFIGS = {(key, det): build_configs(det, key) for key in BENCHMARKS for det in DETECTORS}

print("configurations per detector (same count on every benchmark)")
for det in DETECTORS:
    print(f"  {det:6s} {len(CONFIGS[(BENCHMARKS[0], det)]):4d}")
print(f"  total per benchmark: "
      f"{sum(len(CONFIGS[(BENCHMARKS[0], d)]) for d in DETECTORS)}")


def make_detector(detector, config):
    """What `run_detector` expects."""
    return detector, config


# the compiled detectors raise the same alarms at the same samples as the classes
_rng = np.random.default_rng(SEED + 11)
checks = 0
for key in BENCHMARKS:
    errors, _ = build_stream(key, 0, "intact", 0)
    for det in DETECTORS:
        picks = _rng.choice(len(CONFIGS[(key, det)]), 6, replace=False)
        for i in picks:
            config = dict(CONFIGS[(key, det)][i])
            extra = {"phase": int(PHASE[3] * config["clock"])} if det == "ADWIN" else {}
            reference = run_reference(errors, lambda: DETECTOR_CLASS[det](**config, **extra))
            assert np.array_equal(reference, run_detector(errors, (det, config), stream=3)), (key, det, config)
            checks += 1
print(f"compiled detectors match the classes on {checks} runs")

# built once here, so forked workers share them
for c in CONFIGS[(BENCHMARKS[0], "KSWIN")]:
    kswin_draws(c["window_size"], c["stat_size"], 0, c["seed"])
    if c["stat_size"] not in _KS_TABLES:
        _KS_TABLES[c["stat_size"]] = ks_pvalue_table(c["stat_size"])
''')

md(r"""
### 6.2 False-alarm rate of every configuration
""")

code(r'''
def calibration_job(job):
    """Worker: how many false alarms does one configuration raise on in-control traffic?"""
    benchmark, arm, detector, config_index = job
    config = CONFIGS[(benchmark, detector)][config_index]
    factory = make_detector(detector, config)
    alarms = samples = 0
    for domain in CALIBRATION_DOMAINS[benchmark]:
        stream = CALIBRATION_STREAMS[(benchmark, arm, domain)]
        alarms += len(run_detector(stream, factory))
        samples += len(stream)
    return alarms, samples


jobs = [(key, arm, det, i)
        for key in BENCHMARKS for arm in ARMS for det in DETECTORS
        for i in range(len(CONFIGS[(key, det)]))]

print(f"{len(jobs):,} calibration runs over {CALIBRATION_LENGTH:,} samples each, "
      f"on {N_JOBS} cores ...", flush=True)
started = time.time()
with Pool(N_JOBS) as pool:
    measured = pool.map(calibration_job, jobs, chunksize=4)
print(f"  {time.time() - started:.0f}s")

CALIBRATION_TABLE = pd.DataFrame(jobs, columns=["key", "arm", "detector", "config"])
CALIBRATION_TABLE["false alarms"] = [m[0] for m in measured]
CALIBRATION_TABLE["samples"] = [m[1] for m in measured]
# a configuration that never fires has an infinite ARL0; the band excludes it
CALIBRATION_TABLE["arl0"] = np.where(
    CALIBRATION_TABLE["false alarms"] > 0,
    CALIBRATION_TABLE["samples"] / CALIBRATION_TABLE["false alarms"].clip(lower=1),
    np.inf)
CALIBRATION_TABLE["benchmark"] = CALIBRATION_TABLE["key"].map(PRETTY)
save_table(CALIBRATION_TABLE.drop(columns="key"), "calibration")

print("\nin-control ARL0 reachable on the intact arm")
summary = (CALIBRATION_TABLE[CALIBRATION_TABLE["arm"] == "intact"]
           .assign(silent=lambda d: ~np.isfinite(d["arl0"]))
           .groupby(["benchmark", "detector"])
           .agg(configs=("config", "size"),
                silent=("silent", "sum"),
                loudest=("arl0", "min"),
                quietest_finite=("arl0", lambda s: s[np.isfinite(s)].max()))
           .reset_index())
print(summary.to_string(index=False))
''')

md(r"""
### 6.3 Reachable rates
""")

code(r'''
FLOORS = save_table(summary, "floors")
pivot = FLOORS.pivot(index="benchmark", columns="detector", values="quietest_finite")
print("quietest in-control ARL0 that still raised an alarm (intact arm)")
print(pivot.reindex(columns=DETECTORS).round(0).to_string())
print(f"\nconfigurations silent for all {CALIBRATION_LENGTH:,} in-control samples")
print(FLOORS.pivot(index="benchmark", columns="detector", values="silent")
      .reindex(columns=DETECTORS).to_string())
''')

# ----------------------------------------------------------------------------- selection
md(r"""
## 7. Two ways to calibrate
""")

code(r'''
SELECTION_COLUMNS = ["n_drifts", "n_caught", "delay_sum", "delay_n", "false_alarms",
                     "exposed"]


def selection_job(job):
    """Worker: one configuration over every order of one arm, kept per order."""
    benchmark, arm, detector, config_index = job
    config = CONFIGS[(benchmark, detector)][config_index]
    factory = make_detector(detector, config)
    delta_max = DELTA_MAX[benchmark]
    out = np.zeros((len(ORDERS[benchmark]), len(SELECTION_COLUMNS)))
    for i in range(len(ORDERS[benchmark])):
        errors, boundaries = build_stream(benchmark, i, arm, 0)
        r = score_alarms(run_detector(errors, factory, stream=i), boundaries, delta_max, len(errors))
        finite = np.isfinite(r["delay"])
        out[i] = (r["n_drifts"], r["n_caught"], float(r["delay"][finite].sum()),
                  int(finite.sum()), r["false_alarms"], r["exposed"])
    return out


selection_jobs = [(key, arm, det, i)
                  for key in BENCHMARKS for arm in ARMS for det in DETECTORS
                  for i in range(len(CONFIGS[(key, det)]))]

print(f"{len(selection_jobs):,} configurations over every order, on {N_JOBS} cores ...",
      flush=True)
started = time.time()
with Pool(N_JOBS) as pool:
    per_order = pool.map(selection_job, selection_jobs, chunksize=2)
print(f"  {time.time() - started:.0f}s")

# (n_configs, n_orders, 6) per detector, so a fold's tuning sum is one slice
SELECTION_STATS = {}
for job, stats in zip(selection_jobs, per_order):
    SELECTION_STATS.setdefault(job[:3], {})[job[3]] = stats
SELECTION_STATS = {k: np.stack([v[i] for i in range(len(v))])
                   for k, v in SELECTION_STATS.items()}
del per_order

_TUNING = {}


def tuning(benchmark, arm, detector, fold):
    """(recall, mean delay, ARL0) per configuration over the three tuning folds."""
    hit = _TUNING.get((benchmark, arm, detector, fold))
    if hit is not None:
        return hit
    agg = SELECTION_STATS[(benchmark, arm, detector)][:, TUNING_ORDERS[(benchmark, fold)],
                                                      :].sum(axis=1)
    drifts, caught, delay_sum, delay_n, fa, exposed = agg.T
    recall = caught / np.maximum(drifts, 1)
    delay = np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf)
    arl0 = np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf)
    _TUNING[(benchmark, arm, detector, fold)] = (recall, delay, arl0)
    return recall, delay, arl0


rows = []
for key in BENCHMARKS:
    for arm in ARMS:
        for det in DETECTORS:
            recall, delay, arl0 = tuning(key, arm, det, 0)
            finite = np.isfinite(arl0)
            rows.append({"benchmark": PRETTY[key], "arm": arm, "detector": det,
                         "configs": len(recall),
                         "recall min": recall.min(), "recall max": recall.max(),
                         "arl0 loudest": arl0.min(),
                         "arl0 quietest finite": arl0[finite].max() if finite.any() else np.nan,
                         "silent configs": int((~finite).sum())})
TUNING_RANGE = save_table(pd.DataFrame(rows), "tuning_range")
print("\nrecall each detector can be tuned to on fold 0's tuning orders, budget ignored")
print(TUNING_RANGE[TUNING_RANGE["arm"] == "intact"]
      .pivot(index="benchmark", columns="detector", values="recall max")
      .reindex(columns=DETECTORS).round(3).to_string())
print("\nlowest recall reachable (a floor above a target makes Mode B overshoot)")
print(TUNING_RANGE[TUNING_RANGE["arm"] == "intact"]
      .pivot(index="benchmark", columns="detector", values="recall min")
      .reindex(columns=DETECTORS).round(3).to_string())
''')

code(r'''
def choose_budget(benchmark, arm, detector, fold, arl0_target):
    """Mode A: highest recall inside the band."""
    recall, delay, arl0 = tuning(benchmark, arm, detector, fold)
    ok = np.flatnonzero((arl0 >= arl0_target) & (arl0 <= BAND_WIDTH * arl0_target))
    if not len(ok):
        return None
    distance = np.abs(arl0[ok] / arl0_target - 1.0)
    return int(ok[np.lexsort((distance, delay[ok], -recall[ok]))[0]])


def choose_recall(benchmark, arm, detector, fold, recall_target):
    """Mode B: quietest configuration reaching at least the target recall."""
    recall, delay, arl0 = tuning(benchmark, arm, detector, fold)
    ok = np.flatnonzero(recall >= recall_target)
    if not len(ok):
        return None
    quiet = np.where(np.isfinite(arl0[ok]), arl0[ok], np.inf)
    return int(ok[np.lexsort((delay[ok], -quiet))[0]])


RECALL_TARGETS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

rows = []
for key in BENCHMARKS:
    for arm in ARMS:
        for det in DETECTORS:
            for target in ARL0_TARGETS:
                n = sum(choose_budget(key, arm, det, f, target) is not None
                        for f in range(N_FOLDS))
                rows.append({"benchmark": PRETTY[key], "arm": arm, "detector": det,
                             "mode": "budget", "target": target, "folds reachable": n})
            for target in RECALL_TARGETS:
                n = sum(choose_recall(key, arm, det, f, target) is not None
                        for f in range(N_FOLDS))
                rows.append({"benchmark": PRETTY[key], "arm": arm, "detector": det,
                             "mode": "recall", "target": target, "folds reachable": n})
REACHABLE = save_table(pd.DataFrame(rows), "reachable")

print(f"an operating point is used only if all {N_FOLDS} folds yield a configuration")
for mode in ("budget", "recall"):
    sub = REACHABLE[(REACHABLE["mode"] == mode) & (REACHABLE["arm"] == "intact")]
    print(f"\nmode {mode}, intact arm: "
          f"{int((sub['folds reachable'] == N_FOLDS).sum())} of {len(sub)} points usable")
    print(sub.pivot_table(index=["benchmark", "detector"], columns="target",
                          values="folds reachable").reindex(DETECTORS, level=1).to_string())
''')

code(r'''
CHOSEN = {}
rows = []
for key in BENCHMARKS:
    for arm in ARMS:
        for det in DETECTORS:
            for mode, targets, picker in (("budget", ARL0_TARGETS, choose_budget),
                                          ("recall", RECALL_TARGETS, choose_recall)):
                for target in targets:
                    picks = [picker(key, arm, det, f, target) for f in range(N_FOLDS)]
                    usable = all(p is not None for p in picks)
                    CHOSEN[(key, arm, det, mode, target)] = picks if usable else None
                    row = {"benchmark": PRETTY[key], "arm": arm, "detector": det,
                           "mode": mode, "target": target, "usable": usable}
                    if usable:
                        for f, p in enumerate(picks):
                            recall, delay, arl0 = tuning(key, arm, det, f)
                            row[f"fold {f} arl0"] = float(arl0[p])
                            row[f"fold {f} recall"] = float(recall[p])
                        row["distinct configs"] = len(set(picks))
                        row["config fold 0"] = json.dumps(CONFIGS[(key, det)][picks[0]])
                    rows.append(row)
PICKS = save_table(pd.DataFrame(rows), "chosen_configs")
print(f"operating points usable on all {N_FOLDS} folds: "
      f"{int(PICKS['usable'].sum())} of {len(PICKS)}")
print(PICKS[PICKS["arm"] == "intact"].groupby(["mode", "detector"])["usable"]
      .agg(["sum", "size"]).to_string())
''')

# ----------------------------------------------------------------------------- report
md(r"""
## 8. Results on the held-out folds
""")

code(r'''
N_ROTATIONS = 100


def report_job(job):
    """Worker: one configuration over one fold's scored streams."""
    benchmark, arm, detector, config_index, fold = job
    config = CONFIGS[(benchmark, detector)][config_index]
    factory = make_detector(detector, config)
    delta_max = DELTA_MAX[benchmark]
    rng = np.random.default_rng(SEED + 991 + 13 * fold + config_index)

    per_stream, caught, delay, delta_p, null, stream = [], [], [], [], [], []
    for order_index, replicate in scoring_streams(benchmark, arm, fold):
        errors, boundaries = build_stream(benchmark, order_index, arm, replicate)
        alarms = run_detector(errors, factory, stream=order_index + 1000 * replicate)
        r = score_alarms(alarms, boundaries, delta_max, len(errors))
        finite = np.isfinite(r["delay"])

        null_hits = np.zeros(len(boundaries))
        if len(alarms):
            for shift in rng.integers(0, len(errors), N_ROTATIONS):
                null_hits += caught_flags(
                    rotate_alarms(alarms, int(shift), len(errors)), boundaries, delta_max)
        null_hits /= N_ROTATIONS
        per_stream.append((r["n_drifts"], r["n_caught"], float(r["delay"][finite].sum()),
                           int(finite.sum()), r["n_alarms"], r["false_alarms"],
                           r["exposed"], null_hits.sum()))
        caught.append(r["caught"])
        delay.append(r["delay"])
        delta_p.append(transition_sizes(benchmark, ORDERS[benchmark][order_index]))
        null.append(null_hits)
        stream.append(np.full(len(boundaries), fold * 10_000 + order_index * 10 + replicate))
    return (np.array(per_stream, dtype=float), np.concatenate(caught),
            np.concatenate(delay), np.concatenate(delta_p), np.concatenate(null),
            np.concatenate(stream))


report_meta = [(key, arm, det, mode, target)
               for key in BENCHMARKS for arm in ARMS for det in DETECTORS
               for mode, targets in (("budget", ARL0_TARGETS), ("recall", RECALL_TARGETS))
               for target in targets
               if CHOSEN[(key, arm, det, mode, target)] is not None]

unique_jobs = sorted({(key, arm, det, CHOSEN[(key, arm, det, mode, target)][f], f)
                      for key, arm, det, mode, target in report_meta
                      for f in range(N_FOLDS)})
print(f"{len(unique_jobs):,} distinct fold runs (for {len(report_meta):,} operating "
      f"points), {N_ROTATIONS} rotations each, on {N_JOBS} cores ...", flush=True)
started = time.time()
with Pool(N_JOBS) as pool:
    unique_reports = pool.map(report_job, unique_jobs, chunksize=1)
print(f"  {time.time() - started:.0f}s")
REPORTS = dict(zip(unique_jobs, unique_reports))
PER_STREAM = {}
''')

code(r'''
STREAM_COLUMNS = ["n_drifts", "n_caught", "delay_sum", "delay_n",
                  "n_alarms", "false_alarms", "exposed", "null_caught"]

summary_rows, event_frames = [], []
for key, arm, det, mode, target in report_meta:
    picks = CHOSEN[(key, arm, det, mode, target)]
    parts = [REPORTS[(key, arm, det, picks[f], f)] for f in range(N_FOLDS)]
    stats = np.concatenate([p[0] for p in parts])
    caught = np.concatenate([p[1] for p in parts])
    delay = np.concatenate([p[2] for p in parts])
    delta_p = np.concatenate([p[3] for p in parts])
    null = np.concatenate([p[4] for p in parts])
    stream = np.concatenate([p[5] for p in parts])
    PER_STREAM[(key, arm, det, mode, target)] = stats
    col = {name: stats[:, i] for i, name in enumerate(STREAM_COLUMNS)}

    n_drifts = col["n_drifts"].sum()
    n_caught = col["n_caught"].sum()
    recall = n_caught / n_drifts
    fa = col["false_alarms"].sum()
    exposed = col["exposed"].sum()
    mean_delay = (col["delay_sum"].sum() / col["delay_n"].sum()
                  if col["delay_n"].sum() else np.nan)

    summary_rows.append({
        "benchmark": PRETTY[key], "arm": arm, "detector": det,
        "mode": mode, "target": target,
        "streams": len(stats), "drifts": int(n_drifts), "caught": int(n_caught),
        "episode recall": recall,
        "null recall": col["null_caught"].sum() / n_drifts,
        "skill": recall - col["null_caught"].sum() / n_drifts,
        "mean delay": mean_delay,
        "median delay": float(np.nanmedian(delay)) if n_caught else np.nan,
        "mean ndt": mean_delay / DELTA_MAX[key] if np.isfinite(mean_delay) else np.nan,
        "alarms": int(col["n_alarms"].sum()),
        "false alarms": int(fa),
        "achieved arl0": (exposed / fa) if fa else np.inf,
        "achieved fa per 1000": 1000.0 * fa / exposed,
        "distinct configs": len(set(picks)),
    })
    event_frames.append(pd.DataFrame({
        "benchmark": PRETTY[key], "arm": arm, "detector": det, "mode": mode,
        "target": target, "stream": stream, "delta p": delta_p, "caught": caught,
        "delay": delay, "null caught": null}))

RESULTS_TABLE = pd.DataFrame(summary_rows)
EVENTS = pd.concat(event_frames, ignore_index=True)
save_table(EVENTS, "events")

BUDGET = RESULTS_TABLE[RESULTS_TABLE["mode"] == "budget"].copy()
BUDGET["arl0 target"] = BUDGET["target"].astype(int)
ISORECALL = RESULTS_TABLE[RESULTS_TABLE["mode"] == "recall"].copy()
ISORECALL["recall target"] = ISORECALL["target"]

INTACT = BUDGET[BUDGET["arm"] == "intact"].copy()
print("mode A, episode recall, intact arm")
print(INTACT.pivot_table(index=["benchmark", "detector"], columns="arl0 target",
                         values="episode recall").to_string())
print("\nmode B, false alarms per 1,000 needed to reach a target recall, intact arm")
print(ISORECALL[ISORECALL["arm"] == "intact"]
      .pivot_table(index=["benchmark", "detector"], columns="recall target",
                   values="achieved fa per 1000").to_string())
''')

md(r"""
### 8.1 Calibration transfer
""")

code(r'''
transfer = BUDGET.replace(np.inf, np.nan).dropna(subset=["achieved arl0"]).copy()
transfer["ratio"] = transfer["achieved arl0"] / transfer["arl0 target"]
save_table(transfer[["benchmark", "arm", "detector", "arl0 target", "achieved arl0",
                     "achieved fa per 1000", "ratio"]], "fa_transfer")

print("achieved ARL0 / target, median by detector and arm "
      "(1.0 = exact; the band allows up to 3.0)")
print(transfer.pivot_table(index="detector", columns="arm", values="ratio",
                           aggfunc="median").reindex(DETECTORS).round(2).to_string())

violated = transfer[transfer["ratio"] < 1.0]
print(f"\noperating points that came in noisier than the budget: "
      f"{len(violated)} of {len(transfer)}"
      + (f", worst {violated['ratio'].min():.2f}x" if len(violated) else ""))

spread = (transfer[transfer["arm"] == "intact"]
          .groupby(["benchmark", "arl0 target"])
          .agg(detectors=("detector", "size"), lowest=("achieved arl0", "min"),
               highest=("achieved arl0", "max")))
spread["spread"] = spread["highest"] / spread["lowest"]
print("\nspread of achieved ARL0 between detectors within one cell, intact arm")
print(spread.round(2).to_string())
COMPARABLE_SPREAD = 3.0
print(f"\ncells where the spread exceeds {COMPARABLE_SPREAD:.0f}x and the comparison is "
      f"not at a common rate: {int((spread['spread'] > COMPARABLE_SPREAD).sum())}")
''')

code(r'''
fig, ax = plt.subplots(figsize=(5.2, 3.0))
for det in DETECTORS:
    sub = transfer[(transfer["arm"] == "intact") & (transfer["detector"] == det)]
    ax.scatter(sub["arl0 target"], sub["ratio"], s=14, color=DETECTOR_COLOUR[det],
               label=det, alpha=0.85, edgecolors="none")
ax.axhline(1.0, color=GREY_TEXT, lw=1.0)
ax.axhspan(1.0, BAND_WIDTH, color=GREY_TEXT, alpha=0.10, lw=0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(ARL0_TARGETS)
ax.set_xticklabels([f"{t:,}" for t in ARL0_TARGETS], rotation=45)
ax.set_xlabel("false-alarm budget (samples between false alarms)")
ax.set_ylabel("achieved / target")
ax.set_title("calibration transfer to the held-out folds, intact arm")
ax.legend(frameon=False, ncol=3, fontsize=7)
tidy(ax)
save_figure(fig, "fa_transfer")
plt.close(fig)
''')

md(r"""
### 8.2 Complete cells
""")

code(r'''
counts = (INTACT.groupby(["benchmark", "arl0 target"])["detector"].nunique()
          .rename("detectors").reset_index())
counts["complete"] = counts["detectors"] == len(DETECTORS)
missing = []
for _, row in counts.iterrows():
    have = set(INTACT[(INTACT["benchmark"] == row["benchmark"])
                      & (INTACT["arl0 target"] == row["arl0 target"])]["detector"])
    missing.append(", ".join(d for d in DETECTORS if d not in have) or "-")
counts["missing"] = missing
CELLS = save_table(counts, "cells")
print(CELLS.to_string(index=False))
COMPLETE = {(r.benchmark, r["arl0 target"]) for _, r in CELLS.iterrows() if r["complete"]}
print(f"\ncomplete cells: {len(COMPLETE)} of {len(CELLS)}")
INTACT["complete cell"] = [
    (b, t) in COMPLETE for b, t in zip(INTACT["benchmark"], INTACT["arl0 target"])]
''')

md(r"""
### 8.3 Cluster bootstrap
""")

code(r'''
N_BOOTSTRAP = 2000


def bootstrap_interval(stats, rng):
    """Percentile intervals for recall and mean delay, resampling whole streams."""
    n = len(stats)
    idx = rng.integers(0, n, size=(N_BOOTSTRAP, n))
    drifts = stats[:, 0][idx].sum(axis=1)
    caught = stats[:, 1][idx].sum(axis=1)
    delay_sum = stats[:, 2][idx].sum(axis=1)
    delay_n = stats[:, 3][idx].sum(axis=1)
    recall = caught / np.where(drifts > 0, drifts, np.nan)
    delay = delay_sum / np.where(delay_n > 0, delay_n, np.nan)
    return (np.nanpercentile(recall, [2.5, 97.5]),
            np.nanpercentile(delay, [2.5, 97.5]))


rng = np.random.default_rng(SEED + 4242)
lo_r, hi_r, lo_d, hi_d = [], [], [], []
for _, row in RESULTS_TABLE.iterrows():
    key = next(k for k in BENCHMARKS if PRETTY[k] == row["benchmark"])
    stats = PER_STREAM[(key, row["arm"], row["detector"], row["mode"], row["target"])]
    (rl, rh), (dl, dh) = bootstrap_interval(stats, rng)
    lo_r.append(rl); hi_r.append(rh); lo_d.append(dl); hi_d.append(dh)
RESULTS_TABLE["recall lo"] = lo_r
RESULTS_TABLE["recall hi"] = hi_r
RESULTS_TABLE["delay lo"] = lo_d
RESULTS_TABLE["delay hi"] = hi_d
save_table(RESULTS_TABLE, "results")

BUDGET = RESULTS_TABLE[RESULTS_TABLE["mode"] == "budget"].copy()
BUDGET["arl0 target"] = BUDGET["target"].astype(int)
ISORECALL = RESULTS_TABLE[RESULTS_TABLE["mode"] == "recall"].copy()
ISORECALL["recall target"] = ISORECALL["target"]
INTACT = BUDGET[BUDGET["arm"] == "intact"].copy()
INTACT["complete cell"] = [
    (b, t) in COMPLETE for b, t in zip(INTACT["benchmark"], INTACT["arl0 target"])]

show = INTACT[INTACT["complete cell"]].copy()
show["recall (95% CI)"] = [f"{r:.3f} [{a:.3f}, {b:.3f}]" for r, a, b
                           in zip(show["episode recall"], show["recall lo"],
                                  show["recall hi"])]
print("complete cells, intact arm")
print(show.pivot_table(index=["benchmark", "arl0 target"], columns="detector",
                       values="recall (95% CI)", aggfunc="first")
      .reindex(columns=DETECTORS).to_string())
''')

# ----------------------------------------------------------------------------- figure 1
md(r"""
## 9. Question 1 — drifts caught at a fixed rate
""")

code(r'''
fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(9.8, 3.2), sharey=True)
for ax, key in zip(axes, BENCHMARKS):
    for det in DETECTORS:
        sub = (INTACT[(INTACT["benchmark"] == PRETTY[key]) & (INTACT["detector"] == det)]
               .sort_values("arl0 target"))
        if sub.empty:
            continue
        ax.fill_between(sub["arl0 target"], sub["recall lo"], sub["recall hi"],
                        color=DETECTOR_COLOUR[det], alpha=0.13, lw=0)
        ax.plot(sub["arl0 target"], sub["episode recall"], lw=1.3,
                color=DETECTOR_COLOUR[det], label=det, zorder=3)
        full = sub[sub["complete cell"]]
        part = sub[~sub["complete cell"]]
        ax.plot(full["arl0 target"], full["episode recall"], "o", ms=3.8,
                color=DETECTOR_COLOUR[det], zorder=4)
        ax.plot(part["arl0 target"], part["episode recall"], "o", ms=3.8, mfc="white",
                mec=DETECTOR_COLOUR[det], mew=1.0, zorder=4)
    ax.set_xscale("log")
    ax.set_xticks(ARL0_TARGETS)
    ax.set_xticklabels([f"{t:,}" for t in ARL0_TARGETS], rotation=45)
    ax.set_xlabel("false-alarm budget\n(samples between false alarms)")
    ax.set_title(PRETTY[key])
    ax.set_ylim(-0.03, 1.03)
    tidy(ax)
axes[0].set_ylabel("episode recall\n(fraction of domain changes caught)")
axes[0].legend(frameon=False, loc="upper right", ncol=2)
save_figure(fig, "caught_vs_fa")
plt.close(fig)
''')

md(r"""
### 9.1 In counts
""")

code(r'''
counts_table = (show.assign(**{"caught / drifts": [
                    f"{int(c):,} / {int(d):,}" for c, d in zip(show["caught"],
                                                               show["drifts"])]})
                .pivot_table(index=["benchmark", "arl0 target"], columns="detector",
                             values="caught / drifts", aggfunc="first")
                .reindex(columns=DETECTORS))
print("domain changes caught, intact arm, complete cells")
print(counts_table.to_string())
save_table(show[["benchmark", "arl0 target", "detector", "streams", "drifts", "caught",
                 "episode recall", "recall lo", "recall hi", "null recall", "skill",
                 "mean delay", "delay lo", "delay hi", "alarms", "false alarms",
                 "achieved arl0", "achieved fa per 1000"]], "primary_intact")
''')

md(r"""
### 9.2 Skill over the rotation null
""")

code(r'''
fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(9.8, 3.2), sharey=True)
for ax, key in zip(axes, BENCHMARKS):
    ax.axhline(0.0, color=GREY_TEXT, lw=1.0, ls=(0, (4, 3)), zorder=1)
    for det in DETECTORS:
        sub = (INTACT[(INTACT["benchmark"] == PRETTY[key]) & (INTACT["detector"] == det)]
               .sort_values("arl0 target"))
        if sub.empty:
            continue
        ax.plot(sub["arl0 target"], sub["skill"], marker="o", ms=3.8, lw=1.3,
                color=DETECTOR_COLOUR[det], label=det, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(ARL0_TARGETS)
    ax.set_xticklabels([f"{t:,}" for t in ARL0_TARGETS], rotation=45)
    ax.set_xlabel("false-alarm budget\n(samples between false alarms)")
    ax.set_title(PRETTY[key])
    tidy(ax)
axes[0].set_ylabel("skill\n(recall minus rotation null)")
axes[0].legend(frameon=False, loc="upper right", ncol=2)
save_figure(fig, "skill_vs_fa")
plt.close(fig)

print("recall and the rotation null it is measured against, intact arm, complete cells")
print(show.assign(**{"recall / null": [f"{r:.3f} / {n:.3f}" for r, n
                                       in zip(show["episode recall"],
                                              show["null recall"])]})
      .pivot_table(index=["benchmark", "arl0 target"], columns="detector",
                   values="recall / null", aggfunc="first")
      .reindex(columns=DETECTORS).to_string())
''')

# ----------------------------------------------------------------------------- figure 2
md(r"""
## 10. Question 2 — what a fixed recall costs
""")

code(r'''
ISO = ISORECALL[ISORECALL["arm"] == "intact"].copy()

fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(9.8, 3.2), sharey=True)
for ax, key in zip(axes, BENCHMARKS):
    panel = ISO[ISO["benchmark"] == PRETTY[key]]
    for det in DETECTORS:
        sub = panel[panel["detector"] == det].sort_values("recall target")
        if sub.empty:
            continue
        ax.plot(sub["recall target"], sub["achieved fa per 1000"], marker="o", ms=3.8,
                lw=1.3, color=DETECTOR_COLOUR[det], label=det, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("target episode recall")
    ax.set_title(PRETTY[key])
    tidy(ax)
axes[0].set_ylabel("false alarms per 1,000 samples\nspent to reach it")
if axes[0].get_legend_handles_labels()[0]:
    axes[0].legend(frameon=False, loc="upper left", ncol=2)
save_figure(fig, "isorecall_cost")
plt.close(fig)

fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(9.8, 3.2))
for ax, key in zip(axes, BENCHMARKS):
    panel = ISO[ISO["benchmark"] == PRETTY[key]]
    for det in DETECTORS:
        sub = panel[panel["detector"] == det].sort_values("recall target")
        if sub.empty:
            continue
        ax.errorbar(sub["recall target"], sub["mean delay"],
                    yerr=[sub["mean delay"] - sub["delay lo"],
                          sub["delay hi"] - sub["mean delay"]],
                    marker="o", ms=3.8, lw=1.3, elinewidth=0.7, capsize=1.5,
                    color=DETECTOR_COLOUR[det], label=det, zorder=3)
    ax.set_xlabel("target episode recall")
    ax.set_title(PRETTY[key])
    ax.set_ylim(0, DELTA_MAX[key])
    tidy(ax)
    ax.set_ylabel("mean delay (samples)" if key == BENCHMARKS[0] else "")
if axes[0].get_legend_handles_labels()[0]:
    axes[0].legend(frameon=False, loc="upper left", ncol=2)
save_figure(fig, "isorecall_delay")
plt.close(fig)
''')

md(r"""
### 10.1 As a table
""")

code(r'''
iso = ISO.copy()
iso["delivered"] = iso["episode recall"]
iso["overshoot"] = iso["delivered"] - iso["recall target"]

wide = []
for (b, t), g in iso.groupby(["benchmark", "recall target"]):
    row = {"benchmark": b, "target recall": t}
    seen = g.set_index("detector")
    for d in DETECTORS:
        row[f"{d} fa"] = float(seen.loc[d, "achieved fa per 1000"]) if d in seen.index else np.nan
        row[f"{d} delay"] = float(seen.loc[d, "mean delay"]) if d in seen.index else np.nan
    row["detectors"] = int(len(seen))
    cheap = {d: row[f"{d} fa"] for d in DETECTORS if np.isfinite(row[f"{d} fa"])}
    quick = {d: row[f"{d} delay"] for d in DETECTORS if np.isfinite(row[f"{d} delay"])}
    row["cheapest"] = min(cheap, key=cheap.get) if cheap else "-"
    row["fastest"] = min(quick, key=quick.get) if quick else "-"
    wide.append(row)
MATCHED = save_table(pd.DataFrame(wide), "iso_recall")

print("false alarms per 1,000 spent to reach a target recall, intact arm")
print(iso.pivot_table(index=["benchmark", "recall target"], columns="detector",
                      values="achieved fa per 1000").reindex(columns=DETECTORS)
      .round(2).to_string())
print("\nmean delay in samples at that target recall")
print(iso.pivot_table(index=["benchmark", "recall target"], columns="detector",
                      values="mean delay").reindex(columns=DETECTORS)
      .round(0).to_string())
print("\ndelivered recall minus target (a floor above the target forces an overshoot)")
print(iso.pivot_table(index=["benchmark", "recall target"], columns="detector",
                      values="overshoot").reindex(columns=DETECTORS)
      .round(3).to_string())
print("\ncheapest and fastest per cell")
print(MATCHED[["benchmark", "target recall", "detectors", "cheapest", "fastest"]]
      .to_string(index=False))
''')

# ----------------------------------------------------------------------------- covariates
md(r"""
## 11. Controls
### 11.1 Recall against drift size
""")

code(r'''
HEADLINE_ARL0 = 1000

bins = np.array([0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 1.0])
centres = np.sqrt(np.maximum(bins[:-1], 0.005) * bins[1:])

fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(9.8, 3.2), sharey=True)
events = EVENTS[(EVENTS["arm"] == "intact") & (EVENTS["mode"] == "budget")
                & (EVENTS["target"] == HEADLINE_ARL0)]
for ax, key in zip(axes, BENCHMARKS):
    sub = events[events["benchmark"] == PRETTY[key]]
    sub = sub.assign(bin=pd.cut(sub["delta p"], bins, labels=False, include_lowest=True))
    for det in DETECTORS:
        grouped = sub[sub["detector"] == det].groupby("bin")["caught"].agg(["mean", "size"])
        grouped = grouped[grouped["size"] >= 30]
        if grouped.empty:
            continue
        ax.plot(centres[grouped.index.astype(int)], grouped["mean"], marker="o", ms=3.8,
                lw=1.3, color=DETECTOR_COLOUR[det], label=det)
    ax.set_xscale("log")
    ax.set_xlabel("size of the drift, |change in error rate|")
    ax.set_title(PRETTY[key])
    ax.set_ylim(-0.03, 1.03)
    tidy(ax)
axes[0].set_ylabel(f"episode recall at one false\nalarm per {HEADLINE_ARL0:,}")
axes[0].legend(frameon=False, loc="upper left")
save_figure(fig, "caught_vs_drift_size")
plt.close(fig)

''')

code(r'''
SMALL_DELTA_P = 0.02
MIN_SUBSET_EVENTS = 30


def subset_interval(caught, stream, rng):
    """Percentile interval for a recall over a selection of events, resampling the streams
    they came from."""
    ids = np.unique(stream)
    per = [caught[stream == i] for i in ids]
    idx = rng.integers(0, len(ids), size=(N_BOOTSTRAP, len(ids)))
    est = np.array([np.concatenate([per[j] for j in row]).mean() for row in idx])
    return np.percentile(est, [2.5, 97.5])


rng = np.random.default_rng(SEED + 5151)
all_recall = INTACT.set_index(["benchmark", "arl0 target", "detector"])["episode recall"]
rows = []
tiny = EVENTS[(EVENTS["arm"] == "intact") & (EVENTS["mode"] == "budget")
              & (EVENTS["delta p"].abs() < SMALL_DELTA_P)]
for (bench, target, det), g in tiny.groupby(["benchmark", "target", "detector"]):
    if len(g) < MIN_SUBSET_EVENTS:
        continue
    lo, hi = subset_interval(g["caught"].to_numpy(), g["stream"].to_numpy(), rng)
    rows.append({"benchmark": bench, "arl0 target": int(target), "detector": det,
                 "events": len(g), "recall": g["caught"].mean(), "recall lo": lo,
                 "recall hi": hi, "null recall": g["null caught"].mean(),
                 "skill": g["caught"].mean() - g["null caught"].mean(),
                 "all recall": all_recall[(bench, int(target), det)]})
SMALL = save_table(pd.DataFrame(rows), "small_subset")
print(f"changes with |delta p| < {SMALL_DELTA_P}, at least {MIN_SUBSET_EVENTS} events, "
      "intact arm: recall [95% CI], skill, and recall on all changes")
SMALL["cell"] = [f"{r:.3f} [{a:.2f}, {b:.2f}]  {s:+.3f}  {o:.3f}" for r, a, b, s, o in zip(
    SMALL["recall"], SMALL["recall lo"], SMALL["recall hi"], SMALL["skill"], SMALL["all recall"])]
print(SMALL.pivot_table(index=["benchmark", "arl0 target"], columns="detector", values="cell",
                        aggfunc="first").reindex(columns=DETECTORS).to_string())
''')

md(r"""
### 11.2 Traffic texture
""")

code(r'''
head = BUDGET[BUDGET["arl0 target"] == HEADLINE_ARL0]
arm_fill = {"intact": "#2a78d6", "blocks-permuted": "#8aa8c9", "shuffled": "#ccd6e2"}

fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(9.8, 3.0), sharey=True)
width = 0.26
for ax, key in zip(axes, BENCHMARKS):
    sub = head[head["benchmark"] == PRETTY[key]]
    complete = [d for d in DETECTORS
                if sub[sub["detector"] == d]["arm"].nunique() == len(ARMS)]
    x = np.arange(len(complete))
    for j, arm in enumerate(ARMS):
        values = [float(sub[(sub["detector"] == d) & (sub["arm"] == arm)]
                        ["episode recall"].iloc[0]) for d in complete]
        ax.bar(x + (j - 1) * width, values, width, color=arm_fill[arm],
               label=arm if key == BENCHMARKS[0] else None)
    ax.set_xticks(x)
    ax.set_xticklabels(complete, rotation=30, ha="right")
    ax.set_title(f"{PRETTY[key]}, one false alarm per {HEADLINE_ARL0:,}")
    ax.set_ylim(0, 1.0)
    tidy(ax)
axes[0].set_ylabel("episode recall")
if axes[0].get_legend_handles_labels()[0]:
    axes[0].legend(frameon=False, fontsize=7)
save_figure(fig, "texture_arms")
plt.close(fig)

rows = []
for key in BENCHMARKS:
    sub = head[head["benchmark"] == PRETTY[key]]
    for det in DETECTORS:
        d = sub[sub["detector"] == det]
        if d["arm"].nunique() < len(ARMS):
            continue
        rows.append({"benchmark": PRETTY[key], "detector": det,
                     **{arm: float(d[d["arm"] == arm]["episode recall"].iloc[0])
                        for arm in ARMS}})
TEXTURE = pd.DataFrame(rows)
if not TEXTURE.empty:
    TEXTURE["intact - shuffled"] = TEXTURE["intact"] - TEXTURE["shuffled"]
save_table(TEXTURE, "texture_arms")
print(TEXTURE.to_string(index=False))
''')

md(r"""
### 11.3 Shared domains
""")

code(r'''
rows = []
for key in BENCHMARKS:
    for det in DETECTORS:
        for target in ARL0_TARGETS:
            picks = CHOSEN[(key, "intact", det, "budget", target)]
            if picks is None:
                continue
            for f in range(N_FOLDS):
                recall, _, _ = tuning(key, "intact", det, f)
                held = REPORTS[(key, "intact", det, picks[f], f)][0]
                scored = held[:, 1].sum() / held[:, 0].sum()
                rows.append({"benchmark": PRETTY[key], "detector": det,
                             "arl0 target": target, "fold": f,
                             "tuning recall": float(recall[picks[f]]),
                             "scored recall": float(scored),
                             "optimism": float(recall[picks[f]] - scored)})
OPTIMISM = save_table(pd.DataFrame(rows), "selection_optimism")
print("tuning recall minus held-out recall (positive = the pick was optimistic)")
print(OPTIMISM.groupby("detector")["optimism"]
      .agg(["mean", "median", "max"]).reindex(DETECTORS).round(3).to_string())
print("\ndistinct ordered domain pairs behind the scored events, and how many exist")
for key in BENCHMARKS:
    g = TRANSITIONS[TRANSITIONS["benchmark"] == PRETTY[key]]
    n = len(DOMAINS[key])
    print(f"  {PRETTY[key]:16s} {len(set(zip(g['from'], g['to']))):5d} of "
          f"{n * (n - 1):5d} possible, from {len(ORDERS[key])} presentations")
''')

# ----------------------------------------------------------------------------- ranking
md(r"""
## 12. Ranking
""")

code(r'''
ranked = []
for key in BENCHMARKS:
    for target in ARL0_TARGETS:
        if (PRETTY[key], target) not in COMPLETE:
            continue
        sub = INTACT[(INTACT["benchmark"] == PRETTY[key])
                     & (INTACT["arl0 target"] == target)].copy()
        sub = sub.sort_values(["episode recall", "mean delay"], ascending=[False, True])
        sub["rank"] = np.arange(1, len(sub) + 1)
        ranked.append(sub[["benchmark", "detector", "arl0 target", "episode recall",
                           "recall lo", "recall hi", "skill", "mean delay",
                           "achieved arl0", "rank"]])
RANKING = save_table(pd.concat(ranked, ignore_index=True), "ranking")

n_cells = len(RANKING) // len(DETECTORS)
print(f"complete cells ranked: {n_cells}")
print(f"\nwins (rank 1) out of {n_cells}")
print(RANKING[RANKING["rank"] == 1].groupby("detector").size()
      .reindex(DETECTORS).fillna(0).astype(int).to_string())
print(f"\nmean rank, each detector over the same {n_cells} cells")
print(RANKING.groupby("detector")["rank"].mean().reindex(DETECTORS).round(2)
      .sort_values().to_string())
print("\nrank per cell")
print(RANKING.pivot_table(index=["benchmark", "arl0 target"], columns="detector",
                          values="rank").reindex(columns=DETECTORS).astype(int).to_string())
''')

md(r"""
### 12.1 Pairwise, using every cell
""")

code(r'''
pairs = []
matrix = pd.DataFrame(0, index=DETECTORS, columns=DETECTORS)
compared = pd.DataFrame(0, index=DETECTORS, columns=DETECTORS)
for (bench, target), cell in INTACT.groupby(["benchmark", "arl0 target"]):
    by_detector = cell.set_index("detector")
    for a, b in itertools.permutations(DETECTORS, 2):
        if a not in by_detector.index or b not in by_detector.index:
            continue
        ra, rb = by_detector.loc[a], by_detector.loc[b]
        compared.loc[a, b] += 1
        better = (ra["episode recall"], -ra["mean delay"]) > (rb["episode recall"],
                                                              -rb["mean delay"])
        matrix.loc[a, b] += int(better)
        pairs.append({"benchmark": bench, "arl0 target": target, "row": a, "column": b,
                      "row recall": ra["episode recall"],
                      "column recall": rb["episode recall"], "row wins": int(better)})
PAIRWISE = save_table(pd.DataFrame(pairs), "pairwise")

print("row caught more than column, out of the budgets where both are admissible")
print(pd.DataFrame(
    [[("-" if a == b else ("n/a" if compared.loc[a, b] == 0
                           else f"{matrix.loc[a, b]}/{compared.loc[a, b]}"))
      for b in DETECTORS] for a in DETECTORS],
    index=DETECTORS, columns=DETECTORS).to_string())

total_wins = matrix.sum(axis=1)
total_comparisons = compared.sum(axis=1)
overall = pd.DataFrame({
    "comparisons": total_comparisons,
    "wins": total_wins,
    "win rate": total_wins / total_comparisons.replace(0, np.nan),
    "budgets admissible": INTACT.groupby("detector").size().reindex(DETECTORS).fillna(0)
                                .astype(int),
}).reindex(DETECTORS)
PAIRWISE_SUMMARY = save_table(overall.reset_index().rename(columns={"index": "detector"}),
                              "pairwise_summary")
print("\npairwise win rate over every cell where the detector was admissible")
print(overall.sort_values("win rate", ascending=False).round(3).to_string())
''')

code(r'''
if n_cells:
    fig, ax = plt.subplots(figsize=(5.4, 0.42 * n_cells + 1.2))
    grid = (RANKING.pivot_table(index=["benchmark", "arl0 target"], columns="detector",
                                values="rank").reindex(columns=DETECTORS))
    im = ax.imshow(grid.to_numpy(), cmap="Blues_r", vmin=1, vmax=len(DETECTORS),
                   aspect="auto")
    ax.set_xticks(range(len(DETECTORS)))
    ax.set_xticklabels(DETECTORS, rotation=30, ha="right")
    ax.set_yticks(range(len(grid)))
    ax.set_yticklabels([f"{b}, 1 per {t:,}" for b, t in grid.index])
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.to_numpy()[i, j]
            ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=8,
                    color="white" if v <= 2 else GREY_TEXT)
    ax.set_title("rank by drifts caught (1 = best), complete cells only")
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    save_figure(fig, "ranking_heatmap")
    plt.close(fig)
''')

# ----------------------------------------------------------------------------- summary
md(r"""
## 12a. Three references

**A periodic alarm.** No information at all: an alarm every L samples at a random phase. Its recall and
false-alarm rate are what a detector must beat, and the reference a rotation null cannot give for a
detector whose alarms are periodic themselves.

**Selection that never saw the scored domain.** Domains are dealt into at most six groups. For each group
the configuration is chosen on the tuning folds from the boundaries and stretches that do not touch the
group, and scored on the held-out fold's boundaries and stretches that do. The paper's own pick is scored
on the same events, so the difference is what sharing domains between tuning and scoring buys.

**Selection that never saw a change position.** The configuration whose total alarm rate on the tuning
folds lies inside the band and nearest its lower edge. A deployment can measure that.

**Two more detectors.** Page-Hinkley and HDDM-A on the error bit, under the same selection.
""")

code(r'''
PERIODS = np.unique(np.round(np.logspace(np.log10(20), np.log10(40_000), 80)).astype(int))


def periodic_job(job):
    benchmark, period = job
    rng = np.random.default_rng(SEED + 613 + int(period))
    out = np.zeros(6)
    for i in range(len(ORDERS[benchmark])):
        errors, boundaries = build_stream(benchmark, i, "intact", 0)
        alarms = np.arange(rng.integers(period), len(errors), period)
        r = score_alarms(alarms, boundaries, DELTA_MAX[benchmark], len(errors))
        finite = np.isfinite(r["delay"])
        out += (r["n_drifts"], r["n_caught"], r["delay"][finite].sum(), finite.sum(), r["false_alarms"],
                r["exposed"])
    return out


jobs = [(k, int(L)) for k in BENCHMARKS for L in PERIODS]
with Pool(N_JOBS) as pool:
    stats = dict(zip(jobs, pool.map(periodic_job, jobs, chunksize=4)))
rows = []
for key in BENCHMARKS:
    s = np.array([stats[(key, int(L))] for L in PERIODS])
    recall = s[:, 1] / s[:, 0]
    arl0 = s[:, 5] / np.maximum(s[:, 4], 1)
    fa = 1000.0 * s[:, 4] / s[:, 5]
    delay = s[:, 2] / np.maximum(s[:, 3], 1)
    for A in ARL0_TARGETS:
        ok = np.flatnonzero((arl0 >= A) & (arl0 <= BAND_WIDTH * A))
        if len(ok):
            j = ok[np.argmax(recall[ok])]
            rows.append({"benchmark": PRETTY[key], "mode": "budget", "target": A, "period": int(PERIODS[j]),
                         "recall": recall[j], "fa per 1000": fa[j], "mean delay": delay[j]})
    for rho in RECALL_TARGETS:
        ok = np.flatnonzero(recall >= rho)
        if len(ok):
            j = ok[np.argmin(fa[ok])]
            rows.append({"benchmark": PRETTY[key], "mode": "recall", "target": rho, "period": int(PERIODS[j]),
                         "recall": recall[j], "fa per 1000": fa[j], "mean delay": delay[j]})
PERIODIC = save_table(pd.DataFrame(rows), "periodic_reference")
print(PERIODIC[PERIODIC["mode"] == "recall"].pivot(index="benchmark", columns="target",
                                                   values="fa per 1000").round(3).to_string())
''')

code(r'''
N_DOMAIN_GROUPS = 6
GROUP_COLUMNS = ["n_drifts", "n_caught", "delay_sum", "delay_n", "false_alarms", "exposed"]


def domain_groups(benchmark):
    domains = DOMAINS[benchmark]
    return {d: i % N_DOMAIN_GROUPS for i, d in enumerate(domains)}


def group_job(job):
    """One configuration, every order: the six counts per order, group and side (0 away from the group,
    1 touching it)."""
    benchmark, det, config_index = job
    spec = make_detector(det, CONFIGS[(benchmark, det)][config_index])
    group_of = domain_groups(benchmark)
    G = max(group_of.values()) + 1
    out = np.zeros((len(ORDERS[benchmark]), G, 2, len(GROUP_COLUMNS)), dtype=np.float32)
    for i, order in enumerate(ORDERS[benchmark]):
        errors, boundaries = build_stream(benchmark, i, "intact", 0)
        alarms = run_detector(errors, spec, stream=i)
        r = score_alarms(alarms, boundaries, DELTA_MAX[benchmark], len(errors))
        caught = r["caught"]
        credited = np.searchsorted(alarms, boundaries[caught], side="left")
        false_alarms = np.delete(alarms, credited)
        segment = np.searchsorted(boundaries, false_alarms, side="right")
        fa = np.bincount(segment, minlength=len(order))
        lengths = np.diff(np.r_[0, boundaries, len(errors)])
        groups = np.array([group_of[d] for d in order])
        delay = np.where(caught, r["delay"], 0.0)
        for g in range(G):
            inside = groups == g
            touch = inside[:-1] | inside[1:]
            for side, b, seg in ((0, ~touch, ~inside), (1, touch, inside)):
                out[i, g, side] = (b.sum(), caught[b].sum(), delay[b].sum(), (caught & b).sum(),
                                   fa[seg].sum(), lengths[seg].sum())
    return out


def rates(agg):
    drifts, caught, delay_sum, delay_n, fa, exposed = agg.T
    return (caught / np.maximum(drifts, 1),
            np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf),
            np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf))


def pick(agg, mode, target):
    """The selection rules of section 7 on an aggregate of (configurations, 6) counts."""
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


jobs = [(k, d, i) for k in BENCHMARKS for d in DETECTORS for i in range(len(CONFIGS[(k, d)]))]
started = time.time()
with Pool(N_JOBS) as pool:
    grouped = pool.map(group_job, jobs, chunksize=4)
print(f"{len(jobs):,} configurations by domain group: {time.time() - started:.0f}s")
GROUPED = {}
for job, g in zip(jobs, grouped):
    GROUPED.setdefault(job[:2], {})[job[2]] = g
GROUPED = {k: np.stack([v[i] for i in range(len(v))]) for k, v in GROUPED.items()}
del grouped

rows = []
for key in BENCHMARKS:
    for det in DETECTORS:
        S = GROUPED[(key, det)].astype(np.float64)          # (configs, orders, groups, sides, 6)
        for mode, targets in (("budget", ARL0_TARGETS), ("recall", RECALL_TARGETS)):
            for target in targets:
                shared = CHOSEN[(key, "intact", det, mode, target)]
                if shared is None:
                    continue
                own, same = np.zeros(6), np.zeros(6)
                complete = True
                for f in range(N_FOLDS):
                    tune, score = TUNING_ORDERS[(key, f)], FOLDS[key][f]
                    for g in range(S.shape[2]):
                        c = pick(S[:, tune, g, 0, :].sum(axis=1), mode, target)
                        if c is None:
                            complete = False
                            continue
                        own += S[c, score, g, 1, :].sum(axis=0)
                        same += S[shared[f], score, g, 1, :].sum(axis=0)
                if complete:
                    rows.append({"benchmark": PRETTY[key], "detector": det, "mode": mode, "target": target,
                                 "recall shared": same[1] / same[0], "recall unseen": own[1] / own[0],
                                 "fa per 1000 shared": 1000.0 * same[4] / same[5],
                                 "fa per 1000 unseen": 1000.0 * own[4] / own[5]})
LEAVE_DOMAIN_OUT = save_table(pd.DataFrame(rows), "leave_domain_out")
print(LEAVE_DOMAIN_OUT.groupby(["benchmark", "mode"])[["recall shared", "recall unseen", "fa per 1000 shared",
                                                       "fa per 1000 unseen"]].mean().round(3).to_string())

rows = []
for key in BENCHMARKS:
    for det in DETECTORS:
        stats = SELECTION_STATS[(key, "intact", det)]       # (configs, orders, 6)
        for A in ARL0_TARGETS:
            total = np.zeros(6); complete = True
            for f in range(N_FOLDS):
                drifts, caught, _, _, fa, exposed = stats[:, TUNING_ORDERS[(key, f)], :].sum(axis=1).T
                alarms = fa + caught
                arl = np.where(alarms > 0, exposed / np.maximum(alarms, 1), np.inf)
                ok = np.flatnonzero((arl >= A) & (arl <= BAND_WIDTH * A))
                if not len(ok):
                    complete = False
                    break
                c = ok[np.argmin(arl[ok])]
                total += stats[c, FOLDS[key][f], :].sum(axis=0)
            if complete:
                rows.append({"benchmark": PRETTY[key], "detector": det, "target": A,
                             "recall": total[1] / total[0], "fa per 1000": 1000.0 * total[4] / total[5]})
LABEL_FREE = save_table(pd.DataFrame(rows), "label_free")
print(LABEL_FREE.groupby("benchmark")[["recall", "fa per 1000"]].mean().round(3).to_string())
''')

code(r'''
@njit
def page_hinkley_run(x, delta, threshold, min_instances):
    """Page 1954, on the error bit, one-sided for a rise, reset after each alarm."""
    n = 0; mean = 0.0; cum = 0.0
    out = np.empty(len(x), np.int64); k = 0
    for t in range(len(x)):
        n += 1
        mean += (x[t] - mean) / n
        cum = max(0.0, cum + x[t] - mean - delta)
        if n >= min_instances and cum > threshold:
            out[k] = t; k += 1
            n = 0; mean = 0.0; cum = 0.0
    return out[:k]


@njit
def hddm_a_run(x, confidence):
    """Frias-Blanco et al. 2015, HDDM-A, one-sided for a rise in the error rate, reset after each alarm."""
    n = 0; c = 0.0; n_min = 0; c_min = 0.0
    log_c = math.log(1.0 / confidence); log_2c = math.log(2.0 / confidence)
    out = np.empty(len(x), np.int64); k = 0
    for t in range(len(x)):
        n += 1; c += x[t]
        if n_min == 0:
            n_min = n; c_min = c
        if c / n + math.sqrt(log_c / (2.0 * n)) <= c_min / n_min + math.sqrt(log_c / (2.0 * n_min)):
            n_min = n; c_min = c
        if n_min < n:
            m = (n - n_min) / n_min / n
            if c / n - c_min / n_min >= math.sqrt(m / 2.0 * log_2c):
                out[k] = t; k += 1
                n = 0; c = 0.0; n_min = 0; c_min = 0.0
    return out[:k]


EXTRA = {"Page-Hinkley": [{"delta": d, "threshold": float(l), "min_instances": m}
                          for d in (0.001, 0.005, 0.01, 0.05, 0.1)
                          for l in np.round(np.logspace(0, 3, 16), 2) for m in (30, 100, 300)],
         "HDDM-A": [{"confidence": float(f"{a:.4g}")} for a in np.logspace(np.log10(0.5), -12, 60)]}


def extra_job(job):
    benchmark, det, config_index = job
    c = EXTRA[det][config_index]
    out = np.zeros((len(ORDERS[benchmark]), 6))
    for i in range(len(ORDERS[benchmark])):
        errors, boundaries = build_stream(benchmark, i, "intact", 0)
        x = np.ascontiguousarray(errors, dtype=np.int64)
        alarms = (page_hinkley_run(x, c["delta"], c["threshold"], c["min_instances"]) if det == "Page-Hinkley"
                  else hddm_a_run(x, c["confidence"]))
        r = score_alarms(alarms, boundaries, DELTA_MAX[benchmark], len(errors))
        finite = np.isfinite(r["delay"])
        out[i] = (r["n_drifts"], r["n_caught"], r["delay"][finite].sum(), finite.sum(), r["false_alarms"], r["exposed"])
    return out


page_hinkley_run(np.zeros(5, np.int64), 0.01, 1.0, 2); hddm_a_run(np.zeros(5, np.int64), 0.01)
jobs = [(k, d, i) for k in BENCHMARKS for d in EXTRA for i in range(len(EXTRA[d]))]
with Pool(N_JOBS) as pool:
    extra = pool.map(extra_job, jobs, chunksize=4)
EXTRA_STATS = {}
for job, e in zip(jobs, extra):
    EXTRA_STATS.setdefault(job[:2], {})[job[2]] = e
EXTRA_STATS = {k: np.stack([v[i] for i in range(len(v))]) for k, v in EXTRA_STATS.items()}
rows = []
for (key, det), S in EXTRA_STATS.items():
    for mode, targets in (("budget", ARL0_TARGETS), ("recall", RECALL_TARGETS)):
        for target in targets:
            total = np.zeros(6); complete = True
            for f in range(N_FOLDS):
                c = pick(S[:, TUNING_ORDERS[(key, f)], :].sum(axis=1), mode, target)
                if c is None:
                    complete = False
                    break
                total += S[c, FOLDS[key][f], :].sum(axis=0)
            if complete:
                rows.append({"benchmark": PRETTY[key], "detector": det, "mode": mode, "target": target,
                             "recall": total[1] / total[0], "fa per 1000": 1000.0 * total[4] / total[5],
                             "mean delay": total[2] / max(total[3], 1)})
EXTRA_DETECTORS = save_table(pd.DataFrame(rows), "extra_detectors")
print(EXTRA_DETECTORS[EXTRA_DETECTORS["mode"] == "budget"].pivot_table(
    index=["benchmark", "detector"], columns="target", values="recall").round(3).to_string())
''')

md(r"""
## 13. Summary
""")

code(r'''
line = "=" * 82
print(line)
print("RQ1: which detector catches the most domain changes at a fixed false-alarm rate,")
print("     and what a fixed recall costs in false alarms and in delay")
print(line)

print(f"\n1. {len(BENCHMARKS)} benchmarks, {len(DETECTORS)} detectors, "
      f"{sum(len(CONFIGS[(BENCHMARKS[0], d)]) for d in DETECTORS)} configurations per "
      f"benchmark,\n   {N_FOLDS}-fold order-wise selection, "
      f"{int(INTACT['drifts'].sum()):,} scored drift events on the intact arm of mode A.")

print(f"\n2. Mode A, drifts caught at a fixed rate, complete cells only "
      f"({n_cells} of {len(CELLS)} cells complete):")
if n_cells:
    wins = RANKING[RANKING["rank"] == 1].groupby("detector").size().reindex(
        DETECTORS).fillna(0).astype(int)
    print("   wins:      " + ", ".join(f"{d} {wins[d]}" for d in DETECTORS))
    mean_rank = RANKING.groupby("detector")["rank"].mean().reindex(DETECTORS)
    print("   mean rank: " + ", ".join(f"{d} {mean_rank[d]:.2f}" for d in DETECTORS))
    print(f"   best mean rank: {mean_rank.idxmin()} ({mean_rank.min():.2f})")
print("   pairwise win rate over every cell where the detector was admissible:")
for det, row in PAIRWISE_SUMMARY.set_index("detector").reindex(DETECTORS).iterrows():
    print(f"     {det:6s} {row['wins']:>4.0f} / {row['comparisons']:>4.0f} = "
          f"{row['win rate']:.3f}   (admissible at {row['budgets admissible']:.0f} "
          f"of {len(BENCHMARKS) * len(ARL0_TARGETS)} budgets)")

print("\n3. Winner per complete cell:")
for key in BENCHMARKS:
    parts = []
    for target in ARL0_TARGETS:
        top = RANKING[(RANKING["benchmark"] == PRETTY[key])
                      & (RANKING["arl0 target"] == target) & (RANKING["rank"] == 1)]
        if len(top):
            parts.append(f"{target:,}:{top['detector'].iloc[0]}")
    print(f"   {PRETTY[key]:16s} " + ("  ".join(parts) if parts else "no complete cell"))

print("\n4. Is the lead larger than the bootstrap interval?")
separated = 0
for key in BENCHMARKS:
    for target in ARL0_TARGETS:
        cell = RANKING[(RANKING["benchmark"] == PRETTY[key])
                       & (RANKING["arl0 target"] == target)].sort_values("rank")
        if len(cell) < 2:
            continue
        first, second = cell.iloc[0], cell.iloc[1]
        gap = first["recall lo"] > second["recall hi"]
        separated += int(gap)
        print(f"   {PRETTY[key]:16s} 1 per {target:>6,}: {first['detector']:5s} "
              f"{first['episode recall']:.3f} [{first['recall lo']:.3f}, "
              f"{first['recall hi']:.3f}] vs {second['detector']:5s} "
              f"{second['episode recall']:.3f} [{second['recall lo']:.3f}, "
              f"{second['recall hi']:.3f}]  {'separated' if gap else 'overlapping'}")
print(f"   separated in {separated} of {n_cells} complete cells")

print("\n5. Mode B, what a target recall costs (false alarms per 1,000) and the delay:")
for key in BENCHMARKS:
    sub = MATCHED[MATCHED["benchmark"] == PRETTY[key]]
    for _, r in sub.iterrows():
        cheap = r["cheapest"]; quick = r["fastest"]
        print(f"   {PRETTY[key]:16s} recall {r['target recall']:.1f}: "
              f"{r['detectors']} detectors, cheapest {cheap} "
              f"{r[cheap + ' fa']:.2f}/1000, fastest {quick} "
              f"{r[quick + ' delay']:,.0f} samples")

print("\n6. Does the cheapest detector at a recall also arrive fastest?")
agree = MATCHED[MATCHED["cheapest"] == MATCHED["fastest"]]
print(f"   {len(agree)} of {len(MATCHED)} recall levels, "
      f"{sorted(set(agree['cheapest'])) if len(agree) else 'none'}")

print("\n7. Skill over the rotation null, complete cells:")
if n_cells:
    print(RANKING.pivot_table(index=["benchmark", "arl0 target"], columns="detector",
                              values="skill").reindex(columns=DETECTORS).round(3)
          .to_string().replace("\n", "\n   "))

print("\n8. Budgets no configuration could reach on all four folds, intact arm:")
unreachable = PICKS[(~PICKS["usable"]) & (PICKS["arm"] == "intact")
                    & (PICKS["mode"] == "budget")]
if unreachable.empty:
    print("   none")
else:
    for det in DETECTORS:
        sub = unreachable[unreachable["detector"] == det]
        if sub.empty:
            continue
        parts = [f"{b} {{{', '.join(f'{int(t):,}' for t in g['target'])}}}"
                 for b, g in sub.groupby("benchmark")]
        print(f"   {det:6s} " + "; ".join(parts))

print("\n9. Recall targets no configuration could reach, intact arm:")
unreachable_r = PICKS[(~PICKS["usable"]) & (PICKS["arm"] == "intact")
                      & (PICKS["mode"] == "recall")]
if unreachable_r.empty:
    print("   none")
else:
    for det in DETECTORS:
        sub = unreachable_r[unreachable_r["detector"] == det]
        if sub.empty:
            continue
        parts = [f"{b} {{{', '.join(f'{t:.1f}' for t in g['target'])}}}"
                 for b, g in sub.groupby("benchmark")]
        print(f"   {det:6s} " + "; ".join(parts))

print("\n10. Did the fixed rate survive contact with the held-out folds?")
print(f"    median achieved/target by arm (band allows 1.0 to {BAND_WIDTH:.0f}.0):")
print(transfer.pivot_table(index="detector", columns="arm", values="ratio",
                           aggfunc="median").reindex(DETECTORS).round(2)
      .to_string().replace("\n", "\n    "))
print(f"    points noisier than the budget: {len(violated)} of {len(transfer)}")
print(f"    intact cells whose between-detector spread exceeds "
      f"{COMPARABLE_SPREAD:.0f}x: {int((spread['spread'] > COMPARABLE_SPREAD).sum())} "
      f"of {len(spread)}")

print(f"\n11. Acquisition texture at one false alarm per {HEADLINE_ARL0:,} "
      "(recall, intact minus shuffled):")
if TEXTURE.empty:
    print("    no detector is admissible on all three arms at this budget")
else:
    for key in BENCHMARKS:
        sub = TEXTURE[TEXTURE["benchmark"] == PRETTY[key]]
        if sub.empty:
            continue
        print(f"    {PRETTY[key]:16s} " + "  ".join(
            f"{r['detector']} {r['intact - shuffled']:+.3f}" for _, r in sub.iterrows()))
print(line)
''')

md(r"""
### Files written
""")

code(r'''
manifest = {
    "tables": sorted(set(WRITTEN["tables"])),
    "figures": sorted(set(WRITTEN["figures"])),
    "benchmarks": [PRETTY[k] for k in BENCHMARKS],
    "detectors": DETECTORS,
    "arms": ARMS,
    "n_folds": N_FOLDS,
    "arl0_targets": ARL0_TARGETS,
    "recall_targets": RECALL_TARGETS,
    "band_width": BAND_WIDTH,
    "delta_max": {PRETTY[k]: DELTA_MAX[k] for k in BENCHMARKS},
    "n_rotations": N_ROTATIONS,
    "n_bootstrap": N_BOOTSTRAP,
    "seed": SEED,
}
(RESULTS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
print(f"results/rq1/  {len(manifest['tables'])} tables")
for name in manifest["tables"]:
    print(f"  {name}.csv")
print(f"figures/rq1/  {len(manifest['figures'])} figures owned by this notebook")
for name in manifest["figures"]:
    print(f"  {name}.pdf / .png")
''')

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
out = Path(__file__).resolve().parent.parent / "notebooks" / "rq1.ipynb"
nbf.write(nb, str(out))
print(f"wrote {out} ({len(cells)} cells, "
      f"{sum(1 for c in cells if c.cell_type == 'code')} code)")
