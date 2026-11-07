"""What the RQ3 checks share: the notebook's code, and a pool that fails when a worker dies.

Used by rq3_save_picks.py, rq3_block_alarms.py, rq3_extra_channels.py and rq3_uw_refit.py. `RQ3_OUT` sends a
check's output somewhere else, which is how the smoke runs keep clear of results/.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = Path(__file__).resolve().parent.parent


class ExecutorPool:
    """multiprocessing.Pool's calls on a ProcessPoolExecutor: a killed worker raises, Pool.map would hang."""

    def __init__(self, workers):
        self.executor = ProcessPoolExecutor(workers)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.executor.shutdown()

    def map(self, fn, jobs, chunksize=1):
        return list(self.executor.map(fn, jobs, chunksize=chunksize))

    def imap(self, fn, jobs, chunksize=1):
        return self.executor.map(fn, jobs, chunksize=chunksize)


def load_notebook(ns, patch=None):
    """Run rq3.ipynb's cells up to the main evaluation in the namespace `ns`, signals not recomputed. `patch` may
    rewrite a cell's source first. Workers come from CHECK_WORKERS and tables from `save_table` go to ns["RESULTS"]."""
    os.chdir(ROOT / "notebooks")
    for i, cell in enumerate(json.loads((ROOT / "notebooks" / "rq3.ipynb").read_text())["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or source.startswith("started = time.time()\ncompute_signals"):
            continue
        if source.startswith("RES, PAIRED = evaluate"):
            break
        exec(compile(patch(source) if patch else source, f"rq3_cell_{i}", "exec"), ns)
    ns["Pool"] = ExecutorPool
    ns["NJ"] = int(os.environ.get("CHECK_WORKERS", 8))

    def save_table(frame, name):
        frame.to_csv(ns["RESULTS"] / f"{name}.csv", index=False)
        print(f"wrote {ns['RESULTS'].name}/{name}.csv ({len(frame):,} rows)", flush=True)
        return frame

    ns["save_table"] = save_table


def out_dir(default):
    """`default`, or RQ3_OUT when a smoke run sets it."""
    path = Path(os.environ.get("RQ3_OUT", default))
    path.mkdir(parents=True, exist_ok=True)
    return path


def link_signals(signal_dir, source_dir, channels):
    """Make finished signals of `channels` visible in `signal_dir`, so a run reads them without a copy."""
    signal_dir.mkdir(parents=True, exist_ok=True)
    for channel in channels:
        link = signal_dir / channel
        if not link.exists():
            os.symlink(os.path.relpath(source_dir / channel, signal_dir), link)


# ------------------------------------------------------------------ shift tests without the p-value cap
V2_ROOT = Path(os.environ.get("RQ3_OUT", ROOT / "results" / "rq3_v2"))
TESTED_CHANNELS = ("ks", "mmd", "bbsd")


def uncap(ns):
    """Make the notebook's window jobs store each test's own statistic and no p-value: D for KS and BBSD, the
    standardised z for MMD. Both are monotone in the p-value of the capped run, so the statistic is that run's score
    with the ceiling taken off; capped() below rebuilds the old score from it."""
    np = ns["np"]

    def ks_stat(A, B):
        n, m = len(A), len(B)
        X = np.vstack([A, B])
        D = np.empty(X.shape[1])
        for j in range(X.shape[1]):
            a, b = np.sort(A[:, j]), np.sort(B[:, j])
            D[j] = np.abs(np.searchsorted(a, X[:, j], "right") / n - np.searchsorted(b, X[:, j], "right") / m).max()
        return D.max()

    def mmd_z(A, B, gamma, rng):
        X = np.vstack([A, B])
        n, N = len(A), len(A) + len(B)
        sq = (X * X).sum(1)
        K = np.exp(-gamma * np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
        w = np.r_[np.full(n, 1.0 / n), np.full(N - n, -1.0 / (N - n))]
        W = np.column_stack([w] + [rng.permutation(w) for _ in range(ns["MMD_PERMS"])])
        stats = np.einsum("ij,ij->j", W, K @ W)
        return (stats[0] - stats[1:].mean()) / (stats[1:].std() + 1e-12)

    ns["ks_logp"], ns["mmd_logp"], ns["p_score"] = ks_stat, mmd_z, lambda value: np.float32(value)


def capped(np, statistic, channel, R, T, columns, cap=10.0):
    """The score the capped run stored for these statistics, Eq. pscore of the first version."""
    from scipy.stats import kstwo, norm
    if channel.startswith("mmd"):
        logp = -norm.logsf(statistic.astype(np.float64)) / np.log(10)
    else:
        n = int(round(R * T / (R + T)))
        p = kstwo.sf(statistic.astype(np.float64), n)
        logp = -np.log10(np.maximum(np.minimum(1.0, columns * p), 1e-300))
    return (0.5 + 0.5 * np.minimum(1.0, np.maximum(0.0, logp) / cap)).astype(np.float32)


def tail_score(np, values, pool):
    """0.5 + 0.5 (-log10 S) / log10 N: S the share of the N values of `pool` at or above each value. The channels'
    [0.5, 1] scale again, with the channels' flag levels and thresholds now reading the test's own tail: 0.5 is the
    pool's minimum and 1 its maximum, and every 0.005 of theta divides the tail share by the same factor."""
    pool = np.sort(pool)
    n = len(pool)
    tail = np.maximum(n - np.searchsorted(pool, values, side="left"), 1) / n
    return (0.5 - 0.5 * np.log10(tail) / np.log10(n)).astype(np.float32)


def map_signals(ns, channel, key, raw_dir, mapped_dir, old_dir, columns, step=10):
    """Raw statistics of every stream of `key` to tail scores. The pool of a window pair is that pair's scored
    positions on all streams of the benchmark: no label and no change position is read. Checks the raw statistics
    against the capped run's signals, then compresses them. Returns the manifest rows."""
    np, n0 = ns["np"], ns["WARMUP"][key]
    orders = range(len(ns["ORDERS"][key]))
    target = Path(mapped_dir) / channel
    target.mkdir(parents=True, exist_ok=True)
    name = lambda o: f"{key}_{o:03d}.npz"
    raw = {}
    for o in orders:
        with np.load(Path(raw_dir) / channel / name(o)) as z:
            raw[o] = {v: z[v] for v in z.files}
    pairs = [f"{channel}|{R}|{T}" for R, T in ns["GRID"][key]]
    rows, checked = [], 0
    pools = {v: np.concatenate([raw[o][v][n0::step] for o in orders]) for v in pairs}
    for o in list(orders)[:2]:
        old_file = Path(old_dir) / channel / name(o)
        if not old_file.exists():
            continue
        with np.load(old_file) as z:
            for v in pairs:
                _, R, T = v.split("|")
                R, T = int(R), int(T)
                got = capped(np, raw[o][v][R + T:], channel, R, T, columns)
                want = z[v][R + T:]
                assert np.abs(got - want).max() < 1e-4, (channel, key, o, v, float(np.abs(got - want).max()))
                checked += 1
    for v in pairs:
        pool = pools[v]
        _, R, T = v.split("|")
        rest = []
        for fold in ns["FOLDS"][key]:
            tuning = [o for o in orders if o not in set(fold)]
            if fold and tuning:
                own = np.concatenate([raw[o][v][n0::step] for o in tuning])
                rest.append(np.abs(tail_score(np, pool, own) - tail_score(np, pool, pool)))
        rows.append({"benchmark": key, "channel": channel, "R": int(R), "T": int(T), "pool": int(len(pool)),
                     "distinct": int(len(np.unique(pool))), "max statistic": float(pool.max()),
                     "share at maximum": float((pool == pool.max()).mean()),
                     "fold gap 99%": float(np.percentile(np.concatenate(rest), 99)) if rest else 0.0})
    for o in orders:
        out = {v: tail_score(np, raw[o][v], pools[v]) for v in pairs}
        np.savez_compressed(target / name(o), **out)
        np.savez_compressed(Path(raw_dir) / channel / name(o), **raw[o])
    print(f"{channel} {key}: {checked} series equal the capped run below the cap", flush=True)
    return rows
