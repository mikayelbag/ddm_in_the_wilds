"""Inner batches against two-window drift detectors, through RQ3's protocol: four experiments.

    RQ3_BENCH=camelyon17,terra BC_PAIRS=50|50 BC_RUN=poc python scripts/batch_claim.py arrange
    RQ3_BENCH=terra BC_PAIRS=100|100,200|100,400|100 BC_RUN=poc python scripts/batch_claim.py superbatch
    BC_RUN=poc python scripts/batch_claim.py analyse

arrange     E1, E2 and E4. The streams of RQ3 (PRE removed, domains capped, the same orders and folds) with each domain's
            samples rearranged before anything is computed, one arrangement at a time (BC_ARRANGE, default
            intact,blocks,shuffled):
              intact     acquisition order, as in the paper
              blocks     whole blocks (slide, plate, camera-day, article, site) in a random order, each kept in its order
              shuffled   the domain's samples in a random order
              mix<p>     a share p/100 of the domain's positions drawn at random and their samples permuted among them;
                         the other samples stay where they are. Between-block contrasts shrink by about (1 - p/100).
            The rearrangement of a domain is fixed per seed and benchmark (generator keys in manifest.json), so it is the
            same in every domain order and the notebook's window memo stays valid. Every channel is computed afresh on
            the rearranged streams: error (the five detectors on the error bit), c2st (RQ2's channel), c2stfg (C2ST-G),
            px (CF), uw (UW), ks (KS on 32 warm-up components), ks_uw (whitened KS) and ks_pre (KS on PRE's features,
            unwhitened). PRE's features and UW's whitening are fitted on PRE, which no stream contains, so they do not
            change with the arrangement. Selection is the notebook's: tuning folds, the band [A, 3A], detector ANY and
            every single detector, scored on the held-out fold; the KS tests read their statistic through the tail map
            of each fold's tuning streams (rq3_fold_map.py). Budget mode only.
            E4, on the intact arrangement: every false alarm of each channel's ANY pick at the strict budgets, on the
            held-out streams, outside the detection windows and outside positions whose window pair reaches back over a
            domain boundary, placed against the block boundaries (rq3_block_alarms.py's zones of width T and T + R),
            and against the share h of the current window taken by one block that the reference window does not hold
            (h >= 0.5: at least half the current window is a batch the reference never saw; this one still varies where
            blocks are shorter than T). Distinct sites, a bootstrap over blocks.
superbatch  E3. PRE's blocks of each domain merged into super-batches, consecutive in acquisition order and of about
            equal rows, about BC_B (default 22, Camelyon17's PRE slides) in all: round(BC_B / domains) per domain, at
            least 2, at most the domain's blocks. Whitening by the covariance of the real super-batch means against the
            same with rows dealt to super-batches of the same sizes at random (BC_DRAWS draws), at equal rank, read by
            the cross-fitted AUC (uw_sb, uw_rb<r>) and by KS (ks_sb, ks_rb<r>); uw, ks_uw and ks_pre as references.
            Intact streams. With super-batches equal to the blocks the whitening reproduces the notebook's uw (checked).
analyse     tables of the run from the per-stream counts the two stages saved (stream bootstrap, 2 000 draws, paired
            across arrangements and channels by stream): e1_recall.csv, e1_strict.csv, e1_contrasts.csv, e2_dose.csv,
            e3_superbatch.csv, e3_contrasts.csv, e4_alarms.csv.

Output: results/batch_claim/<BC_RUN>/ (RQ3_OUT replaces it), seed and backbone runs in <run>/<variant>/. Signals in
<root>/signals/ (not committed); a stopped run resumes per channel and stream. Per arrangement: results.csv,
chosen_configs.csv.gz (every pick), per_stream.npz (the nine counts of report_job per stream and cell), manifest.json.
BC_PAIRS: window pairs as R|T, comma separated, or "all"; the warm-up stays the full grid's, so the scored positions are
the paper's. BC_CHANNELS narrows the channels; CHECK_WORKERS the workers. Before a non-intact arrangement is computed
the intact signals of the first stream are compared with the paper's stored ones where those exist (BC_CHECK=0 skips):
equal below 1e-4 or a failure, except uw and px, which only warn: their stored signals on every benchmark but Terra
Incognita (and at seeds 1 and 2 and with DINOv2) predate the notebook's switch of c2st_cv_blocked from scikit-learn's
lbfgs at 200 iterations to fit_logistic's Newton steps (2026-11-06), so a fresh run differs from them.
"""
import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

from rq3_common import ROOT as CODE_ROOT, ExecutorPool, load_notebook, tail_score, uncap

STAGE = sys.argv[1] if len(sys.argv) > 1 else "arrange"
assert STAGE in ("arrange", "superbatch", "labelfree", "analyse"), STAGE
RUN = os.environ.get("BC_RUN", "poc")
STRICT = (2000, 5000, 10000)
POOL_STEP = 10
MAPPED_PREFIX = "ks"


def run_root(variant):
    base = Path(os.environ.get("RQ3_OUT", CODE_ROOT / "results" / "batch_claim" / RUN))
    return base / variant if variant else base


if STAGE == "analyse":
    import numpy as np
    import pandas as pd
else:
    load_notebook(globals())
    uncap(globals())                      # KS stores its statistic D; mapped per fold below
    N_JOBS = NJ                           # pair_signals reads N_JOBS

    class BCPool(ExecutorPool):
        def imap_unordered(self, fn, jobs, chunksize=1):
            return self.imap(fn, jobs, chunksize=chunksize)

    Pool = BCPool
    ROOT_OUT = run_root(VARIANT)
    ROOT_OUT.mkdir(parents=True, exist_ok=True)
    FULL_GRID = {k: list(v) for k, v in GRID.items()}
    if os.environ.get("BC_PAIRS", "all") != "all":
        wanted = [tuple(int(x) for x in p.split("|")) for p in os.environ["BC_PAIRS"].split(",")]
        GRID = {k: [p for p in GRID[k] if p in wanted] for k in GRID}
    BENCHMARKS = [k for k in BENCHMARKS if GRID[k]]
    try:
        COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CODE_ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        COMMIT = ""
    with_units = {}
    for key in BENCHMARKS:
        with np.load(CACHE / f"{key}_cache.npz", allow_pickle=True) as z:
            with_units[key] = z["unit"].astype(str)
    UNITS = with_units
    BASE_STATE = {k: ({d: ERRORS[k][d] for d in DOMAINS[k]}, {d: ACTS[k][d] for d in DOMAINS[k]},
                      {d: INDEX[k][d] for d in DOMAINS[k]}) for k in BENCHMARKS}
    BASE = {"ks_uw": "uw", "ks_pre": "pre"}          # KS on PRE's features, whitened and not
    EXTRA = {}                                       # superbatch: {benchmark: {channel: features in cache order}}
    ORDER_FREE |= {"ks_uw", "ks_pre"}
    notebook_features, notebook_memo_ok, notebook_window_job = features, memo_ok, window_job

    def memo_ok(channel):
        return channel in BASE or channel in EXTRA_CHANNELS or notebook_memo_ok(channel)

    def features(benchmark, order_index, channel):
        if channel in EXTRA_CHANNELS:
            return EXTRA[benchmark][EXTRA_CHANNELS[channel]][stream_index(benchmark, order_index)].astype(np.float64)
        return notebook_features(benchmark, order_index, BASE.get(channel, channel))

    def window_job(job):
        benchmark, order_index, channel, R, T, ends, keys = job
        if channel == "ks" or channel not in BASE and channel not in EXTRA_CHANNELS:
            return notebook_window_job(job)
        z = features(benchmark, order_index, channel)
        out = np.empty(len(ends), np.float32)
        for i, end in enumerate(ends):
            A, B = z[end - T - R:end - T], z[end - T:end]
            out[i] = p_score(ks_logp(A, B)) if channel.startswith(MAPPED_PREFIX) else c2st_cv_blocked(A, B, CV_FOLDS)
        return out

    EXTRA_CHANNELS = {}                              # channel -> feature set in EXTRA


# ------------------------------------------------------------------ arrangements
def arrangement(name, units, key, domain):
    """Positions of a domain's samples under an arrangement: sample i of the new order is sample perm[i] of the old."""
    n = len(units)
    gen = lambda tag: np.random.default_rng([SEED, 8801, zlib.crc32(f"{key}|{domain}|{tag}".encode())])
    if name == "intact":
        return np.arange(n)
    if name == "blocks":
        starts = np.r_[0, np.flatnonzero(units[1:] != units[:-1]) + 1, n]
        runs = [np.arange(a, b) for a, b in zip(starts[:-1], starts[1:])]
        return np.concatenate([runs[i] for i in gen("blocks").permutation(len(runs))])
    if name == "shuffled":
        return gen("shuffled").permutation(n)
    if name.startswith("piece"):                               # blocks cut into pieces of m, pieces permuted
        m = int(name[5:])
        starts = np.r_[0, np.flatnonzero(units[1:] != units[:-1]) + 1, n]
        runs = [np.arange(a, min(a + m, b)) for a, b in zip(starts[:-1], starts[1:]) for a in range(a, b, m)]
        return np.concatenate([runs[i] for i in gen(name).permutation(len(runs))])
    if name.startswith("mix"):
        p = int(name[3:]) / 100.0
        chosen = np.flatnonzero(gen("mix").random(n) < p)        # nested across levels
        perm = np.arange(n)
        perm[chosen] = chosen[gen(name).permutation(len(chosen))]
        return perm
    raise ValueError(name)


def apply_arrangement(name):
    rows = []
    for k in BENCHMARKS:
        errors, acts, index = BASE_STATE[k]
        for d in DOMAINS[k]:
            perm = arrangement(name, UNITS[k][index[d]], k, d)
            assert np.array_equal(np.sort(perm), np.arange(len(perm)))
            ERRORS[k][d], ACTS[k][d], INDEX[k][d] = errors[d][perm], np.ascontiguousarray(acts[d][perm]), index[d][perm]
            rows.append({"benchmark": PRETTY[k], "domain": d, "samples": len(perm), "moved": int((perm != np.arange(len(perm))).sum()),
                         "block changes": int((UNITS[k][INDEX[k][d]][1:] != UNITS[k][INDEX[k][d]][:-1]).sum())})
    return rows


# ------------------------------------------------------------------ signals
def paper_signals(signal_dir):
    """Error, boundaries and RQ2's c2st for every stream of the current arrangement, cached in signal_dir."""
    global VARIANTS
    signal_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, o) for k in BENCHMARKS for o in range(len(ORDERS[k]))]
    missing = [(k, o) for k, o in jobs if not (signal_dir / f"{k}_{o:03d}.npz").exists()]
    if missing:
        wanted = [(k, R, T, [o for kk, o in missing if kk == k]) for k in BENCHMARKS for R, T in GRID[k]
                  if any(kk == k for kk, _ in missing)]
        started = time.time()
        for (k, o), scores in pair_signals(wanted, STEP).items():
            errors, _, boundaries = build_stream(k, o)
            np.savez(signal_dir / f"{k}_{o:03d}.npz", error=errors.astype(np.int64), boundaries=boundaries,
                     delta_p=transition_sizes(k, ORDERS[k][o]), holdout=np.array([1]), **scores)
        print(f"c2st: {len(missing)} streams, {time.time() - started:.0f}s", flush=True)
    SIGNALS.clear()
    for k, o in jobs:
        with np.load(signal_dir / f"{k}_{o:03d}.npz") as z:
            SIGNALS[(k, o)] = {v: z[v] for v in z.files}
    VARIANTS = {k: ["error"] + [f"c2st|{R}|{T}" for R, T in GRID[k]] for k in BENCHMARKS}


SOLVER_CHANGED = ("uw", "px")    # stored uw and px signals older than 2026-11-06 came from sklearn's lbfgs (max_iter 200)


def check_intact(signal_root, channels):
    """The first stream's intact signals against the paper's stored ones, where they exist."""
    src = CODE_ROOT / "results" / "rq3" / VARIANT if VARIANT else CODE_ROOT / "results" / "rq3"
    raw = CODE_ROOT / "results" / "rq3_v2" / VARIANT if VARIANT else CODE_ROOT / "results" / "rq3_v2"
    where = {"c2st": src / "signals" / "paper", "error": src / "signals" / "paper", "px": src / "signals" / "px",
             "uw": src / "signals" / "uw", "ks": raw / "signals_raw" / "ks",
             "ks_uw": raw / "signals_raw" / "shift_features" / "ks_uw", "ks_pre": raw / "signals_raw" / "shift_features" / "ks_pre"}
    checked = []
    for k in BENCHMARKS:
        for ch in channels:
            old_file = where.get(ch, Path("/nonexistent")) / f"{k}_000.npz"
            mine = signal_root / ("paper" if ch in ("c2st", "error") else ch) / f"{k}_000.npz"
            if not old_file.exists() or not mine.exists():
                continue
            with np.load(old_file) as a, np.load(mine) as b:
                names = ["error"] if ch == "error" else [f"{ch}|{R}|{T}" for R, T in GRID[k]]
                for v in names:
                    if v not in a.files:
                        continue
                    diff = np.abs(a[v].astype(np.float64) - b[v].astype(np.float64))
                    gap = float(diff.max())
                    assert gap < 1e-4 or ch in SOLVER_CHANGED, (k, ch, v, gap)
                    checked.append({"series": f"{k}:{v}", "max gap": gap, "share of positions differing": float((diff > 1e-6).mean())})
                    if gap >= 1e-4:
                        print(f"WARNING {k}:{v} differs from the stored series by up to {gap:.4f} at "
                              f"{(diff > 1e-6).mean():.1%} of positions", flush=True)
    print(f"intact signals against the paper's stored ones: {len(checked)} series, "
          f"{sum(c['max gap'] < 1e-4 for c in checked)} equal", flush=True)
    return checked


# ------------------------------------------------------------------ selection and scoring
def fold_sweep_job(job):
    """p_sweep_job on the streams in `orders` only; the other rows stay zero (rq3_fold_map.py)."""
    k, v, det, orders = job
    delta_max, n0 = DELTA_MAX[k], WARMUP[k]
    configs = CONFIGS[("held", k, det)]
    out = np.zeros((len(configs), len(ORDERS[k]), len(SWEEP_COLUMNS)), dtype=np.float32)
    for o in orders:
        values, scale = p_input(k, o, v, det)
        b = SIGNALS[(k, o)]["boundaries"] - n0
        b = b[b >= 0]
        for ci, config in enumerate(configs):
            r = score_alarms(run_det(det, values, config, stream=o) * scale, b, delta_max, len(values) * scale)
            finite = np.isfinite(r["delay"])
            out[ci, o] = (r["n_drifts"], r["n_caught"], float(r["delay"][finite].sum()), int(finite.sum()),
                          r["false_alarms"], r["exposed"])
    return out


def alarm_job(job):
    """The alarms of one pick on its held-out streams, in scored positions."""
    benchmark, detector, variant, config_index, fold = job
    config = CONFIGS[("held", benchmark, detector)][config_index]
    out = {}
    for o in FOLDS[benchmark][fold]:
        values, scale = p_input(benchmark, o, variant, detector)
        out[o] = run_det(detector, values, config, stream=o) * scale
    return out


def choose_cells(sweep, k, channels, folds):
    picks = {}
    for ch in channels:
        for det in DETS + ["ANY"]:
            for f in folds:
                table = tuning_table(sweep, k, ch, det, f)
                for target in ARL0_TARGETS:
                    p = p_choose(table, "budget", target)
                    if p is not None:
                        picks[(k, ch, det, target, f)] = p
    return picks


def put_map(k, ch, raw, orders):
    n0 = WARMUP[k]
    for v in raw[0]:
        pool = np.concatenate([raw[o][v][n0::POOL_STEP] for o in orders])
        for o in range(len(ORDERS[k])):
            SERIES[(k, o)][v] = tail_score(np, raw[o][v], pool)


def evaluate_bc(channels, e4_channels=()):
    """Picks per fold and cell, held-out counts per stream, and the held-out alarms of the E4 picks."""
    unmapped = [c for c in channels if not c.startswith(MAPPED_PREFIX)]
    mapped = [c for c in channels if c.startswith(MAPPED_PREFIX)]
    for ch in channels:
        if ch not in ("error", "c2st", "c2stfg") and ch not in NEW_CHANNELS:
            NEW_CHANNELS.append(ch)
            ALL_CHANNELS.append(ch)
    build_series([c for c in channels if c not in ("error", "c2st", "c2stfg")])
    started = time.time()
    jobs = sorted({(k, v, det) for k in BENCHMARKS for ch in unmapped for det in DETS for v in p_variants(k, ch, det)})
    with Pool(NJ) as pool:
        sweep = dict(zip(jobs, pool.map(p_sweep_job, jobs, chunksize=4)))
    print(f"[sweep] unmapped {len(jobs)} sweeps, {time.time() - started:.0f}s", flush=True)
    picks = {}
    for k in BENCHMARKS:
        picks.update(choose_cells(sweep, k, unmapped, range(N_FOLDS)))
    del sweep
    reports, alarms = {}, {}

    def run_reports(selected):
        want = sorted({(k,) + p + (f,) for (k, ch, det, target, f), p in selected.items()} - set(reports))
        with Pool(NJ) as pool:
            reports.update(zip(want, pool.map(p_report_job, want, chunksize=4)))
        e4 = sorted({(k,) + p + (f,) for (k, ch, det, target, f), p in selected.items()
                     if ch in e4_channels and det == "ANY" and target in STRICT} - set(alarms))
        with Pool(NJ) as pool:
            alarms.update(zip(e4, pool.map(alarm_job, e4, chunksize=2)))

    run_reports(picks)
    print(f"[report] unmapped, {time.time() - started:.0f}s", flush=True)
    stats, e4_stats = {}, {}
    collect(picks, reports, stats)
    for k in BENCHMARKS:
        e4_stats.update(place_alarms(picks, alarms, k, [c for c in unmapped if c in e4_channels]))
    alarms.clear()
    for k in BENCHMARKS:
        if not mapped:
            break
        raw = {ch: [{v: SERIES[(k, o)][v].copy() for v in SERIES[(k, o)] if v.split("|")[0] == ch}
                    for o in range(len(ORDERS[k]))] for ch in mapped}
        fold_picks = {}
        for f in range(N_FOLDS):
            tuning = TUNING_ORDERS[(k, f)]
            for ch in mapped:
                put_map(k, ch, raw[ch], tuning)
            jobs = sorted({(k, v, det) for ch in mapped for det in DETS for v in p_variants(k, ch, det)})
            with Pool(NJ) as pool:
                sweep = dict(zip(jobs, pool.map(fold_sweep_job, [j + (tuning,) for j in jobs], chunksize=4)))
            these = choose_cells(sweep, k, mapped, [f])
            reports_f = {}
            want = sorted({(k,) + p + (f,) for p in these.values()})
            with Pool(NJ) as pool:
                reports_f.update(zip(want, pool.map(p_report_job, want, chunksize=4)))
            e4 = sorted({(k,) + p + (f,) for (kk, ch, det, target, ff), p in these.items()
                         if ch in e4_channels and det == "ANY" and target in STRICT})
            with Pool(NJ) as pool:
                alarms.update(zip(e4, pool.map(alarm_job, e4, chunksize=2)))
            for cell, p in these.items():
                reports[(cell, "map")] = reports_f[(k,) + p + (f,)]
            fold_picks.update(these)
            print(f"  {PRETTY[k]} fold {f}: mapped {len(jobs)} sweeps, {len(these)} picks, {time.time() - started:.0f}s", flush=True)
        collect(fold_picks, {(cell[0],) + p + (cell[4],): reports[(cell, "map")] for cell, p in fold_picks.items()}, stats)
        e4_stats.update(place_alarms(fold_picks, alarms, k, [c for c in mapped if c in e4_channels]))
        alarms.clear()
        picks.update(fold_picks)
        for o in range(len(ORDERS[k])):              # raw again, for the next benchmark's build
            for ch in mapped:
                SERIES[(k, o)].update(raw[ch][o])
    return picks, stats, e4_stats


def collect(picks, reports, stats):
    cells = {}
    for (k, ch, det, target, f), p in picks.items():
        cells.setdefault((k, ch, det, target), {})[f] = p
    for (k, ch, det, target), by_fold in cells.items():
        if len(by_fold) < N_FOLDS:
            continue
        s = np.vstack([reports[(k,) + by_fold[f] + (f,)] for f in range(N_FOLDS)])
        stats[(k, ch, det, target)] = s[np.argsort(s[:, 0], kind="stable")]


# ------------------------------------------------------------------ E4: where the false alarms fall
def block_interval(fa, fa_zone, pos, pos_zone, rng, draws=2000):
    """rq3_block_alarms.py: zone share of false alarms over zone share of positions, a bootstrap over blocks."""
    ratio = lambda a, b, c, d: (a / np.maximum(b, 1)) / np.maximum(c / np.maximum(d, 1), 1e-12)
    w = rng.multinomial(len(fa), np.full(len(fa), 1 / len(fa)), size=draws).astype(float)
    r = ratio(w @ fa_zone, w @ fa, w @ pos_zone, w @ pos)
    r = r[(w @ fa) > 0]
    return ratio(fa_zone.sum(), fa.sum(), pos_zone.sum(), pos.sum()), np.percentile(r, 2.5), np.percentile(r, 97.5)


def domain_flags(units, R, T):
    """Per offset of one domain: block id, a block boundary in the last T and in the last T + R samples, and whether
    one block absent from the reference window R holds at least half the current window T."""
    n = len(units)
    _, ids = np.unique(units, return_inverse=True)
    starts = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    last = np.full(n, -(1 << 40))
    last[starts] = starts
    last = np.maximum.accumulate(last)
    pos = np.arange(n)
    zone_t, zone_rt = pos - last < T, pos - last < T + R
    h = np.zeros(n)
    for i in range(R + T, n):
        cur, ref = ids[i - T:i], ids[i - T - R:i - T]
        fresh = cur[~np.isin(cur, ref)]
        if len(fresh):
            h[i] = np.bincount(fresh).max() / T
    return ids, zone_t, zone_rt, h >= 0.5


def place_alarms(picks, alarms, k, channels):
    """E4 rows of benchmark k for `channels`: distinct false-alarm sites (pick, domain, offset) against the distinct
    quiet positions of the same picks, summed per block for the bootstrap over blocks."""
    rows = []
    rng = np.random.default_rng([SEED, 7101, zlib.crc32(k.encode())])
    n0, delta_max = WARMUP[k], DELTA_MAX[k]
    small = min(GRID[k], key=lambda p: (p[1], p[0]))
    flag_cache = {}
    for ch in channels:
        for target in STRICT:
            cell = {f: picks.get((k, ch, "ANY", target, f)) for f in range(N_FOLDS)}
            if any(p is None for p in cell.values()):
                continue
            seen_pos, seen_fa, widths = {}, {}, {}
            for f, p in cell.items():
                det, variant, ci = p
                if variant == "error":
                    R, T = small
                else:
                    _, R, T = variant.partition("#")[0].split("|")
                    R, T = int(R), int(T)
                for o, a in alarms[(k,) + p + (f,)].items():
                    order = ORDERS[k][o]
                    edges = np.r_[0, np.cumsum([len(ERRORS[k][d]) for d in order])]
                    n = edges[-1] - n0
                    b = SIGNALS[(k, o)]["boundaries"] - n0
                    free = np.ones(n, bool)
                    for x in b[b >= 0]:
                        free[x:x + max(delta_max, R + T + STEP)] = False
                    where = np.searchsorted(edges, np.arange(n) + n0, side="right") - 1
                    offset = np.arange(n) + n0 - edges[where]
                    fa = np.asarray(a, dtype=np.int64)
                    fa = fa[fa < n]
                    fa = fa[free[fa]]
                    for d_i in np.unique(where[free]):
                        d = order[d_i]
                        size = len(ERRORS[k][d])
                        widths[(p, d)] = (R, T)
                        sp = seen_pos.setdefault((p, d), np.zeros(size, bool))
                        sp[offset[free & (where == d_i)]] = True
                        sf = seen_fa.setdefault((p, d), np.zeros(size, bool))
                        sf[offset[fa[where[fa] == d_i]]] = True
            per_block = {}
            for (p, d), sp in seen_pos.items():
                R, T = widths[(p, d)]
                if (d, R, T) not in flag_cache:
                    flag_cache[(d, R, T)] = domain_flags(UNITS[k][INDEX[k][d]], R, T)
                ids, zt, zrt, hh = flag_cache[(d, R, T)]
                sf = seen_fa[(p, d)]
                nb = ids.max() + 1
                acc = np.vstack([np.bincount(ids, weights=w.astype(float), minlength=nb) for w in
                                 (sf, sf & zt, sf & zrt, sf & hh, sp, sp & zt, sp & zrt, sp & hh)]).T
                for j in range(nb):
                    per_block[(d, j)] = per_block.get((d, j), 0) + acc[j]
            A = np.array([v for v in per_block.values() if np.any(v)]) if per_block else np.zeros((0, 8))
            for name, col in (("T", 1), ("T+R", 2), ("h>=0.5", 3)):
                if len(A) and A[:, 0].sum():
                    ratio, lo, hi = block_interval(A[:, 0], A[:, col], A[:, 4], A[:, 4 + col], rng)
                else:
                    ratio = lo = hi = np.nan
                rows.append({"benchmark": PRETTY[k], "channel": ch, "target": target, "zone": name,
                             "picks": len(set(cell.values())), "distinct false alarms": int(A[:, 0].sum()) if len(A) else 0,
                             "in zone": int(A[:, col].sum()) if len(A) else 0,
                             "share of false alarms": A[:, col].sum() / max(A[:, 0].sum(), 1) if len(A) else np.nan,
                             "share of positions": A[:, 4 + col].sum() / max(A[:, 4].sum(), 1) if len(A) else np.nan,
                             "quiet positions": int(A[:, 4].sum()) if len(A) else 0,
                             "blocks with false alarms": int((A[:, 0] > 0).sum()) if len(A) else 0, "blocks": len(A),
                             "ratio": ratio, "ratio lo": lo, "ratio hi": hi})
    return {(k, r["channel"], r["target"], r["zone"]): r for r in rows}


# ------------------------------------------------------------------ saving
def save_run(out, picks, stats, extra_manifest):
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"benchmark": PRETTY[k], "channel": ch, "detector": det, "mode": "budget", "target": target, "fold": f,
                   "pick detector": p[0], "variant": p[1], "config index": p[2],
                   "config": json.dumps(CONFIGS[("held", k, p[0])][p[2]], sort_keys=True)}
                  for (k, ch, det, target, f), p in sorted(picks.items())]).to_csv(out / "chosen_configs.csv.gz", index=False)
    rows = []
    for (k, ch, det, target), s in stats.items():
        drifts, caught, fa, exposed = s[:, 1].sum(), s[:, 2].sum(), s[:, 6].sum(), s[:, 7].sum()
        rows.append({"benchmark": PRETTY[k], "channel": ch, "detector": det, "target": target, "streams": len(s),
                     "drifts": int(drifts), "caught": int(caught), "recall": caught / drifts,
                     "false alarms": int(fa), "fa per 1000": 1000.0 * fa / exposed,
                     "mean delay": s[:, 3].sum() / s[:, 4].sum() if s[:, 4].sum() else np.nan})
    pd.DataFrame(rows).sort_values(["benchmark", "channel", "detector", "target"]).to_csv(out / "results.csv", index=False)
    np.savez_compressed(out / "per_stream.npz", **{f"{k}|{ch}|{det}|{target}": s for (k, ch, det, target), s in stats.items()})
    manifest = {"stage": STAGE, "seed": SEED, "backbone": BACKBONE, "benchmarks": BENCHMARKS, "commit": COMMIT,
                "grid": {k: [list(p) for p in GRID[k]] for k in BENCHMARKS}, "warm-up": {k: WARMUP[k] for k in BENCHMARKS},
                "budgets": ARL0_TARGETS, "band": BAND_WIDTH, "folds": N_FOLDS, "flag levels": FLAG_LEVELS,
                "detectors": DETS, "rotations": N_ROTATIONS, "map": "tail_score on each fold's tuning streams, every tenth position",
                "per_stream columns": ["order", "drifts", "caught", "delay sum", "delays", "alarms", "false alarms",
                                       "exposed", "rotation null caught"]}
    manifest.update(extra_manifest)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(f"wrote {out}", flush=True)


def strict_print(stats, channels):
    table = {}
    for (k, ch, det, target), s in stats.items():
        if det == "ANY" and target in STRICT:
            table.setdefault((PRETTY[k], ch), []).append(s[:, 2].sum() / s[:, 1].sum())
    frame = pd.Series({key: np.mean(v) for key, v in table.items()}).unstack()
    print(frame[[c for c in channels if c in frame.columns]].round(3).to_string(), flush=True)


# ------------------------------------------------------------------ stages
if STAGE == "arrange":
    ARRANGEMENTS = os.environ.get("BC_ARRANGE", "intact,blocks,shuffled").split(",")
    CHANNELS = os.environ.get("BC_CHANNELS", "error,c2st,c2stfg,px,uw,ks,ks_uw,ks_pre").split(",")
    NEW = [c for c in CHANNELS if c not in ("error", "c2st", "c2stfg")]
    for ch in NEW:
        if ch not in NEW_CHANNELS:
            NEW_CHANNELS.append(ch)
            ALL_CHANNELS.append(ch)
    for key in BENCHMARKS:
        load_extra(key)
    for arr in ARRANGEMENTS:
        out = ROOT_OUT / "arrange" / arr
        if (out / "results.csv").exists():
            print(f"{arr}: finished, skipped", flush=True)
            continue
        started = time.time()
        moved = apply_arrangement(arr)
        signal_root = ROOT_OUT / "signals" / arr
        paper_signals(signal_root / "paper")
        SIGNAL_DIR = signal_root
        for ch in NEW:
            for key in BENCHMARKS:
                t0 = time.time()
                compute_signals_memo(ch, key)
                print(f"{arr} {ch} {key}: {time.time() - t0:.0f}s", flush=True)
        checked = check_intact(signal_root, CHANNELS) if arr == "intact" and os.environ.get("BC_CHECK", "1") == "1" else []
        picks, stats, e4 = evaluate_bc(CHANNELS, e4_channels=CHANNELS if arr == "intact" else ())
        save_run(out, picks, stats, {"arrangement": arr, "channels": CHANNELS, "moved": moved, "intact check": checked,
                                     "arrangement generator": "default_rng([seed, 8801, crc32('<benchmark>|<domain>|<tag>')])",
                                     "seconds": round(time.time() - started)})
        if e4:
            pd.DataFrame(list(e4.values())).to_csv(out / "e4_alarms.csv", index=False)
        strict_print(stats, CHANNELS)
        print(f"== {arr} done, {time.time() - started:.0f}s", flush=True)
    for k in BENCHMARKS:                              # leave the namespace as loaded
        ERRORS[k], ACTS[k], INDEX[k] = BASE_STATE[k]


if STAGE == "superbatch":
    B_TOTAL = int(os.environ.get("BC_B", 22))
    DRAWS = int(os.environ.get("BC_DRAWS", 3))

    def whiten_by(Z, dev):
        S = dev.T @ dev / len(dev)
        S = S + 1e-3 * np.trace(S) / len(S) * np.eye(len(S))
        w, V = eigh(S)
        return (Z @ (V @ np.diag(w ** -0.5) @ V.T)).astype(np.float32)

    def deviations(Zp, groups, labels):
        """Group mean minus the mean of its (cell type, domain) cell, as pre_features computes them."""
        dev = []
        for g in np.unique(groups):
            m = groups == g
            mu = Zp[m].mean(0)
            for u in np.unique(labels[m]):
                dev.append(Zp[m & (labels == u)].mean(0) - mu)
        return np.array(dev)

    def superbatch_features(k):
        with np.load(CACHE / f"{k}_cache.npz", allow_pickle=True) as z:
            c = {n: z[n] for n in z.files if n in ("row", "unit", "domain", "cell_type")}
        o = acquisition_rows(k, c)
        pre = PREPPED[k]["pre"]
        rows = o[pre[o]]                              # PRE rows in acquisition order, cache indices
        Zp = PREPPED[k]["preall"][rows].astype(np.float64)
        domain = c["domain"][rows].astype(str)
        unit = np.char.add(domain, np.char.add("|", c["unit"][rows].astype(str)))
        sup = c["cell_type"][rows] if "cell_type" in c else np.zeros(len(rows), int)
        cellid = np.char.add(np.asarray(sup).astype(str), np.char.add("#", domain))
        Z = PREPPED[k]["preall"].astype(np.float64)
        uw = whiten_by(Z, deviations(Zp, cellid, unit))
        gap = float(np.abs(uw - PREPPED[k]["uw"]).max() / np.abs(PREPPED[k]["uw"]).max())
        assert gap < 1e-3, (k, gap)
        cells = list(dict.fromkeys(cellid))
        per_cell = max(2, int(round(B_TOTAL / len(cells))))
        real = np.empty(len(rows), dtype=object)
        info = []
        for cell in cells:
            m = np.flatnonzero(cellid == cell)
            units, first = np.unique(unit[m], return_index=True)
            units = units[np.argsort(first)]
            size = np.array([(unit[m] == u).sum() for u in units])
            B = min(per_cell, len(units))
            before = np.r_[0, np.cumsum(size)[:-1]]
            group = np.minimum(B - 1, (B * (before + size / 2) // size.sum()).astype(int))
            for u, g in zip(units, group):
                real[m[unit[m] == u]] = f"{cell}|{g}"
            info.append({"cell": cell, "blocks": len(units), "super-batches": len(np.unique(group)),
                         "rows": int(size.sum()), "blocks per super-batch": np.bincount(group).tolist(),
                         "rows per super-batch": np.bincount(group, weights=size).astype(int).tolist()})
        out = {"uw": PREPPED[k]["uw"], "pre": PREPPED[k]["preall"],
               "sb": whiten_by(Z, deviations(Zp, cellid, real.astype(str)))}
        for r in range(DRAWS):
            gen = np.random.default_rng([SEED, 9902, r, zlib.crc32(k.encode())])
            dealt = real.astype(str).copy()
            for cell in cells:
                m = np.flatnonzero(cellid == cell)
                dealt[m] = gen.permutation(dealt[m])
            out[f"rb{r}"] = whiten_by(Z, deviations(Zp, cellid, dealt))
        groups_total = sum(x["super-batches"] for x in info)
        print(f"{PRETTY[k]}: PRE {len(rows)} rows, {len(np.unique(unit))} blocks -> {groups_total} super-batches "
              f"in {len(cells)} cells; uw reproduced to {gap:.1e}", flush=True)
        return out, info, gap

    out = ROOT_OUT / "superbatch" / f"B{B_TOTAL}"
    assert not (out / "results.csv").exists(), f"{out} holds a finished run"
    started = time.time()
    INFO = {}
    for k in BENCHMARKS:
        EXTRA[k], INFO[k], _ = superbatch_features(k)
    EXTRA_CHANNELS.update({"uw_sb": "sb", "ks_sb": "sb"})
    for r in range(DRAWS):
        EXTRA_CHANNELS.update({f"uw_rb{r}": f"rb{r}", f"ks_rb{r}": f"rb{r}"})
    ORDER_FREE |= set(EXTRA_CHANNELS)
    CHANNELS = ["uw", "uw_sb"] + [f"uw_rb{r}" for r in range(DRAWS)] + ["ks_uw", "ks_pre", "ks_sb"] + [f"ks_rb{r}" for r in range(DRAWS)]
    for ch in CHANNELS:
        if ch not in NEW_CHANNELS:
            NEW_CHANNELS.append(ch)
            ALL_CHANNELS.append(ch)
    for key in BENCHMARKS:
        load_extra(key)
    SIGNAL_DIR = ROOT_OUT / "signals" / f"superbatch_B{B_TOTAL}"
    for ch in CHANNELS:
        for key in BENCHMARKS:
            t0 = time.time()
            compute_signals_memo(ch, key)
            print(f"superbatch {ch} {key}: {time.time() - t0:.0f}s", flush=True)
    picks, stats, _ = evaluate_bc(CHANNELS)
    save_run(out, picks, stats, {"channels": CHANNELS, "super-batches per benchmark": INFO, "B total": B_TOTAL,
                                 "draws": DRAWS, "random generator": "default_rng([seed, 9902, draw, crc32(benchmark)])",
                                 "seconds": round(time.time() - started)})
    strict_print(stats, CHANNELS)


if STAGE == "labelfree":
    # UW without block labels: PRE rows in acquisition order cut into contiguous chunks of c rows within each
    # (cell type, domain) cell; the chunk means stand in for the block means. Channels uw_lf<c> and ks_lf<c>.
    CHUNKS = [int(c) for c in os.environ.get("BC_CHUNKS", "50,200").split(",")]
    RANDOM_CHUNKS = os.environ.get("BC_RANDOM_CHUNKS", "0") == "1"   # control: rows dealt to chunks at random
    TAG = "lr" if RANDOM_CHUNKS else "lf"

    def whiten_by(Z, dev):
        S = dev.T @ dev / len(dev)
        S = S + 1e-3 * np.trace(S) / len(S) * np.eye(len(S))
        w, V = eigh(S)
        return (Z @ (V @ np.diag(w ** -0.5) @ V.T)).astype(np.float32)

    def chunk_features(k):
        with np.load(CACHE / f"{k}_cache.npz", allow_pickle=True) as z:
            c = {n: z[n] for n in z.files if n in ("row", "unit", "domain", "cell_type")}
        o = acquisition_rows(k, c)
        rows = o[PREPPED[k]["pre"][o]]
        Zp = PREPPED[k]["preall"][rows].astype(np.float64)
        domain = c["domain"][rows].astype(str)
        sup = c["cell_type"][rows] if "cell_type" in c else np.zeros(len(rows), int)
        cellid = np.char.add(np.asarray(sup).astype(str), np.char.add("#", domain))
        Z = PREPPED[k]["preall"].astype(np.float64)
        out, info = {}, {}
        for size in CHUNKS:
            dev = []
            for cell in dict.fromkeys(cellid):
                m = np.flatnonzero(cellid == cell)
                if RANDOM_CHUNKS:
                    m = np.random.default_rng([SEED, 7707, size, zlib.crc32(f"{k}|{cell}".encode())]).permutation(m)
                mu = Zp[m].mean(0)
                n_chunks = max(1, len(m) // size)
                for part in np.array_split(m, n_chunks):
                    dev.append(Zp[part].mean(0) - mu)
            out[f"{TAG}{size}"] = whiten_by(Z, np.array(dev))
            info[size] = len(dev)
        print(f"{PRETTY[k]}: PRE {len(rows)} rows, chunks {info}", flush=True)
        return out, info

    out = ROOT_OUT / ("labelfree_random" if RANDOM_CHUNKS else "labelfree")
    assert not (out / "results.csv").exists(), f"{out} holds a finished run"
    started = time.time()
    INFO = {}
    for k in BENCHMARKS:
        EXTRA[k], INFO[k] = chunk_features(k)
    for size in CHUNKS:
        EXTRA_CHANNELS.update({f"uw_{TAG}{size}": f"{TAG}{size}", f"ks_{TAG}{size}": f"{TAG}{size}"})
    ORDER_FREE |= set(EXTRA_CHANNELS)
    CHANNELS = ["uw", "ks_uw", "ks_pre"] + [f"uw_{TAG}{c}" for c in CHUNKS] + [f"ks_{TAG}{c}" for c in CHUNKS]
    for ch in CHANNELS:
        if ch not in NEW_CHANNELS:
            NEW_CHANNELS.append(ch)
            ALL_CHANNELS.append(ch)
    for key in BENCHMARKS:
        load_extra(key)
    SIGNAL_DIR = ROOT_OUT / "signals" / ("labelfree_random" if RANDOM_CHUNKS else "labelfree")
    for ch in CHANNELS:
        for key in BENCHMARKS:
            t0 = time.time()
            compute_signals_memo(ch, key)
            print(f"labelfree {ch} {key}: {time.time() - t0:.0f}s", flush=True)
    picks, stats, _ = evaluate_bc(CHANNELS)
    save_run(out, picks, stats, {"channels": CHANNELS, "chunks per benchmark": INFO,
                                 "seconds": round(time.time() - started)})
    strict_print(stats, CHANNELS)


# ------------------------------------------------------------------ analyse
N_DRAWS = 2000
CHANNEL_NAME = {"error": "error bit", "c2st": "C2ST", "c2stfg": "C2ST-G", "px": "CF", "uw": "UW", "ks": "KS",
                "ks_uw": "whitened KS", "ks_pre": "KS on PRE"}
DOSE = {"intact": 0.0, "mix25": 0.25, "mix50": 0.5, "mix75": 0.75, "shuffled": 1.0}


NAMES = {"camelyon17": "Camelyon17", "rxrx1": "RxRx1", "terra": "Terra Incognita", "civil": "CivilComments",
         "iwildcam": "iWildCam", "fmow": "fMoW"}


def load_cells(path):
    """per_stream.npz as {(benchmark, channel, detector, target): counts}, benchmarks by their names in the paper."""
    with np.load(path) as z:
        out = {}
        for name in z.files:
            k, ch, det, target = name.split("|")
            out[(NAMES.get(k, k), ch, det, int(target))] = z[name]
        return out


def boot_recall(cells, keys, idx):
    """Pooled recall of the cells in `keys` (strict budgets pooled) for every bootstrap row of stream indices."""
    caught = sum(cells[k][:, 2][idx].sum(1) for k in keys)
    drifts = sum(cells[k][:, 1][idx].sum(1) for k in keys)
    return caught / drifts


def point_recall(cells, keys):
    return sum(cells[k][:, 2].sum() for k in keys) / sum(cells[k][:, 1].sum() for k in keys)


def analyse_root(root):
    rows_rec, rows_strict, rows_con, rows_dose = [], [], [], []
    arr_dir = root / "arrange"
    runs = {p.name: load_cells(p / "per_stream.npz") for p in sorted(arr_dir.glob("*")) if (p / "per_stream.npz").exists()} \
        if arr_dir.exists() else {}
    if runs:
        benches = sorted({k[0] for cells in runs.values() for k in cells})
        for b in benches:
            rng = np.random.default_rng([4242, zlib.crc32(b.encode())])
            any_cells = next(c for c in runs.values() if (b, "error", "ANY", STRICT[0]) in c)
            n = len(next(v for k, v in any_cells.items() if k[0] == b))
            idx = rng.integers(0, n, size=(N_DRAWS, n))
            chans = sorted({k[1] for cells in runs.values() for k in cells if k[0] == b})
            dets = sorted({k[2] for cells in runs.values() for k in cells if k[0] == b})
            boot = {}
            for arr, cells in runs.items():
                for ch in chans:
                    for det in dets:
                        keys = [(b, ch, det, t) for t in STRICT]
                        if not all(k in cells for k in keys):
                            continue
                        assert all(np.array_equal(cells[k][:, :2], any_cells[keys[0]][:, :2]) for k in keys)
                        boot[(arr, ch, det)] = (point_recall(cells, keys), boot_recall(cells, keys, idx))
                        p, d = boot[(arr, ch, det)]
                        fa = sum(cells[k][:, 6].sum() for k in keys) / sum(cells[k][:, 7].sum() for k in keys) * 1000
                        rows_strict.append({"arrangement": arr, "benchmark": b, "channel": ch, "detector": det, "recall": p,
                                            "recall lo": np.percentile(d, 2.5), "recall hi": np.percentile(d, 97.5),
                                            "fa per 1000": fa, "streams": n})
                        for t in ARL0_TARGETS_ALL:
                            k = (b, ch, det, t)
                            if k in cells:
                                s = cells[k]
                                r = s[:, 2][idx].sum(1) / s[:, 1][idx].sum(1)
                                rows_rec.append({"arrangement": arr, "benchmark": b, "channel": ch, "detector": det, "target": t,
                                                 "recall": s[:, 2].sum() / s[:, 1].sum(), "recall lo": np.percentile(r, 2.5),
                                                 "recall hi": np.percentile(r, 97.5), "fa per 1000": 1000 * s[:, 6].sum() / s[:, 7].sum()})
            ci = lambda d: (np.percentile(d, 2.5), np.percentile(d, 97.5), min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (N_DRAWS + 1)))
            for ch in chans:
                for det in dets:
                    for arr in runs:
                        if arr == "intact" or (arr, ch, det) not in boot or ("intact", ch, det) not in boot:
                            continue
                        (p1, d1), (p0, d0) = boot[(arr, ch, det)], boot[("intact", ch, det)]
                        lo, hi, pv = ci(d1 - d0)
                        rows_con.append({"benchmark": b, "contrast": f"{arr} - intact", "channel": ch, "vs": "",
                                         "detector": det, "diff": p1 - p0, "diff lo": lo, "diff hi": hi, "p": pv})
            for arr in runs:
                if (arr, "uw", "ANY") not in boot:
                    continue
                pu, du = boot[(arr, "uw", "ANY")]
                for ch in chans:
                    if ch == "uw" or (arr, ch, "ANY") not in boot:
                        continue
                    pc, dc = boot[(arr, ch, "ANY")]
                    lo, hi, pv = ci(du - dc)
                    rows_con.append({"benchmark": b, "contrast": f"gap {arr}", "channel": "uw", "vs": ch, "detector": "ANY",
                                     "diff": pu - pc, "diff lo": lo, "diff hi": hi, "p": pv})
                    if arr != "intact" and ("intact", "uw", "ANY") in boot and ("intact", ch, "ANY") in boot:
                        pu0, du0 = boot[("intact", "uw", "ANY")]
                        pc0, dc0 = boot[("intact", ch, "ANY")]
                        lo, hi, pv = ci((du - dc) - (du0 - dc0))
                        rows_con.append({"benchmark": b, "contrast": f"gap change {arr} - intact", "channel": "uw", "vs": ch,
                                         "detector": "ANY", "diff": (pu - pc) - (pu0 - pc0), "diff lo": lo, "diff hi": hi, "p": pv})
            for arr, dose in DOSE.items():
                for ch in chans:
                    if (arr, ch, "ANY") in boot:
                        p, d = boot[(arr, ch, "ANY")]
                        rows_dose.append({"benchmark": b, "channel": ch, "arrangement": arr, "shuffled share": dose,
                                          "recall": p, "recall lo": np.percentile(d, 2.5), "recall hi": np.percentile(d, 97.5)})
        pd.DataFrame(rows_rec).to_csv(root / "e1_recall.csv", index=False)
        pd.DataFrame(rows_strict).to_csv(root / "e1_strict.csv", index=False)
        pd.DataFrame(rows_con).to_csv(root / "e1_contrasts.csv", index=False)
        if any(r["arrangement"].startswith("mix") for r in rows_dose):
            pd.DataFrame(rows_dose).to_csv(root / "e2_dose.csv", index=False)
        e4 = arr_dir / "intact" / "e4_alarms.csv"
        if e4.exists():
            pd.read_csv(e4).to_csv(root / "e4_alarms.csv", index=False)
        print(f"{root}: E1 {len(rows_strict)} strict rows, {len(rows_con)} contrasts", flush=True)
    for sb in sorted((root / "superbatch").glob("B*")) if (root / "superbatch").exists() else []:
        cells = load_cells(sb / "per_stream.npz")
        rows, cons = [], []
        for b in sorted({k[0] for k in cells}):
            rng = np.random.default_rng([4243, zlib.crc32(b.encode())])
            n = len(next(v for k, v in cells.items() if k[0] == b))
            idx = rng.integers(0, n, size=(N_DRAWS, n))
            chans = sorted({k[1] for k in cells if k[0] == b})
            boot = {}
            for ch in chans:
                keys = [(b, ch, "ANY", t) for t in STRICT]
                if all(k in cells for k in keys):
                    boot[ch] = (point_recall(cells, keys), boot_recall(cells, keys, idx))
                    rows.append({"benchmark": b, "B": sb.name, "channel": ch, "recall": boot[ch][0],
                                 "recall lo": np.percentile(boot[ch][1], 2.5), "recall hi": np.percentile(boot[ch][1], 97.5)})
            for test in ("uw", "ks"):
                rand = [c for c in chans if c.startswith(f"{test}_rb")]
                if f"{test}_sb" not in boot or not rand:
                    continue
                p_r = np.mean([boot[c][0] for c in rand])
                d_r = np.mean([boot[c][1] for c in rand], 0)
                p_s, d_s = boot[f"{test}_sb"]
                d = d_s - d_r
                cons.append({"benchmark": b, "B": sb.name, "test": test, "real": p_s, "random mean": p_r,
                             "random draws": " ".join(f"{boot[c][0]:.3f}" for c in rand), "diff": p_s - p_r,
                             "diff lo": np.percentile(d, 2.5), "diff hi": np.percentile(d, 97.5),
                             "draws below real": int(sum(boot[c][0] < p_s for c in rand)), "draws": len(rand)})
        pd.DataFrame(rows).to_csv(root / f"e3_superbatch_{sb.name}.csv", index=False)
        pd.DataFrame(cons).to_csv(root / f"e3_contrasts_{sb.name}.csv", index=False)
        print(f"{sb}: E3 {len(rows)} rows", flush=True)


if STAGE == "analyse":
    ARL0_TARGETS_ALL = [250, 500, 1000, 2000, 5000, 10000]
    base = run_root("")
    roots = sorted({p.parent for name in ("arrange", "superbatch") for p in base.rglob(name) if p.is_dir()})
    for root in roots:
        analyse_root(root)
    # every root's tables in one file per table at the base, with the run's seed and backbone from its manifests
    names = sorted({f.name for root in roots for f in root.glob("e[1-4]_*.csv")})
    for name in names:
        parts = []
        for root in roots:
            f = root / name
            if not f.exists() or root == base:
                continue
            frame = pd.read_csv(f)
            manifest = next(iter(sorted((root / "arrange").glob("*/manifest.json")) + sorted((root / "superbatch").glob("*/manifest.json"))), None)
            meta = json.loads(manifest.read_text()) if manifest else {}
            frame.insert(0, "run", str(root.relative_to(base)))
            frame.insert(1, "seed", meta.get("seed"))
            frame.insert(2, "backbone", meta.get("backbone"))
            parts.append(frame)
        if parts and len(roots) > 1:
            pd.concat(parts, ignore_index=True).to_csv(base / f"all_{name}", index=False)
            print(f"wrote all_{name}", flush=True)
