"""RQ3 without leaks: every change is scored by monitors that never saw either of its two domains.

    RQ3_BENCH=terra LF_T=100 python scripts/leakfree.py            # one benchmark, window pairs with T = 100
    RQ3_BENCH=camelyon17 LF_T=all python scripts/leakfree.py       # the full window grid

Protocol (leave-pair-out). The domains of a benchmark are dealt into G = min(#domains, 6) groups, domain i to group
i mod G, so that on a benchmark with at most six domains every domain is its own group. An exclusion set is a pair of
groups. A change from domain C to domain D is scored under the set {group(C), group(D)} (a change inside one group under
{g, g + 1 mod G}), and a stretch of domain C under every set holding group(C). For set S:
  - everything fitted on the source pool (scalers, components, the whitening, label-free chunks, the Fisher contrast) is
    refitted on the pool's rows outside S;
  - the tail map of every KS channel is rebuilt from tuning-stream positions whose window pair holds no sample of S;
  - detector, input and configuration (detector ANY) are chosen on the tuning folds from the changes and stretches that
    involve no domain of S;
  - the pick is scored on the held-out fold's changes scored under S and stretches of S's domains.
Recall pools every change once. False alarms per 1 000 samples pool every (set, stretch) scoring. A set whose pool
outside S is empty (Terra Incognita, whose pool is one camera) is dropped for every channel, so all channels are scored
on the same changes.

Channels:
  error, c2st, c2stfg, px (CF), ks            read no source pool; selection and the KS map withheld per set
  uw, pre                                       UW and its unwhitened features under the cross-fitted AUC, refitted
  ks_uw, ks_pre                                 KS on UW's features, whitened and not, refitted, mapped per set
  uw_lf50                                       UW whitened by contiguous chunks of 50 pool rows (no block labels)
  sw, sw_r                                      self-whitening: PRE features (refitted) whitened by the covariance of
                                                contiguous 50-sample chunk means of the stream's own last H samples
                                                before the reference window (H = min(1000, shortest domain)); sw_r deals
                                                the same history rows to the chunks at random (the contiguity control)
  fc                                            Fisher contrast: UW's whitened features with the directions in which the
                                                pool's domain means (outside S) differ stretched by 1 + LF_ALPHA (2)
Output: results/leakfree_dec06/<LF_RUN or t100|full>/<benchmark>/: results.csv, per_stream.npz, picks.csv.gz,
manifest.json. Signals in <run>/signals/ (not committed).
"""
import itertools
import json
import os
import sys
import time
import zlib
from pathlib import Path

from rq3_common import ROOT as CODE_ROOT, ExecutorPool, load_notebook, tail_score, uncap

WITHHELD = set()


def fit_rows(unit, domain, pre):
    return pre & ~np.isin(domain.astype(str), sorted(WITHHELD))


def patch(source):
    if "def pre_features" not in source:
        return source
    for old, new in (("    # feature groups standardised and reduced on PRE\n",
                      "    fit = fit_rows(unit, domain, pre)\n    FIT_MASK[benchmark] = (fit, o, domain.astype(str), unit, "
                      "c['cell_type'][o] if 'cell_type' in c else np.zeros(len(o), int))\n"
                      "    if not fit.any():\n        return None\n"),
                     ("X = d[g][pre].astype(np.float64)", "X = d[g][fit].astype(np.float64)"),
                     ("Zp, dp, up = Z[pre], domain[pre], unit[pre]", "Zp, dp, up = Z[fit], domain[fit], unit[fit]"),
                     ('c["cell_type"][o][pre] if "cell_type" in c else np.zeros(pre.sum(), int)',
                      'c["cell_type"][o][fit] if "cell_type" in c else np.zeros(fit.sum(), int)')):
        assert old in source, old
        source = source.replace(old, new)
    return source


FIT_MASK = {}
load_notebook(globals(), patch)
uncap(globals())
N_JOBS = NJ
STRICT = (2000, 5000, 10000)
POOL_STEP = 10
CHUNK = 50
ALPHA = float(os.environ.get("LF_ALPHA", 2.0))
LF_T = os.environ.get("LF_T", "100")
if LF_T != "all":
    GRID = {k: [p for p in GRID[k] if p[1] == int(LF_T)] for k in GRID}
VARIANTS = {k: ["error"] + [f"c2st|{R}|{T}" for R, T in GRID[k]] for k in BENCHMARKS}
ARRANGE = os.environ.get("LF_ARRANGE", "intact")
RUN = os.environ.get("LF_RUN", ("t100" if LF_T == "100" else ("full" if LF_T == "all" else f"t{LF_T}"))
                     + ("" if ARRANGE == "intact" else f"_{ARRANGE}"))
OUT_ROOT = Path(os.environ.get("LF_OUT", CODE_ROOT / "results" / "leakfree_dec06")) / RUN
SIGNAL_DIR = OUT_ROOT / "signals"
WANTED = os.environ.get("LF_CHANNELS", "error,c2st,c2stfg,px,ks,uw,pre,ks_uw,ks_pre,uw_lf50,sw,sw_r,fc").split(",")
FIXED = [c for c in WANTED if c in ("error", "c2st", "c2stfg", "px", "ks")]
REFIT = [c for c in WANTED if c not in FIXED]
MAPPED = lambda ch: ch.split("@")[0] in ("ks", "ks_uw", "ks_pre")
SOURCE = {"uw": "uw", "pre": "preall", "ks_uw": "uw", "ks_pre": "preall", "uw_lf50": "lf50", "sw": "preall",
          "sw_r": "preall", "fc": "fc"}
CUR = {}                                    # benchmark -> {feature name: array in cache order} for the set in hand
HIST = {}                                   # benchmark -> history length of sw

notebook_features, notebook_memo_ok, notebook_window_job, notebook_window_keys = features, memo_ok, window_job, window_keys


def base_of(channel):
    return channel.split("@")[0]


def memo_ok(channel):
    return base_of(channel) in SOURCE or notebook_memo_ok(channel)


def features(benchmark, order_index, channel):
    b = base_of(channel)
    if b in SOURCE:
        return CUR[benchmark][SOURCE[b]][stream_index(benchmark, order_index)].astype(np.float64)
    return notebook_features(benchmark, order_index, channel)


def whitener(dev, d):
    if len(dev) < 2:
        return np.eye(d)
    S = dev.T @ dev / len(dev)
    S = S + 1e-3 * np.trace(S) / len(S) * np.eye(len(S))
    w, V = eigh(S)
    return V @ np.diag(w ** -0.5) @ V.T


def history_whitener(H, random, key):
    n = len(H) // CHUNK
    if n < 2:
        return np.eye(H.shape[1])
    rows = np.arange(n * CHUNK)
    if random:
        rows = np.random.default_rng([SEED, 4401, zlib.crc32(repr(key).encode())]).permutation(rows)
    means = H[rows].reshape(n, CHUNK, -1).mean(1)
    return whitener(means - H[:n * CHUNK].mean(0), H.shape[1])


def window_keys(benchmark, order_index, R, T, channel):
    if base_of(channel) not in ("sw", "sw_r"):
        return notebook_window_keys(benchmark, order_index, R, T, channel)
    order = ORDERS[benchmark][order_index]
    starts = np.r_[0, np.cumsum([len(ERRORS[benchmark][d]) for d in order])]
    ends = positions(int(starts[-1]), R, T, STEP)
    s = ends - R - T
    h = np.maximum(s - HIST[benchmark], 0)
    i0 = np.searchsorted(starts, s, "right") - 1
    i1 = np.searchsorted(starts, ends - 1, "right") - 1
    ih = np.searchsorted(starts, h, "right") - 1
    assert (i1 - i0 <= 1).all() and (i0 - ih <= 1).all()
    keys = []
    for a, off, b, c, hh, ss in zip(i0, s - starts[i0], i1, ih, h, s):
        head = str(order[c]) if c != a else ("^" if ss - hh < HIST[benchmark] else "")
        keys.append((head, str(order[a]), int(off), str(order[b]) if b != a else ""))
    return ends, keys


def window_job(job):
    benchmark, order_index, channel, R, T, ends, keys = job
    b = base_of(channel)
    if b not in SOURCE:
        return notebook_window_job(job)
    z = features(benchmark, order_index, channel)
    out = np.empty(len(ends), np.float32)
    for i, end in enumerate(ends):
        A, B = z[end - T - R:end - T], z[end - T:end]
        if b.startswith("ks"):
            out[i] = p_score(ks_logp(A, B))
        elif b in ("sw", "sw_r"):
            s = end - T - R
            W = history_whitener(z[max(0, s - HIST[benchmark]):s], b == "sw_r", (R, T) + tuple(keys[i]))
            out[i] = c2st_cv_blocked(A @ W, B @ W, CV_FOLDS)
        else:
            out[i] = c2st_cv_blocked(A, B, CV_FOLDS)
    return out


class LFPool(ExecutorPool):
    def imap_unordered(self, fn, jobs, chunksize=1):
        return self.imap(fn, jobs, chunksize=chunksize)


Pool = LFPool


# ------------------------------------------------------------------ the pool refitted without a set
def refit(k, withheld):
    """PRE features, UW, label-free chunks and the Fisher contrast fitted on the pool rows outside `withheld`."""
    WITHHELD.clear()
    WITHHELD.update(withheld)
    P = pre_features(k)
    WITHHELD.clear()
    if P is None:
        return None, {}
    fit, o, domain, unit, cell = FIT_MASK[k]          # all in acquisition order (row i of o)
    Z = P["preall"].astype(np.float64)                 # cache order
    rows = o[fit]                                      # fit rows, cache indices, in acquisition order
    Zp = Z[rows]
    cellid = np.char.add(np.asarray(cell[fit]).astype(str), np.char.add("#", domain[fit]))
    dev = []
    for c in dict.fromkeys(cellid):
        m = np.flatnonzero(cellid == c)
        mu = Zp[m].mean(0)
        for part in np.array_split(m, max(1, len(m) // CHUNK)):
            dev.append(Zp[part].mean(0) - mu)
    lf = Z @ whitener(np.array(dev), Z.shape[1])
    U = P["uw"].astype(np.float64)
    Up = U[rows]
    cells = np.asarray(cell[fit]).astype(str)
    means = []
    for s in np.unique(cells):
        m = cells == s
        grand = Up[m].mean(0)
        for x in np.unique(domain[fit][m]):
            means.append(Up[m & (domain[fit] == x)].mean(0) - grand)
    means = np.array(means)
    n_dom = len(np.unique(domain[fit]))
    kdir = 0
    fc = U.copy()
    if len(means) >= 2:
        w, V = eigh(means.T @ means / len(means))
        order = np.argsort(w)[::-1]
        kdir = int(min(n_dom - 1, 16, (w[order] > 1e-9 * w.max()).sum()))
        if kdir:
            Vk = V[:, order[:kdir]]
            fc = U + ALPHA * (U @ Vk) @ Vk.T
    info = {"pool rows": int(fit.sum()), "pool blocks": int(len(np.unique(unit[fit]))), "pool domains": n_dom,
            "lf chunks": len(dev), "fc directions": kdir}
    return {"uw": U.astype(np.float32), "preall": Z.astype(np.float32), "lf50": lf.astype(np.float32),
            "fc": fc.astype(np.float32)}, info


# ------------------------------------------------------------------ events and sets
def layout(k):
    """Groups, sets, and per stream: scored changes (positions after warm-up), their set, the stretch domains' groups,
    stretch lengths, and the group of every sample."""
    doms = DOMAINS[k]
    G = min(len(doms), 6)
    group = {d: i % G for i, d in enumerate(doms)}
    sets = [frozenset(p) for p in itertools.combinations(range(G), 2)]
    n0 = WARMUP[k]
    streams = []
    for o, order in enumerate(ORDERS[k]):
        full = SIGNALS[(k, o)]["boundaries"] - n0
        keep = full >= 0
        b = full[keep]
        first = len(order) - 1 - len(b)
        gs = np.array([group[d] for d in order])
        ch_set = []
        for i in np.flatnonzero(keep):
            ga, gb = gs[i], gs[i + 1]
            if ga == gb:
                gb = (ga + 1) % G
            ch_set.append(sets.index(frozenset((ga, gb))))
        lengths = np.diff(np.r_[0, b, SIGNALS[(k, o)]["error"].shape[0] - n0])
        sizes = [len(ERRORS[k][d]) for d in order]
        streams.append({"b": b, "set": np.array(ch_set, int), "seg_group": gs[first:], "lengths": lengths,
                        "sample_group": np.repeat(gs, sizes)})
    return group, sets, streams


def masks(st, sets, s):
    S = sets[s]
    in_s = np.isin(st["seg_group"], list(S))
    gi = np.array([st["seg_group"][:-1], st["seg_group"][1:]]) if len(st["seg_group"]) > 1 else np.zeros((2, 0), int)
    touch = np.isin(gi, list(S)).any(0) if gi.size else np.zeros(0, bool)
    return ~touch, st["set"] == s, ~in_s, in_s       # change away, change scored, stretch away, stretch scored


def event_counts(st, alarms, delta_max, set_ids, sets):
    """(len(set_ids), 2, 6): away and scored counts per set."""
    b = st["b"]
    r = score_alarms(alarms, b, delta_max, int(st["lengths"].sum()))
    caught = r["caught"]
    delay = np.where(caught, r["delay"], 0.0)
    false_alarms = np.delete(alarms, np.searchsorted(alarms, b[caught], side="left"))
    fa = np.bincount(np.searchsorted(b, false_alarms, side="right"), minlength=len(b) + 1)
    out = np.zeros((len(set_ids), 2, 6))
    for j, s in enumerate(set_ids):
        ca, cs, sa, ss = masks(st, sets, s)
        for side, bm, sm in ((0, ca, sa), (1, cs, ss)):
            out[j, side] = (bm.sum(), caught[bm].sum(), delay[bm].sum(), (caught & bm).sum(), fa[sm].sum(),
                            st["lengths"][sm].sum())
    return out


def sweep_job(job):
    """Per configuration, fold and set: away and scored counts. `orders`: the streams to run (others stay zero)."""
    k, v, det, set_ids, orders = job
    configs = CONFIGS[("held", k, det)]
    out = np.zeros((len(configs), N_FOLDS, len(set_ids), 2, 6), dtype=np.float64)
    fold_of_order = {o: f for f in range(N_FOLDS) for o in FOLDS[k][f]}
    for o in orders:
        values, scale = p_input(k, o, v, det)
        for c, config in enumerate(configs):
            alarms = run_det(det, values, config, stream=o) * scale
            out[c, fold_of_order[o]] += event_counts(LAYOUT[k][2][o], alarms, DELTA_MAX[k], set_ids, LAYOUT[k][1])
    return out.astype(np.float32)


def report_job(job):
    """One pick on its held-out fold: per stream (order, changes, caught, false alarms, exposed) on set s's scored events."""
    k, det, v, c, f, s = job
    config = CONFIGS[("held", k, det)][c]
    rows = []
    for o in FOLDS[k][f]:
        values, scale = p_input(k, o, v, det)
        alarms = run_det(det, values, config, stream=o) * scale
        e = event_counts(LAYOUT[k][2][o], alarms, DELTA_MAX[k], [s], LAYOUT[k][1])[0, 1]
        rows.append((o, e[0], e[1], e[4], e[5]))
    return np.array(rows, float)


def table(agg, index):
    drifts, caught, delay_sum, delay_n, fa, exposed = agg.T
    return (index, caught / np.maximum(drifts, 1), np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf),
            np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf))


def members(k, channel):
    return [(det, v) for det in DETS for v in p_variants(k, channel, det)]


def sweep(k, channel, set_ids, orders=None):
    """Stacked (configs, folds, sets, 2, 6) over every detector and variant of the channel, and the index."""
    mem = members(k, channel)
    orders = list(range(len(ORDERS[k]))) if orders is None else orders
    jobs = [(k, v, det, tuple(set_ids), tuple(orders)) for det, v in mem]
    with Pool(NJ) as pool:
        done = pool.map(sweep_job, jobs, chunksize=2)
    index = [(det, v, c) for det, v in mem for c in range(len(CONFIGS[("held", k, det)]))]
    return np.concatenate(done), index


def select(Q, index, j, f, target):
    """Pick on folds other than f, away events of the j-th set in Q."""
    other = [x for x in range(N_FOLDS) if x != f]
    return p_choose(table(Q[:, other, j, 0, :].sum(axis=1), index), "budget", target)


# ------------------------------------------------------------------ the run
def set_tag(k, s):
    return "b" if s is None else f"s{s}"


def put_series(k, channel):
    """Load a channel's signals into SERIES (raw for KS channels)."""
    for o in range(len(ORDERS[k])):
        with np.load(SIGNAL_DIR / channel / f"{k}_{o:03d}.npz") as z:
            SERIES[(k, o)].update({v: z[v] for v in z.files if v.startswith(channel + "|")})


def drop_series(k, channel):
    for o in range(len(ORDERS[k])):
        for v in [v for v in SERIES[(k, o)] if v.split("|")[0] == channel]:
            del SERIES[(k, o)][v]


def map_for(k, channel, raw, s, f):
    """Tail map of a KS channel from fold f's tuning positions whose window pair holds no sample of set s."""
    n0 = WARMUP[k]
    S = list(LAYOUT[k][1][s])
    tuning = TUNING_ORDERS[(k, f)]
    for v in raw[0]:
        _, R, T = v.split("|")
        span = int(R) + int(T) + STEP
        pool = []
        for o in tuning:
            g = LAYOUT[k][2][o]["sample_group"]
            p = np.arange(n0, len(raw[o][v]), POOL_STEP)
            ok = ~(np.isin(g[p], S) | np.isin(g[np.maximum(p - span, 0)], S))
            pool.append(raw[o][v][p[ok]])
        pool = np.concatenate(pool)
        for o in range(len(ORDERS[k])):
            SERIES[(k, o)][v] = tail_score(np, raw[o][v], pool)


def evaluate(k, channel, label, set_ids, rows, picks, per_stream):
    """Selection and scoring of one channel name (fixed or one set's refit) on the sets in set_ids."""
    put_series(k, channel)
    reports = {}
    if MAPPED(channel):
        raw = [{v: SERIES[(k, o)][v].copy() for v in SERIES[(k, o)] if v.split("|")[0] == channel}
               for o in range(len(ORDERS[k]))]
        for s in set_ids:
            for f in range(N_FOLDS):
                map_for(k, channel, raw, s, f)
                Q, index = sweep(k, channel, [s], TUNING_ORDERS[(k, f)])
                for A in ARL0_TARGETS:
                    p = select(Q, index, 0, f, A)
                    if p is not None:
                        picks.append((label, s, f, A) + p)
                        reports[(s, f, A)] = report_job((k,) + p + (f, s))
    else:
        Q, index = sweep(k, channel, set_ids)
        jobs, keys = [], []
        for j, s in enumerate(set_ids):
            for f in range(N_FOLDS):
                for A in ARL0_TARGETS:
                    p = select(Q, index, j, f, A)
                    if p is not None:
                        picks.append((label, s, f, A) + p)
                        jobs.append((k,) + p + (f, s))
                        keys.append((s, f, A))
        with Pool(NJ) as pool:
            reports.update(zip(keys, pool.map(report_job, jobs, chunksize=4)))
    drop_series(k, channel)
    for (s, f, A), r in reports.items():
        per_stream.setdefault((label, A), []).append(np.c_[np.full(len(r), s), r])


def run_benchmark(k):
    started = time.time()
    out = OUT_ROOT / k
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "results.csv").exists(), f"{out} holds a finished run"
    load_extra(k)
    HIST[k] = int(min(1000, SEGMENT_LENGTH[k]))
    LAYOUT[k] = layout(k)
    group, sets, streams = LAYOUT[k]
    with np.load(CACHE / f"{k}_cache.npz", allow_pickle=True) as z:
        cached_domains = z["domain"].astype(str)
    pool_domains = set(cached_domains[PREPPED[k]["pre"]])
    base, base_info = refit(k, set())
    manifest = {"benchmark": k, "grid": [list(p) for p in GRID[k]], "groups": {d: int(g) for d, g in group.items()},
                "sets": [sorted(int(x) for x in S) for S in sets], "pool domains": sorted(pool_domains),
                "history": HIST[k], "alpha": ALPHA, "base fit": base_info, "refits": {}, "dropped sets": []}
    feats = {}
    live = []
    for s, S in enumerate(sets):
        withheld = {d for d, g in group.items() if g in S}
        if not withheld & pool_domains:
            feats[s] = None                            # the base fit already holds no domain of S
            live.append(s)
            continue
        f_s, info = refit(k, withheld)
        if f_s is None:
            manifest["dropped sets"].append(sorted(withheld))
            continue
        feats[s] = f_s
        manifest["refits"][f"s{s}"] = {"withheld": sorted(withheld), **info}
        live.append(s)
    n_changes = sum(int(np.isin(st["set"], live).sum()) for st in streams)
    n_all = sum(len(st["b"]) for st in streams)
    print(f"{PRETTY[k]}: {len(sets)} sets, {len(live)} live, {sum(v is not None for v in feats.values())} refits; "
          f"changes scored {n_changes} of {n_all}; base {base_info}", flush=True)
    manifest["changes scored"], manifest["changes"] = n_changes, n_all
    # signals
    CUR[k] = base
    names = {}                                         # (base channel, set) -> channel name
    if any(feats[s] is None for s in live):
        for ch in REFIT:
            names[(ch, None)] = f"{ch}@b"
    for s in live:
        if feats[s] is not None:
            for ch in REFIT:
                names[(ch, s)] = f"{ch}@s{s}"
    for name in set(names.values()) | set(FIXED) - {"error", "c2st", "c2stfg"}:
        ORDER_FREE.add(name) if base_of(name) in SOURCE else None
        if name not in NEW_CHANNELS:
            NEW_CHANNELS.append(name)
            ALL_CHANNELS.append(name)
    for (ch, s), name in sorted(names.items(), key=lambda x: (x[0][1] is not None, x[0][1] or 0)):
        CUR[k] = base if s is None else feats[s]
        t0 = time.time()
        compute_signals_memo(name, k)
        print(f"  {name}: {time.time() - t0:.0f}s", flush=True)
    for ch in FIXED:
        if ch not in ("error", "c2st", "c2stfg"):
            compute_signals_memo(ch, k)
    print(f"  signals done, {time.time() - started:.0f}s", flush=True)
    # selection and scoring
    SERIES.clear()
    for o in range(len(ORDERS[k])):
        SERIES[(k, o)] = {v: SIGNALS[(k, o)][v] for v in VARIANTS[k][1:]}
    picks, per_stream = [], {}
    for ch in FIXED:
        t0 = time.time()
        if ch in ("error", "c2st", "c2stfg"):
            Q, index = sweep(k, ch, live)
            jobs, keys = [], []
            for j, s in enumerate(live):
                for f in range(N_FOLDS):
                    for A in ARL0_TARGETS:
                        p = select(Q, index, j, f, A)
                        if p is not None:
                            picks.append((ch, s, f, A) + p)
                            jobs.append((k,) + p + (f, s))
                            keys.append((s, f, A))
            with Pool(NJ) as pool:
                for (s, f, A), r in zip(keys, pool.map(report_job, jobs, chunksize=4)):
                    per_stream.setdefault((ch, A), []).append(np.c_[np.full(len(r), s), r])
        else:
            evaluate(k, ch, ch, live, None, picks, per_stream)
        print(f"  {ch}: {time.time() - t0:.0f}s", flush=True)
    for ch in REFIT:
        t0 = time.time()
        base_sets = [s for s in live if feats[s] is None]
        if base_sets:
            evaluate(k, names[(ch, None)], ch, base_sets, None, picks, per_stream)
        for s in live:
            if feats[s] is not None:
                evaluate(k, names[(ch, s)], ch, [s], None, picks, per_stream)
        print(f"  {ch}: {time.time() - t0:.0f}s", flush=True)
    # tables
    rows, arrays = [], {}
    for (ch, A), parts in per_stream.items():
        x = np.vstack(parts)                           # set, order, changes, caught, fa, exposed
        n_sets = len(np.unique(x[:, 0]))
        per_order = np.zeros((len(ORDERS[k]), 4))
        np.add.at(per_order, x[:, 1].astype(int), x[:, 2:6])
        arrays[f"{ch}|{A}"] = per_order
        tot = per_order.sum(0)
        rows.append({"benchmark": PRETTY[k], "channel": ch, "target": A, "sets": n_sets, "changes": int(tot[0]),
                     "recall": tot[1] / max(tot[0], 1), "fa per 1000": 1000 * tot[2] / max(tot[3], 1)})
    res = pd.DataFrame(rows).sort_values(["channel", "target"])
    res.to_csv(out / "results.csv", index=False)
    np.savez_compressed(out / "per_stream.npz", **arrays)
    pd.DataFrame(picks, columns=["channel", "set", "fold", "target", "detector", "variant", "config"]).to_csv(
        out / "picks.csv.gz", index=False)
    manifest["seconds"] = round(time.time() - started)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    strict = res[res["target"].isin(STRICT)].groupby("channel")[["recall", "fa per 1000"]].mean().round(3)
    print(f"== {PRETTY[k]} done, {time.time() - started:.0f}s; strict means:\n{strict.to_string()}", flush=True)


LAYOUT = {}
if ARRANGE != "intact":
    # the arrangement functions of batch_claim.py, run here without its stages
    import ast
    tree = ast.parse((CODE_ROOT / "scripts" / "batch_claim.py").read_text())
    wanted = {"arrangement", "apply_arrangement", "paper_signals"}
    exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted], []),
                 "batch_claim_arrangements", "exec"), globals())
    UNITS = {}
    for key in BENCHMARKS:
        with np.load(CACHE / f"{key}_cache.npz", allow_pickle=True) as z:
            UNITS[key] = z["unit"].astype(str)
    BASE_STATE = {k: ({d: ERRORS[k][d] for d in DOMAINS[k]}, {d: ACTS[k][d] for d in DOMAINS[k]},
                      {d: INDEX[k][d] for d in DOMAINS[k]}) for k in BENCHMARKS}
    apply_arrangement(ARRANGE)
    paper_signals(OUT_ROOT / "signals" / "paper")
    print(f"arrangement {ARRANGE} applied; paper signals recomputed", flush=True)
for key in BENCHMARKS:
    if (OUT_ROOT / key / "results.csv").exists():
        print(f"{key}: finished, skipped", flush=True)
        continue
    run_benchmark(key)
