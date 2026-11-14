"""Published online change detectors under RQ3's protocol.

    python scripts/rq3_online_baselines.py [mmd,scanb,jang,conformal]

Each method runs on the 32 principal components the MMD and KS channels use, fitted on the warm-up
prefix, on RQ3's streams. Thresholds are candidates like any detector's configuration: chosen on the
tuning folds for the band, scored on the held-out fold. That replaces each method's own calibration and
gives it the same access to change positions as every other channel. The streams hold several changes,
so a method with a fixed reference restarts after an alarm: the next R samples become its reference.
R and W come from the benchmark's window grid.

    mmd        Cobb et al. 2022, statistic: MMD between a fixed reference and a sliding window of W samples
    scanb      Li et al. 2019, online scan B-statistic: test block of the last W samples, reference blocks of
               size W from the R samples before it, sliding because a fixed pool goes stale after a change
    jang       Jang et al. 2022, Algorithm 1: a discriminator updated online, predicting each pair before its
               gradient step, the accuracy over the last 2w predictions compared with 1/2. Logistic here
    conformal  Inductive conformal test: k-nearest-neighbour nonconformity against half the reference,
               p-values from the other half, CUSUM of the power betting function (Volkhonskiy et al. 2017)

Writes results/rq3/online/<method>.csv, <method>_events.npz with, per benchmark and budget, whether
each held-out change was caught, for the paired comparison in rq3_online_paired.py, <method>_picks.csv with the
setting and threshold of every target and fold, and <method>_manifest.json with the threshold grids read off the probe
streams. Jang's statistic is bounded by one half, so its grid runs to 0.50; the first run stopped at 0.48, under the
strictest budget on two benchmarks. RQ3_V2=1 writes to results/rq3_v2/ instead (see rq3_uncapped.py).

ONLINE_FEATURES=uw runs the methods on the PRE pipeline's whitened features instead of the 32 components, and writes to
online_uw/ beside online/, which it never rewrites.

ONLINE_LOW=1 extends the threshold grids of mmd (Cobb) and jang downwards, where the first run's picks sat at the lowest
threshold (RxRx1 at the budgets of 2 000 and 5 000): mmd gets N_LOW more thresholds on the same geometric step below its
lowest one, jang the distances 0.02 and 0.04 below 0.06. Every threshold of the first grid is kept, so the first run's
picks remain candidates. Writes to online_low/ beside online/, which it never rewrites.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT / "notebooks")
METHODS = (sys.argv[1] if len(sys.argv) > 1 else "scanb,jang,conformal,mmd").split(",")
WORKERS = int(os.environ.get("ONLINE_WORKERS", 6))
SMOKE = int(os.environ.get("ONLINE_SMOKE", 0))
N_THETAS = 24
LOW = bool(os.environ.get("ONLINE_LOW"))
N_LOW = 8

for i, cell in enumerate(json.loads((ROOT / "notebooks" / "rq3.ipynb").read_text())["cells"]):
    source = "".join(cell["source"])
    if cell["cell_type"] != "code" or source.startswith("started = time.time()\ncompute_signals"):
        continue
    if source.startswith('RES, PAIRED = evaluate'):
        break
    exec(compile(source, f"rq3_cell_{i}", "exec"), globals())

import math

from numba import njit

OUT_DIR = RESULTS / "online"
if os.environ.get("RQ3_V2"):
    sys.path.insert(0, str(ROOT / "scripts"))
    from rq3_common import V2_ROOT
    OUT_DIR = (V2_ROOT / VARIANT if VARIANT else V2_ROOT) / "online"
ONLINE_FEATURES = os.environ.get("ONLINE_FEATURES", "mmd")    # "mmd": the 32 components of the KS and MMD channels
assert ONLINE_FEATURES in ("mmd", "uw"), ONLINE_FEATURES
if ONLINE_FEATURES == "uw":
    OUT_DIR = OUT_DIR.parent / "online_uw"
    assert not any((OUT_DIR / f"{m}.csv").exists() for m in METHODS), f"{OUT_DIR} holds a finished method"
if LOW:
    assert ONLINE_FEATURES == "mmd" and set(METHODS) <= {"mmd", "jang"}, "ONLINE_LOW extends Cobb's and Jang's grids only"
    OUT_DIR = OUT_DIR.parent / "online_low"
    assert not any((OUT_DIR / f"{m}.csv").exists() for m in METHODS), f"{OUT_DIR} holds a finished method"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@njit(cache=False)
def gauss(z, i, j, gamma):
    s = 0.0
    for k in range(z.shape[1]):
        d = z[i, k] - z[j, k]
        s += d * d
    return math.exp(-gamma * s)


@njit(cache=False)
def mmd_run(z, n0, N, W, theta, gamma, trace):
    """Fixed reference, sliding window of W, unbiased in the window. With trace set, no alarms: returns the
    statistic. Alarm indices are relative to n0."""
    n = len(z)
    out = np.empty(n, np.int64)
    k = 0
    series = np.zeros(n if trace else 1)
    ring = np.zeros(W)
    pair = np.zeros((W, W))
    t = n0
    r0 = n0 - N
    while t < n:
        rr = 0.0
        for a in range(N):
            for b in range(a):
                rr += gauss(z, r0 + a, r0 + b, gamma)
        rr *= 2.0 / (N * (N - 1))
        seen = 0
        cross = 0.0
        within = 0.0
        alarmed = False
        while t < n:
            slot = seen % W
            if seen >= W:
                cross -= ring[slot]
                for s in range(W):
                    if s != slot:
                        within -= pair[slot, s]
            kr = 0.0
            for a in range(N):
                kr += gauss(z, t, r0 + a, gamma)
            ring[slot] = kr / N
            cross += ring[slot]
            filled = min(seen, W)
            for s in range(W):
                if s != slot and (s < filled or seen >= W):
                    v = gauss(z, t, t - ((slot - s) % W), gamma)
                    pair[slot, s] = v
                    pair[s, slot] = v
                    within += v
            seen += 1
            if seen >= W:
                stat = rr + 2.0 * within / (W * (W - 1)) - 2.0 * cross / W
                if trace:
                    series[t] = stat
                elif stat > theta:
                    out[k] = t - n0
                    k += 1
                    alarmed = True
            t += 1
            if alarmed:
                break
        if alarmed:
            r0 = t
            t += N
    if trace:
        return series.astype(np.int64) * 0, series
    return out[:k], series


def scanb_series(z, n0, R, T, step):
    """MMD^2_u of each reference block against the common test block, averaged; every `step` samples."""
    n = len(z)
    gamma = mmd_gamma(z[:n0])
    blocks = max(R // T, 1)
    size = min(T, R)
    out = np.zeros(n, np.float64)
    off = 1 - np.eye(size, dtype=np.float32)
    sq = (z * z).sum(1)
    for t in range(R + T, n, step):
        y = z[t - T:t]
        kyy = np.exp(-gamma * np.maximum(sq[t - T:t, None] + sq[None, t - T:t] - 2 * y @ y.T, 0))
        yy = (kyy.sum() - T) / (T * (T - 1))
        total = 0.0
        for b in range(blocks):
            lo = t - T - (b + 1) * size
            x = z[lo:lo + size]
            kxx = np.exp(-gamma * np.maximum(sq[lo:lo + size, None] + sq[None, lo:lo + size] - 2 * x @ x.T, 0))
            kxy = np.exp(-gamma * np.maximum(sq[lo:lo + size, None] + sq[None, t - T:t] - 2 * x @ y.T, 0))
            total += (kxx * off).sum() / (size * (size - 1)) + yy - 2 * kxy.mean()
        out[t:t + step] = total / blocks
    return out


@njit(cache=False)
def jang_run(z, n0, R, w, lr, theta, seed):
    """Alg. 1 of Jang et al. with S uniform over the reference and restart after an alarm."""
    np.random.seed(seed)
    n, d = z.shape
    out = np.empty(n, np.int64)
    k = 0
    r0 = n0 - R
    t = n0
    while t < n:
        wt = np.zeros(d)
        bias = 0.0
        hits = np.zeros(2 * w, np.int64)
        count = 0
        total = 0
        alarmed = False
        while t < n:
            src = r0 + np.random.randint(R)
            for row, label in ((src, 0.0), (t, 1.0)):
                s = bias
                for c in range(d):
                    s += wt[c] * z[row, c]
                correct = 1 if (s > 0.0) == (label > 0.5) else 0
                slot = total % (2 * w)
                if total >= 2 * w:
                    count -= hits[slot]
                hits[slot] = correct
                count += correct
                total += 1
            if total >= 2 * w and abs(count / (2.0 * w) - 0.5) >= theta:
                out[k] = t - n0
                k += 1
                alarmed = True
            for row, label in ((src, 0.0), (t, 1.0)):
                s = bias
                for c in range(d):
                    s += wt[c] * z[row, c]
                g = 1.0 / (1.0 + math.exp(-s)) - label
                bias -= lr * g
                for c in range(d):
                    wt[c] -= lr * g * z[row, c]
            t += 1
            if alarmed:
                break
        if alarmed:
            r0 = t
            t += R
    return out[:k]


@njit(cache=False)
def knn_score(z, row, lo, hi, kk):
    best = np.full(kk, 1e300)
    for j in range(lo, hi):
        if j == row:
            continue
        s = 0.0
        for c in range(z.shape[1]):
            d = z[row, c] - z[j, c]
            s += d * d
        if s < best[kk - 1]:
            p = kk - 1
            while p > 0 and best[p - 1] > s:
                best[p] = best[p - 1]
                p -= 1
            best[p] = s
    return math.sqrt(best.mean())


@njit(cache=False)
def conformal_run(z, n0, R, eps, theta, seed):
    np.random.seed(seed)
    n = len(z)
    out = np.empty(n, np.int64)
    k = 0
    r0 = n0 - R
    t = n0
    half = R // 2
    kk = 5
    while t < n:
        cal = np.empty(R - half)
        for i in range(R - half):
            cal[i] = knn_score(z, r0 + half + i, r0, r0 + half, kk)
        cal.sort()
        cusum = 0.0
        alarmed = False
        while t < n:
            a = knn_score(z, t, r0, r0 + half, kk)
            greater = len(cal) - np.searchsorted(cal, a, side="right")
            equal = np.searchsorted(cal, a, side="right") - np.searchsorted(cal, a, side="left")
            p = (greater + np.random.random() * (equal + 1)) / (len(cal) + 1)
            p = max(p, 1e-12)
            cusum = max(0.0, cusum + math.log(eps) + (eps - 1.0) * math.log(p))
            if cusum >= theta:
                out[k] = t - n0
                k += 1
                alarmed = True
            t += 1
            if alarmed:
                break
        if alarmed:
            r0 = t
            t += R
    return out[:k]


def stream_features(key, o):
    return np.ascontiguousarray(features(key, o, ONLINE_FEATURES), dtype=np.float64)


def pairs_of(key):
    return sorted(GRID[key])


def score_counts(alarms, b, key, n):
    r = score_alarms(alarms, b, DELTA_MAX[key], n)
    finite = np.isfinite(r["delay"])
    return (r["n_drifts"], r["n_caught"], float(r["delay"][finite].sum()), int(finite.sum()), r["false_alarms"], r["exposed"])


def theta_grid(values):
    v = np.asarray(values, float)
    lo, hi = np.quantile(v, 0.2), v.max()
    lo = max(lo, hi * 1e-3, 1e-6)
    grid = np.geomspace(lo, hi, N_THETAS)
    if LOW:                                    # the same geometric step, continued below the first grid
        step = grid[1] / grid[0]
        grid = np.r_[grid[0] * step ** -np.arange(N_LOW, 0, -1), grid]
    return grid


def configs_for(method, key):
    """(parameters, thresholds) per parameter setting, thresholds read off a few streams."""
    n0 = WARMUP[key]
    probe = list(range(0, len(ORDERS[key]), max(1, len(ORDERS[key]) // 4)))[:4]
    out = []
    if method == "mmd":
        for R, T in pairs_of(key):
            vals = []
            for o in probe:
                z = stream_features(key, o)
                gamma = mmd_gamma(z[:n0])
                vals.append(mmd_run(z, n0, R, T, 0.0, gamma, True)[1][n0:])
            out.append(((R, T), theta_grid(np.concatenate(vals))))
    elif method == "scanb":
        for R, T in pairs_of(key):
            vals = [scanb_series(stream_features(key, o), n0, R, T, STEP)[n0:] for o in probe[:2]]
            v = np.concatenate(vals)
            out.append(((R, T), np.quantile(v[v != 0], 1 - np.geomspace(0.5, 2e-4, 2 * N_THETAS))))
    elif method == "jang":
        for R in sorted({R for R, T in GRID[key]}):
            for w in (25, 50, 100, 200):
                for lr in (0.01, 0.1):
                    low = [0.02, 0.04] if LOW else []
                    out.append(((R, w, lr), np.r_[low, np.arange(0.06, 0.5, 0.02), 0.49, 0.495, 0.5]))
    elif method == "conformal":
        for R in sorted({R for R, T in GRID[key]}):
            for eps in (0.2, 0.5, 0.8):
                out.append(((R, eps), np.geomspace(2, 400, N_THETAS)))
    return out


def stream_job(job):
    """Every configuration of a method on one stream: (configs, 6)."""
    method, key, o, settings = job
    n0 = WARMUP[key]
    z = stream_features(key, o)
    _, _, boundaries = build_stream(key, o)
    b = boundaries - n0
    b = b[b >= 0]
    n = len(z) - n0
    rows = []
    for params, thetas in settings:
        if method == "scanb":
            series = scanb_series(z, n0, params[0], params[1], STEP)[n0:]
        gamma = mmd_gamma(z[:n0]) if method == "mmd" else 0.0
        for theta in thetas:
            if method == "mmd":
                alarms = mmd_run(z, n0, params[0], params[1], float(theta), gamma, False)[0]
            elif method == "scanb":
                alarms = thr_run(series, float(theta), DELTA_MAX[key])
            elif method == "jang":
                alarms = jang_run(z, n0, params[0], params[1], params[2], float(theta), SEED + o)
            else:
                alarms = conformal_run(z, n0, params[0], params[1], float(theta), SEED + o)
            rows.append(score_counts(alarms, b, key, n))
    return np.array(rows)


def event_job(job):
    """One configuration on one stream: per change (order, from, to, caught)."""
    method, key, o, params, theta = job
    n0 = WARMUP[key]
    z = stream_features(key, o)
    _, _, boundaries = build_stream(key, o)
    full = boundaries - n0
    keep = np.flatnonzero(full >= 0)
    b = full[keep]
    n = len(z) - n0
    if method == "mmd":
        alarms = mmd_run(z, n0, params[0], params[1], float(theta), mmd_gamma(z[:n0]), False)[0]
    elif method == "scanb":
        alarms = thr_run(scanb_series(z, n0, params[0], params[1], STEP)[n0:], float(theta), DELTA_MAX[key])
    elif method == "jang":
        alarms = jang_run(z, n0, params[0], params[1], params[2], float(theta), SEED + o)
    else:
        alarms = conformal_run(z, n0, params[0], params[1], float(theta), SEED + o)
    caught = score_alarms(alarms, b, DELTA_MAX[key], n)["caught"]
    order = ORDERS[key][o]
    index = {d: i for i, d in enumerate(DOMAINS[key])}
    return np.array([(o, index[order[j]], index[order[j + 1]], int(hit)) for j, hit in zip(keep, caught)],
                    dtype=np.int64).reshape(-1, 4)


def choose(stats, orders, mode, target):
    drifts, caught, delay_sum, delay_n, fa, exposed = stats[:, orders, :].sum(axis=1).T
    recall = caught / np.maximum(drifts, 1)
    delay = np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf)
    arl0 = np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf)
    if mode == "budget":
        ok = np.flatnonzero((arl0 >= target) & (arl0 <= BAND_WIDTH * target))
        if not len(ok):
            return None
        return int(ok[np.lexsort((np.abs(arl0[ok] / target - 1.0), delay[ok], -recall[ok]))[0]])
    ok = np.flatnonzero(recall >= target)
    if not len(ok):
        return None
    return int(ok[np.lexsort((delay[ok], -arl0[ok]))[0]])


for method in METHODS:
    rows, events, pick_rows, grids = [], {}, [], {}
    for key in BENCHMARKS:
        started = time.time()
        settings = configs_for(method, key)
        grids[key] = [{"setting": [float(x) for x in params], "thresholds": [float(t) for t in thetas]} for params, thetas in settings]
        n_orders = SMOKE or len(ORDERS[key])
        jobs = [(method, key, o, settings) for o in range(n_orders)]
        with ProcessPoolExecutor(WORKERS) as pool:
            done = list(pool.map(stream_job, jobs))
        S = np.stack(done, axis=1)
        print(f"{method} {PRETTY[key]}: {S.shape[0]} configurations, {time.time() - started:.0f}s", flush=True)
        flat = [(params, theta) for params, thetas in settings for theta in thetas]
        assert len(flat) == S.shape[0]
        picks = {}
        for mode, targets in (("budget", ARL0_TARGETS), ("recall", RECALL_TARGETS)):
            for target in targets:
                total, complete = np.zeros(6), True
                for f in range(N_FOLDS):
                    tune = [o for o in TUNING_ORDERS[(key, f)] if o < n_orders]
                    score = [o for o in FOLDS[key][f] if o < n_orders]
                    c = choose(S, tune, mode, target)
                    if c is None:
                        complete = False
                        break
                    total += S[c, score, :].sum(axis=0)
                    pick_rows.append({"benchmark": PRETTY[key], "method": method, "mode": mode, "target": target, "fold": f,
                                      "setting": " ".join(f"{x:g}" for x in flat[c][0]), "theta": float(flat[c][1])})
                    if mode == "budget":
                        picks.setdefault(target, []).extend((method, key, o) + flat[c] for o in score)
                if complete and total[0]:
                    rows.append({"benchmark": PRETTY[key], "method": method, "mode": mode, "target": target,
                                 "recall": total[1] / total[0], "fa per 1000": 1000 * total[4] / total[5],
                                 "mean delay": total[2] / max(total[3], 1)})
                elif mode == "budget":
                    picks.pop(target, None)
        jobs = sorted({job for chosen in picks.values() for job in chosen}, key=repr)
        with ProcessPoolExecutor(WORKERS) as pool:
            hits = dict(zip(jobs, pool.map(event_job, jobs, chunksize=4)))
        for target, chosen in picks.items():
            events[f"{key}|{int(target)}"] = np.vstack([hits[job] for job in chosen])
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / f"{method}.csv", index=False)
    np.savez_compressed(OUT_DIR / f"{method}_events.npz", **events)
    pd.DataFrame(pick_rows).to_csv(OUT_DIR / f"{method}_picks.csv", index=False)
    (OUT_DIR / f"{method}_manifest.json").write_text(json.dumps({"seed": SEED, "method": method, "grids": grids}))
    print(table[table["mode"] == "budget"].pivot_table(index="benchmark", columns="target", values="recall").round(3).to_string(), flush=True)
