"""Mechanism checks behind the RQ2 closing paragraph and the RQ1 small-change subset.

Reads only cached artefacts: results/rq2/signals*, results/rq2/*.csv, results/rq1/*.csv and
cache/rxrx1_cache.npz. Nothing here re-fits, re-selects or re-scores the paper's numbers;
where a detector is run again it is on one (R, T) pair with configurations picked on all
orders pooled, which is optimistic and is used only to compare mechanisms with each other.

Writes results/forensics/*.csv and prints every number quoted in the response notes.
"""
import math
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
RQ1, RQ2 = ROOT / "results" / "rq1", ROOT / "results" / "rq2"
OUT = ROOT / "results" / "forensics"
OUT.mkdir(exist_ok=True)
BUILDER = ROOT.parent / "build_rq2_representation.py"

BENCHMARKS = ["camelyon17", "rxrx1", "terra"]
PRETTY = {"camelyon17": "Camelyon17", "rxrx1": "RxRx1", "terra": "Terra Incognita"}
SEGMENT_LENGTH = {"camelyon17": 4000, "rxrx1": 400, "terra": 3898}
DELTA_MAX = {"camelyon17": 500, "rxrx1": 200, "terra": 500}
WARMUP = {"camelyon17": 1000, "rxrx1": 300, "terra": 1000}
EVERY_PAIR = {"camelyon17": (400, 200), "rxrx1": (200, 100), "terra": (400, 100)}
STEP, TEST_FRACTION, FLAG_ALPHA, BAND = 10, 0.2, 0.05, 3.0
TARGETS = [250, 500, 1000, 2000, 5000, 10000]
SEED = 0

# The detector kernels and the grid are lifted verbatim from the RQ2 builder so nothing
# can drift between what the paper ran and what is run here.
src = BUILDER.read_text()
kernels = src[src.index("INF = 1e300"):src.index("# compile once in the parent")]
kernels = kernels.replace("ADWIN_ROWS = 64\n", "ADWIN_ROWS = 64\n")
exec(compile(kernels, "rq2_kernels", "exec"))
grid_src = src[src.index("def build_configs"):src.index("    return configs") + len("    return configs")]
exec(compile(grid_src, "rq2_grid", "exec"))


def flag_threshold(T, alpha=FLAG_ALPHA):
    n_test = 2 * int(round(T * TEST_FRACTION))
    return (int(binom.isf(alpha, n_test, 0.5)) + 1) / n_test


def load_signals(benchmark, step1=False):
    out = []
    for path in sorted((RQ2 / "signals").glob(f"{benchmark}_*.npz")):
        with np.load(path) as z:
            sig = {k: z[k] for k in z.files}
        if step1:
            with np.load(RQ2 / "signals_step1" / path.name) as z:
                sig.update({k: z[k] for k in z.files})
        out.append(sig)
    return out


def score(alarms, boundaries, delta_max):
    if len(alarms) == 0:
        return np.zeros(len(boundaries), bool), np.full(len(boundaries), np.nan), 0
    first = np.minimum(np.searchsorted(alarms, boundaries, side="left"), len(alarms) - 1)
    caught = (alarms[first] >= boundaries) & (alarms[first] < boundaries + delta_max)
    delay = np.where(caught, alarms[first] - boundaries, np.nan)
    return caught, delay, len(alarms) - int(caught.sum())


# ------------------------------------------------------------------ 1. shape of s_t at a change
def profile_rows():
    rows, runs = [], []
    for key in BENCHMARKS:
        R, T = EVERY_PAIR[key]
        L = R + T
        tau = flag_threshold(T)
        variant = f"c2st|{R}|{T}"
        offsets = np.arange(-L, 3 * L + 1, 10)
        acc = np.zeros(len(offsets)); cnt = np.zeros(len(offsets))
        far = []
        for sig in load_signals(key, step1=True):
            s = sig[variant].astype(np.float64)
            n0 = WARMUP[key]
            for b in sig["boundaries"]:
                idx = b + offsets
                ok = (idx >= n0) & (idx < len(s))
                acc[ok] += s[idx[ok]]; cnt[ok] += 1
                # raised run: consecutive samples at or above tau starting at first crossing after b
                seg = s[b:b + 3 * L]
                above = seg >= tau
                if above.any():
                    start = int(np.argmax(above))
                    end = start
                    while end < len(above) and above[end]:
                        end += 1
                    runs.append({"benchmark": PRETTY[key], "first crossing": start,
                                 "raised run": end - start, "peak": float(seg.max()),
                                 "peak offset": int(np.argmax(seg))})
                else:
                    runs.append({"benchmark": PRETTY[key], "first crossing": np.nan,
                                 "raised run": 0, "peak": float(seg.max()),
                                 "peak offset": int(np.argmax(seg))})
            # in-domain: no window straddles a boundary, i.e. t outside every [b, b + R + T)
            mask = np.ones(len(s), bool); mask[:n0] = False
            for b in sig["boundaries"]:
                mask[b:b + L] = False
            far.append(s[mask])
        mean = acc / np.maximum(cnt, 1)
        base = float(np.concatenate(far).mean())
        peak_i = int(np.argmax(mean))
        half = base + 0.5 * (mean[peak_i] - base)
        above = mean > half
        rows.append({"benchmark": PRETTY[key], "R": R, "T": T, "tau": round(tau, 3),
                     "in-domain mean s": round(base, 3),
                     "in-domain sd s": round(float(np.concatenate(far).std()), 3),
                     "in-domain P(s>=tau)": round(float((np.concatenate(far) >= tau).mean()), 3),
                     "peak mean s": round(float(mean[peak_i]), 3), "peak offset": int(offsets[peak_i]),
                     "half-height width": int(above.sum() * 10),
                     "mean s at 2(R+T)": round(float(mean[offsets == 2 * L][0]), 3),
                     "mean s at 3(R+T)": round(float(mean[offsets == 3 * L][0]), 3)})
        pd.DataFrame({"offset": offsets, "mean s": mean}).to_csv(OUT / f"profile_{key}.csv", index=False)
    runs = pd.DataFrame(runs)
    summary = runs.groupby("benchmark").agg(events=("raised run", "size"),
                                            crossed=("first crossing", lambda x: int(x.notna().sum())),
                                            median_first_crossing=("first crossing", "median"),
                                            median_raised_run=("raised run", "median"),
                                            p90_raised_run=("raised run", lambda x: x.quantile(0.9)),
                                            median_peak=("peak", "median"))
    return pd.DataFrame(rows), summary


# ------------------------------------------------------------------ 2. DDM / EDDM / RDDM on the same bit
@njit
def rddm_trace(x, drift_level, warn_level, min_instances, max_concept, min_concept, warn_limit):
    """rddm_run with the periodic (non-alarm) rebuild times returned alongside the alarms."""
    buf = np.empty(min_concept, np.int64); blen = 0; bhead = 0
    n = 1; p = 1.0; s = 0.0; p_min = INF; s_min = INF; ps_min = INF
    n_warn = 0; n_in = 0; pending = False
    out = np.empty(len(x), np.int64); k = 0
    reb = np.empty(len(x), np.int64); kr = 0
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
            reb[kr] = t; kr += 1
            pending = True
    return out[:k], reb[:kr]


def run(detector, values, config):
    if detector == "DDM":
        return ddm_run(values, config["drift_level"], config["min_instances"])
    if detector == "EDDM":
        return eddm_run(values, config["drift_level"], config["min_errors"])
    if detector == "RDDM":
        return rddm_run(values, config["drift_level"], config["warn_level"], config["min_instances"],
                        config["max_concept"], config["min_concept"], config["warn_limit"])
    if detector == "ADWIN":
        return adwin_run(values, config["delta"], 5, config["min_window"], config["clock"])
    raise ValueError(detector)


def inputs_for(key, alpha, feed="held"):
    R, T = EVERY_PAIR[key]
    variant = f"c2st|{R}|{T}"
    n0 = WARMUP[key]
    tau = flag_threshold(T, alpha)
    out = []
    for sig in load_signals(key):
        s = sig[variant][n0:].astype(np.float64)
        if feed == "point":
            s = s[::STEP]
        b = sig["boundaries"] - n0
        out.append((s, (s >= tau).astype(np.int64), b[b >= 0]))
    return out


def sweep_one(args):
    key, detector, alpha, feed = args
    scale = STEP if feed == "point" else 1
    configs = build_configs(detector, key, scale=scale)
    inputs = inputs_for(key, alpha, feed)
    stats = np.zeros((len(configs), 4))   # drifts, caught, false alarms, exposed
    for ci, cfg in enumerate(configs):
        for s, bits, b in inputs:
            values = s if detector == "ADWIN" else bits
            alarms = run(detector, values, cfg) * scale
            caught, _, fa = score(alarms, b, DELTA_MAX[key])
            stats[ci] += (len(b), caught.sum(), fa, len(values) * scale)
    return key, detector, alpha, feed, configs, stats


def pooled_pick(configs, stats, target):
    drifts, caught, fa, exposed = stats.T
    arl0 = np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf)
    recall = caught / np.maximum(drifts, 1)
    ok = np.flatnonzero((arl0 >= target) & (arl0 <= BAND * target))
    if not len(ok):
        return None, np.nan, np.nan
    i = ok[np.lexsort((np.abs(arl0[ok] / target - 1.0), -recall[ok]))[0]]
    return configs[i], recall[i], arl0[i]


def mechanism_tables(sweeps):
    rows = []
    for (key, det, alpha, feed), (configs, stats) in sweeps.items():
        for target in TARGETS:
            cfg, rec, arl = pooled_pick(configs, stats, target)
            rows.append({"benchmark": PRETTY[key], "feed": feed, "alpha": alpha, "detector": det,
                         "budget": target, "recall": rec, "achieved arl0": arl,
                         "config": "" if cfg is None else str({k: v for k, v in cfg.items()
                                                                if k in ("drift_level", "min_instances",
                                                                         "min_errors", "max_concept",
                                                                         "delta", "min_window", "clock")})})
    return pd.DataFrame(rows)


def rddm_rebuild_check(sweeps):
    """For the RDDM configuration picked at each budget: how often does a periodic rebuild land
    inside the raised stretch after a change, and what happens to those changes."""
    rows = []
    for key in BENCHMARKS:
        R, T = EVERY_PAIR[key]
        L = R + T
        configs, stats = sweeps[(key, "RDDM", FLAG_ALPHA, "held")]
        dconf, dstats = sweeps[(key, "DDM", FLAG_ALPHA, "held")]
        inputs = inputs_for(key, FLAG_ALPHA)
        for target in TARGETS:
            cfg, rec, _ = pooled_pick(configs, stats, target)
            dcfg, drec, _ = pooled_pick(dconf, dstats, target)
            if cfg is None:
                continue
            n = hit = hit_missed = miss = 0
            ddm_same = 0
            for s, bits, b in inputs:
                alarms, rebuilds = rddm_trace(bits, cfg["drift_level"], cfg["warn_level"],
                                              cfg["min_instances"], cfg["max_concept"],
                                              cfg["min_concept"], cfg["warn_limit"])
                caught, _, _ = score(alarms, b, DELTA_MAX[key])
                # DDM with RDDM's own threshold and warm-up, i.e. RDDM without the rebuild
                d_alarms = ddm_run(bits, cfg["drift_level"], cfg["min_instances"])
                d_caught, _, _ = score(d_alarms, b, DELTA_MAX[key])
                for i, bb in enumerate(b):
                    n += 1
                    inside = np.any((rebuilds >= bb) & (rebuilds < bb + L))
                    hit += inside
                    miss += not caught[i]
                    hit_missed += inside and not caught[i]
                    ddm_same += d_caught[i]
            rows.append({"benchmark": PRETTY[key], "budget": target, "max_concept": cfg["max_concept"],
                         "min_concept": cfg["min_concept"], "drift_level": cfg["drift_level"],
                         "raised stretch R+T": L, "events": n,
                         "rebuild inside stretch": round(hit / n, 3),
                         "missed": round(miss / n, 3),
                         "missed | rebuild inside": round(hit_missed / max(hit, 1), 3),
                         "missed | no rebuild": round((miss - hit_missed) / max(n - hit, 1), 3),
                         "RDDM recall (pooled pick)": round(rec, 3),
                         "same threshold, no rebuild (DDM) recall": round(ddm_same / n, 3),
                         "DDM recall (own pooled pick)": round(drec, 3)})
    return pd.DataFrame(rows)


def trailing_alarms(sweeps):
    """Where the alarms of the pooled-pick configuration fall relative to the changes: inside
    the credited window, in the tail of the raised stretch after it (charged as false alarms),
    or elsewhere in the domain."""
    rows = []
    for key in BENCHMARKS:
        L = sum(EVERY_PAIR[key]); dm = DELTA_MAX[key]
        inputs = inputs_for(key, FLAG_ALPHA)
        for det in ("ADWIN", "DDM", "EDDM", "RDDM"):
            configs, stats = sweeps[(key, det, FLAG_ALPHA, "held")]
            for target in TARGETS:
                cfg, rec, arl = pooled_pick(configs, stats, target)
                if cfg is None:
                    continue
                inside = tail = elsewhere = 0; n_alarms = 0
                for s_, bits, b in inputs:
                    alarms = run(det, s_ if det == "ADWIN" else bits, cfg)
                    n_alarms += len(alarms)
                    for a in alarms:
                        j = np.searchsorted(b, a, side="right") - 1
                        if j < 0:
                            elsewhere += 1; continue
                        off = a - b[j]
                        if off < dm:
                            inside += 1
                        elif off < 2 * L:
                            tail += 1
                        else:
                            elsewhere += 1
                rows.append({"benchmark": PRETTY[key], "detector": det, "budget": target,
                             "recall": round(rec, 3), "alarms": n_alarms,
                             "in window": round(inside / n_alarms, 3),
                             "tail (window end to 2(R+T))": round(tail / n_alarms, 3),
                             "elsewhere": round(elsewhere / n_alarms, 3)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. point feed: same cells?
def point_feed_cells():
    r = pd.read_csv(RQ2 / "results.csv")
    r = r[(r["mode"] == "budget") & (r.channel == "c2st")]
    cells = {}
    for feed in ("held", "point"):
        x = r[r.feed == feed]
        complete = x.groupby(["benchmark", "target"])["detector"].nunique()
        cells[feed] = set(complete[complete == 5].index)
    shared = cells["held"] & cells["point"]
    out = []
    for feed in ("held", "point"):
        x = r[(r.feed == feed)].set_index(["benchmark", "target"])
        for label, keep in (("all complete", cells[feed]), ("shared complete", shared)):
            sub = x.loc[sorted(keep)].reset_index()
            piv = sub.pivot_table(index=["benchmark", "target"], columns="detector", values="episode recall")
            ranks = piv.rank(axis=1, ascending=False)
            row = {"feed": feed, "cells": label, "n": len(piv)}
            row.update({d: round(v, 2) for d, v in ranks.mean().items()})
            out.append(row)
    extra = sorted(cells["point"] - cells["held"])
    lost = sorted(cells["held"] - cells["point"])
    return pd.DataFrame(out), shared, extra, lost


# ------------------------------------------------------------------ 4. the two 0.552 numbers
def adwin_unpaired():
    r = pd.read_csv(RQ2 / "results.csv")
    x = r[(r.feed == "held") & (r["mode"] == "budget") & (r.detector == "ADWIN")]
    have = x.groupby(["benchmark", "target"])["channel"].apply(set)
    both = have[have.apply(lambda s: s == {"error", "c2st"})].index
    only_c2st = have[have.apply(lambda s: s == {"c2st"})].index
    x = x.set_index(["benchmark", "target", "channel"])["episode recall"]
    paired_err = x.loc[[(b, t, "error") for b, t in both]]
    paired_c2 = x.loc[[(b, t, "c2st") for b, t in both]]
    extra = x.loc[[(b, t, "c2st") for b, t in only_c2st]]
    return paired_err, paired_c2, extra


# ------------------------------------------------------------------ 5. small-|dp| changes: rate vs spacing
def rxrx1_segments():
    """domain_segments() from the RQ1 builder, RxRx1 only, same seed and cap."""
    with np.load(ROOT / "cache" / "rxrx1_cache.npz", allow_pickle=True) as z:
        cache = {k: z[k] for k in z.files}
    keep = np.isin(cache["split"], ["id_val", "id_test", "val", "test"])
    error = (cache["pred"] != cache["y"]).astype(np.int8)[keep]
    domain = cache["domain"].astype(str)[keep]
    block = cache["unit"].astype(str)[keep]
    row = cache["row"][keep]
    rng = np.random.default_rng(SEED)
    cap = 400
    segments = {}
    for label in sorted(np.unique(domain)):
        inside = np.flatnonzero(domain == label)
        inside = inside[np.lexsort((row[inside], block[inside]))]
        if len(inside) > cap:
            unique = np.unique(block[inside])
            keepm = np.zeros(len(inside), bool); total = 0
            for bid in unique[rng.permutation(len(unique))]:
                member = block[inside] == bid
                size = int(member.sum())
                if total + size > cap:
                    continue
                keepm |= member; total += size
                if total == cap:
                    break
            inside = inside[keepm]
        segments[label] = error[inside].astype(np.int64)
    return segments


def gap_stats(bits):
    pos = np.flatnonzero(bits)
    gaps = np.diff(pos).astype(float)
    if len(gaps) < 2:
        return np.nan, np.nan, np.nan
    m, sd = gaps.mean(), gaps.std(ddof=1)
    return m, sd, m + 2 * sd


def spacing_test():
    seg = rxrx1_segments()
    rates = {d: float(v.mean()) for d, v in seg.items()}
    tr = pd.read_csv(RQ1 / "transitions.csv")
    tr = tr[(tr.benchmark == "RxRx1") & (tr["delta p"].abs() < 0.02)]
    pairs = tr.groupby(["from", "to"]).size().reset_index(name="events")
    # dispersion of the gaps relative to a Bernoulli stream at the same rate: for a geometric
    # gap, sd/mean = sqrt(1 - p); the ratio below is 1 for an unclustered stream
    rng = np.random.default_rng(SEED + 77)
    rows = []
    for _, r in pairs.iterrows():
        a, b = str(r["from"]), str(r["to"])
        rec = {"from": a, "to": b, "events": int(r["events"]),
               "rate from": rates[a], "rate to": rates[b], "|dp|": abs(rates[a] - rates[b])}
        for side, d in (("from", a), ("to", b)):
            m, sd, sc = gap_stats(seg[d])
            p = rates[d]
            rec[f"score {side}"] = sc
            rec[f"cv ratio {side}"] = (sd / m) / math.sqrt(1 - p)
            shuf = [gap_stats(rng.permutation(seg[d]))[2] for _ in range(50)]
            rec[f"score {side} shuffled"] = float(np.mean(shuf))
        rec["log score ratio"] = math.log(rec["score to"] / rec["score from"])
        rec["log score ratio shuffled"] = math.log(rec["score to shuffled"] / rec["score from shuffled"])
        rec["log cv-ratio change"] = math.log(rec["cv ratio to"] / rec["cv ratio from"])
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rxrx1_small_dp_spacing.csv", index=False)
    return df


def small_dp_by_rate():
    """RQ1 events on RxRx1, intact, fixed budget: DDM and EDDM recall on the small changes,
    split by the error rate of the domain being entered. Streams are matched to orders by
    their sequence of realised error-rate differences."""
    ev = pd.read_csv(RQ1 / "events.csv")
    ev = ev[(ev.benchmark == "RxRx1") & (ev.arm == "intact") & (ev["mode"] == "budget")
            & ev.detector.isin(["DDM", "EDDM"])].copy()
    ev["pos"] = ev.groupby(["detector", "target", "stream"]).cumcount()
    tr = pd.read_csv(RQ1 / "transitions.csv")
    tr = tr[tr.benchmark == "RxRx1"].copy()
    tr["pos"] = tr.groupby("order").cumcount()
    sig_t = {o: tuple(np.round(g.sort_values("pos")["delta p"].values, 6)) for o, g in tr.groupby("order")}
    one = ev[(ev.detector == "DDM") & (ev.target == 1000)]
    sig_s = {st: tuple(np.round(g.sort_values("pos")["delta p"].values, 6)) for st, g in one.groupby("stream")}
    lookup = {v: k for k, v in sig_t.items()}
    stream_to_order = {st: lookup[v] for st, v in sig_s.items()}
    ev["order"] = ev.stream.map(stream_to_order)
    m = ev.merge(tr[["order", "pos", "rate to", "rate from"]], on=["order", "pos"])
    m = m[m["delta p"].abs() < 0.02]
    m["rate bin"] = pd.cut(m["rate to"], [0, 0.5, 0.7, 0.9, 1.0])
    out = m.pivot_table(index=["target", "rate bin"], columns="detector", values="caught",
                        aggfunc="mean", observed=True)
    out["n"] = m[m.detector == "DDM"].groupby(["target", "rate bin"], observed=True).size()
    return out.reset_index()


# ------------------------------------------------------------------ 6. missing error rates
def error_rates():
    d = pd.read_csv(RQ1 / "domains.csv")
    inv = pd.read_csv(RQ2 / "inventory.csv")
    per = d.groupby("benchmark")["error rate"].agg(["min", "max", "mean", "size"])
    cam = d[d.benchmark == "Camelyon17"].sort_values("error rate")[["domain", "n", "error rate"]]
    return per, cam, inv[["benchmark", "error rate"]]


if __name__ == "__main__":
    pd.set_option("display.width", 200)

    print("=" * 78 + "\n1. Shape of the C2ST accuracy s_t around a change (step-1 signals, modal pair)\n" + "=" * 78)
    prof, runs = profile_rows()
    print(prof.to_string(index=False)); print(); print(runs.to_string())
    prof.to_csv(OUT / "profile_summary.csv", index=False); runs.to_csv(OUT / "raised_runs.csv")

    print("\n" + "=" * 78 + "\n2. Same bit, three detectors; tau moved off 0.05; point feed\n" + "=" * 78)
    jobs = [(k, d, a, "held") for k in BENCHMARKS for d in ("DDM", "EDDM", "RDDM") for a in (0.01, 0.05, 0.20)]
    jobs += [(k, "ADWIN", 0.05, "held") for k in BENCHMARKS]
    jobs += [(k, d, 0.05, "point") for k in BENCHMARKS for d in ("DDM", "EDDM", "RDDM", "ADWIN")]
    with Pool(16) as pool:
        done = pool.map(sweep_one, jobs)
    sweeps = {(k, d, a, f): (c, s) for k, d, a, f, c, s in done}
    mech = mechanism_tables(sweeps)
    mech.to_csv(OUT / "pooled_pick_recall.csv", index=False)
    held = mech[(mech.feed == "held")].pivot_table(index=["benchmark", "budget"], columns=["alpha", "detector"],
                                                  values="recall")
    print("recall, held feed, one (R,T) per benchmark, configuration picked on all orders pooled")
    print(held.round(3).to_string())
    print("\nmean over budgets and benchmarks where all three bit detectors are calibratable:")
    m = mech[(mech.feed == "held") & (mech.detector != "ADWIN")].pivot_table(
        index=["benchmark", "budget", "alpha"], columns="detector", values="recall").dropna()
    print(m.groupby("alpha").mean().round(3).to_string(), "   cells:", m.groupby("alpha").size().to_dict())
    pt = mech[mech.feed == "point"].pivot_table(index=["benchmark", "budget"], columns="detector", values="recall")
    print("\npoint feed, alpha 0.05:"); print(pt.round(3).to_string())

    print("\n" + "=" * 78 + "\n2b. RDDM: periodic rebuild inside the raised stretch\n" + "=" * 78)
    reb = rddm_rebuild_check(sweeps)
    reb.to_csv(OUT / "rddm_rebuild.csv", index=False)
    print(reb.to_string(index=False))

    print("\n" + "=" * 78 + "\n2c. Where the alarms fall (held feed, alpha 0.05, pooled picks)\n" + "=" * 78)
    ta = trailing_alarms(sweeps); ta.to_csv(OUT / "alarm_positions.csv", index=False)
    print(ta.pivot_table(index=["benchmark", "budget"], columns="detector",
                         values=["in window", "tail (window end to 2(R+T))", "elsewhere"]).round(2).to_string())

    print("\n" + "=" * 78 + "\n3. Point feed: mean rank on all complete cells vs the cells shared with held\n" + "=" * 78)
    ranks, shared, extra, lost = point_feed_cells()
    print(ranks.to_string(index=False))
    print("shared complete cells:", len(shared), "| point-only:", extra, "| held-only:", lost)

    print("\n" + "=" * 78 + "\n4. ADWIN 0.552 vs 0.528 vs 0.652\n" + "=" * 78)
    pe, pc, ex = adwin_unpaired()
    print(f"paired cells {len(pe)}: error bit {pe.mean():.3f}, activations {pc.mean():.3f}, gain {pc.mean() - pe.mean():+.3f}")
    print(f"activations-only cells {len(ex)}:"); print(ex.round(3).to_string())
    print(f"unpaired activations mean over all {len(pc) + len(ex)}: {pd.concat([pc, ex]).mean():.3f}")

    print("\n" + "=" * 78 + "\n5. RxRx1 small-|dp| changes: rate change vs spacing change\n" + "=" * 78)
    sp = spacing_test()
    w = sp["events"]
    def wmed(col):
        return float(np.median(np.repeat(sp[col].values, w.values)))
    print(f"domain pairs {len(sp)}, events {int(w.sum())}, |dp| median {wmed('|dp|'):.4f} max {sp['|dp|'].max():.4f}")
    print(f"cv ratio (sd/mean of gaps over its Bernoulli value), all 51 domains: "
          f"median {np.median([sp['cv ratio from'].mean(), sp['cv ratio to'].mean()]):.3f}")
    allcv = pd.concat([sp[["from", "cv ratio from"]].rename(columns={"from": "d", "cv ratio from": "cv"}),
                       sp[["to", "cv ratio to"]].rename(columns={"to": "d", "cv ratio to": "cv"})]).drop_duplicates("d")
    print(f"per-domain cv ratio: min {allcv.cv.min():.3f} median {allcv.cv.median():.3f} max {allcv.cv.max():.3f}  (1 = unclustered)")
    print(f"|log EDDM-score ratio| across the small-|dp| boundary, event-weighted median: "
          f"observed {wmed('log score ratio') if False else float(np.median(np.repeat(sp['log score ratio'].abs().values, w.values))):.3f}, "
          f"same domains shuffled within domain {float(np.median(np.repeat(sp['log score ratio shuffled'].abs().values, w.values))):.3f}")
    print(f"|log cv-ratio change|, event-weighted median: {float(np.median(np.repeat(sp['log cv-ratio change'].abs().values, w.values))):.3f}")
    big = (sp["log cv-ratio change"].abs() > 0.1)
    print(f"boundaries where clustering moves by more than 10% while |dp| < 0.02: {int(w[big].sum())} of {int(w.sum())} events")
    sign = np.sign(sp["log score ratio"]) == -np.sign(sp["rate to"] - sp["rate from"])
    print(f"boundaries where the EDDM score moves the way the rate says it should: {int(w[sign].sum())} of {int(w.sum())}")

    print("\nsmall-|dp| recall by entered-domain error rate (RQ1 events.csv, intact, fixed budget):")
    bins = small_dp_by_rate(); bins.to_csv(OUT / "rxrx1_small_dp_by_rate.csv", index=False)
    print(bins[bins.target.isin([500, 1000, 2000])].round(3).to_string(index=False))

    print("\n" + "=" * 78 + "\n6. Error rates\n" + "=" * 78)
    per, cam, inv = error_rates()
    print(per.round(3).to_string()); print(); print(cam.to_string(index=False)); print(); print(inv.to_string(index=False))
