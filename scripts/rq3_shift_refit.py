"""KS on PRE's features, whitened and not, with the scored domain withheld from what PRE fits as well as from
selection, seed 0, detector ANY.

    RQ3_V2=1 python scripts/rq3_shift_refit.py

rq3_domain_checks.py with DOMAIN_EXTRA withholds a group of domains from selection only: the pipeline's scalers,
components and between-block covariance stay fitted on a PRE that may hold the group's domains. Here, as
rq3_uw_refit.py does for UW, for each group whose domains are in PRE every fit that reads PRE uses the PRE rows outside
the group, KS's statistic is recomputed on every window pair of the refitted features, whitened (ks_uw) and not
(ks_pre), mapped by its tail over every stream of the benchmark as the selection-only run maps it, and the group is
scored as in rq3_domain_checks.py: chosen on the tuning folds from the changes and stretches that do not touch it, scored
on the held-out fold's changes and stretches that do. A group with no PRE outside it cannot be refitted and keeps its
selection-only counts (Terra Incognita, whose PRE is part of one stream camera), as does a group with no domain in PRE,
and RxRx1 and iWildCam, where no group is in PRE, are not run.

Writes results/rq3_v2/domain_checks_shift/:
  shift_refit.csv           per benchmark, channel and budget, pooled over the groups as leave_domain_out.csv pools
                            them: changes, recall and false alarms per 1,000 shared, unseen and refit, groups refitted
  shift_refit_groups.csv    the same per group
  shift_refit_picks.csv     the pick of every group, budget and fold, unseen and refit
  shift_refit_map.csv       the tail map of each refitted channel (rq3_common.map_signals)
  shift_refit_manifest.json the PRE rows and blocks each refit kept
The unseen columns must reproduce leave_domain_out.csv of the same folder (asserted). Raw statistics and tail scores
of the refits: results/rq3_v2/signals_raw/refit/ and signals/refit/, not committed. RQ3_OUT redirects all of it;
REFIT_STREAMS=1 sweeps nothing and writes nothing above: it rescores the committed picks of shift_refit_picks.csv stream
by stream, checks the sums against shift_refit_groups.csv, and writes shift_refit_streams.csv.gz to
results/rq3_v2/domain_checks_refit/ (RQ3_STREAMS_OUT moves it), the input of rq3_refit_paired.py. The refitted signals
must exist; they are read, not recomputed.
REFIT_GROUPS=0, REFIT_PAIRS=200 (the pairs with T = 200) and RQ3_BENCH shrink a smoke run.
LOD_MODE=recall selects at the fixed recall targets (0.5 to 0.95) instead of the budgets, reads the unseen rows to
reproduce from domain_checks_shift_recall/leave_domain_out.csv (rq3_domain_checks.py with the same setting), and names
every file above with _recall after shift_refit (shift_refit_recall.csv, ..._groups.csv, ..._picks.csv, ..._map.csv,
..._manifest.json, and with REFIT_STREAMS=1 shift_refit_recall_streams.csv.gz). The refitted signals are the budget run's.
"""
import json
import os
from pathlib import Path

from rq3_common import ROOT as CODE_ROOT, V2_ROOT, link_signals, load_notebook, map_signals, uncap

WITHHELD, POOL_LOG = set(), {}
assert os.environ.get("RQ3_V2"), "reads the uncapped tree"
MODE = os.environ.get("LOD_MODE", "budget")
assert MODE in ("budget", "recall"), MODE
TAG = "shift_refit" if MODE == "budget" else "shift_refit_recall"


def fit_rows(unit, domain, pre):
    """PRE rows outside the withheld domains."""
    return pre & ~np.isin(domain.astype(str), sorted(WITHHELD))


def patch(source):
    if "def pre_features" not in source:
        return source
    for old, new in (("    # feature groups standardised and reduced on PRE\n",
                      "    fit = fit_rows(unit, domain, pre)\n    POOL_LOG[benchmark] = (int(fit.sum()), len(np.unique(unit[fit])))\n"
                      "    if not fit.any():\n        return None\n"),
                     ("X = d[g][pre].astype(np.float64)", "X = d[g][fit].astype(np.float64)"),
                     ("Zp, dp, up = Z[pre], domain[pre], unit[pre]", "Zp, dp, up = Z[fit], domain[fit], unit[fit]"),
                     ('c["cell_type"][o][pre] if "cell_type" in c else np.zeros(pre.sum(), int)',
                      'c["cell_type"][o][fit] if "cell_type" in c else np.zeros(fit.sum(), int)')):
        assert old in source, old
        source = source.replace(old, new)
    return source


load_notebook(globals(), patch)
uncap(globals())
assert not VARIANT, "seed 0 only"
SOURCE = CODE_ROOT / "results" / "rq3_v2"
OUT = V2_ROOT / "domain_checks_shift"
STREAMS = bool(os.environ.get("REFIT_STREAMS"))
if STREAMS:
    STREAMS_OUT = Path(os.environ.get("RQ3_STREAMS_OUT", CODE_ROOT / "results" / "rq3_v2" / "domain_checks_refit"))
    STREAMS_OUT.mkdir(parents=True, exist_ok=True)
    assert not (STREAMS_OUT / f"{TAG}_streams.csv.gz").exists(), f"{STREAMS_OUT} holds a finished run"
    COMMITTED_PICKS = pd.read_csv(SOURCE / "domain_checks_shift" / f"{TAG}_picks.csv")
    COMMITTED_ROWS = pd.read_csv(SOURCE / "domain_checks_shift" / f"{TAG}_groups.csv")
else:
    assert not (OUT / f"{TAG}.csv").exists(), f"{OUT} holds a finished run"
OUT.mkdir(parents=True, exist_ok=True)
LOD = pd.read_csv(SOURCE / ("domain_checks_shift" if MODE == "budget" else "domain_checks_shift_recall") / "leave_domain_out.csv")
TARGETS = ARL0_TARGETS if MODE == "budget" else RECALL_TARGETS
RAW, MAPPED = V2_ROOT / "signals_raw" / "refit", V2_ROOT / "signals" / "refit"
BASES = ["ks_uw", "ks_pre"]
link_signals(MAPPED, SOURCE / "signals" / "shift_features", BASES)
N_GROUPS = 6
BENCHMARKS = [k for k in BENCHMARKS if k in ("camelyon17", "terra", "civil", "fmow")]
if os.environ.get("REFIT_PAIRS"):
    GRID = {k: [p for p in GRID[k] if p[1] == int(os.environ["REFIT_PAIRS"])] for k in GRID}
ONLY_GROUPS = os.environ.get("REFIT_GROUPS")
ONLY_GROUPS = None if ONLY_GROUPS is None else {int(g) for g in ONLY_GROUPS.split(",")}
SOURCE_OF = {}                                    # refitted channel -> (PREPPED key, base channel)
NEW_CHANNELS += [c for c in BASES if c not in NEW_CHANNELS]
notebook_features, notebook_memo_ok, notebook_window_job = features, memo_ok, window_job


def memo_ok(channel):
    return channel in SOURCE_OF or notebook_memo_ok(channel)


def features(benchmark, order_index, channel):
    if channel in SOURCE_OF:
        return PREPPED[benchmark][SOURCE_OF[channel][0]][stream_index(benchmark, order_index)].astype(np.float64)
    return notebook_features(benchmark, order_index, channel)


def window_job(job):
    benchmark, order_index, channel, R, T, ends, keys = job
    if channel not in SOURCE_OF:
        return notebook_window_job(job)
    z = features(benchmark, order_index, channel)
    out = np.empty(len(ends), np.float32)
    for i, end in enumerate(ends):
        out[i] = p_score(ks_logp(z[end - T - R:end - T], z[end - T:end]))
    return out


def groups_of(k):
    return {d: i % N_GROUPS for i, d in enumerate(DOMAINS[k])}


def sweep_job(job):
    """rq3_domain_checks.sweep_job: per configuration, six counts per fold, and per fold, group and side (0 away,
    1 touching). `wanted` limits the groups."""
    k, v, det, wanted = job
    delta_max, n0 = DELTA_MAX[k], WARMUP[k]
    configs = CONFIGS[("held", k, det)]
    gmap = groups_of(k)
    G = max(gmap.values()) + 1
    plain = np.zeros((len(configs), N_FOLDS, 6))
    grouped = np.zeros((len(configs), N_FOLDS, G, 2, 6), dtype=np.float32)
    fold_of_order = {o: f for f in range(N_FOLDS) for o in FOLDS[k][f]}
    for o, order in enumerate(ORDERS[k]):
        f = fold_of_order[o]
        values, scale = p_input(k, o, v, det)
        full = SIGNALS[(k, o)]["boundaries"] - n0
        keep = full >= 0
        b = full[keep]
        groups = np.array([gmap[d] for d in order])
        inside_all = [groups == g for g in range(G)]
        touch_all = [(x[:-1] | x[1:])[keep] for x in inside_all]
        first = len(order) - 1 - len(b)
        lengths = np.diff(np.r_[0, b, len(values) * scale])
        seg_groups = groups[first:]
        for c, config in enumerate(configs):
            alarms = run_det(det, values, config, stream=o) * scale
            r = score_alarms(alarms, b, delta_max, len(values) * scale)
            caught = r["caught"]
            finite = np.isfinite(r["delay"])
            plain[c, f] += (r["n_drifts"], r["n_caught"], r["delay"][finite].sum(), finite.sum(), r["false_alarms"], r["exposed"])
            false_alarms = np.delete(alarms, np.searchsorted(alarms, b[caught], side="left"))
            fa = np.bincount(np.searchsorted(b, false_alarms, side="right"), minlength=len(b) + 1)
            delay = np.where(caught, r["delay"], 0.0)
            for g in wanted:
                seg = seg_groups == g
                for side, bm, sm in ((0, ~touch_all[g], ~seg), (1, touch_all[g], seg)):
                    grouped[c, f, g, side] += (bm.sum(), caught[bm].sum(), delay[bm].sum(), (caught & bm).sum(), fa[sm].sum(), lengths[sm].sum())
    return plain, grouped


def stream_job(job):
    """One pick on its fold's streams: per stream, the four counts on the changes and stretches touching group g, as
    sweep_job adds them up (changes, caught, false alarms, exposed samples)."""
    k, det, v, c, f, g = job
    delta_max, n0 = DELTA_MAX[k], WARMUP[k]
    config = CONFIGS[("held", k, det)][c]
    gmap = groups_of(k)
    out = []
    for o in FOLDS[k][f]:
        order = ORDERS[k][o]
        values, scale = p_input(k, o, v, det)
        full = SIGNALS[(k, o)]["boundaries"] - n0
        keep = full >= 0
        b = full[keep]
        inside = np.array([gmap[d] for d in order]) == g
        touch = (inside[:-1] | inside[1:])[keep]
        first = len(order) - 1 - len(b)
        lengths = np.diff(np.r_[0, b, len(values) * scale])
        seg = inside[first:]
        alarms = run_det(det, values, config, stream=o) * scale
        r = score_alarms(alarms, b, delta_max, len(values) * scale)
        caught = r["caught"]
        false_alarms = np.delete(alarms, np.searchsorted(alarms, b[caught], side="left"))
        fa = np.bincount(np.searchsorted(b, false_alarms, side="right"), minlength=len(b) + 1)
        out.append((o, int(touch.sum()), int(caught[touch].sum()), int(fa[seg].sum()), float(lengths[seg].sum())))
    return out


def streams_of_picks(k, picks, channel_of):
    """Stream rows of every committed pick of benchmark k; channel_of(row) names the output channel."""
    jobs = [(k, r["pick detector"], r["variant"], int(r["config index"]), int(r["fold"]), int(r["group"]))
            for _, r in picks.iterrows()]
    with Pool(NJ) as pool:
        done = pool.map(stream_job, jobs, chunksize=4)
    rows = []
    for (_, r), counts in zip(picks.iterrows(), done):
        rows += [{"benchmark": r["benchmark"], "channel": channel_of(r), "selection": r["selection"],
                  "target": int(r["target"]) if MODE == "budget" else float(r["target"]),
                  "fold": int(r["fold"]), "group": int(r["group"]), "stream": o, "changes": n, "caught": hit,
                  "false alarms": fa, "exposed": ex} for o, n, hit, fa, ex in counts]
    return rows


STREAM_ROWS = []


def table(aggs, index):
    drifts, caught, delay_sum, delay_n, fa, exposed = np.concatenate(aggs).T
    return (index, caught / np.maximum(drifts, 1), np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf),
            np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf))


def sweep_channel(k, channel, wanted):
    """Stacked (plain, grouped) over every detector and variant of `channel`, and their index."""
    members = [(det, v) for det in DETS for v in p_variants(k, channel, det)]
    jobs = [(k, v, det, tuple(wanted)) for det, v in members]
    with Pool(NJ) as pool:
        done = pool.map(sweep_job, jobs, chunksize=4)
    index = [(det, v, c) for det, v in members for c in range(len(CONFIGS[("held", k, det)]))]
    return (np.concatenate([d[0] for d in done]), np.concatenate([d[1] for d in done]).astype(np.float64), index)


def unseen_counts(Q, index, g, A, log=None):
    """Pooled counts on the held-out changes and stretches touching g, each fold's pick chosen away from g."""
    own = np.zeros(6)
    for f in range(N_FOLDS):
        other = [j for j in range(N_FOLDS) if j != f]
        c = p_choose(table([Q[:, other, g, 0, :].sum(axis=1)], index), MODE, A)
        if c is None:
            return None
        own += Q[index.index(c), f, g, 1, :]
        if log is not None:
            log.append((f, *c))
    return own


def shared_counts(P, Q, index, g, A):
    same = np.zeros(6)
    for f in range(N_FOLDS):
        other = [j for j in range(N_FOLDS) if j != f]
        c = p_choose(table([P[:, other].sum(axis=1)], index), MODE, A)
        if c is None:
            return None
        same += Q[index.index(c), f, g, 1, :]
    return same


rates = lambda x: (x[1] / x[0], 1000 * x[4] / x[5])
group_rows, pooled_rows, pick_rows, map_rows, manifest, started = [], [], [], [], {}, time.time()
for k in BENCHMARKS:
    load_extra(k)
    with np.load(CACHE / f"{k}_cache.npz", allow_pickle=True) as z:
        cached_domains = z["domain"].astype(str)
    pre_domains = set(cached_domains[PREPPED[k]["pre"]])
    gmap = groups_of(k)
    G = max(gmap.values()) + 1
    wanted = sorted(ONLY_GROUPS) if ONLY_GROUPS is not None else list(range(G))
    refits, skipped = {}, []                      # group -> {base: refitted channel}
    for g in wanted:
        members = {d for d, x in gmap.items() if x == g}
        if not members & pre_domains:
            continue
        WITHHELD.clear()
        WITHHELD.update(members)
        refit = pre_features(k)
        WITHHELD.clear()
        if refit is None:
            skipped.append(sorted(str(d) for d in members))
            continue
        refits[g] = {}
        for base, key in (("ks_uw", "uw"), ("ks_pre", "preall")):
            name = f"{base}_r{g}"
            PREPPED[k][f"{key}_r{g}"] = refit[key]
            SOURCE_OF[name] = (f"{key}_r{g}", base)
            ORDER_FREE.add(name)
            refits[g][base] = name
            if name not in NEW_CHANNELS:
                NEW_CHANNELS.append(name)
                ALL_CHANNELS.append(name)
        manifest.setdefault(k, {})[f"group {g}"] = {"withheld": sorted(members), "PRE rows and blocks kept": POOL_LOG[k]}
    SIGNAL_DIR = RAW
    for g in refits:
        for name in refits[g].values():
            compute_signals_memo(name, k)
            if not (MAPPED / name / f"{k}_000.npz").exists():
                map_rows += map_signals(globals(), name, k, RAW, MAPPED, RAW / "unchecked", PREPPED[k]["uw"].shape[1])
    manifest.setdefault(k, {})["skipped, no PRE outside"] = skipped
    print(f"{PRETTY[k]}: {len(refits)} groups refitted, skipped {skipped}, {time.time() - started:.0f}s", flush=True)
    SIGNAL_DIR = MAPPED
    every_bench, BENCHMARKS = BENCHMARKS, [k]
    SERIES.clear()
    build_series(BASES + [n for g in refits for n in refits[g].values()])
    BENCHMARKS = every_bench
    if STREAMS:
        mine = COMMITTED_PICKS[COMMITTED_PICKS["benchmark"] == PRETTY[k]]
        STREAM_ROWS += streams_of_picks(k, mine, lambda r: r["channel"])
        print(f"  {len(mine)} picks rescored by stream, {time.time() - started:.0f}s", flush=True)
        continue
    base_sweeps = {base: sweep_channel(k, base, wanted) for base in BASES}
    refit_sweeps = {(g, base): sweep_channel(k, name, [g]) for g in refits for base, name in refits[g].items()}
    print(f"  swept, {time.time() - started:.0f}s", flush=True)
    for base in BASES:
        P0, Q0, index0 = base_sweeps[base]
        for A in TARGETS:
            pooled, complete = np.zeros((3, 6)), True
            for g in wanted:
                Qr, index_r = (refit_sweeps[(g, base)][1], refit_sweeps[(g, base)][2]) if g in refits else (Q0, index0)
                log_unseen, log_refit = [], []
                same, own, refit = (shared_counts(P0, Q0, index0, g, A), unseen_counts(Q0, index0, g, A, log_unseen),
                                    unseen_counts(Qr, index_r, g, A, log_refit))
                if same is None or own is None or refit is None:
                    complete = False
                    continue
                pooled += np.vstack([same, own, refit])
                pick_rows += [{"benchmark": PRETTY[k], "channel": base, "group": g, "target": A, "selection": sel, "fold": f,
                               "pick detector": det, "variant": v, "config index": c}
                              for sel, log in (("unseen", log_unseen), ("refit", log_refit)) for f, det, v, c in log]
                if own[0]:
                    group_rows.append({"benchmark": PRETTY[k], "channel": base, "group": g,
                                       "domains": " ".join(d for d, x in gmap.items() if x == g), "refitted": g in refits,
                                       "target": A, "changes": int(own[0]),
                                       **{f"{what} {side}": val for side, x in (("shared", same), ("unseen", own), ("refit", refit))
                                          for what, val in zip(("recall", "fa per 1000"), rates(x))}})
            if not complete or not pooled[1, 0]:
                continue
            row = {"benchmark": PRETTY[k], "channel": base, "target": A, "changes": int(pooled[1, 0]), "groups refitted": len(refits),
                   **{f"{what} {side}": val for side, x in zip(("shared", "unseen", "refit"), pooled)
                      for what, val in zip(("recall", "fa per 1000"), rates(x))}}
            pooled_rows.append(row)
            if ONLY_GROUPS is None and not os.environ.get("REFIT_PAIRS"):
                old = LOD[(LOD["benchmark"] == PRETTY[k]) & (LOD["channel"] == base) & (LOD["target"] == A)]
                assert len(old) == 1 and np.isclose(old["recall unseen"].iloc[0], row["recall unseen"]) and \
                    np.isclose(old["fa per 1000 unseen"].iloc[0], row["fa per 1000 unseen"]), (k, base, A)
    print(f"  done, {time.time() - started:.0f}s", flush=True)
    for name, frame in ((TAG, pooled_rows), (f"{TAG}_groups", group_rows), (f"{TAG}_picks", pick_rows),
                        (f"{TAG}_map", map_rows)):
        pd.DataFrame(frame).to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{TAG}_manifest.json").write_text(json.dumps({**({"mode": MODE} if MODE != "budget" else {}),
        "seed": SEED, "grid": {b: [list(p) for p in GRID[b]] for b in BENCHMARKS}, "refits": manifest,
        "map": "rq3_common.tail_score over every stream of the benchmark, as shift_features"}, indent=1, default=int))
if STREAMS:
    st = pd.DataFrame(STREAM_ROWS)
    sums = st.groupby(["benchmark", "channel", "group", "target", "selection"])[["changes", "caught", "false alarms", "exposed"]].sum()
    checked = 0
    for _, row in COMMITTED_ROWS[COMMITTED_ROWS["benchmark"].isin(set(st["benchmark"]))].iterrows():
        for sel in ("unseen", "refit"):
            x = sums.loc[(row["benchmark"], row["channel"], row["group"], row["target"], sel)]
            key = (row["benchmark"], row["channel"], row["group"], row["target"], sel)
            assert x["changes"] == row["changes"], key
            assert np.isclose(x["caught"] / x["changes"], row[f"recall {sel}"]), key
            assert np.isclose(1000 * x["false alarms"] / x["exposed"], row[f"fa per 1000 {sel}"]), key
            checked += 1
    st.to_csv(STREAMS_OUT / f"{TAG}_streams.csv.gz", index=False)
    print(f"VALIDATION shift_refit streams: {checked} group rows of shift_refit_groups.csv reproduced; wrote {len(st)} stream rows",
          flush=True)
    raise SystemExit(0)
table_out = pd.DataFrame(pooled_rows)
if len(table_out):
    strict = table_out[table_out["target"] >= 2000] if MODE == "budget" else table_out
    print(strict.groupby(["channel", "benchmark"])[["recall shared", "recall unseen", "recall refit", "fa per 1000 unseen",
                                                    "fa per 1000 refit"]].mean().round(3).to_string())
