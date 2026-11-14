"""UW's leave-domain-out selection with the scored domain withheld from what UW fits as well, seed 0, detector ANY.

    python scripts/rq3_uw_refit.py

rq3_domain_checks.py withholds a group of domains from selection only: UW's scaler, components and covariance stay
fitted on a PRE that may hold those domains. Here, for each group whose domains are in PRE, every fit that reads PRE
uses the PRE rows outside the group, UW's signals are recomputed on every window pair, and the group is scored as in
rq3_domain_checks.py: chosen on the tuning folds from the changes and stretches that do not touch it, scored on the
held-out fold's changes and stretches that do. A group with no PRE outside it cannot be refitted and is skipped: on
Terra Incognita PRE is one camera. Groups with no domain in PRE need no refit, so their numbers equal the selection-only
ones. On RxRx1 and iWildCam no group is in PRE, so both are left out here.

Writes results/rq3/domain_checks/uw_refit.csv, per benchmark, group, budget: shared (the main pick), unseen (selection
withheld) and refit (selection and fit withheld), recall and false alarms per 1,000; and uw_refit_manifest.json with
the PRE rows and blocks each refit kept; uw_refit_picks.csv, the pick of every group, budget and fold. Signals: results/rq3/signals/refit/ (not committed). RQ3_OUT redirects both.
REFIT_STREAMS=1 sweeps nothing and writes nothing above: it rescores the committed picks of uw_refit_picks.csv stream by
stream on the changes and stretches touching their group, checks that the sums give uw_refit.csv's recall and false
alarms, and writes uw_refit_streams.csv.gz to results/rq3_v2/domain_checks_refit/ (RQ3_STREAMS_OUT moves it), the input
of rq3_refit_paired.py. The refitted signals must exist; they are read, not recomputed.
REFIT_PAIRS=100 keeps the pairs with T = 100; REFIT_GROUPS=0 keeps group 0, for a smoke run. REFIT_NONE=1 refits
nothing, so its unseen column must reproduce leave_domain_out.csv.
LOD_MODE=recall selects at the fixed recall targets (0.5 to 0.95) instead of the budgets, as rq3_domain_checks.py does
with the same setting, and names every file above with _recall after uw_refit (uw_refit_recall.csv, ..._picks.csv,
..._manifest.json, and with REFIT_STREAMS=1 uw_refit_recall_streams.csv.gz), so the budget files are never rewritten.
The refitted signals are the budget run's: they are read, not recomputed.
"""
import json
import os
from pathlib import Path

from rq3_common import ROOT as CODE_ROOT, link_signals, load_notebook, out_dir

WITHHELD, POOL_LOG = set(), {}
MODE = os.environ.get("LOD_MODE", "budget")
assert MODE in ("budget", "recall"), MODE
TAG = "uw_refit" if MODE == "budget" else "uw_refit_recall"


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
N_GROUPS = 6
OUT = out_dir(RESULTS / "domain_checks")
MAIN_SIGNALS = SIGNAL_DIR
SIGNAL_DIR = (OUT / "signals") if os.environ.get("RQ3_OUT") else MAIN_SIGNALS / "refit"
link_signals(SIGNAL_DIR, MAIN_SIGNALS, ["uw"])
if os.environ.get("REFIT_PAIRS"):
    GRID = {k: [p for p in GRID[k] if p[1] == int(os.environ["REFIT_PAIRS"])] for k in GRID}
BENCHMARKS = [k for k in BENCHMARKS if k in ("camelyon17", "terra", "civil", "fmow")]
ONLY_GROUPS = os.environ.get("REFIT_GROUPS")
ONLY_GROUPS = None if ONLY_GROUPS is None else {int(g) for g in ONLY_GROUPS.split(",")}
NO_REFIT = bool(os.environ.get("REFIT_NONE"))
STREAMS = bool(os.environ.get("REFIT_STREAMS"))
if STREAMS:
    STREAMS_OUT = Path(os.environ.get("RQ3_STREAMS_OUT", CODE_ROOT / "results" / "rq3_v2" / "domain_checks_refit"))
    STREAMS_OUT.mkdir(parents=True, exist_ok=True)
    assert not (STREAMS_OUT / f"{TAG}_streams.csv.gz").exists(), f"{STREAMS_OUT} holds a finished run"
    COMMITTED_PICKS = pd.read_csv(OUT / f"{TAG}_picks.csv")
    COMMITTED_ROWS = pd.read_csv(OUT / f"{TAG}.csv")
elif MODE == "recall":
    assert not (OUT / f"{TAG}.csv").exists(), f"{OUT} holds a finished recall run"
TARGETS = ARL0_TARGETS if MODE == "budget" else RECALL_TARGETS
notebook_features, notebook_memo_ok = features, memo_ok


def memo_ok(channel):
    return channel.startswith("uwr") or notebook_memo_ok(channel)


def features(benchmark, order_index, channel):
    if channel.startswith("uwr"):
        return PREPPED[benchmark][channel][stream_index(benchmark, order_index)].astype(np.float64)
    return notebook_features(benchmark, order_index, channel)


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


rows, pick_rows, manifest, started = [], [], {}, time.time()
for k in BENCHMARKS:
    load_extra(k)
    with np.load(CACHE / f"{k}_cache.npz", allow_pickle=True) as z:
        cached_domains = z["domain"].astype(str)
    pre_domains = set(cached_domains[PREPPED[k]["pre"]])
    gmap = groups_of(k)
    G = max(gmap.values()) + 1
    names = {}                    # group -> refitted channel
    skipped = []
    for g in range(G):
        members = {d for d, x in gmap.items() if x == g}
        if not members & pre_domains or (ONLY_GROUPS is not None and g not in ONLY_GROUPS) or NO_REFIT:
            continue
        WITHHELD.clear()
        WITHHELD.update(members)
        refit = pre_features(k)
        WITHHELD.clear()
        if refit is None:
            skipped.append(sorted(members))
            continue
        name = f"uwr{g}"
        names[g] = name
        PREPPED[k][name] = refit["uw"]
        manifest.setdefault(k, {})[name] = {"withheld": sorted(members), "PRE rows and blocks kept": POOL_LOG[k]}
        ORDER_FREE.add(name)
        if name not in NEW_CHANNELS:
            ALL_CHANNELS.append(name)
            NEW_CHANNELS.append(name)
    for name in names.values():
        compute_signals_memo(name, k)
    print(f"{PRETTY[k]}: {len(names)} refits, skipped {skipped}, {time.time() - started:.0f}s", flush=True)
    every_bench, BENCHMARKS = BENCHMARKS, [k]
    SERIES.clear()
    build_series(["uw"] + list(names.values()))
    BENCHMARKS = every_bench
    if STREAMS:
        mine = COMMITTED_PICKS[COMMITTED_PICKS["benchmark"] == PRETTY[k]]
        STREAM_ROWS += streams_of_picks(k, mine, lambda r: "uw")
        print(f"  {len(mine)} picks rescored by stream, {time.time() - started:.0f}s", flush=True)
        continue
    wanted = sorted(ONLY_GROUPS) if ONLY_GROUPS is not None else list(range(G))
    P0, Q0, index0 = sweep_channel(k, "uw", wanted)
    swept = {g: sweep_channel(k, name, [g]) for g, name in names.items()}
    print(f"  swept, {time.time() - started:.0f}s", flush=True)
    for g in wanted:
        Qr, index_r = (swept[g][1], swept[g][2]) if g in swept else (Q0, index0)
        for A in TARGETS:
            log_unseen, log_refit = [], []
            same, own, refit = (shared_counts(P0, Q0, index0, g, A), unseen_counts(Q0, index0, g, A, log_unseen),
                                unseen_counts(Qr, index_r, g, A, log_refit))
            if same is None or own is None or refit is None or not own[0]:
                continue
            pick_rows += [{"benchmark": PRETTY[k], "group": g, "target": A, "selection": name, "fold": f, "pick detector": det,
                           "variant": v, "config index": c}
                          for name, log in (("unseen", log_unseen), ("refit", log_refit)) for f, det, v, c in log]
            rows.append({"benchmark": PRETTY[k], "group": g, "domains": " ".join(d for d, x in gmap.items() if x == g),
                         "refitted": g in swept, "target": A, "changes": int(own[0]),
                         "recall shared": same[1] / same[0], "recall unseen": own[1] / own[0], "recall refit": refit[1] / refit[0],
                         "fa per 1000 shared": 1000 * same[4] / same[5], "fa per 1000 unseen": 1000 * own[4] / own[5],
                         "fa per 1000 refit": 1000 * refit[4] / refit[5]})
    manifest.setdefault(k, {})["skipped"] = skipped
    pd.DataFrame(rows).to_csv(OUT / f"{TAG}.csv", index=False)
    pd.DataFrame(pick_rows).to_csv(OUT / f"{TAG}_picks.csv", index=False)
    (OUT / f"{TAG}_manifest.json").write_text(json.dumps({**({"mode": MODE} if MODE != "budget" else {}),
        "seed": SEED, "grid": {b: [list(p) for p in GRID[b]] for b in BENCHMARKS}, "refits": manifest}, indent=1, default=int))
if STREAMS:
    st = pd.DataFrame(STREAM_ROWS)
    sums = st.groupby(["benchmark", "group", "target", "selection"])[["changes", "caught", "false alarms", "exposed"]].sum()
    checked = 0
    for _, row in COMMITTED_ROWS[COMMITTED_ROWS["benchmark"].isin(set(st["benchmark"]))].iterrows():
        for sel in ("unseen", "refit"):
            x = sums.loc[(row["benchmark"], row["group"], row["target"], sel)]
            assert x["changes"] == row["changes"], (row["benchmark"], row["group"], row["target"], sel)
            assert np.isclose(x["caught"] / x["changes"], row[f"recall {sel}"]), (row["benchmark"], row["group"], row["target"], sel)
            assert np.isclose(1000 * x["false alarms"] / x["exposed"], row[f"fa per 1000 {sel}"]), (row["benchmark"], row["group"], sel)
            checked += 1
    st.to_csv(STREAMS_OUT / f"{TAG}_streams.csv.gz", index=False)
    print(f"VALIDATION uw_refit streams: {checked} group rows of uw_refit.csv reproduced; wrote {len(st)} stream rows", flush=True)
    raise SystemExit(0)
table_out = pd.DataFrame(rows)
strict = table_out[table_out["target"] >= 2000] if MODE == "budget" else table_out
print(strict.groupby("benchmark")[["recall shared", "recall unseen", "recall refit", "fa per 1000 unseen", "fa per 1000 refit"]].mean().round(3).to_string())
