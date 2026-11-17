"""The tail-mapped shift tests with a map fitted on each fold's tuning streams alone, through RQ3's protocol.

    RQ3_V2=1 python scripts/rq3_fold_map.py
    RQ3_SEED=1 | RQ3_BACKBONE=dinov2 for the other runs

rq3_common.map_signals maps a test's statistic by its tail share among the scored positions of every stream of the
benchmark, held-out ones included. Here the held-out streams never enter the map their own scores are read through: for
each fold f the raw statistics of every stream are mapped with the pool of fold f's tuning streams alone, detector,
input and configuration are chosen on those streams as select_configs of the notebook chooses them, and the pick is scored
on fold f's held-out streams under the same map. The four folds are then pooled as in evaluate. Nothing else changes.

Channels: ks, mmd and bbsd (rq3_uncapped.py), the shift tests on PRE's features (shift_features) and, where their raw
statistics exist, the controls (shift_controls) and parts (shift_groups). FOLD_CHANNELS=<list> narrows them. The other
channels keep the run's picks and are rescored for pairing only.

Writes <root>/fold_map/ (FOLD_NAME renames it), <root> being results/rq3_v2/ or results/rq3_v2/<variant>/, or RQ3_OUT:
  results.csv               the rows of results.csv for the remapped channels, every detector and ANY
  chosen_configs.csv.gz     one pick per cell and fold, as chosen_configs.csv
  paired.csv                detector ANY, every pair the run's paired files hold that touches a remapped channel, with
                            stream-bootstrap intervals (2 000 replicates), and each remapped channel against itself
                            under the pooled map (vs "<channel>:pooled")
  paired_m20000.csv         the same pairs with p-values from 20 000 replicates and the point differences
  map_gaps.csv              per channel, pair and fold: the tuning-only map minus the pooled map over every pooled
                            position, at the 99th percentile, at the maximum, and at the maximum over positions whose
                            pooled tail share is 1e-3 or less
  pick_gaps.csv             per pooled pick of ANY that reads a threshold or flag level: the score the tuning-only map
                            gives at the pooled pick's cut, minus the cut, in units of THR's step
  manifest.json
Before anything is chosen, every pooled pick of detector ANY is rescored and must reproduce the counts of its run.

paper_rq3_tables.py and fig_rq3_paper.py read these rows in place of the pooled ones with RQ3_MAP=tuning
(scripts/rq3_map_switch.py). RQ3_BENCH and FOLD_CHANNELS shrink a smoke run; FOLD_CHECK=1 also reruns fold 0's
selection under the pooled map and asserts that it reproduces the run's picks.

RDDM_LOCK=long | none: the main run's selection again, seed 0 and ResNet-50 only, with RDDM's configurations that can lock
onto the domain boundaries taken out of every channel's grid. RQ1 found that a rebuild interval tied to the segment length
locks RDDM's reference onto the boundaries. `long` drops every RDDM configuration whose rebuild interval (max_concept) is
no longer than the benchmark's longest stream domain, which leaves the intervals of 4 and 16 segments; `none` drops RDDM
altogether. The other detectors and every other choice are as in the main run. Besides the remapped channels, the
channels in LOCK_CHANNELS (default error, c2st, c2stfg, px, uw, pu, cpu: unmapped, so selected on their stored scores) are
selected again too. Writes <root>/fold_map_rddm_<rule>/ with the files above, each channel also paired against its
main-run self ("<channel>:main"), and refuses to start if that folder exists. Before anything is chosen it checks that
the main run's picks rescore to its counts: the pooled picks of the unmapped channels to results.csv, and the tuning-map
picks of the remapped ones, fold by fold, to fold_map/results.csv. After each fold's selection it checks that every main-run
pick of detector ANY that the rule does not remove is chosen again (removing configurations that lost cannot change the
winner). Prints VALIDATION lines for both checks, then the main and the new strict means.
Run it with FOLD_CHANNELS=ks,mmd,bbsd,ks_uw,ks_pre, or every remapped control is selected again too.
Smoke: RQ3_BENCH=terra,civil FOLD_CHANNELS=ks,ks_uw LOCK_CHANNELS=px,uw CHECK_WORKERS=4 RQ3_OUT=<scratch>.
"""
import json
import os
import zlib

from rq3_common import ROOT as CODE_ROOT, V2_ROOT, load_notebook, tail_score

assert os.environ.get("RQ3_V2"), "reads the uncapped tree"
load_notebook(globals())
SOURCE = CODE_ROOT / "results" / "rq3_v2" / VARIANT if VARIANT else CODE_ROOT / "results" / "rq3_v2"
LOCK_RULE = os.environ.get("RDDM_LOCK", "")
assert LOCK_RULE in ("", "long", "none"), f"RDDM_LOCK={LOCK_RULE}: long or none"
OUT = (V2_ROOT / VARIANT if VARIANT else V2_ROOT) / os.environ.get(
    "FOLD_NAME", f"fold_map_rddm_{LOCK_RULE}" if LOCK_RULE else "fold_map")
assert not (OUT / "results.csv").exists(), f"{OUT} holds a finished run"
if LOCK_RULE:
    assert (SEED, BACKBONE) == (0, "rn50"), "the lock check reruns the main run's selection: seed 0, ResNet-50"
    assert not OUT.exists(), f"{OUT} exists"
OUT.mkdir(parents=True, exist_ok=True)
M_LARGE = int(os.environ.get("BOOTSTRAP_M", 20000))
POOL_STEP = 10                                     # map_signals' pool: every tenth scored position
TAIL = 1e-3

# suite: (raw statistics, pooled tail scores, picks and results, channels native to it)
SUITES = {"main": (SOURCE / "signals_raw", SOURCE / "signals", SOURCE, ["ks", "mmd", "bbsd"]),
          "shift_features": (SOURCE / "signals_raw" / "shift_features", SOURCE / "signals" / "shift_features",
                             SOURCE / "shift_features", ["ks_uw", "ks_pre", "mmd_uw", "mmd_pre"]),
          "shift_controls": (SOURCE / "signals_raw" / "shift_controls", SOURCE / "signals" / "shift_controls",
                             SOURCE / "shift_controls", ["ks_sh", "ks_tw", "mmd_sh", "mmd_tw"]),
          "shift_groups": (SOURCE / "signals_raw" / "shift_groups", SOURCE / "signals" / "shift_groups",
                           SOURCE / "shift_groups", ["ks_ax", "ks_act", "ks_hand"])}
SUITES = {s: v for s, v in SUITES.items() if (v[2] / "results.csv").exists() and (v[0] / v[3][0]).exists()}
WANTED = os.environ.get("FOLD_CHANNELS")
HOME = {ch: s for s, v in SUITES.items() for ch in v[3] if not WANTED or ch in WANTED.split(",")}
MAPPED = list(HOME)
UNMAPPED = ["error", "c2st", "c2stfg", "px", "uw", "pu", "cpu"]
REFS = ["c2st", "c2stfg", "px", "uw", "ks", "mmd", "bbsd", "ks_uw", "ks_pre", "mmd_uw", "mmd_pre"]
for ch in MAPPED:
    if ch not in NEW_CHANNELS:
        NEW_CHANNELS.append(ch)
        ALL_CHANNELS.append(ch)


def read_picks(d):
    path = d / "chosen_configs.csv"
    table = pd.read_csv(path if path.exists() else d / "chosen_configs.csv.gz")
    return table[table["benchmark"].isin([PRETTY[k] for k in BENCHMARKS])]


# pooled picks: each channel from its own suite, the unmapped ones from the main run
PICKS = read_picks(SOURCE)
PICKS = PICKS[PICKS["channel"].isin(UNMAPPED) | (PICKS["channel"].isin(MAPPED) & PICKS["channel"].map(lambda c: HOME.get(c) == "main"))]
for s, (_, _, d, own) in SUITES.items():
    if s != "main" and any(HOME.get(c) == s for c in own):
        x = read_picks(d)
        PICKS = pd.concat([PICKS, x[x["channel"].map(lambda c: HOME.get(c) == s)]], ignore_index=True)
PICKS = PICKS[PICKS["detector"] == "ANY"]
RUN_RESULTS = {s: pd.read_csv(v[2] / "results.csv") for s, v in SUITES.items()}
COUNTS = pd.concat([t[(t["channel"] == c) & (t["detector"] == "ANY")]
                    for c in UNMAPPED + MAPPED for t in [RUN_RESULTS[HOME.get(c, "main")]]], ignore_index=True)
# every (channel, reference) pair that some run file of this tree holds
HELD = set()
for s, (_, _, d, _) in SUITES.items():
    for name in ("paired.csv", "paired_m20000.csv"):
        if (d / name).exists():
            q = pd.read_csv(d / name, usecols=["channel", "vs"]).drop_duplicates()
            HELD |= set(zip(q["channel"], q["vs"]))
print(f"remapped: {MAPPED}; pooled picks {len(PICKS):,} rows; {len(HELD)} channel pairs in the run's files", flush=True)

RESELECT = []                   # unmapped channels selected again (RDDM_LOCK only)
if LOCK_RULE:
    LONGEST = {k: int(max(len(v) for v in ERRORS[k].values())) for k in BENCHMARKS}
    RESELECT = [c for c in os.environ.get("LOCK_CHANNELS", ",".join(UNMAPPED)).split(",") if c]
    assert set(RESELECT) <= set(UNMAPPED), RESELECT

    def locked(k, detector, config_index):
        """Whether the rule takes this configuration out of the grid."""
        if detector != "RDDM":
            return False
        return LOCK_RULE == "none" or CONFIGS[("held", k, "RDDM")][config_index]["max_concept"] <= LONGEST[k]

    _tuning_table_all = tuning_table

    def tuning_table(sweep, benchmark, channel, detector, fold):
        """The notebook's tuning table without the configurations the rule removes."""
        table = _tuning_table_all(sweep, benchmark, channel, detector, fold)
        if table is None:
            return None
        index, recall, delay, arl0 = table
        keep = np.array([not locked(benchmark, d, c) for d, _, c in index])
        if not keep.any():
            return None
        return [x for x, y in zip(index, keep) if y], recall[keep], delay[keep], arl0[keep]

    # the main run's picks of detector ANY, against which the new ones are checked: the remapped channels' tuning-map
    # picks (fold_map/) and the unmapped channels' picks (the run's own)
    MAIN_MAP = read_picks(SOURCE / "fold_map")
    MAIN_MAP = MAIN_MAP[(MAIN_MAP["detector"] == "ANY") & MAIN_MAP["channel"].isin(MAPPED)]
    MAIN_MAP_COUNTS = pd.read_csv(SOURCE / "fold_map" / "results.csv")
    MAIN_MAP_COUNTS = MAIN_MAP_COUNTS[MAIN_MAP_COUNTS["detector"] == "ANY"]
    MAIN_PICKS = pd.concat([MAIN_MAP, PICKS[PICKS["channel"].isin(RESELECT)]], ignore_index=True)
    print(f"RDDM_LOCK={LOCK_RULE}: RDDM rebuild intervals kept above " + ", ".join(f"{k} {n}" for k, n in LONGEST.items())
          + f" samples; selected again: {MAPPED + RESELECT}", flush=True)


def load_series(k):
    """SERIES of benchmark k for the unmapped channels; the mapped ones are filled per fold."""
    global BENCHMARKS
    every, BENCHMARKS = BENCHMARKS, [k]
    SERIES.clear()
    build_series(["px", "uw", "pu", "cpu"])
    BENCHMARKS = every


def load_raw(k, ch):
    raw_dir = SUITES[HOME[ch]][0] / ch
    out = []
    for o in range(len(ORDERS[k])):
        with np.load(raw_dir / f"{k}_{o:03d}.npz") as z:
            out.append({v: z[v] for v in z.files if v.startswith(ch + "|")})
    return out


def pool_of(raw, v, orders, n0):
    return np.concatenate([raw[o][v][n0::POOL_STEP] for o in orders])


def put_map(k, ch, raw, orders):
    """SERIES of ch on every stream of k, mapped by the pool of `orders`."""
    n0 = WARMUP[k]
    for v in raw[0]:
        pool = pool_of(raw, v, orders, n0)
        for o in range(len(ORDERS[k])):
            SERIES[(k, o)][v] = tail_score(np, raw[o][v], pool)


def fold_sweep_job(job):
    """p_sweep_job on the streams in `orders` only; the other rows stay zero."""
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


def choose(k, f, channels):
    """{(k, channel, detector, mode, target): pick} on fold f's tuning streams, every detector and ANY."""
    rows = TUNING_ORDERS[(k, f)]
    jobs = sorted({(k, v, det) for ch in channels for det in DETS for v in p_variants(k, ch, det)})
    with Pool(NJ) as pool:
        done = pool.map(fold_sweep_job, [j + (rows,) for j in jobs], chunksize=4)
    sweep = dict(zip(jobs, done))
    picks = {}
    for ch in channels:
        for det in DETS + ["ANY"]:
            table = tuning_table(sweep, k, ch, det, f)
            for mode, targets in (("budget", ARL0_TARGETS), ("recall", RECALL_TARGETS)):
                for target in targets:
                    p = p_choose(table, mode, target)
                    if p is not None:
                        picks[(k, ch, det, mode, target)] = p
    return picks, len(jobs)


def report(jobs, rotations):
    global N_ROTATIONS
    keep, N_ROTATIONS = N_ROTATIONS, rotations
    with Pool(NJ) as pool:
        out = dict(zip(jobs, pool.map(p_report_job, jobs, chunksize=4)))
    N_ROTATIONS = keep
    return out


def cut_of(detector, variant, config):
    """The score at which a pick fires: THR's threshold or the flag level of a binary detector."""
    if detector == "THR":
        return float(config["theta"])
    if "#f" in variant:
        return int(variant.split("#f")[1]) / 100.0
    return None


started = time.time()
pooled_cells, fold_cells, chosen, gap_rows, pick_gap_rows, sweeps = {}, {}, {}, [], [], 0
main_cells = {}                                    # RDDM_LOCK: the main run's ANY cells of every reselected channel
for k in BENCHMARKS:
    bench = PRETTY[k]
    load_series(k)
    raw = {ch: load_raw(k, ch) for ch in MAPPED}
    every = list(range(len(ORDERS[k])))
    for ch in MAPPED:
        put_map(k, ch, raw[ch], every)
        mapped_dir = SUITES[HOME[ch]][1] / ch
        for o in every[:2]:                         # the pooled map is the stored one
            with np.load(mapped_dir / f"{k}_{o:03d}.npz") as z:
                for v in raw[ch][o]:
                    assert np.abs(SERIES[(k, o)][v] - z[v]).max() < 1e-6, (k, ch, o, v)
    # every pooled pick of ANY rescored: the run's counts
    mine = PICKS[PICKS["benchmark"] == bench]
    jobs = sorted({(k, r["pick detector"], r["variant"], int(r["config index"]), int(r["fold"])) for _, r in mine.iterrows()})
    reports = report(jobs, 1)
    for (ch, mode, target), cell in mine.groupby(["channel", "mode", "target"]):
        cell = cell.sort_values("fold")
        stats = np.vstack([reports[(k, r["pick detector"], r["variant"], int(r["config index"]), int(r["fold"]))]
                           for _, r in cell.iterrows()])
        stats = stats[np.argsort(stats[:, 0], kind="stable")]
        want = COUNTS[(COUNTS["benchmark"] == bench) & (COUNTS["channel"] == ch) & (COUNTS["mode"] == mode)
                      & np.isclose(COUNTS["target"], target)]
        assert len(want) == 1 and (int(stats[:, 2].sum()), int(stats[:, 6].sum())) == \
            (int(want["caught"].iloc[0]), int(want["false alarms"].iloc[0])), (bench, ch, mode, target)
        pooled_cells[(bench, ch, mode, float(target))] = stats
    print(f"{'VALIDATION ' if LOCK_RULE else ''}{bench}: {len(jobs)} pooled picks rescore to the run's counts, {time.time() - started:.0f}s", flush=True)
    if os.environ.get("FOLD_CHECK"):
        picks, _ = choose(k, 0, MAPPED)
        old = mine[(mine["channel"].isin(MAPPED)) & (mine["fold"] == 0)]
        for _, r in old.iterrows():
            target = r["target"] if r["mode"] == "recall" else int(r["target"])
            assert picks[(k, r["channel"], "ANY", r["mode"], target)] == (r["pick detector"], r["variant"], int(r["config index"])), r
        print(f"  fold 0 under the pooled map: {len(old)} picks of ANY as in the run", flush=True)

    per_fold, main_fold = {}, {}
    for f in range(N_FOLDS):
        tuning = TUNING_ORDERS[(k, f)]
        for ch in MAPPED:
            n0 = WARMUP[k]
            for v in raw[ch][0]:
                pool_all, pool_f = pool_of(raw[ch], v, every, n0), pool_of(raw[ch], v, tuning, n0)
                s_all, s_f = tail_score(np, pool_all, pool_all), tail_score(np, pool_all, pool_f)
                gap = s_f.astype(np.float64) - s_all
                tail = s_all >= 0.5 - 0.5 * np.log10(TAIL) / np.log10(len(pool_all))
                _, R, T = v.split("|")
                gap_rows.append({"benchmark": bench, "channel": ch, "R": int(R), "T": int(T), "fold": f,
                                 "pool": len(pool_all), "tuning pool": len(pool_f), "gap 99%": float(np.percentile(np.abs(gap), 99)),
                                 "gap max": float(np.abs(gap).max()), "tail positions": int(tail.sum()),
                                 "gap max in tail": float(np.abs(gap[tail]).max()) if tail.any() else np.nan})
                # the cut of every pooled pick on this variant, read through the tuning-only map
                ordered = np.sort(pool_all)
                score_sorted = tail_score(np, ordered, pool_all)
                these = PICKS[(PICKS["benchmark"] == bench) & (PICKS["channel"] == ch) & (PICKS["fold"] == f)
                              & (PICKS["variant"].str.split("#").str[0] == v)]
                for _, r in these.iterrows():
                    cut = cut_of(r["pick detector"], r["variant"], json.loads(r["config"]))
                    if cut is None:
                        continue
                    i = np.searchsorted(score_sorted, cut, side="left")
                    moved = float(tail_score(np, ordered[i:i + 1], pool_f)[0]) if i < len(ordered) else np.nan
                    pick_gap_rows.append({"benchmark": bench, "channel": ch, "mode": r["mode"], "target": r["target"],
                                          "fold": f, "pick detector": r["pick detector"], "variant": r["variant"], "cut": cut,
                                          "tuning-only score at the cut": moved, "gap in THR steps": (moved - cut) / 0.005})
            put_map(k, ch, raw[ch], tuning)
        if LOCK_RULE:
            mine_f = MAIN_MAP[(MAIN_MAP["benchmark"] == bench) & (MAIN_MAP["fold"] == f)]
            main_jobs = sorted({(k, r["pick detector"], r["variant"], int(r["config index"]), f) for _, r in mine_f.iterrows()})
            main_fold[f] = (mine_f, report(main_jobs, 1))
        picks, n = choose(k, f, MAPPED + RESELECT)
        sweeps += n
        jobs = sorted({(k,) + p + (f,) for p in picks.values()})
        per_fold[f] = (picks, report(jobs, N_ROTATIONS))
        print(f"  fold {f}: {n} sweeps, {len(picks)} picks, {len(jobs)} held-out runs, {time.time() - started:.0f}s", flush=True)
        if LOCK_RULE:
            same = removed = 0
            for _, r in MAIN_PICKS[(MAIN_PICKS["benchmark"] == bench) & (MAIN_PICKS["fold"] == f)].iterrows():
                if locked(k, r["pick detector"], int(r["config index"])):
                    removed += 1
                    continue
                target = r["target"] if r["mode"] == "recall" else int(r["target"])
                assert picks[(k, r["channel"], "ANY", r["mode"], target)] == (r["pick detector"], r["variant"], int(r["config index"])), r
                same += 1
            print(f"VALIDATION {bench} fold {f}: {same} main-run picks of ANY that the rule keeps are chosen again;"
                  f" {removed} removed by the rule", flush=True)
    if LOCK_RULE:
        # the main run's tuning-map picks of the remapped channels, rescored fold by fold: fold_map/results.csv
        mine = MAIN_MAP[MAIN_MAP["benchmark"] == bench]
        for (ch, mode, target), cell in mine.groupby(["channel", "mode", "target"]):
            if cell["fold"].nunique() < N_FOLDS:
                continue
            stats = np.vstack([main_fold[int(r["fold"])][1][(k, r["pick detector"], r["variant"], int(r["config index"]), int(r["fold"]))]
                               for _, r in cell.sort_values("fold").iterrows()])
            stats = stats[np.argsort(stats[:, 0], kind="stable")]
            want = MAIN_MAP_COUNTS[(MAIN_MAP_COUNTS["benchmark"] == bench) & (MAIN_MAP_COUNTS["channel"] == ch)
                                   & (MAIN_MAP_COUNTS["mode"] == mode) & np.isclose(MAIN_MAP_COUNTS["target"], target)]
            assert len(want) == 1 and (int(stats[:, 2].sum()), int(stats[:, 6].sum())) == \
                (int(want["caught"].iloc[0]), int(want["false alarms"].iloc[0])), (bench, ch, mode, target)
            main_cells[(bench, ch, mode, float(target))] = stats
        print(f"VALIDATION {bench}: {mine.groupby(['channel', 'mode', 'target']).ngroups} tuning-map cells of the main run"
              " rescore to fold_map/results.csv", flush=True)
    for key in {c for f in per_fold for c in per_fold[f][0]}:
        if all(key in per_fold[f][0] for f in range(N_FOLDS)):
            picks = [per_fold[f][0][key] for f in range(N_FOLDS)]
            stats = np.vstack([per_fold[f][1][(k,) + picks[f] + (f,)] for f in range(N_FOLDS)])
            chosen[key] = picks
            fold_cells[key] = stats[np.argsort(stats[:, 0], kind="stable")]
    del raw

# ------------------------------------------------------------------ results, as evaluate writes them
gens = {k: np.random.default_rng([SEED + 4242, zlib.crc32(k.encode())]) for k in BENCHMARKS}
rows = []
for (k, ch, det, mode, target), stats in sorted(fold_cells.items(), key=lambda x: (BENCHMARKS.index(x[0][0]), str(x[0][1:]))):
    picks = chosen[(k, ch, det, mode, target)]
    drifts, caught = stats[:, 1].sum(), stats[:, 2].sum()
    fa, exposed = stats[:, 6].sum(), stats[:, 7].sum()
    (rlo, rhi), (dlo, dhi), (flo, fhi) = stream_bootstrap(stats, gens[k])
    rows.append({"benchmark": PRETTY[k], "channel": ch, "detector": det, "mode": mode, "target": target,
                 "streams": len(stats), "drifts": int(drifts), "caught": int(caught), "recall": caught / drifts,
                 "recall lo": rlo, "recall hi": rhi, "skill": (caught - stats[:, 8].sum()) / drifts,
                 "mean delay": stats[:, 3].sum() / stats[:, 4].sum() if stats[:, 4].sum() else np.nan,
                 "false alarms": int(fa), "fa per 1000": 1000.0 * fa / exposed, "fa lo": flo, "fa hi": fhi,
                 "detectors": " ".join(sorted({p[0] for p in picks})), "variants": " ".join(sorted({p[1] for p in picks}))})
res = pd.DataFrame(rows)
res.to_csv(OUT / "results.csv", index=False)
pd.DataFrame([{"benchmark": PRETTY[k], "channel": ch, "detector": det, "mode": mode, "target": target, "fold": f,
               "pick detector": p[0], "variant": p[1], "config index": p[2],
               "config": json.dumps(CONFIGS[("held", k, p[0])][p[2]], sort_keys=True)}
              for (k, ch, det, mode, target), picks in chosen.items() for f, p in enumerate(picks)]).to_csv(
    OUT / "chosen_configs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

# ------------------------------------------------------------------ pairs, detector ANY
cells = dict(pooled_cells)
for (k, ch, det, mode, target), stats in fold_cells.items():
    if det == "ANY":
        cells[(PRETTY[k], ch, mode, float(target))] = stats
for (bench, ch, mode, target), stats in pooled_cells.items():
    if ch in MAPPED and not LOCK_RULE:
        cells[(bench, ch + ":pooled", mode, target)] = stats
    elif ch in RESELECT:
        main_cells[(bench, ch, mode, target)] = stats
for (bench, ch, mode, target), stats in main_cells.items():
    cells[(bench, ch + ":main", mode, target)] = stats
two_sided = lambda d, m: min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (m + 1))
small, large = [], []
for (bench, ch, mode, target), stats in cells.items():
    if ch == "error" or ch.endswith(":pooled") or ch.endswith(":main"):
        continue
    if LOCK_RULE:
        if ch not in MAPPED + RESELECT:
            continue
        refs = [r for r in REFS + ["pu", "cpu", "error"] if r in MAPPED + RESELECT] + [ch + ":main"]
    else:
        refs = [r for r in REFS if (ch, r) in HELD and (ch in MAPPED or r in MAPPED)] + ([ch + ":pooled"] if ch in MAPPED else [])
    for ref in refs:
        base = cells.get((bench, ref, mode, target))
        if base is None or ref == ch:
            continue
        assert np.array_equal(stats[:, :2], base[:, :2])
        point = {"recall": stats[:, 2].sum() / stats[:, 1].sum(), "ref recall": base[:, 2].sum() / base[:, 1].sum(),
                 "recall diff": (stats[:, 2].sum() - base[:, 2].sum()) / stats[:, 1].sum(),
                 "fa per 1000": 1000.0 * stats[:, 6].sum() / stats[:, 7].sum(),
                 "ref fa per 1000": 1000.0 * base[:, 6].sum() / base[:, 7].sum(),
                 "fa diff": 1000.0 * (stats[:, 6].sum() - base[:, 6].sum()) / stats[:, 7].sum()}
        key = {"benchmark": bench, "channel": ch, "vs": ref, "detector": "ANY", "mode": mode, "target": target}
        for m, out in ((N_BOOTSTRAP, small), (M_LARGE, large)):
            rng = np.random.default_rng([SEED, m, zlib.crc32(repr((bench, ch, ref, mode, float(target))).encode())])
            idx = rng.integers(0, len(stats), size=(m, len(stats)))
            dr = (stats[:, 2][idx].sum(1) - base[:, 2][idx].sum(1)) / stats[:, 1][idx].sum(1)
            dfa = 1000.0 * (stats[:, 6][idx].sum(1) - base[:, 6][idx].sum(1)) / stats[:, 7][idx].sum(1)
            if out is small:
                out.append({**key, **point, "recall diff lo": np.percentile(dr, 2.5), "recall diff hi": np.percentile(dr, 97.5),
                            "fa diff lo": np.percentile(dfa, 2.5), "fa diff hi": np.percentile(dfa, 97.5),
                            "recall p": two_sided(dr, m), "fa p": two_sided(dfa, m)})
            else:
                out.append({**key, "recall p": two_sided(dr, m), "fa p": two_sided(dfa, m), "replicates": m,
                            "recall diff": point["recall diff"], "fa diff": point["fa diff"]})
pd.DataFrame(small).to_csv(OUT / "paired.csv", index=False)
pd.DataFrame(large).to_csv(OUT / "paired_m20000.csv", index=False)
pd.DataFrame(gap_rows).to_csv(OUT / "map_gaps.csv", index=False)
pd.DataFrame(pick_gap_rows).to_csv(OUT / "pick_gaps.csv", index=False)

if LOCK_RULE:
    five = [PRETTY[k] for k in BENCHMARKS if k != "fmow"]
    main_rows = pd.concat([MAIN_MAP_COUNTS[MAIN_MAP_COUNTS["channel"].isin(MAPPED)], COUNTS[COUNTS["channel"].isin(RESELECT)]])
    for name, table in (("main run", main_rows), (f"RDDM_LOCK={LOCK_RULE}", res[res["detector"] == "ANY"])):
        s = table[(table["mode"] == "budget") & (table["target"] >= 2000) & table["benchmark"].isin([PRETTY[k] for k in BENCHMARKS])]
        out = pd.DataFrame({"strict recall, five": s[s["benchmark"].isin(five)].groupby("channel")["recall"].mean(),
                            "fa per 1000, five": s[s["benchmark"].isin(five)].groupby("channel")["fa per 1000"].mean(),
                            "strict recall, all": s.groupby("channel")["recall"].mean()})
        if "fMoW" in set(s["benchmark"]):
            out["fMoW"] = s[s["benchmark"] == "fMoW"].groupby("channel")["recall"].mean()
        print(("VALIDATION " if name == "main run" else "") + f"{name}, strict budgets:\n" + out.round(3).to_string(), flush=True)
    q = pd.DataFrame(large)
    q = q[~q["vs"].str.endswith(":main")].copy()
    q["p"] = np.where(q["mode"] == "budget", q["recall p"], q["fa p"])
    q["diff"] = np.where(q["mode"] == "budget", q["recall diff"], -q["fa diff"])
    def holm(p):
        """Holm-adjusted p-values of one family, as paper_rq3_tables.holm."""
        p = np.asarray(p, float)
        order = np.argsort(p, kind="stable")
        out = np.empty_like(p)
        out[order] = np.maximum.accumulate(np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order]))
        return out

    q["p holm"] = q.groupby(["channel", "vs", "mode"])["p"].transform(holm)
    sel = q[(q["channel"] == "uw") & (q["mode"] == "budget") & (q["target"] >= 2000) & q["benchmark"].isin(five)]
    print("UW ahead / behind at the strict cells of five benchmarks (Holm, M = 20 000):\n" + sel.groupby("vs").apply(
        lambda g: f"{int(((g['p holm'] < 0.05) & (g['diff'] > 0)).sum())}/{int(((g['p holm'] < 0.05) & (g['diff'] < 0)).sum())}"
        f" of {len(g)}").to_string(), flush=True)
strict = res[(res["detector"] == "ANY") & (res["mode"] == "budget") & (res["target"] >= 2000)]
pooled = COUNTS[(COUNTS["mode"] == "budget") & (COUNTS["target"] >= 2000) & COUNTS["channel"].isin(MAPPED)
                & COUNTS["benchmark"].isin([PRETTY[k] for k in BENCHMARKS])]
print(pd.DataFrame({"pooled": pooled.groupby("channel")["recall"].mean(), "tuning only": strict.groupby("channel")["recall"].mean(),
                    "fa pooled": pooled.groupby("channel")["fa per 1000"].mean(),
                    "fa tuning only": strict.groupby("channel")["fa per 1000"].mean()}).round(3).to_string())
(OUT / "manifest.json").write_text(json.dumps({
    "seed": SEED, "backbone": BACKBONE, "benchmarks": BENCHMARKS, "remapped": MAPPED, "suites": {c: HOME[c] for c in MAPPED},
    "map": "rq3_common.tail_score; pool of fold f: every tenth scored position of fold f's tuning streams, for fold f's"
           " selection and held-out scoring", "flag levels": FLAG_LEVELS, "thresholds": [THETAS[0], THETAS[-1], len(THETAS)],
    "grid": {k: [list(p) for p in GRID[k]] for k in BENCHMARKS}, "sweeps": sweeps, "replicates": [N_BOOTSTRAP, M_LARGE],
    "rddm lock": ({"rule": LOCK_RULE, "longest domain": LONGEST, "reselected": MAPPED + RESELECT} if LOCK_RULE else None),
    "seconds": round(time.time() - started)}, indent=1))
print(f"done, {time.time() - started:.0f}s", flush=True)
