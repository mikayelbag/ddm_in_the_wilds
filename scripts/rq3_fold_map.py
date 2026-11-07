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
"""
import json
import os
import zlib

from rq3_common import ROOT as CODE_ROOT, V2_ROOT, load_notebook, tail_score

assert os.environ.get("RQ3_V2"), "reads the uncapped tree"
load_notebook(globals())
SOURCE = CODE_ROOT / "results" / "rq3_v2" / VARIANT if VARIANT else CODE_ROOT / "results" / "rq3_v2"
OUT = (V2_ROOT / VARIANT if VARIANT else V2_ROOT) / os.environ.get("FOLD_NAME", "fold_map")
assert not (OUT / "results.csv").exists(), f"{OUT} holds a finished run"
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
    print(f"{bench}: {len(jobs)} pooled picks rescore to the run's counts, {time.time() - started:.0f}s", flush=True)
    if os.environ.get("FOLD_CHECK"):
        picks, _ = choose(k, 0, MAPPED)
        old = mine[(mine["channel"].isin(MAPPED)) & (mine["fold"] == 0)]
        for _, r in old.iterrows():
            target = r["target"] if r["mode"] == "recall" else int(r["target"])
            assert picks[(k, r["channel"], "ANY", r["mode"], target)] == (r["pick detector"], r["variant"], int(r["config index"])), r
        print(f"  fold 0 under the pooled map: {len(old)} picks of ANY as in the run", flush=True)

    per_fold = {}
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
        picks, n = choose(k, f, MAPPED)
        sweeps += n
        jobs = sorted({(k,) + p + (f,) for p in picks.values()})
        per_fold[f] = (picks, report(jobs, N_ROTATIONS))
        print(f"  fold {f}: {n} sweeps, {len(picks)} picks, {len(jobs)} held-out runs, {time.time() - started:.0f}s", flush=True)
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
    if ch in MAPPED:
        cells[(bench, ch + ":pooled", mode, target)] = stats
two_sided = lambda d, m: min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (m + 1))
small, large = [], []
for (bench, ch, mode, target), stats in cells.items():
    if ch == "error" or ch.endswith(":pooled"):
        continue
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
    "seconds": round(time.time() - started)}, indent=1))
print(f"done, {time.time() - started:.0f}s", flush=True)
