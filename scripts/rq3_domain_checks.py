"""RQ3 selection and inference at the level of domains.

    python scripts/rq3_domain_checks.py

Two checks the main run does not make, on seed 0 and detector ANY:

Leave-domain-out selection. Domains are dealt into at most six groups. For each group the detector, input
and configuration are chosen on the tuning folds from the changes and stretches that do not touch the
group, and scored on the held-out fold's changes and stretches that do. The main run's own pick is scored
on the same events. As in RQ1 and RQ2.

Domain-level inference. Every change is a pair of domains, and the changes of a benchmark repeat a few
pairs across orders, so a bootstrap over streams overstates the sample. Paired differences in recall
against each reference are bootstrapped over ordered domain pairs and over domains, the weight of a change
then being the product of its two domains' weights.

Writes results/rq3/domain_checks/: leave_domain_out.csv and domain_inference.csv; lod_picks.csv, the pick of every fold
and group; lod_streams.csv.gz, the held-out counts of each pick stream by stream; lod_paired.csv, paired stream-bootstrap
intervals on those counts, per benchmark and budget and as the mean over benchmarks and the strict budgets.

RQ3_V2=1 reads the uncapped shift tests and writes to results/rq3_v2/domain_checks/ (see rq3_uncapped.py).
DOMAIN_CHANNELS=uw,px and DOMAIN_PAIRS=200|100 shrink a smoke run.

DOMAIN_EXTRA=ks_uw,ks_pre,mmd_uw,mmd_pre (with RQ3_V2=1) adds the shift tests on PRE's features, read from
results/rq3_v2/signals/shift_features/, and writes to <root>/domain_checks_shift/ instead, so the files above are never
rewritten. The whitened tests then join UW in the paired intervals and the domain-level inference. Run with
DOMAIN_CHANNELS=uw,ks,mmd,c2stfg,<the extra channels>: the rows of uw, ks, mmd and c2stfg must equal leave_domain_out.csv.

LOD_MODE=recall selects at the fixed recall targets (0.5 to 0.95: the quietest configuration whose tuning recall reaches
the target) instead of the budgets, and writes the same files to <folder>_recall/ beside the budget folder, never into it.
lod_paired.csv then pairs false alarms at matched targets; its summary rows are the mean over every recall target
(scope "recall mean") in place of the strict budgets.

RDDM_LOCK=long | none (with RQ3_V2=1, fixed budgets, seed 0): leave-domain-out selection again with RDDM's configurations
that can lock onto the domain boundaries taken out of every channel's grid, as in rq3_fold_map.py: `long` drops every RDDM
configuration whose rebuild interval is no longer than the benchmark's longest stream domain, `none` drops RDDM. Writes
the same files to <folder>_rddm_<rule>/ beside the budget folder and refuses to start if that folder exists. After each
benchmark's selection it checks that every pick of the main run (domain_checks/ and domain_checks_shift/lod_picks.csv)
that the rule keeps is chosen again, and prints a VALIDATION line; it prints the main run's strict means first.
Smoke: RQ3_BENCH=terra,civil DOMAIN_EXTRA=ks_uw DOMAIN_CHANNELS=uw,px,ks_uw CHECK_WORKERS=4 RQ3_OUT=<scratch>.

Seeds and backbone (RQ3_SEED=1 | 2, RQ3_BACKBONE=dinov2, with RQ3_V2=1): the run reads that variant's signals, those of
results/rq3/<variant>/signals/ for px and uw and of results/rq3_v2/<variant>/signals/ for the shift tests, and writes to
results/rq3_v2/<variant>/domain_checks/ (or domain_checks_shift/ with DOMAIN_EXTRA), never to the seed-0 folders. It
refuses to start if that folder exists. Before any new number it prints a VALIDATION line per benchmark: every fold pick
of the shared selection must equal that variant's saved pick (chosen_configs.csv.gz and shift_features/chosen_configs.csv,
detector ANY), and its in-sample recall and false alarms must equal that variant's results.csv; the run stops otherwise.
A subset of benchmarks (RQ3_BENCH) is a smoke and needs RQ3_OUT=<scratch>: links and outputs then go under <scratch>/<variant>/
and nothing is written under results/. The notebook's own tables (results/rq3/<variant>/inventory.csv, window_grid.csv)
are never rewritten by this script.
A run must hold every benchmark of the variant's saved run (five at seeds 1 and 2, six with DINOv2).
    RQ3_SEED=1 RQ3_V2=1 DOMAIN_EXTRA=ks_uw,ks_pre RQ3_BENCH=terra,civil DOMAIN_CHANNELS=uw,px,pu,ks_uw,ks_pre \
        CHECK_WORKERS=4 RQ3_OUT=<scratch> python scripts/rq3_domain_checks.py         # smoke
    RQ3_SEED=1 RQ3_V2=1 RQ3_BENCH=camelyon17,rxrx1,terra,civil,iwildcam DOMAIN_EXTRA=ks_uw,ks_pre \
        python scripts/rq3_domain_checks.py                    # results/rq3_v2/seed1/domain_checks_shift/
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
WORKERS = int(os.environ.get("CHECK_WORKERS", 8))
MODE = os.environ.get("LOD_MODE", "budget")
assert MODE in ("budget", "recall"), MODE
N_GROUPS = 6
N_DRAWS = 2000


for i, cell in enumerate(json.loads((ROOT / "notebooks" / "rq3.ipynb").read_text())["cells"]):
    source = "".join(cell["source"])
    if cell["cell_type"] != "code" or source.startswith("started = time.time()\ncompute_signals"):
        continue
    if source.startswith("RES, PAIRED = evaluate"):
        break
    exec(compile(source, f"rq3_cell_{i}", "exec"), globals())
    if "def save_table(" in source:     # the notebook's tables (inventory, window grid) are read here, never rewritten
        globals()["save_table"] = lambda frame, name: frame

OUT_DIR = ROOT / "results" / "rq3" / "domain_checks"
SMOKE = bool(os.environ.get("RQ3_OUT"))
if VARIANT:
    assert os.environ.get("RQ3_V2"), "seed and backbone runs read the uncapped tree: RQ3_V2=1"
if os.environ.get("RQ3_V2"):
    sys.path.insert(0, str(ROOT / "scripts"))
    from rq3_common import V2_ROOT, link_signals
    TREE = V2_ROOT / VARIANT if VARIANT else V2_ROOT                       # where this run links and writes
    SAVED_TREE = ROOT / "results" / "rq3_v2" / VARIANT if VARIANT else ROOT / "results" / "rq3_v2"   # the variant's run
    assert SAVED_TREE.is_dir(), f"{SAVED_TREE} missing: run rq3_uncapped.py for this variant first"
    link_signals(TREE / "signals", SIGNAL_DIR, ["px", "uw"])
    SIGNAL_DIR, OUT_DIR = TREE / "signals", TREE / "domain_checks"
    if VARIANT:
        link_signals(SIGNAL_DIR, SAVED_TREE / "signals", BASELINES)   # no-op unless RQ3_OUT moved the root
        for channel in ["px", "uw"] + BASELINES:                      # never the seed-0 signals at another seed
            target = (SIGNAL_DIR / channel).resolve()
            assert VARIANT in target.parts, f"{SIGNAL_DIR / channel} -> {target} is not a {VARIANT} signal"
EXTRA = [c for c in os.environ.get("DOMAIN_EXTRA", "").split(",") if c]
if EXTRA:
    assert os.environ.get("RQ3_V2"), "DOMAIN_EXTRA reads the uncapped tree"
    link_signals(SIGNAL_DIR, SAVED_TREE / "signals" / "shift_features", EXTRA)
    link_signals(SIGNAL_DIR, SAVED_TREE / "signals", BASELINES)   # no-op unless RQ3_OUT moved the root
    if VARIANT:
        for channel in EXTRA:
            target = (SIGNAL_DIR / channel).resolve()
            assert VARIANT in target.parts, f"{SIGNAL_DIR / channel} -> {target} is not a {VARIANT} signal"
    NEW_CHANNELS += [c for c in EXTRA if c not in NEW_CHANNELS]
    ALL_CHANNELS += [c for c in EXTRA if c not in ALL_CHANNELS]
    OUT_DIR = TREE / "domain_checks_shift"
    assert MODE == "recall" or os.environ.get("RDDM_LOCK") or not (OUT_DIR / "lod_paired.csv").exists(), \
        f"{OUT_DIR} holds a finished run"
if MODE == "recall":
    OUT_DIR = OUT_DIR.with_name(OUT_DIR.name + "_recall")
    assert not (OUT_DIR / "lod_paired.csv").exists(), f"{OUT_DIR} holds a finished run"
LOCK_RULE = os.environ.get("RDDM_LOCK", "")
if LOCK_RULE:
    assert LOCK_RULE in ("long", "none"), f"RDDM_LOCK={LOCK_RULE}: long or none"
    assert os.environ.get("RQ3_V2") and MODE == "budget" and SEED == 0 and BACKBONE == "rn50", \
        "the lock check reruns the main budget run: RQ3_V2=1, seed 0, ResNet-50"
    assert not os.environ.get("DOMAIN_PAIRS"), "the check compares with the main run's picks over the full grid"
    OUT_DIR = OUT_DIR.with_name(OUT_DIR.name + f"_rddm_{LOCK_RULE}")
    assert not OUT_DIR.exists(), f"{OUT_DIR} exists"
    LONGEST = {k: int(max(len(v) for v in ERRORS[k].values())) for k in BENCHMARKS}
    MAIN_RUN = ROOT / "results" / "rq3_v2"

    def locked(k, detector, config_index):
        """Whether the rule takes this configuration out of the grid."""
        if detector != "RDDM":
            return False
        return LOCK_RULE == "none" or CONFIGS[("held", k, "RDDM")][config_index]["max_concept"] <= LONGEST[k]

    MAIN_LOD = pd.concat([pd.read_csv(MAIN_RUN / d / "lod_picks.csv") for d in ("domain_checks", "domain_checks_shift")])
    MAIN_LOD = MAIN_LOD.drop_duplicates(["benchmark", "channel", "target", "fold", "group"])
    MAIN_UNSEEN = pd.concat([pd.read_csv(MAIN_RUN / d / "leave_domain_out.csv") for d in ("domain_checks", "domain_checks_shift")])
    MAIN_UNSEEN = MAIN_UNSEEN.drop_duplicates(["benchmark", "channel", "target"])
    print(f"RDDM_LOCK={LOCK_RULE}: RDDM rebuild intervals kept above " + ", ".join(f"{k} {n}" for k, n in LONGEST.items())
          + " samples", flush=True)
TARGETS = ARL0_TARGETS if MODE == "budget" else RECALL_TARGETS
if VARIANT:
    assert VARIANT in OUT_DIR.parts, f"{OUT_DIR}: a {VARIANT} run writes under its own folder"
    assert not OUT_DIR.exists(), f"{OUT_DIR} exists"
if SMOKE:
    assert not OUT_DIR.resolve().is_relative_to((ROOT / "results").resolve()), f"smoke would write {OUT_DIR}"
CHANNELS = [c for c in ALL_CHANNELS if c in ("error", "c2st", "c2stfg", "px", "uw", "pu", "cpu") or c in BASELINES + EXTRA]
REFERENCES = ["c2st", "c2stfg", "px"] + BASELINES + [c for c in EXTRA if not c.endswith("_uw")]
METHODS = ["cpu", "pu", "uw"] + [c for c in EXTRA if c.endswith("_uw")]
PAIRED_METHODS = ["uw"] + [c for c in EXTRA if c.endswith("_uw")]
PAIRED_REFERENCES = ["pu", "px", "cpu", "c2stfg", "c2st", "error"] + BASELINES + EXTRA
STRICT = (2000, 5000, 10000) if MODE == "budget" else tuple(RECALL_TARGETS)
SUMMARY = "strict mean" if MODE == "budget" else "recall mean"
if os.environ.get("DOMAIN_CHANNELS"):
    CHANNELS = os.environ["DOMAIN_CHANNELS"].split(",")
    REFERENCES = [c for c in REFERENCES if c in CHANNELS]
# the fusions are built from their parts, which must be loaded with them
build_series(sorted(set(CHANNELS) | {p for c in CHANNELS if c in FUSED for p in FUSED[c][1] if p in NEW_CHANNELS}))
if os.environ.get("DOMAIN_PAIRS"):
    wanted = [tuple(int(x) for x in p.split("|")) for p in os.environ["DOMAIN_PAIRS"].split(",")]
    GRID = {k: [p for p in GRID[k] if p in wanted] for k in GRID}
CHECK_SAVED = bool(VARIANT)
if VARIANT:
    assert not os.environ.get("DOMAIN_PAIRS"), "a variant run is checked against its saved picks over the full grid"
if CHECK_SAVED:
    def read_saved(name):
        paths = [SAVED_TREE / f"{name}.csv.gz", SAVED_TREE / f"{name}.csv",
                 SAVED_TREE / "shift_features" / f"{name}.csv.gz", SAVED_TREE / "shift_features" / f"{name}.csv"]
        frames, seen = [], set()
        for path in paths:
            if path.exists() and (path.parent, name) not in seen:
                seen.add((path.parent, name))
                frames.append(pd.read_csv(path))
        return pd.concat(frames)
    SAVED_PICKS = read_saved("chosen_configs")
    SAVED_PICKS = SAVED_PICKS[(SAVED_PICKS["detector"] == "ANY") & (SAVED_PICKS["mode"] == MODE)]
    SAVED_PICKS = SAVED_PICKS.drop_duplicates(["benchmark", "channel", "target", "fold"])
    SAVED_RES = read_saved("results")
    SAVED_RES = SAVED_RES[(SAVED_RES["detector"] == "ANY") & (SAVED_RES["mode"] == MODE)]
    SAVED_RES = SAVED_RES.drop_duplicates(["benchmark", "channel", "target"])
    RUN_BENCH, SAVED_BENCH = {PRETTY[k] for k in BENCHMARKS}, set(SAVED_RES["benchmark"])
    assert RUN_BENCH <= SAVED_BENCH, f"{sorted(RUN_BENCH - SAVED_BENCH)} not in the {VARIANT} run"
    assert SMOKE or RUN_BENCH == SAVED_BENCH, \
        f"a subset of the {VARIANT} run's benchmarks {sorted(SAVED_BENCH)} is a smoke: set RQ3_OUT=<scratch>"
OUT_DIR.mkdir(parents=True, exist_ok=True)            # only after every check that can refuse the run
print(f"writing {OUT_DIR}", flush=True)
if LOCK_RULE:
    s = MAIN_UNSEEN[MAIN_UNSEEN["channel"].isin(CHANNELS) & MAIN_UNSEEN["target"].isin([2000, 5000, 10000])
                    & MAIN_UNSEEN["benchmark"].isin([PRETTY[k] for k in BENCHMARKS])]
    print("VALIDATION main run, leave-domain-out, strict means over the benchmarks of this run:\n"
          + s.groupby("channel")[["recall shared", "recall unseen", "fa per 1000 unseen"]].mean().round(3).to_string(), flush=True)


def groups_of(k):
    return {d: i % N_GROUPS for i, d in enumerate(DOMAINS[k])}


def prepare(k, o, v, det, gmap):
    """What a stream's scoring needs and no configuration changes."""
    G = max(gmap.values()) + 1
    n0 = WARMUP[k]
    order = ORDERS[k][o]
    values, scale = p_input(k, o, v, det)
    full = SIGNALS[(k, o)]["boundaries"] - n0
    keep = full >= 0
    b = full[keep]
    groups = np.array([gmap[d] for d in order])
    inside_all = [groups == g for g in range(G)]
    touch_all = [(x[:-1] | x[1:])[keep] for x in inside_all]
    first = len(order) - 1 - len(b)                     # domains before the first scored change
    lengths = np.diff(np.r_[0, b, len(values) * scale])
    return values, scale, b, touch_all, lengths, groups[first:]


def counts(k, o, det, config, prepared):
    """Six counts of one configuration on one stream, and the same per group and side (0 away, 1 touching)."""
    values, scale, b, touch_all, lengths, seg_groups = prepared
    alarms = run_det(det, values, config, stream=o) * scale
    r = score_alarms(alarms, b, DELTA_MAX[k], len(values) * scale)
    caught = r["caught"]
    finite = np.isfinite(r["delay"])
    plain = (r["n_drifts"], r["n_caught"], r["delay"][finite].sum(), finite.sum(), r["false_alarms"], r["exposed"])
    false_alarms = np.delete(alarms, np.searchsorted(alarms, b[caught], side="left"))
    fa = np.bincount(np.searchsorted(b, false_alarms, side="right"), minlength=len(b) + 1)
    delay = np.where(caught, r["delay"], 0.0)
    grouped = np.zeros((len(touch_all), 2, 6))
    for g in range(len(touch_all)):
        seg = seg_groups == g
        for side, bm, sm in ((0, ~touch_all[g], ~seg), (1, touch_all[g], seg)):
            grouped[g, side] = (bm.sum(), caught[bm].sum(), delay[bm].sum(), (caught & bm).sum(), fa[sm].sum(), lengths[sm].sum())
    return plain, grouped


def sweep_job(job):
    """Per configuration: six counts per fold, and per fold, group and side (0 away, 1 touching)."""
    k, v, det = job
    configs = CONFIGS[("held", k, det)]
    gmap = groups_of(k)
    G = max(gmap.values()) + 1
    plain = np.zeros((len(configs), N_FOLDS, 6))
    grouped = np.zeros((len(configs), N_FOLDS, G, 2, 6), dtype=np.float32)
    fold_of_order = {o: f for f in range(N_FOLDS) for o in FOLDS[k][f]}
    for o in range(len(ORDERS[k])):
        f = fold_of_order[o]
        prepared = prepare(k, o, v, det, gmap)
        for c, config in enumerate(configs):
            one, by_group = counts(k, o, det, config, prepared)
            plain[c, f] += one
            grouped[c, f] += by_group
    return plain, grouped


def stream_job(job):
    """A leave-domain-out pick on its fold's streams: per stream, the counts on the changes and stretches touching its group."""
    k, det, v, c, f, g = job
    gmap = groups_of(k)
    config = CONFIGS[("held", k, det)][c]
    return np.array([(o, *counts(k, o, det, config, prepare(k, o, v, det, gmap))[1][g, 1]) for o in FOLDS[k][f]])


def table(aggs, index):
    drifts, caught, delay_sum, delay_n, fa, exposed = np.concatenate(aggs).T
    return (index, caught / np.maximum(drifts, 1), np.where(delay_n > 0, delay_sum / np.maximum(delay_n, 1), np.inf),
            np.where(fa > 0, exposed / np.maximum(fa, 1), np.inf))


def event_job(job):
    """One configuration on one held-out fold: per change (order, from, to, caught)."""
    k, det, v, c, f = job
    config = CONFIGS[("held", k, det)][c]
    n0 = WARMUP[k]
    rows = []
    for o in FOLDS[k][f]:
        values, scale = p_input(k, o, v, det)
        full = SIGNALS[(k, o)]["boundaries"] - n0
        keep = np.flatnonzero(full >= 0)
        b = full[keep]
        r = score_alarms(run_det(det, values, config, stream=o) * scale, b, DELTA_MAX[k], len(values) * scale)
        order = ORDERS[k][o]
        index = {d: i for i, d in enumerate(DOMAINS[k])}
        for j, hit in zip(keep, r["caught"]):
            rows.append((o, index[order[j]], index[order[j + 1]], int(hit)))
    return np.array(rows, dtype=np.int64).reshape(-1, 4)


lod_rows, inference_rows, pick_rows, stream_rows = [], [], [], []
rng = np.random.default_rng(SEED + 7001)
for k in BENCHMARKS:
    started = time.time()
    jobs = sorted({(k, v, det) for ch in CHANNELS for det in DETS for v in p_variants(k, ch, det)})
    with ProcessPoolExecutor(WORKERS) as pool:
        sweep = dict(zip(jobs, pool.map(sweep_job, jobs, chunksize=4)))
    print(f"{PRETTY[k]}: {len(jobs)} sweeps, {time.time() - started:.0f}s", flush=True)
    G = max(groups_of(k).values()) + 1
    picks, held_picks = {}, {}
    checked, unchecked, strict_seen = [0, 0], set(), {}
    for ch in CHANNELS:
        members = [(det, v) for det in DETS for v in p_variants(k, ch, det)]
        index = [(det, v, c) for det, v in members for c in range(len(CONFIGS[("held", k, det)]))]
        P = np.concatenate([sweep[(k, v, det)][0] for det, v in members])
        Q = np.concatenate([sweep[(k, v, det)][1] for det, v in members]).astype(np.float64)
        if LOCK_RULE:
            keep = np.array([not locked(k, det, c) for det, _, c in index])
            index, P, Q = [x for x, y in zip(index, keep) if y], P[keep], Q[keep]
        for A in TARGETS:
            if CHECK_SAVED:                     # the shared selection is the variant's own: same picks, same counts
                saved = SAVED_PICKS[(SAVED_PICKS["benchmark"] == PRETTY[k]) & (SAVED_PICKS["channel"] == ch)
                                    & (SAVED_PICKS["target"] == A)]
                if len(saved):
                    insample = np.zeros(6)
                    for _, r in saved.iterrows():
                        f = int(r["fold"])
                        other = [j for j in range(N_FOLDS) if j != f]
                        mine = p_choose(table([P[:, other].sum(axis=1)], index), MODE, A)
                        assert mine == (r["pick detector"], r["variant"], int(r["config index"])), (PRETTY[k], ch, A, f, mine)
                        insample += P[index.index(mine), f]
                    checked[0] += len(saved)
                    row = SAVED_RES[(SAVED_RES["benchmark"] == PRETTY[k]) & (SAVED_RES["channel"] == ch) & (SAVED_RES["target"] == A)]
                    if len(saved) == N_FOLDS and len(row):
                        got = (int(insample[0]), int(insample[1]), int(insample[4]))
                        want = tuple(int(row[c].iloc[0]) for c in ("drifts", "caught", "false alarms"))
                        assert got == want, (PRETTY[k], ch, A, "changes, caught, false alarms", got, want)
                        recall = insample[1] / insample[0]
                        checked[1] += 1
                        if A in STRICT:
                            strict_seen.setdefault(ch, []).append(recall)
                else:
                    unchecked.add(ch)
            own, same, complete, fold_picks, group_picks = np.zeros(6), np.zeros(6), True, [], []
            for f in range(N_FOLDS):
                other = [j for j in range(N_FOLDS) if j != f]
                shared = p_choose(table([P[:, other].sum(axis=1)], index), MODE, A)
                if shared is None:
                    complete = False
                    break
                fold_picks.append(shared)
                s = index.index(shared)
                for g in range(G):
                    c = p_choose(table([Q[:, other, g, 0, :].sum(axis=1)], index), MODE, A)
                    if c is None:
                        complete = False
                        continue
                    own += Q[index.index(c), f, g, 1, :]
                    same += Q[s, f, g, 1, :]
                    group_picks.append((c, f, g))
            if complete and own[0]:
                picks[(ch, A)] = fold_picks
                held_picks[(ch, A)] = group_picks
                lod_rows.append({"benchmark": PRETTY[k], "channel": ch, "target": A, "recall shared": same[1] / same[0],
                                 "recall unseen": own[1] / own[0], "fa per 1000 shared": 1000 * same[4] / same[5],
                                 "fa per 1000 unseen": 1000 * own[4] / own[5]})
            elif not complete and len(fold_picks) == N_FOLDS:
                picks[(ch, A)] = fold_picks
    del sweep
    if CHECK_SAVED:
        print(f"VALIDATION {PRETTY[k]} ({VARIANT}): {checked[0]} fold picks of the shared selection equal the saved picks;"
              f" in-sample recall and false alarms equal results.csv in {checked[1]} cells; strict in-sample means "
              + ", ".join(f"{c} {np.mean(v):.3f}" for c, v in strict_seen.items())
              + (f"; no saved picks for {sorted(unchecked)}" if unchecked else ""), flush=True)
    if LOCK_RULE:
        new = {(ch, A, f, g): c for (ch, A), chosen in held_picks.items() for c, f, g in chosen}
        same = removed = missing = 0
        for _, r in MAIN_LOD[(MAIN_LOD["benchmark"] == PRETTY[k]) & MAIN_LOD["channel"].isin(CHANNELS)].iterrows():
            if locked(k, r["pick detector"], int(r["config index"])):
                removed += 1
                continue
            key = (r["channel"], int(r["target"]), int(r["fold"]), int(r["group"]))
            if key not in new:                  # another group of the cell lost its last admissible configuration
                missing += 1
                continue
            assert new[key] == (r["pick detector"], r["variant"], int(r["config index"])), r
            same += 1
        print(f"VALIDATION {PRETTY[k]}: {same} leave-domain-out picks of the main run that the rule keeps are chosen again;"
              f" {removed} removed by the rule; {missing} in cells no longer complete", flush=True)
    unique = sorted({(k, p[0], p[1], p[2], f) for fp in picks.values() for f, p in enumerate(fp)})
    with ProcessPoolExecutor(WORKERS) as pool:
        events = dict(zip(unique, pool.map(event_job, unique, chunksize=2)))
    print(f"  {len(unique)} event runs, {time.time() - started:.0f}s", flush=True)
    jobs = sorted({(k, *c, f, g) for chosen in held_picks.values() for c, f, g in chosen})
    with ProcessPoolExecutor(WORKERS) as pool:
        per_stream = dict(zip(jobs, pool.map(stream_job, jobs, chunksize=2)))
    for (ch, A), chosen in held_picks.items():
        for c, f, g in chosen:
            pick_rows.append({"benchmark": PRETTY[k], "channel": ch, "target": A, "fold": f, "group": g, "pick detector": c[0],
                              "variant": c[1], "config index": c[2],
                              "config": json.dumps(CONFIGS[("held", k, c[0])][c[2]], sort_keys=True)})
            for row in per_stream[(k, *c, f, g)]:
                stream_rows.append((PRETTY[k], ch, A, f, g, int(row[0]), row[1], row[2], row[5], row[6]))
    print(f"  {len(jobs)} stream runs, {time.time() - started:.0f}s", flush=True)
    n_dom = len(DOMAINS[k])
    for (ch, A), fp in picks.items():
        if ch not in METHODS:
            continue
        for ref in REFERENCES:
            if (ref, A) not in picks:
                continue
            take = lambda c: np.vstack([events[(k,) + picks[(c, A)][f] + (f,)] for f in range(N_FOLDS)])
            a, r = take(ch), take(ref)
            a, r = a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))], r[np.lexsort((r[:, 2], r[:, 1], r[:, 0]))]
            assert np.array_equal(a[:, :3], r[:, :3])
            diff = (a[:, 3] - r[:, 3]).astype(float)
            pair = a[:, 1] * n_dom + a[:, 2]
            ids, cluster = np.unique(pair, return_inverse=True)
            sums, sizes = np.bincount(cluster, diff), np.bincount(cluster)
            draw = rng.integers(0, len(ids), size=(N_DRAWS, len(ids)))
            by_pair = sums[draw].sum(1) / sizes[draw].sum(1)
            w = rng.multinomial(n_dom, np.full(n_dom, 1 / n_dom), size=N_DRAWS).astype(float)
            weight = w[:, a[:, 1]] * w[:, a[:, 2]]
            total = weight.sum(1)
            by_domain = (weight @ diff)[total > 0] / total[total > 0]
            p = lambda d: min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
            inference_rows.append({"benchmark": PRETTY[k], "channel": ch, "vs": ref, "target": A, "changes": len(diff),
                                   "pairs": len(ids), "recall": a[:, 3].mean(), "ref recall": r[:, 3].mean(),
                                   "diff": diff.mean(), "pair lo": np.percentile(by_pair, 2.5), "pair hi": np.percentile(by_pair, 97.5),
                                   "pair p": p(by_pair), "domain lo": np.percentile(by_domain, 2.5),
                                   "domain hi": np.percentile(by_domain, 97.5), "domain p": p(by_domain)})
    pd.DataFrame(lod_rows).to_csv(OUT_DIR / "leave_domain_out.csv", index=False)
    pd.DataFrame(inference_rows).to_csv(OUT_DIR / "domain_inference.csv", index=False)
    pd.DataFrame(pick_rows).to_csv(OUT_DIR / "lod_picks.csv", index=False)


def paired_intervals(streams):
    """UW (and each whitened test of DOMAIN_EXTRA) against each reference on the withheld-domain picks: a stream bootstrap inside each benchmark, the same draws
    for both channels. Rows per benchmark and budget, and over benchmarks and strict budgets (scope "strict mean")."""
    rng = np.random.default_rng(SEED + 7002)
    sums = streams.groupby(["benchmark", "channel", "target", "stream"])[["changes", "caught", "false alarms", "exposed"]].sum()
    cells = {key: g.droplevel([0, 1, 2]) for key, g in sums.groupby(level=[0, 1, 2])}
    ids = {b: np.sort(streams.loc[streams["benchmark"] == b, "stream"].unique()) for b in streams["benchmark"].unique()}
    draws = {b: rng.integers(0, len(s), size=(N_DRAWS, len(s))) for b, s in ids.items()}

    def replicate(b, ch, A):
        """Recall and false alarms per 1 000 samples: the point value and every draw."""
        t = cells[(b, ch, A)].reindex(ids[b], fill_value=0).to_numpy(float)
        pick = lambda x: (x[draws[b]].sum(1))
        point = (t[:, 1].sum() / t[:, 0].sum(), 1000 * t[:, 2].sum() / t[:, 3].sum())
        return point, pick(t[:, 1]) / np.maximum(pick(t[:, 0]), 1), 1000 * pick(t[:, 2]) / np.maximum(pick(t[:, 3]), 1)

    def row(scope, target, ref, a, r, fa_a, fa_r, pa, pr, method="uw"):
        d, dfa = a - r, fa_a - fa_r
        two_sided = lambda x: min(1.0, 2 * (1 + min((x <= 0).sum(), (x >= 0).sum())) / (len(x) + 1))
        return {"scope": scope, "target": target, "channel": method, "vs": ref, "recall": pa[0], "ref recall": pr[0],
                "recall diff": pa[0] - pr[0], "recall lo": np.percentile(d, 2.5), "recall hi": np.percentile(d, 97.5),
                "recall p": two_sided(d), "fa per 1000": pa[1], "ref fa per 1000": pr[1], "fa diff": pa[1] - pr[1],
                "fa lo": np.percentile(dfa, 2.5), "fa hi": np.percentile(dfa, 97.5), "fa p": two_sided(dfa)}

    rows = []
    for method in PAIRED_METHODS:
        for ref in [c for c in PAIRED_REFERENCES + ["uw"] if c in set(streams["channel"]) and c != method]:
            shared = [(b, A) for (b, ch, A) in cells if ch == method and (b, ref, A) in cells]
            for b, A in shared:
                pa, a, fa = replicate(b, method, A)
                pr, r, fr = replicate(b, ref, A)
                rows.append(row(b, A, ref, a, r, fa, fr, pa, pr, method))
            strict = [(b, A) for b, A in shared if A in STRICT]
            if strict:
                parts = [(replicate(b, method, A), replicate(b, ref, A)) for b, A in strict]
                mean = lambda i, j: np.mean([p[i][j] for p in parts], axis=0)
                rows.append(row(SUMMARY, len(strict), ref,
                                np.mean([p[0][1] for p in parts], axis=0), np.mean([p[1][1] for p in parts], axis=0),
                                np.mean([p[0][2] for p in parts], axis=0), np.mean([p[1][2] for p in parts], axis=0),
                                (mean(0, 0)[0], mean(0, 0)[1]), (mean(1, 0)[0], mean(1, 0)[1]), method))
    return pd.DataFrame(rows)


streams = pd.DataFrame(stream_rows, columns=["benchmark", "channel", "target", "fold", "group", "stream", "changes", "caught",
                                             "false alarms", "exposed"])
streams.to_csv(OUT_DIR / "lod_streams.csv.gz", index=False)
paired = paired_intervals(streams)
paired.to_csv(OUT_DIR / "lod_paired.csv", index=False)
if len(paired):                         # empty when the run holds UW alone
    print(paired[paired["scope"] == SUMMARY].round(3).to_string(index=False))
print(pd.DataFrame(lod_rows).groupby("channel")[["recall shared", "recall unseen"]].mean().round(3).to_string())
