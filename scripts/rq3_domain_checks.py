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

LOD_MAP=group (with RQ3_V2=1, DOMAIN_EXTRA, fixed budgets; any variant): leave-domain-out selection in which the tail-mapped
channels (ks, mmd, bbsd and the shift tests of DOMAIN_EXTRA that DOMAIN_CHANNELS holds) see no more of the withheld group
than UW does. For each fold f and group g their raw statistics (signals_raw/) are mapped through a pool of the positions of
fold f's tuning streams whose window pair [p - R - T, p] holds no sample of a domain of g (every tenth scored position, as
the other maps); the pick without g is chosen and scored under that map. The shared pick of each fold is the paper's own,
under that fold's tuning map (fold_map/). Channels without a map are selected as in the saved run. Writes
<root>/domain_checks_shift_groupmap/ (refuses to start if it exists): leave_domain_out.csv, lod_picks.csv,
lod_streams.csv.gz, lod_paired.csv as above (no domain-level inference), groupmap_pools.csv (pool sizes per channel, pair,
fold and group) and manifest.json; LOD_MAP_SUFFIX=_<name> writes <root>/domain_checks_shift_groupmap_<name>/ instead, for
a run of other channels beside it. VALIDATION lines, each an assertion: the pooled map rebuilt from the raw statistics
equals the stored signals; the shared picks of the mapped channels equal fold_map/ and rescore to its counts; under the
pooled map their leave-domain-out picks and rows equal the saved run's; the channels without a map give the saved run's
picks and rows; with every benchmark of the saved run, UW's paired rows against them equal its lod_paired.csv.
    RQ3_V2=1 LOD_MAP=group RQ3_BENCH=terra DOMAIN_EXTRA=ks_uw,ks_pre DOMAIN_CHANNELS=uw,px,pu,ks_uw,ks_pre \
        CHECK_WORKERS=6 RQ3_OUT=<scratch> python scripts/rq3_domain_checks.py               # smoke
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
LOD_MAP = os.environ.get("LOD_MAP", "pooled")
assert LOD_MAP in ("pooled", "group"), f"LOD_MAP={LOD_MAP}: pooled or group"
GROUP_MAP = LOD_MAP == "group"
TAIL_MAPPED = ["ks", "mmd", "bbsd", "ks_uw", "ks_pre", "mmd_uw", "mmd_pre"]     # the channels read through Eq. pscore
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
    OUT_DIR = TREE / ("domain_checks_shift_groupmap" + os.environ.get("LOD_MAP_SUFFIX", "") if GROUP_MAP else "domain_checks_shift")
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
if GROUP_MAP:
    assert EXTRA and MODE == "budget" and not LOCK_RULE, "LOD_MAP=group: RQ3_V2=1, DOMAIN_EXTRA, fixed budgets"
    assert not os.environ.get("DOMAIN_PAIRS"), "LOD_MAP=group is checked against the saved run over the full grid"
    assert not OUT_DIR.exists(), f"{OUT_DIR} exists"
    # the saved leave-domain-out run of this variant (pooled map), which the channels without a map must reproduce
    SAVED_LOD = [SAVED_TREE / d for d in (["domain_checks_shift"] if VARIANT else ["domain_checks", "domain_checks_shift"])]
    for d in SAVED_LOD:
        assert (d / "lod_paired.csv").exists(), f"{d} holds no finished leave-domain-out run"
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
CHECK_SAVED = bool(VARIANT) or GROUP_MAP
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


def prepare(k, o, v, det, gmap, values=None):
    """What a stream's scoring needs and no configuration changes. `values`: a detector input made elsewhere (LOD_MAP=group)."""
    G = max(gmap.values()) + 1
    n0 = WARMUP[k]
    order = ORDERS[k][o]
    values, scale = p_input(k, o, v, det) if values is None else (values, 1)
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


# ------------------------------------------------------------------ LOD_MAP=group: a tail map per fold and withheld group
RAW = {}                     # (benchmark, channel) -> per stream {base: raw statistic}, loaded before each benchmark's pool
POOL_STEP = 10               # as rq3_common.map_signals and rq3_fold_map.py: every tenth scored position


def load_raw(k, ch):
    raw_dir = RAW_DIR[ch]
    out = []
    for o in range(len(ORDERS[k])):
        with np.load(raw_dir / f"{k}_{o:03d}.npz") as z:
            out.append({v: z[v] for v in z.files if v.startswith(ch + "|")})
    return out


def clean_mask(k, o, base, g, gmap):
    """Pool positions of stream o (every tenth from the warm-up on) whose window pair holds no sample of group g: the
    statistic stored at position p is computed on the R + T samples before it, so [p - R - T, p] is checked."""
    _, R, T = base.split("|")
    n0, order = WARMUP[k], ORDERS[k][o]
    n = len(RAW[(k, base.split("|")[0])][o][base])
    p = np.arange(n0, n, POOL_STEP)
    bounds = SIGNALS[(k, o)]["boundaries"]
    seg_lo = np.searchsorted(bounds, np.maximum(p - int(R) - int(T), 0), side="right")
    seg_hi = np.searchsorted(bounds, p, side="right")
    inside = np.r_[0, np.cumsum([gmap[d] == g for d in order])]
    return inside[seg_hi + 1] - inside[seg_lo] == 0


def map_pools(k, ch, base, gmap):
    """The pools a base is mapped with: every stream ("pooled", the saved runs' map), each fold's tuning streams
    (("tune", f), the paper's in-sample map, rq3_fold_map.py) and, for each fold and withheld group, the positions of
    that fold's tuning streams whose window pair holds no sample of the group (("group", f, g))."""
    raw, n0 = RAW[(k, ch)], WARMUP[k]
    G = max(gmap.values()) + 1
    every = range(len(ORDERS[k]))
    pools = {("pooled",): np.concatenate([raw[o][base][n0::POOL_STEP] for o in every])}
    masks = {(o, g): clean_mask(k, o, base, g, gmap) for o in every for g in range(G)}
    for f in range(N_FOLDS):
        tuning = TUNING_ORDERS[(k, f)]
        pools[("tune", f)] = np.concatenate([raw[o][base][n0::POOL_STEP] for o in tuning])
        for g in range(G):
            pools[("group", f, g)] = np.concatenate([raw[o][base][n0::POOL_STEP][masks[(o, g)]] for o in tuning])
    return {name: np.sort(pool) for name, pool in pools.items()}


def mapped_input(k, values, v, det):
    """p_input on a tail score made here: the same slicing, flags and quantisation."""
    series = values[WARMUP[k]:].astype(np.float64)
    if det in BINARY_ONLY:
        return (series >= int(v.partition("#f")[2]) / 100.0).astype(np.int64)
    if det == "KSWIN":
        return np.clip(np.round(series * (N_BINS - 1)), 0, N_BINS - 1).astype(np.int64)
    return series


def group_sweep_job(job):
    """One tail-mapped base on one detector under every map of map_pools, every flag level of it at once. A stream's
    counts are computed once per distinct detector input, so maps that give a stream the same flags share the runs.
    Per variant: P, Q as sweep_job under the pooled map; PT[f] (configs, folds, 6) plain counts under fold f's tuning map
    and QT[f] (configs, groups, 6) the counts on fold f's events touching each group under it; S[f, g] (configs, 6) the
    tuning-fold counts away from group g and H[f, g] fold f's counts touching g, both under the map of (f, g)."""
    k, ch, base, det = job
    variants = [v for v in p_variants(k, ch, det) if v.partition("#f")[0] == base]
    configs = CONFIGS[("held", k, det)]
    gmap = groups_of(k)
    G, C, F = max(gmap.values()) + 1, len(configs), N_FOLDS
    pools = map_pools(k, ch, base, gmap)
    fold_of_order = {o: f for f in range(F) for o in FOLDS[k][f]}
    out = {v: {"P": np.zeros((C, F, 6)), "Q": np.zeros((C, F, G, 2, 6), dtype=np.float32), "PT": np.zeros((F, C, F, 6)),
               "QT": np.zeros((F, C, G, 6)), "S": np.zeros((F, G, C, 6)), "H": np.zeros((F, G, C, 6))} for v in variants}
    runs = inputs = 0
    for o in range(len(ORDERS[k])):
        fo, cache = fold_of_order[o], {}
        for name, pool in pools.items():
            scores = tail_score(np, RAW[(k, ch)][o][base], pool)
            for v in variants:
                values = mapped_input(k, scores, v, det)
                key = (values.dtype.str, len(values), hash(values.tobytes()))
                inputs += 1
                if key not in cache:
                    prepared = prepare(k, o, v, det, gmap, values)
                    done = [counts(k, o, det, config, prepared) for config in configs]
                    cache[key] = (np.array([d[0] for d in done], dtype=np.float64), np.array([d[1] for d in done]))
                    runs += 1
                plain, grouped = cache[key]
                acc = out[v]
                if name[0] == "pooled":
                    acc["P"][:, fo] += plain
                    acc["Q"][:, fo] += grouped
                elif name[0] == "tune":
                    f = name[1]
                    acc["PT"][f, :, fo] += plain
                    if fo == f:
                        acc["QT"][f] += grouped[:, :, 1, :]
                else:
                    f, g = name[1], name[2]
                    if fo == f:
                        acc["H"][f, g] += grouped[:, g, 1, :]
                    else:
                        acc["S"][f, g] += grouped[:, g, 0, :]
    return out, runs, inputs


def group_stream_job(job):
    """A pick of the map of (f, g) on fold f's streams: per stream, the counts on the changes and stretches touching g."""
    k, ch, det, v, c, f, g = job
    gmap = groups_of(k)
    base, raw = v.partition("#f")[0], RAW[(k, ch)]
    pool = np.sort(np.concatenate([raw[o][base][WARMUP[k]::POOL_STEP][clean_mask(k, o, base, g, gmap)]
                                   for o in TUNING_ORDERS[(k, f)]]))
    config = CONFIGS[("held", k, det)][c]
    rows = []
    for o in FOLDS[k][f]:
        values = mapped_input(k, tail_score(np, RAW[(k, ch)][o][v.partition("#f")[0]], pool), v, det)
        rows.append((o, *counts(k, o, det, config, prepare(k, o, v, det, gmap, values))[1][g, 1]))
    return np.array(rows)


if GROUP_MAP:
    from rq3_common import tail_score
    MAPPED_HERE = [c for c in CHANNELS if c in TAIL_MAPPED]
    assert MAPPED_HERE, "LOD_MAP=group needs a tail-mapped channel in DOMAIN_CHANNELS"
    RAW_DIR = {c: SAVED_TREE / "signals_raw" / c if c in BASELINES else SAVED_TREE / "signals_raw" / "shift_features" / c
               for c in MAPPED_HERE}
    for c, d in RAW_DIR.items():
        assert d.is_dir(), f"{d}: no raw statistics for {c}"
        assert not VARIANT or VARIANT in d.resolve().parts, f"{d} is not a {VARIANT} statistic"
    read = lambda name: pd.concat([pd.read_csv(d / name) for d in SAVED_LOD]).drop_duplicates(
        ["benchmark", "channel", "target"] + (["fold", "group"] if name == "lod_picks.csv" else []), keep="last")
    SAVED_UNSEEN, SAVED_LOD_PICKS = read("leave_domain_out.csv"), read("lod_picks.csv")
    FOLD_TREE = SAVED_TREE / "fold_map"
    FOLD_PICKS = pd.read_csv(FOLD_TREE / "chosen_configs.csv.gz")
    FOLD_PICKS = FOLD_PICKS[(FOLD_PICKS["detector"] == "ANY") & (FOLD_PICKS["mode"] == "budget")]
    FOLD_RES = pd.read_csv(FOLD_TREE / "results.csv")
    FOLD_RES = FOLD_RES[(FOLD_RES["detector"] == "ANY") & (FOLD_RES["mode"] == "budget")]
    assert set(MAPPED_HERE) <= set(FOLD_PICKS["channel"]), f"{FOLD_TREE} lacks {sorted(set(MAPPED_HERE) - set(FOLD_PICKS['channel']))}"
    pool_rows, validation = [], {}
    print(f"LOD_MAP=group: tail maps rebuilt per fold and withheld group for {MAPPED_HERE}; raw statistics from "
          + ", ".join(str(d.relative_to(ROOT)) for d in RAW_DIR.values()), flush=True)


def same_number(a, b):
    return abs(float(a) - float(b)) < 1e-9


def group_selection(k, ch, out, index_members):
    """Leave-domain-out selection of one tail-mapped channel. The shared pick of each fold is the paper's own, under
    that fold's tuning map, and is checked against fold_map/; the pick without group g is chosen and scored under the
    map of (f, g). The same selection under the pooled map is checked against the saved run's picks and rows."""
    bench = PRETTY[k]
    G = max(groups_of(k).values()) + 1
    index = [(det, v, c) for det, v in index_members for c in range(len(CONFIGS[("held", k, det)]))]
    axis = {"P": 0, "Q": 0, "PT": 1, "QT": 1, "S": 2, "H": 2}         # the configuration axis of each array
    stack = lambda key: np.concatenate([out[(det, v)][key] for det, v in index_members], axis=axis[key])
    P, Q, PT, QT, S, H = (stack(x) for x in ("P", "Q", "PT", "QT", "S", "H"))
    Q = Q.astype(np.float64)
    checked = {"fold map picks": 0, "fold map cells": 0, "pooled picks": 0, "pooled rows": 0}
    rows, held = [], []
    for A in TARGETS:
        # the paper's in-sample picks under each fold's tuning map: fold_map/chosen_configs and fold_map/results
        saved = FOLD_PICKS[(FOLD_PICKS["benchmark"] == bench) & (FOLD_PICKS["channel"] == ch) & (FOLD_PICKS["target"] == A)]
        shared, insample = [], np.zeros(6)
        for f in range(N_FOLDS):
            other = [j for j in range(N_FOLDS) if j != f]
            pick = p_choose(table([PT[f][:, other].sum(axis=1)], index), MODE, A)
            shared.append(pick)
            r = saved[saved["fold"] == f]
            assert (pick is None) == (len(r) == 0), (bench, ch, A, f, pick, len(r))
            if pick is not None:
                assert pick == (r["pick detector"].iloc[0], r["variant"].iloc[0], int(r["config index"].iloc[0])), (bench, ch, A, f, pick)
                insample += PT[f][index.index(pick), f]
                checked["fold map picks"] += 1
        res = FOLD_RES[(FOLD_RES["benchmark"] == bench) & (FOLD_RES["channel"] == ch) & (FOLD_RES["target"] == A)]
        if all(p is not None for p in shared) and len(res):
            want = tuple(int(res[c].iloc[0]) for c in ("drifts", "caught", "false alarms"))
            assert (int(insample[0]), int(insample[1]), int(insample[4])) == want, (bench, ch, A, insample, want)
            checked["fold map cells"] += 1
        # leave-domain-out under the map of (f, g); the same events scored for the shared pick under the tuning map
        own, same, complete, picks = np.zeros(6), np.zeros(6), True, []
        for f in range(N_FOLDS):
            if shared[f] is None:
                complete = False
                break
            s = index.index(shared[f])
            for g in range(G):
                c = p_choose(table([S[f, g]], index), MODE, A)
                if c is None:
                    complete = False
                    continue
                own += H[f, g][index.index(c)]
                same += QT[f][s, g]
                picks.append((c, f, g))
        if complete and own[0]:
            held.append((A, picks))
            rows.append({"benchmark": bench, "channel": ch, "target": A, "recall shared": same[1] / same[0],
                         "recall unseen": own[1] / own[0], "fa per 1000 shared": 1000 * same[4] / same[5],
                         "fa per 1000 unseen": 1000 * own[4] / own[5]})
        # the saved run's selection, pooled map: same picks, same rows
        p_own, p_same, p_complete = np.zeros(6), np.zeros(6), True
        for f in range(N_FOLDS):
            other = [j for j in range(N_FOLDS) if j != f]
            sp = p_choose(table([P[:, other].sum(axis=1)], index), MODE, A)
            if sp is None:
                p_complete = False
                break
            for g in range(G):
                c = p_choose(table([Q[:, other, g, 0, :].sum(axis=1)], index), MODE, A)
                if c is None:
                    p_complete = False
                    continue
                r = SAVED_LOD_PICKS[(SAVED_LOD_PICKS["benchmark"] == bench) & (SAVED_LOD_PICKS["channel"] == ch)
                                    & (SAVED_LOD_PICKS["target"] == A) & (SAVED_LOD_PICKS["fold"] == f) & (SAVED_LOD_PICKS["group"] == g)]
                if len(r):
                    assert c == (r["pick detector"].iloc[0], r["variant"].iloc[0], int(r["config index"].iloc[0])), (bench, ch, A, f, g, c)
                    checked["pooled picks"] += 1
                p_own += Q[index.index(c), f, g, 1, :]
                p_same += Q[index.index(sp), f, g, 1, :]
        r = SAVED_UNSEEN[(SAVED_UNSEEN["benchmark"] == bench) & (SAVED_UNSEEN["channel"] == ch) & (SAVED_UNSEEN["target"] == A)]
        assert (p_complete and p_own[0] > 0) == (len(r) == 1), (bench, ch, A, "pooled cell completeness")
        if len(r):
            got = (p_same[1] / p_same[0], p_own[1] / p_own[0], 1000 * p_same[4] / p_same[5], 1000 * p_own[4] / p_own[5])
            want = [r[c].iloc[0] for c in ("recall shared", "recall unseen", "fa per 1000 shared", "fa per 1000 unseen")]
            assert all(same_number(a, b) for a, b in zip(got, want)), (bench, ch, A, got, want)
            checked["pooled rows"] += 1
    return rows, held, checked


lod_rows, inference_rows, pick_rows, stream_rows = [], [], [], []
rng = np.random.default_rng(SEED + 7001)
for k in BENCHMARKS:
    started = time.time()
    group_held = {}
    if GROUP_MAP:
        RAW.clear()
        for ch in MAPPED_HERE:                  # loaded before the workers fork, so every worker reads them
            RAW[(k, ch)] = load_raw(k, ch)
        n0, worst, series = WARMUP[k], 0.0, 0
        for ch in MAPPED_HERE:                  # the pooled map rebuilt from the raw statistics is the stored signal
            for base in RAW[(k, ch)][0]:
                pool = np.sort(np.concatenate([x[base][n0::POOL_STEP] for x in RAW[(k, ch)]]))
                for o in range(len(ORDERS[k])):
                    worst = max(worst, float(np.abs(tail_score(np, RAW[(k, ch)][o][base], pool) - SERIES[(k, o)][base]).max()))
                    series += 1
        assert worst < 1e-6, (PRETTY[k], worst)
        print(f"VALIDATION {PRETTY[k]}: the pooled map rebuilt from the raw statistics equals the stored signals on"
              f" {series} series (largest difference {worst:.1e})", flush=True)
        gmap = groups_of(k)
        for ch in MAPPED_HERE:
            for base in RAW[(k, ch)][0]:
                pools = map_pools(k, ch, base, gmap)
                for (kind, *rest), pool in pools.items():
                    if kind == "group":
                        f, g = rest
                        pool_rows.append({"benchmark": PRETTY[k], "channel": ch, "pair": base.split("|", 1)[1], "fold": f,
                                          "group": g, "tuning positions": len(pools[("tune", f)]), "group positions": len(pool)})
    jobs = sorted({(k, v, det) for ch in CHANNELS if ch not in (MAPPED_HERE if GROUP_MAP else [])
                   for det in DETS for v in p_variants(k, ch, det)})
    with ProcessPoolExecutor(WORKERS) as pool:
        sweep = dict(zip(jobs, pool.map(sweep_job, jobs, chunksize=4)))
    print(f"{PRETTY[k]}: {len(jobs)} sweeps, {time.time() - started:.0f}s", flush=True)
    G = max(groups_of(k).values()) + 1
    picks, held_picks = {}, {}
    checked, unchecked, strict_seen = [0, 0], set(), {}
    for ch in CHANNELS:
        members = [(det, v) for det in DETS for v in p_variants(k, ch, det)]
        if GROUP_MAP and ch in MAPPED_HERE:
            gjobs = sorted({(k, ch, v.partition("#f")[0], det) for det, v in members})
            with ProcessPoolExecutor(WORKERS) as pool:
                done = list(pool.map(group_sweep_job, gjobs, chunksize=1))
            out = {(det, v): acc for (_, _, _, det), (got, _, _) in zip(gjobs, done) for v, acc in got.items()}
            runs, inputs = sum(d[1] for d in done), sum(d[2] for d in done)
            rows, held, n_checked = group_selection(k, ch, out, members)
            del out, done
            lod_rows.extend(rows)
            group_held[ch] = held
            validation.setdefault(PRETTY[k], {})[ch] = n_checked
            print(f"  {ch}: {len(gjobs)} map sweeps, {runs:,} detector inputs run of {inputs:,} ({runs / inputs:.0%}); "
                  f"VALIDATION {PRETTY[k]} {ch}: " + ", ".join(f"{n} {what}" for what, n in n_checked.items())
                  + f" equal the saved ones; {time.time() - started:.0f}s", flush=True)
            continue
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
    if GROUP_MAP:
        # the channels without a tail map are selected as in the saved run: same picks, same rows
        rows_here = [r for r in lod_rows if r["benchmark"] == PRETTY[k] and r["channel"] not in MAPPED_HERE]
        for r in rows_here:
            w = SAVED_UNSEEN[(SAVED_UNSEEN["benchmark"] == r["benchmark"]) & (SAVED_UNSEEN["channel"] == r["channel"])
                             & (SAVED_UNSEEN["target"] == r["target"])]
            assert len(w) == 1 and all(same_number(r[c], w[c].iloc[0]) for c in ("recall shared", "recall unseen",
                                       "fa per 1000 shared", "fa per 1000 unseen")), (r, w)
        n_picks = 0
        for (ch, A), chosen in held_picks.items():
            for c, f, g in chosen:
                w = SAVED_LOD_PICKS[(SAVED_LOD_PICKS["benchmark"] == PRETTY[k]) & (SAVED_LOD_PICKS["channel"] == ch)
                                    & (SAVED_LOD_PICKS["target"] == A) & (SAVED_LOD_PICKS["fold"] == f) & (SAVED_LOD_PICKS["group"] == g)]
                assert len(w) == 1 and c == (w["pick detector"].iloc[0], w["variant"].iloc[0], int(w["config index"].iloc[0])), (ch, A, f, g, c)
                n_picks += 1
        unmapped = sorted({r["channel"] for r in rows_here})
        print(f"VALIDATION {PRETTY[k]}: channels without a tail map {unmapped}: {len(rows_here)} leave-domain-out rows and"
              f" {n_picks} picks equal the saved run's", flush=True)
        picks = {}                              # no domain-level inference in this run
    unique = sorted({(k, p[0], p[1], p[2], f) for fp in picks.values() for f, p in enumerate(fp)})
    with ProcessPoolExecutor(WORKERS) as pool:
        events = dict(zip(unique, pool.map(event_job, unique, chunksize=2)))
    print(f"  {len(unique)} event runs, {time.time() - started:.0f}s", flush=True)
    jobs = sorted({(k, *c, f, g) for chosen in held_picks.values() for c, f, g in chosen})
    with ProcessPoolExecutor(WORKERS) as pool:
        per_stream = dict(zip(jobs, pool.map(stream_job, jobs, chunksize=2)))
    for ch, held in group_held.items():        # LOD_MAP=group: the tail-mapped channels, each pick under its own map
        gjobs = sorted({(k, ch, *c, f, g) for _, chosen in held for c, f, g in chosen})
        with ProcessPoolExecutor(WORKERS) as pool:
            done = dict(zip(gjobs, pool.map(group_stream_job, gjobs, chunksize=2)))
        for A, chosen in held:
            held_picks[(ch, A)] = chosen
            for c, f, g in chosen:
                per_stream[(k, *c, f, g, ch)] = done[(k, ch, *c, f, g)]
    for (ch, A), chosen in held_picks.items():
        for c, f, g in chosen:
            pick_rows.append({"benchmark": PRETTY[k], "channel": ch, "target": A, "fold": f, "group": g, "pick detector": c[0],
                              "variant": c[1], "config index": c[2],
                              "config": json.dumps(CONFIGS[("held", k, c[0])][c[2]], sort_keys=True)})
            for row in per_stream[(k, *c, f, g, ch) if ch in group_held else (k, *c, f, g)]:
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
    if not GROUP_MAP:
        pd.DataFrame(inference_rows).to_csv(OUT_DIR / "domain_inference.csv", index=False)
    else:
        pd.DataFrame(pool_rows).to_csv(OUT_DIR / "groupmap_pools.csv", index=False)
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
if GROUP_MAP:
    # UW against the channels without a tail map: the saved run's paired rows, when the run holds the same benchmarks
    saved_paired = pd.concat([pd.read_csv(d / "lod_paired.csv") for d in SAVED_LOD]).drop_duplicates(
        ["scope", "target", "channel", "vs"], keep="last")
    if set(streams["benchmark"]) == set(SAVED_UNSEEN["benchmark"]):
        mine = paired[(paired["channel"] == "uw") & ~paired["vs"].isin(MAPPED_HERE)]
        both = mine.merge(saved_paired, on=["scope", "target", "channel", "vs"], suffixes=("", " saved"))
        assert len(both) == len(mine) > 0, (len(both), len(mine))
        for c in ("recall diff", "recall lo", "recall hi", "fa diff", "fa lo", "fa hi"):
            assert np.allclose(both[c], both[c + " saved"], rtol=0, atol=1e-12), c
        print(f"VALIDATION paired: {len(both)} rows of UW against {sorted(set(mine['vs']))} equal the saved lod_paired.csv",
              flush=True)
    else:
        print("paired rows not compared with the saved run: a subset of its benchmarks draws other bootstrap streams", flush=True)
    import subprocess
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    (OUT_DIR / "manifest.json").write_text(json.dumps({
        "script": "scripts/rq3_domain_checks.py", "commit": commit, "variant": VARIANT or "seed 0", "seed": SEED,
        "backbone": BACKBONE, "benchmarks": [PRETTY[k] for k in BENCHMARKS], "channels": CHANNELS,
        "tail-mapped channels": MAPPED_HERE, "groups": N_GROUPS, "pool step": POOL_STEP,
        "map": "per fold f and withheld group g: every tenth scored position of fold f's tuning streams whose window pair"
               " [p - R - T, p] holds no sample of a domain of g; shared picks under fold f's tuning map (fold_map/)",
        "bootstrap draws": N_DRAWS, "paired generator": SEED + 7002, "validation": validation,
        "saved run": [str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d) for d in SAVED_LOD]}, indent=1))
