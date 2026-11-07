"""Builds ddm_in_the_wilds/notebooks/rq3.ipynb.

RQ3: a monitoring channel that has been shown, on labelled source units, what an ordinary
change of unit (slide, plate, camera-day, article, site) looks like. Does the classifier two-sample
test on features whitened against that unit-to-unit variation, averaged with the same test on
plain features (pu) and with the paper's C2ST (cpu), catch more domain changes than the paper's
C2ST channel and the standard label-free shift tests at the same false-alarm budget, and raise
fewer false alarms at the same recall?

The notebook reuses the RQ2 notebook's code cells unchanged for loading, streams, folds, the five
detectors, the configuration grids and the scoring (taken from build_rq2_representation.py at
build time), and the functions of the RQ3 runner (builders/rq3_paired.py) that produced
the reported numbers. It imports nothing from scripts/.

Inputs: cache/<key>_cache.npz, <key>_feat.npz (as RQ2) and <key>_phys.npz (colour and
acquisition statistics), <key>_layers.npz (ResNet-50 layer 1-2 channel statistics; for
CivilComments the encoder's first two hidden layers).
Outputs: results/rq3/ (random-fold ablation in results/rq3/random/; robustness variants in
results/rq3/<variant>/), figures/rq3/; signal caches results/rq3/signals/.
"""
import ast
import re
import types
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

RQ2_BUILDER = HERE / "build_rq2_representation.py"
RUNNER = HERE / "rq3_paired.py"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


def rq2_cells():
    """Code cells of the RQ2 builder, collected without writing rq2.ipynb."""
    made = lambda kind: (lambda text: types.SimpleNamespace(cell_type=kind, source=text))
    stub = types.ModuleType("nbformat")
    stub.v4 = types.SimpleNamespace(new_markdown_cell=made("markdown"), new_code_cell=made("code"),
                                    new_notebook=lambda cells: types.SimpleNamespace(metadata={}))
    stub.write = lambda *a, **k: None
    real = sys.modules.get("nbformat")
    sys.modules["nbformat"] = stub
    ns = {"__name__": "rq2_builder", "__file__": str(RQ2_BUILDER)}
    exec(compile(RQ2_BUILDER.read_text(), str(RQ2_BUILDER), "exec"), ns)
    sys.modules["nbformat"] = real
    return [c.source for c in ns["cells"] if c.cell_type == "code"]


RQ2 = rq2_cells()


def rq2(head):
    return next(s for s in RQ2 if s.strip().startswith(head))


RUNNER_SRC = RUNNER.read_text()
RUNNER_AST = ast.parse(RUNNER_SRC)


def fn(name):
    """Source of one top-level function of the pilot runner (decorators included)."""
    node = next(n for n in RUNNER_AST.body if isinstance(n, ast.FunctionDef) and n.name == name)
    start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
    lines = RUNNER_SRC.splitlines()[start - 1:node.end_lineno]
    return "\n".join(lines)


def edit(src, old, new):
    assert old in src, f"edit target not found: {old[:60]!r}"
    return src.replace(old, new, 1)


# ----------------------------------------------------------------------------- title
md(r"""
# RQ3 — a channel that knows what a unit change looks like

The RQ2 channel is a two-window classifier two-sample test (C2ST) on ResNet-50 activations. It
fires on every change of distribution, and inside one domain the distribution changes every time
the stream moves to a new unit (slide, plate, camera-day, article). Those unit changes are not
domain changes, and they are what spends the false-alarm budget.

This notebook adds two channels and two means:

* **px**: a cross-fitted C2ST (out-of-fold AUC, three folds) on the first 32 principal
  components of the activations plus seven colour (or text-surface) statistics, both fitted
  on the stream's warm-up prefix.
* **uw**: the same test on features learned once on labelled source units (PRE), whitened
  by the covariance of unit means around their domain mean on PRE. Directions along which units
  routinely differ are shrunk; directions along which they agree are stretched.
* **pu**: the mean of px and uw, window pair by window pair; **cpu**: the mean of the paper's c2st
  score, px and uw.

The folds of px and uw are contiguous: fold f is the f-th third of each window, so near-duplicate
neighbours (camera-trap bursts, adjacent patches) stay on one side of every split. Section 8 runs
the random-fold version as an ablation. Three standard label-free shift tests (Rabanser et al. 2019)
are run as baselines through the same protocol: **ks** (univariate KS on the 32 components,
Bonferroni), **mmd** (Gaussian-kernel MMD standardised against label permutations) and **bbsd**
(KS on the deployed model's confidence, margin and entropy, Bonferroni).

Environment variables select a robustness variant: `RQ3_SEED` (block sample, orders, folds) and
`RQ3_BACKBONE=dinov2` (DINOv2 ViT-S/14 for the images, all-mpnet-base-v2 for CivilComments). A variant
writes to `results/rq3/<variant>/`. fMoW was added after the method was fixed and confirms it.

PRE units are whole source units with labels; they are removed from every stream, and the
paper's channels (error and c2st) are recomputed on the same PRE-free streams, so every
comparison is paired: same streams, same folds, same detectors, same selection rule.
""")

# ----------------------------------------------------------------------------- setup
md("## 1. Setup")
setup = rq2("import os")
setup = edit(setup, """
if os.environ.get("RQ2_SEED"):                   # robustness runs: orders, block sample, folds
    SEED = int(os.environ["RQ2_SEED"])
    RESULTS, FIGURES = RESULTS / f"seed{SEED}", FIGURES / f"seed{SEED}"
    SIGNAL_CACHE, SIGNAL_CACHE_1 = RESULTS / "signals", RESULTS / "signals_step1"
    for d in (RESULTS, FIGURES, SIGNAL_CACHE, SIGNAL_CACHE_1):
        d.mkdir(parents=True, exist_ok=True)
""", "")  # RQ3 has its own seed variants
setup = edit(setup, 'RESULTS = ROOT / "results" / "rq2"', 'RESULTS = ROOT / "results" / "rq3"')
setup = edit(setup, 'FIGURES = ROOT / "figures" / "rq2"', 'FIGURES = ROOT / "figures" / "rq3"')
setup = edit(setup, 'SIGNAL_CACHE = RESULTS / "signals"            # step-10 signals, every (R, T) in the grid',
             'SIGNAL_CACHE = RESULTS / "signals" / "paper"  # the paper\'s channels on the PRE-free streams')
setup = edit(setup, 'SIGNAL_CACHE_1 = RESULTS / "signals_step1"    # step-1 signals, one (R, T) per benchmark\n', '')
setup = edit(setup, "for d in (RESULTS, FIGURES, SIGNAL_CACHE, SIGNAL_CACHE_1):", "for d in (RESULTS, FIGURES, SIGNAL_CACHE):")
setup = setup.replace("results/rq2/", "results/rq3/").replace("figures/rq2/", "figures/rq3/")
setup = edit(setup, "SEED = 0\n", """SEED = int(os.environ.get("RQ3_SEED", 0))           # robustness runs: block sample, orders, folds
BACKBONE = os.environ.get("RQ3_BACKBONE", "rn50")  # robustness runs: second frozen backbone (dinov2)
VARIANT = "" if (SEED, BACKBONE) == (0, "rn50") else "_".join(
    ([BACKBONE] if BACKBONE != "rn50" else []) + ([f"seed{SEED}"] if SEED else []))
MAIN = not VARIANT                                  # the ablation and the diagnostics run on the main variant only
if VARIANT:
    RESULTS, FIGURES = RESULTS / VARIANT, FIGURES / VARIANT
    SIGNAL_CACHE = RESULTS / "signals" / "paper"
    for d in (RESULTS, FIGURES, SIGNAL_CACHE):
        d.mkdir(parents=True, exist_ok=True)
""")
setup = edit(setup, '    frame.to_csv(RESULTS / f"{name}.csv", index=False)\n',
             '    if MAIN and os.environ.get("RQ3_BENCH"):        # a subset run never replaces the main tables\n'
             '        return frame\n    frame.to_csv(RESULTS / f"{name}.csv", index=False)\n')
setup += ('\nCHANNEL_COLOUR.update({"c2stfg": "#d98c7a", "px": "#2a78d6", "uw": "#2e8b57", "pu": "#7b52ab",\n'
          '                       "cpu": "#2b2b2b", "ks": "#9a9a9a", "mmd": "#6f6f6f", "bbsd": "#b8a36b"})\n')
code(setup)

# ----------------------------------------------------------------------------- data
md(r"""
## 2. Data: the RQ2 loader, then PRE units out

The RQ2 loader runs unchanged. The PRE units are then chosen per benchmark and removed:

* Camelyon17: in each of the three source hospitals (id_val), the largest slides stay in the
  stream pool until it holds 1.1 x 2,000 rows; the remaining slides are PRE.
* Terra Incognita: every other camera-day of the source location.
* RxRx1: every other source experiment (id_test).
* CivilComments, iWildCam, fMoW: the PRE units were drawn from the training split when the cache
  was built (split "pre": train articles of the four stream publications that never reach a
  stream; every other camera-day of the eight largest training locations; every other train site
  of the four stream regions). They are outside the evaluation splits, so the streams are
  unchanged.
""")
data = rq2("BENCHMARKS = [")
data = edit(data, '"civil", "iwildcam"]', '"civil", "iwildcam", "fmow"]\n'
            'BENCHMARKS = os.environ.get("RQ3_BENCH", ",".join(BENCHMARKS)).split(",")  # robustness runs: a subset')
data = edit(data, 'feat["rn50"]', 'feat[BACKBONE]')
code(data)

code(r'''
from scipy.linalg import eigh
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PRE_SOURCE_SPLITS = {"camelyon17": ["id_val"], "terra": ["train", "id_val", "id_test"], "rxrx1": ["id_test"]}
PRE_POOL_ROWS = 2000                       # Camelyon17: stream pool kept per source hospital (x 1.1)
GROUPS = {"rn50": 64, "col": None, "acq": 12, "early": 16}    # PCA size per feature group (None: all)
if BACKBONE != "rn50":                     # the layer statistics belong to ResNet-50
    GROUPS.pop("early")


def acquisition_rows(benchmark, cache):
    """Cache rows in acquisition order: domain, then unit for Camelyon17 (slides by number), then row."""
    if benchmark == "camelyon17":
        return np.lexsort((cache["row"], cache["unit"].astype(int), cache["domain"]))
    return np.lexsort((cache["row"], cache["domain"]))


def pre_features(benchmark):
    """PRE mask, the 99 PRE-fitted features (preall) and their unit-whitened version (uw), in
    cache row order."""
    with np.load(CACHE / f"{benchmark}_cache.npz", allow_pickle=True) as z:
        c = {k: z[k] for k in z.files}
    o = acquisition_rows(benchmark, c)
    with np.load(CACHE / f"{benchmark}_feat.npz", allow_pickle=True) as z:
        d = {"rn50": z[BACKBONE][o].astype(np.float32)}
    p = np.load(CACHE / f"{benchmark}_phys.npz", allow_pickle=True)
    assert np.array_equal(p["row"], c["row"])
    proc = np.array([n.startswith("proc") for n in p["names"]])
    d["col"] = np.nan_to_num(p["X"][o][:, proc]).astype(np.float32)
    d["acq"] = np.nan_to_num(p["X"][o][:, ~proc]).astype(np.float32)
    L = np.load(CACHE / f"{benchmark}_layers.npz")
    assert np.array_equal(L["row"], c["row"])
    d["early"] = np.hstack([L[k] for k in ("l1m", "l1s", "l2m", "l2s")])[o].astype(np.float32)
    d = {g: d[g] for g in GROUPS}
    domain, split = c["domain"][o], c["split"][o]
    unit = np.char.add(domain.astype(str), np.char.add("|", c["unit"][o].astype(str)))

    # PRE mask
    if "pre" in set(split):
        pre = split == "pre"
    else:
        pre = np.zeros(len(domain), bool)
        src = np.isin(split, PRE_SOURCE_SPLITS[benchmark])
        sources = [x for x in np.unique(domain) if src[domain == x].all()]
        if benchmark == "rxrx1":
            for x in sources[::2]:
                pre[domain == x] = True
        for x in (sources if benchmark != "rxrx1" else []):
            rows = np.flatnonzero(domain == x)
            units, first = np.unique(unit[rows], return_index=True)
            units = units[np.argsort(first)]
            if benchmark == "terra":
                for u in units[::2]:
                    pre[rows[unit[rows] == u]] = True
            else:
                size = np.array([(unit[rows] == u).sum() for u in units])
                keep, total = set(), 0
                for i in np.argsort(-size):
                    if total >= 1.1 * PRE_POOL_ROWS:
                        break
                    keep.add(units[i]); total += size[i]
                for u in units:
                    if u not in keep:
                        pre[rows[unit[rows] == u]] = True

    # feature groups standardised and reduced on PRE
    blocks = []
    for g, k in GROUPS.items():
        X = d[g][pre].astype(np.float64)
        sc = StandardScaler().fit(X)
        pca = PCA(min(k, X.shape[1]), random_state=0).fit(sc.transform(X)) if k else None
        f = (lambda A, sc=sc, pca=pca: pca.transform(sc.transform(A)) if pca else sc.transform(A))
        sc2 = StandardScaler().fit(f(X))
        blocks.append(sc2.transform(f(d[g].astype(np.float64))))
    Z = np.hstack(blocks)

    # between-unit covariance on PRE: unit mean minus its domain mean (within RxRx1 cell type)
    Zp, dp, up = Z[pre], domain[pre], unit[pre]
    sup = c["cell_type"][o][pre] if "cell_type" in c else np.zeros(pre.sum(), int)
    dev = []
    for s in np.unique(sup):
        for x in np.unique(dp[sup == s]):
            m = (sup == s) & (dp == x)
            mu = Zp[m].mean(0)
            for u in np.unique(up[m]):
                dev.append(Zp[m & (up == u)].mean(0) - mu)
    dev = np.array(dev)
    def whiten(S):
        S = S + 1e-3 * np.trace(S) / len(S) * np.eye(len(S))
        w, V = eigh(S)
        return Z @ (V @ np.diag(w ** -0.5) @ V.T)

    U = whiten(dev.T @ dev / len(dev))
    # controls: the total covariance of PRE, and the unit covariance with rows dealt to units at random
    placebo_rng = np.random.default_rng(SEED + 3301)
    dev_placebo = []
    for s in np.unique(sup):
        for x in np.unique(dp[sup == s]):
            m = np.flatnonzero((sup == s) & (dp == x))
            mu = Zp[m].mean(0)
            dealt = placebo_rng.permutation(up[m])
            for u in np.unique(dealt):
                dev_placebo.append(Zp[m[dealt == u]].mean(0) - mu)
    dev_placebo = np.array(dev_placebo)

    out = {"pre": np.zeros(len(o), bool), "preall": np.empty_like(Z, dtype=np.float32),
           "uw": np.empty_like(U, dtype=np.float32), "tw": np.empty_like(U, dtype=np.float32),
           "sh": np.empty_like(U, dtype=np.float32)}
    out["pre"][o], out["preall"][o], out["uw"][o] = pre, Z, U
    out["tw"][o] = whiten(np.cov(Zp, rowvar=False))
    out["sh"][o] = whiten(dev_placebo.T @ dev_placebo / len(dev_placebo))
    out["units"] = len(np.unique(up))
    return out


PREPPED = {k: pre_features(k) for k in BENCHMARKS}
for k in BENCHMARKS:
    print(f"{PRETTY[k]:16s} PRE {PREPPED[k]['pre'].sum():6,d} rows / {PREPPED[k]['units']:4d} units, "
          f"{PREPPED[k]['uw'].shape[1]} features")
''')

rp = fn("remove_pre")
rp = edit(rp, '        p = np.load(PREP / f"{key}_rq3feat.npz")\n', "")
rp = edit(rp, "            assert np.array_equal(p[\"row\"], z[\"row\"]), \"rq3feat rows differ from the cache\"\n", "")
rp = edit(rp, "        with np.load(CACHE / f\"{key}_cache.npz\", allow_pickle=True) as z:\n", "")
rp = edit(rp, "        PREPPED[key] = {k: p[k] for k in p.files}\n", "        p = PREPPED[key]\n")
rp = edit(rp, '        drop = p["pre"] if not CHECK else np.zeros(len(p["pre"]), bool)\n', '        drop = p["pre"]\n')
rp = edit(rp, '        "PRE rows removed": int(PREPPED[k]["pre"].sum()) if not CHECK else 0,',
          '        "PRE rows removed": int(PREPPED[k]["pre"].sum()),')
code("INDEX = {}\n\n\n" + fn("load_without_pre") + "\n\n\n" + rp + "\n\n\nremove_pre()\n"
     "print(INVENTORY.to_string(index=False))")

# ----------------------------------------------------------------------------- RQ2 machinery
md(r"""
## 3. Detectors, streams, folds and the paper's channel (RQ2 cells, unchanged)
""")
for head in ("INF = 1e300", "from collections import deque", "N_SAMPLED_ORDERS",
             "from sklearn.decomposition import PCA", "def signal_job(job):", "ARL0_TARGETS"):
    code(rq2(head))

# ----------------------------------------------------------------------------- RQ3 channels
md(r"""
## 4. The new channels

Every channel is a score in [0, 1] computed every `STEP` = 10 samples from the samples up to that
point, for every `(R, T)` pair of the RQ2 grid. Detectors added to the RQ2 five: **THR** (alarm when
the score reaches theta, then a refractory period of delta_max). Binary detectors (DDM, EDDM,
RDDM) read the score against a flag level chosen with the configuration on the tuning folds;
**c2stfg** is the paper's c2st score given that same flag grid, so a gain of pu over c2st is not a
gain from the flag grid. Detector **ANY** chooses detector, variant and configuration jointly on
the tuning folds.
""")
consts = r'''
SIGNAL_DIR = RESULTS / "signals"
BASELINES = ["ks", "mmd", "bbsd"]
ABLATIONS = ["pre", "tw", "sh", "ax"]   # section 9: what the unit whitening adds
ABLATION_PAIRS = [(100, 100), (200, 100), (400, 100)]
AX_COMPONENTS = 64
NEW_CHANNELS = ["px", "uw"] + BASELINES + ABLATIONS
FUSED = {"pu": ("mean", ["px", "uw"]), "cpu": ("mean", ["c2st", "px", "uw"])}
ALL_CHANNELS = ["error", "c2st", "c2stfg"] + NEW_CHANNELS + list(FUSED)
FLAG_LEVELS = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
LAMBDAS = [0, 25, 50, 75, 100]
THETAS = [float(t) for t in np.round(np.arange(0.50, 1.0001, 0.005), 3)]
DETS = DETECTORS + ["THR"]
RECALL_TARGETS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
CV_FOLDS = 3
CV_BLOCKED = True    # contiguous folds; section 8 runs the random-fold ablation
LOGP_CAP = 10.0
MMD_PERMS = 100
ORDER_FREE = {"uw", "pre", "tw", "sh", "bbsd"}   # features fixed per sample; px, ks, mmd, ax are fitted on the warm-up
MEMO_CHUNK = 300                     # window positions per job
SWEEP_COLUMNS = ["n_drifts", "n_caught", "delay_sum", "delay_n", "false_alarms", "exposed"]
NJ = N_JOBS
for key in BENCHMARKS:
    CONFIGS[("held", key, "THR")] = [{"theta": t, "refractory": DELTA_MAX[key]} for t in THETAS]
'''
code(consts.strip() + "\n\n\n" + fn("thr_run") + "\n\n\nthr_run(np.zeros(10), 0.5, 2)\n\n\n" + fn("run_det"))

methods = r'''
from sklearn.metrics import roc_auc_score


def _std(X, n0):
    sc = StandardScaler().fit(X[:n0]); return sc.transform(X)


def rep_pca(X, n0, k):
    Xs = _std(X, n0)
    p = PCA(k if k >= 1 else k, random_state=0).fit(Xs[:n0])
    return p.transform(Xs)


def c2st_cv(A, B, rng, folds=5):
    """Cross-fitted C2ST: out-of-fold logistic-regression probabilities, AUC of reference vs current."""
    X = np.vstack([A, B]); y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    perm = rng.permutation(len(X)); p = np.empty(len(X))
    for f in range(folds):
        te = perm[f::folds]; tr = np.setdiff1d(perm, te)
        clf = LogisticRegression(class_weight="balanced", max_iter=200).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)


COL, OUTPUTS = {}, {}
'''
le = fn("load_extra")
le = edit(le, 'p = np.load(HERE / "cache" / f"{benchmark}_phys.npz", allow_pickle=True)',
          'p = np.load(CACHE / f"{benchmark}_phys.npz", allow_pickle=True)')
pos = fn("positions")
pos = edit(pos, "    return ends[:SMOKE_POSITIONS] if SMOKE else ends", "    return ends")
cvs = fn("cv_stream")
cvs = edit(cvs, "else M.c2st_cv(A, B, rng, folds=CV_FOLDS))", "else c2st_cv(A, B, rng, folds=CV_FOLDS))")
feat = fn("features")
feat = feat.replace("M.rep_pca(", "rep_pca(").replace("M._std(", "_std(")
feat = edit(feat, '''    if channel == "ssg4":
        W = H3_W[(benchmark, fold_of(benchmark, order_index))]
        return PREPPED[benchmark]["preall"][ix].astype(np.float64) @ W
''', "")
nsj = fn("new_signal_job")
nsj = edit(nsj, "    if path.exists() and not SMOKE:", "    if path.exists():")
cs = fn("compute_signals")
cs = edit(cs, '''        if "ssg4" in channels:
            fit_h3(key)
''', "")
code(methods.strip() + "\n\n\n" + "\n\n\n".join([fn("c2st_cv_blocked"), le, fn("stream_index"), fn("fold_of"), pos, cvs,
                                                    fn("p_score"), fn("ks_logp"), fn("mmd_gamma"), fn("mmd_logp"),
                                                    feat, nsj, fn("memo_ok"), fn("window_keys"), fn("window_job"),
                                                    fn("compute_signals_memo"), cs]))

md(r"""
### 4.1 Signals (cached under results/rq3/signals/; about 80 minutes per benchmark on 16 cores when absent)
""")
code(r'''
started = time.time()
compute_signals([c for c in NEW_CHANNELS if c not in ABLATIONS], BENCHMARKS)
print(f"  {time.time() - started:.0f}s")
''')

# ----------------------------------------------------------------------------- evaluation
md(r"""
## 5. Selection on the tuning folds, scoring on the held-out fold

As RQ2: four folds of stream orders; on each held-out fold the detector, variant and
configuration are chosen on the other three. **budget** mode: tuning ARL0 inside
`[A, 3A]`, report recall. **recall** mode: tuning recall at least `r`, quietest, report false
alarms per 1,000 samples. Paired 95% intervals resample whole streams; the channels are compared
on the same streams.
""")
ev = fn("evaluate")
ev = edit(ev, '    res.to_csv(OUT / "results.csv", index=False)', '    save_table(res, "results")')
ev = edit(ev, '    paired.to_csv(OUT / "paired.csv", index=False)\n    summarise(res, paired, channels)',
          '    save_table(paired, "paired")\n    summarise(res, paired, channels)\n    return res, paired')
sm = fn("summarise")
sm = edit(sm, '    (OUT / "summary.txt").write_text(text + "\\n")', '    (RESULTS / "summary.txt").write_text(text + "\\n")')
sm = edit(sm, '    lines = ["streams: PRE units removed; " + "; ".join(desc), ""]',
          '    lines = ["streams: PRE units removed; " + "; ".join(desc), ""]')
code("SERIES = {}\nEXTRA_REFS = ()      # further references for the paired table, set by the checks in scripts/\n\n\n" + "\n\n\n".join([fn("build_series"), fn("bases"), fn("p_variants"), fn("p_input"), fn("p_sweep_job"),
                    fn("tuning_table"), fn("p_choose"), fn("p_report_job"), fn("stream_bootstrap"), fn("select_configs"),
                    fn("chosen_table"), ev, sm]))
code(r'''
RES, PAIRED = evaluate(["px", "uw", "pu", "cpu"] + BASELINES)
''')

# ----------------------------------------------------------------------------- headline
md(r"""
## 6. Headline: the unit-aware channels against the paper's channels and the baselines, detector ANY
""")
code(r'''
SHOWN = ["error", "c2st", "c2stfg", "ks", "mmd", "bbsd", "pu", "cpu"]
BUDGETS_SHOWN = [1000, 5000, 10000]
RECALLS_SHOWN = [0.8, 0.9]


def mark(benchmark, channel, mode, target, ref):
    """+ / - when the paired 95% interval of channel minus ref excludes 0 in the channel's favour / against."""
    p = PAIRED[(PAIRED["benchmark"] == benchmark) & (PAIRED["channel"] == channel) & (PAIRED["vs"] == ref)
               & (PAIRED["detector"] == "ANY") & (PAIRED["mode"] == mode) & (PAIRED["target"] == target)]
    if p.empty:
        return ""
    p = p.iloc[0]
    lo, hi = ((p["recall diff lo"], p["recall diff hi"]) if mode == "budget"
              else (-p["fa diff hi"], -p["fa diff lo"]))
    return "+" if lo > 0 else ("-" if hi < 0 else "")


rows = []
anyr = RES[RES["detector"] == "ANY"]
for k in BENCHMARKS:
    for ch in SHOWN:
        row = {"benchmark": PRETTY[k], "channel": ch}
        for A in BUDGETS_SHOWN:
            s = anyr[(anyr["benchmark"] == PRETTY[k]) & (anyr["channel"] == ch) & (anyr["mode"] == "budget")
                     & (anyr["target"] == A)]
            row[f"recall @{A}"] = float(s["recall"].iloc[0]) if len(s) else np.nan
            row[f"mark @{A}"] = mark(PRETTY[k], ch, "budget", A, "c2st") + "/" + mark(PRETTY[k], ch, "budget", A, "c2stfg")
        for r in RECALLS_SHOWN:
            s = anyr[(anyr["benchmark"] == PRETTY[k]) & (anyr["channel"] == ch) & (anyr["mode"] == "recall")
                     & (anyr["target"] == r)]
            row[f"FA/1000 @{r}"] = float(s["fa per 1000"].iloc[0]) if len(s) else np.nan
            row[f"mark @{r}"] = mark(PRETTY[k], ch, "recall", r, "c2st") + "/" + mark(PRETTY[k], ch, "recall", r, "c2stfg")
        rows.append(row)
HEADLINE = save_table(pd.DataFrame(rows), "headline")
print(HEADLINE.to_string(index=False))
''')

code(r'''
# paired cell counts, every detector and ANY: how often each channel's interval against a reference excludes 0
g = PAIRED[PAIRED["vs"].isin(["c2st", "c2stfg"] + BASELINES)]
COUNTS = save_table(pd.DataFrame([{
    "benchmark": b, "channel": ch, "vs": vs, "detector": "ANY" if any_ else "all",
    "budget cells": int((x["mode"] == "budget").sum()),
    "recall better": int(((x["mode"] == "budget") & (x["recall diff lo"] > 0)).sum()),
    "recall worse": int(((x["mode"] == "budget") & (x["recall diff hi"] < 0)).sum()),
    "recall cells": int((x["mode"] == "recall").sum()),
    "fewer FA": int(((x["mode"] == "recall") & (x["fa diff hi"] < 0)).sum()),
    "more FA": int(((x["mode"] == "recall") & (x["fa diff lo"] > 0)).sum()),
} for any_ in (True, False) for (b, ch, vs), x in
    (g[g["detector"] == "ANY"] if any_ else g).groupby(["benchmark", "channel", "vs"], sort=False)]), "paired_counts")
print(COUNTS.to_string(index=False))
''')

code(r'''
fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(11.5, 2.6), sharey=True, squeeze=False)
axes = axes[0]
for ax, k in zip(axes, BENCHMARKS):
    for ch in SHOWN:
        s = anyr[(anyr["benchmark"] == PRETTY[k]) & (anyr["channel"] == ch) & (anyr["mode"] == "budget")]
        s = s.sort_values("target")
        ax.plot(s["target"], s["recall"], marker="o", ms=2.5,
                lw=1.6 if ch in ("pu", "cpu") else 0.9, color=CHANNEL_COLOUR[ch], label=ch,
                ls="-" if ch in ("pu", "cpu", "c2st", "error") else ((0, (1, 1.5)) if ch in BASELINES else (0, (3, 2))))
    ax.set_xscale("log")
    ax.set_title(PRETTY[k])
    ax.set_xlabel("ARL0 budget (samples)")
    ax.set_ylim(0, 1.02)
    tidy(ax)
axes[0].set_ylabel("recall (held-out folds)")
axes[-1].legend(frameon=False, loc="lower left")
save_figure(fig, "recall_vs_budget")
plt.close(fig)
''')

md(r"""
## 7. Near-duplicate neighbours

A cross-fitted test with random folds puts two near-identical consecutive samples on both sides of a
fit/test split, and the classifier then tells the windows apart by memory rather than by a change
of distribution. The cell measures, label-free, how often consecutive samples of a domain are
near-duplicates in the frozen representation (cosine similarity of standardised activations).
""")
code(r'''
rows = []
for k in BENCHMARKS:
    sims = []
    for d in DOMAINS[k]:
        A = ACTS[k][d].astype(np.float64)
        A = (A - A.mean(0)) / (A.std(0) + 1e-6)
        A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-12
        sims.append((A[1:] * A[:-1]).sum(1))
    sims = np.concatenate(sims)
    rows.append({"benchmark": PRETTY[k], "median neighbour cosine": float(np.median(sims)),
                 "share > 0.8": float((sims > 0.8).mean()), "share > 0.9": float((sims > 0.9).mean())})
NEIGHBOURS = save_table(pd.DataFrame(rows), "neighbour_similarity")
print(NEIGHBOURS.to_string(index=False))
''')

md(r"""
## 8. Ablation: random cross-fitting folds

The same px and uw with the folds drawn at random inside each window pair, which is how they were
first run. Main variant only, on the five benchmarks the method was developed on (fMoW was added
after it was fixed). Signals are cached under results/rq3/signals/random/; results go to
results/rq3/random/.
""")
code(r'''
if MAIN and not os.environ.get("RQ3_BENCH"):
    SAVED = {"BENCHMARKS": BENCHMARKS, "RESULTS": RESULTS, "SIGNAL_DIR": SIGNAL_DIR}
    CV_BLOCKED, BENCHMARKS = False, ["camelyon17", "rxrx1", "terra", "civil", "iwildcam"]
    SIGNAL_DIR, RESULTS = RESULTS / "signals" / "random", RESULTS / "random"
    RESULTS.mkdir(exist_ok=True)
    compute_signals(["px", "uw"], BENCHMARKS)
    RES_RANDOM, PAIRED_RANDOM = evaluate(["px", "uw", "pu", "cpu"])
    WRITTEN["tables"][-3:] = ["random/chosen_configs", "random/results", "random/paired"]
    CV_BLOCKED = True
    BENCHMARKS, RESULTS, SIGNAL_DIR = SAVED["BENCHMARKS"], SAVED["RESULTS"], SAVED["SIGNAL_DIR"]
''')

md(r"""
## 9. Ablation: what the unit whitening adds

The same contiguous cross-fitted test on four other feature sets, main variant only:

* **pre**: UW's 99 features before whitening.
* **tw**: those features whitened by their total covariance on PRE, not the between-unit covariance.
* **sh**: whitened by the between-unit covariance after dealing PRE rows to units at random (placebo).
* **ax**: the first 64 principal components of the activations alone, fitted on the warm-up prefix,
  the channel without the colour statistics and with twice CF's components.

All of them, UW and CF included, run on the three window pairs with T = 100 (two on RxRx1), which keeps
the cost of four further channels within reach; the numbers here are therefore not those of section 6.
Results go to results/rq3/ablation/; the paired comparisons against UW are its `paired.csv`.
""")
code(r'''
if MAIN:
    SAVED = {"RESULTS": RESULTS, "GRID": GRID}
    RESULTS = RESULTS / "ablation"
    RESULTS.mkdir(exist_ok=True)
    GRID = {k: [p for p in GRID[k] if p in ABLATION_PAIRS] for k in GRID}
    started = time.time()
    compute_signals(ABLATIONS, BENCHMARKS)
    print(f"  {time.time() - started:.0f}s")
    RES_ABL, PAIRED_ABL = evaluate(["px", "uw"] + ABLATIONS)
    WRITTEN["tables"][-3:] = ["ablation/chosen_configs", "ablation/results", "ablation/paired"]
    RESULTS, GRID = SAVED["RESULTS"], SAVED["GRID"]
''')

code(r'''
import re


def tex_table(frame):
    """Booktabs rows of the headline table for the paper appendix."""
    out = []
    for _, r in frame.iterrows():
        cells = [r["benchmark"] if r["channel"] == SHOWN[0] else "", r["channel"]]
        for A in BUDGETS_SHOWN:
            cells.append(f"{r[f'recall @{A}']:.3f}{r[f'mark @{A}']}")
        for q in RECALLS_SHOWN:
            v = r[f"FA/1000 @{q}"]
            cells.append(("--" if not np.isfinite(v) else f"{v:.3f}") + r[f"mark @{q}"])
        out.append(" & ".join(re.sub(r"([+-]?)/([+-]?)$", lambda m: f"$^{{{m.group(1) or '.'}{m.group(2) or '.'}}}$"
                                     if (m.group(1) or m.group(2)) else "", c) for c in cells) + r" \\")
    return "\n".join(out)


(RESULTS / "rq3_headline_rows.tex").write_text("% generated by rq3.ipynb -- do not edit\n" + tex_table(HEADLINE) + "\n")
print("wrote results/rq3/rq3_headline_rows.tex")
manifest = {"tables": WRITTEN["tables"], "figures": WRITTEN["figures"], "benchmarks": BENCHMARKS,
            "channels": ALL_CHANNELS, "arl0_targets": ARL0_TARGETS, "recall_targets": RECALL_TARGETS,
            "seed": SEED}
(RESULTS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
''')

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
out = Path(__file__).resolve().parent.parent / "notebooks" / "rq3.ipynb"
nbf.write(nb, str(out))
print(f"wrote {out} ({len(cells)} cells, {sum(1 for c in cells if c.cell_type == 'code')} code)")
