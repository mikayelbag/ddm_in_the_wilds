"""Per-change outcomes of the leak-free RQ3 picks (results/leakfree_dec06/t100), for a cluster bootstrap.

    RQ3_BENCH=camelyon17 CHECK_WORKERS=4 python scripts/review_dec14_cluster_rescore.py

leakfree.py saved per stream order only (changes, caught, false alarms, exposed). This script reruns every saved pick
(picks.csv.gz: channel, set, fold, budget, detector, variant, configuration) on the saved signals of the same run
(results/leakfree_dec06/t100/signals), with the same scoring as leakfree.report_job, and keeps the outcome of every
scored change and the false alarms of every scored stretch. Nothing is refitted or reselected. The per-order sums are
checked against the run's per_stream.npz (must match exactly).

    RQ3_BENCH=camelyon17 LF_ARRANGE=shuffled LF_CHANNELS=error,c2st,c2stfg,px,ks,pre,uw,ks_uw,ks_pre ...  # t100_shuffled

Output in results/review_dec14/cluster_boot/<benchmark>/, shuffled/<benchmark>/ for the shuffled run (REVIEW_OUT
overrides the root):
  changes.csv.gz   channel, budget, set, fold, order, change index, from domain, to domain, caught
  stretches.csv.gz channel, budget, set, fold, order, segment index, domain, preceding change index (-1: first
                   stretch), false alarms, samples exposed
  check.json       per (channel, budget): exact match with per_stream.npz
  MANIFEST.json    inputs, seed, counts, runtime
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
os.environ.setdefault("LF_T", "100")
BENCH = os.environ["RQ3_BENCH"]
assert "," not in BENCH, "one benchmark per run"
OUT_BASE = Path(os.environ.get("REVIEW_OUT", CODE / "results" / "review_dec14" / "cluster_boot"))
SMOKE = int(os.environ.get("SMOKE_PICKS", 0))          # > 0: only the first SMOKE picks of each channel
sys.path.insert(0, str(HERE))

_src = (HERE / "leakfree.py").read_text()
_cut = _src.index("for key in BENCHMARKS:\n    if (OUT_ROOT / key / \"results.csv\").exists()")
exec(compile(_src[:_cut], str(HERE / "leakfree.py"), "exec"), globals())
assert LF_T == "100" and RUN == ("t100" if ARRANGE == "intact" else f"t100_{ARRANGE}")


def rescore_job(job):
    """One pick on its held-out fold: per scored change (order, change index, caught) and per scored stretch (order,
    segment index, false alarms, exposed), as in leakfree.event_counts for set s, scored side."""
    k, det, v, c, f, s = job
    config = CONFIGS[("held", k, det)][c]
    sets = LAYOUT[k][1]
    ch_rows, st_rows = [], []
    for o in FOLDS[k][f]:
        st = LAYOUT[k][2][o]
        values, scale = p_input(k, o, v, det)
        alarms = run_det(det, values, config, stream=o) * scale
        b = st["b"]
        r = score_alarms(alarms, b, DELTA_MAX[k], int(st["lengths"].sum()))
        caught = r["caught"]
        false_alarms = np.delete(alarms, np.searchsorted(alarms, b[caught], side="left"))
        fa = np.bincount(np.searchsorted(b, false_alarms, side="right"), minlength=len(b) + 1)
        _, cs, _, ss = masks(st, sets, s)
        for i in np.flatnonzero(cs):
            ch_rows.append((o, i, int(caught[i])))
        for j in np.flatnonzero(ss):
            st_rows.append((o, j, int(fa[j]), int(st["lengths"][j])))
    return np.array(ch_rows, np.int64).reshape(-1, 3), np.array(st_rows, np.int64).reshape(-1, 4)


def main():
    k = BENCH
    started = time.time()
    lf = CODE / "results" / "leakfree_dec06" / RUN / k
    out = OUT_BASE / k if ARRANGE == "intact" else OUT_BASE / ARRANGE / k
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "changes.csv.gz").exists(), f"{out} holds a finished run"
    HIST[k] = int(min(1000, SEGMENT_LENGTH[k]))
    LAYOUT[k] = layout(k)
    group, sets, streams = LAYOUT[k]
    man = json.loads((lf / "manifest.json").read_text())
    dropped = {frozenset(group[d] for d in w) for w in man["dropped sets"]}
    live = [s for s, S in enumerate(sets) if S not in dropped]
    own = {int(x[1:]) for x in man["refits"]}
    picks = pd.read_csv(lf / "picks.csv.gz", dtype={"variant": str})
    with np.load(lf / "per_stream.npz") as z:
        saved = {n: z[n] for n in z.files}
    SERIES.clear()
    for o in range(len(ORDERS[k])):
        SERIES[(k, o)] = {v: SIGNALS[(k, o)][v] for v in VARIANTS[k][1:]}
    changes, stretches = [], []
    for ch, P in picks.groupby("channel", sort=False):
        t0 = time.time()
        if SMOKE:
            P = P.head(SMOKE)
        if ch in ("error", "c2st", "c2stfg"):
            groups = [(None, P)]
        elif ch in FIXED:
            groups = [(ch, P)]
        else:
            groups = [(f"{ch}@s{s}" if s in own else f"{ch}@b", Q) for s, Q in P.groupby("set")]
        for name, Q in groups:
            if name is not None:
                put_series(k, name)
            if name is not None and MAPPED(name):
                raw = [{v: SERIES[(k, o)][v].copy() for v in SERIES[(k, o)] if v.split("|")[0] == name}
                       for o in range(len(ORDERS[k]))]
                parts = []
                for (s, f), R in Q.groupby(["set", "fold"]):
                    map_for(k, name, raw, s, f)
                    jobs = [(k, r.detector, r.variant, int(r.config), int(r.fold), int(r.set)) for r in R.itertuples()]
                    with Pool(NJ) as pool:
                        parts += list(zip(R.itertuples(), pool.map(rescore_job, jobs, chunksize=1)))
            else:
                jobs = [(k, r.detector, r.variant, int(r.config), int(r.fold), int(r.set)) for r in Q.itertuples()]
                with Pool(NJ) as pool:
                    parts = list(zip(Q.itertuples(), pool.map(rescore_job, jobs, chunksize=2)))
            if name is not None:
                drop_series(k, name)
            for r, (cr, sr) in parts:
                for o, i, c in cr:
                    order = ORDERS[k][o]
                    first = len(order) - 1 - len(streams[o]["b"])
                    changes.append((ch, r.target, r.set, r.fold, o, i, str(order[first + i]), str(order[first + i + 1]), c))
                for o, j, fa, n in sr:
                    order = ORDERS[k][o]
                    first = len(order) - 1 - len(streams[o]["b"])
                    stretches.append((ch, r.target, r.set, r.fold, o, j, str(order[first + j]), j - 1, fa, n))
        print(f"  {ch}: {len(P)} picks, {time.time() - t0:.0f}s", flush=True)
    C = pd.DataFrame(changes, columns=["channel", "budget", "set", "fold", "order", "change", "from", "to", "caught"])
    S = pd.DataFrame(stretches, columns=["channel", "budget", "set", "fold", "order", "segment", "domain",
                                         "preceding change", "false alarms", "exposed"])
    check = {}
    if not SMOKE:
        for key, x in saved.items():
            ch, A = key.rsplit("|", 1)
            A = int(A)
            mine = np.zeros_like(x)
            c = C[(C.channel == ch) & (C.budget == A)]
            s_ = S[(S.channel == ch) & (S.budget == A)]
            np.add.at(mine[:, 0], c.order.values, 1)
            np.add.at(mine[:, 1], c.order.values, c.caught.values)
            np.add.at(mine[:, 2], s_.order.values, s_["false alarms"].values)
            np.add.at(mine[:, 3], s_.order.values, s_.exposed.values)
            check[key] = bool(np.array_equal(mine, x))
        assert all(check.values()), {k_: v for k_, v in check.items() if not v}
    C.to_csv(out / "changes.csv.gz", index=False)
    S.to_csv(out / "stretches.csv.gz", index=False)
    (out / "check.json").write_text(json.dumps(check, indent=1))
    (out / "MANIFEST.json").write_text(json.dumps({
        "script": "scripts/review_dec14_cluster_rescore.py", "benchmark": k, "seed": int(SEED),
        "inputs": [f"results/leakfree_dec06/{RUN}/{k}/picks.csv.gz", f"results/leakfree_dec06/{RUN}/{k}/per_stream.npz",
                   f"results/leakfree_dec06/{RUN}/{k}/manifest.json", f"results/leakfree_dec06/{RUN}/signals/",
                   "results/rq3/signals/paper/" if ARRANGE == "intact" else f"results/leakfree_dec06/{RUN}/signals/paper/"],
        "arrangement": ARRANGE,
        "env": {"LF_T": os.environ["LF_T"], "LF_ARRANGE": ARRANGE, "RQ3_BENCH": k, "CHECK_WORKERS": NJ, "SMOKE_PICKS": SMOKE},
        "picks": int(len(picks)), "changes rows": int(len(C)), "stretch rows": int(len(S)), "live sets": live,
        "matches per_stream.npz": bool(check) and all(check.values()), "seconds": round(time.time() - started)},
        indent=1))
    print(f"== {k}: {len(C)} change rows, {len(S)} stretch rows, match {all(check.values()) if check else 'n/a'}, "
          f"{time.time() - started:.0f}s", flush=True)


main()
