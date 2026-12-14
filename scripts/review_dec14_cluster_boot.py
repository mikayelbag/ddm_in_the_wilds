"""Cluster bootstrap over ordered domain pairs for the leak-free RQ3 differences (held-out domains, T = 100, seed 0).

    PAPER_DIR=<paper folder> python scripts/review_dec14_cluster_boot.py

Input: the per-change outcomes of scripts/review_dec14_cluster_rescore.py in results/review_dec14/cluster_boot/
(<benchmark>/ for the recorded streams, shuffled/<benchmark>/ for the streams shuffled within each domain).

Unit. A change from domain C to domain D and the stretch of D that follows it (the first stretch of a stream goes with
the stream's first change) form one presentation of the ordered pair (C, D); every scoring of the change and of the
stretch, under every exclusion set, stays with it. A replicate draws as many ordered pairs as the benchmark has, with
replacement, and keeps all presentations of each drawn pair, so the pair composition varies between replicates; on
RxRx1, whose 34 domains give many pairs with few presentations, the unit is the arriving domain D instead. Monitors are
paired (one draw for all monitors of a benchmark); a mean over benchmarks averages independent draws per benchmark.
Strict recall pools the budgets 2 000, 5 000 and 10 000; recall at a realised rate of 0.5 false alarms per 1 000 samples
is read off each draw's operating curve as in scripts/leakfree_analyse.py (at_fa). Draws in which a benchmark has no
scored change (possible on Terra Incognita, whose scored changes avoid one camera) are left out of the percentiles and
counted.

Sensitivity to the unit (BOOT_UNIT=exclusion): (C, D) and (D, C) are scored by the same monitor, fitted and tuned for
the exclusion set {C, D}, so the run can also resample unordered pairs (exclusion sets) instead of ordered pairs (RxRx1
keeps the arriving domain). That run writes *_exclusion.csv and MANIFEST_boot_exclusion.json and no table; run it first,
then the default run reads its mean rows for the caption of the Online Resource table.

    BOOT_UNIT=exclusion PAPER_DIR=<paper folder> python scripts/review_dec14_cluster_boot.py
    PAPER_DIR=<paper folder> python scripts/review_dec14_cluster_boot.py

Output: results/review_dec14/cluster_boot/{paired_cluster.csv, shuffle_gain_cluster.csv, MANIFEST_boot.json} and
PAPER_DIR/review_dec14_cluster.tex (Online Resource table).
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent.parent
BASE = CODE / "results" / "review_dec14" / "cluster_boot"
LF = CODE / "results" / "leakfree_dec06" / "t100"
PAPER = Path(os.environ.get("PAPER_DIR", CODE.parent / "writing" / "paper_jiis"))
OUT = Path(os.environ.get("BOOT_OUT", BASE))          # a test run writes elsewhere
SEED, DRAWS = 20261214, 2000
STRICT = (2000, 5000, 10000)
TARGETS = (250, 500, 1000, 2000, 5000, 10000)
LEVEL = 0.5
BENCH = ["camelyon17", "rxrx1", "terra", "civil", "iwildcam", "fmow"]
NAME = {"camelyon17": "Camelyon17", "rxrx1": "RxRx1", "terra": "Terra Inc.", "civil": "CivilCom.", "iwildcam": "iWildCam",
        "fmow": "fMoW"}
UNIT = {b: ("domain" if b == "rxrx1" else "pair") for b in BENCH}
MODE = os.environ.get("BOOT_UNIT", "ordered")           # "ordered" (the table) or "exclusion" (sensitivity)
assert MODE in ("ordered", "exclusion"), MODE
SUF = "" if MODE == "ordered" else "_exclusion"
MON = {"error": "error bit", "c2st": "C2ST", "c2stfg": "C2ST-G", "px": "CF", "ks": "KS", "pre": "PRE", "uw": "UW",
       "uw_lf50": "UW, label-free", "ks_pre": "KS on PRE", "ks_uw": "whitened KS", "sw": "SW", "sw_r": "SW-R", "fc": "FC"}
PAIRS = [("uw", "error"), ("uw", "c2st"), ("uw", "c2stfg"), ("uw", "ks"), ("uw", "px"), ("uw", "pre"), ("ks_uw", "ks_pre"),
         ("ks_uw", "ks"), ("uw_lf50", "uw"), ("uw_lf50", "pre"), ("sw", "sw_r"), ("sw", "pre"), ("sw", "uw"), ("fc", "uw"),
         ("px", "c2stfg"), ("fc", "error"), ("fc", "c2stfg"), ("fc", "ks"), ("fc", "px"), ("fc", "pre"), ("fc", "ks_uw"),
         ("uw_lf50", "sw_r"), ("ks_uw", "error"), ("ks_uw", "c2stfg"), ("ks_uw", "px"), ("pre", "px"), ("ks_pre", "ks"),
         ("sw_r", "pre")]
# rows of the Online Resource table: (monitor, reference, benchmarks); "mean" = mean over the six benchmarks
SHOWN = [("uw", "error", ["mean"]), ("uw", "c2stfg", ["mean"]), ("px", "c2stfg", ["mean"]),
         ("uw", "pre", ["mean", "camelyon17", "fmow", "rxrx1"]), ("uw", "px", ["mean"]), ("ks_uw", "ks_pre", ["mean"]),
         ("uw_lf50", "uw", ["mean"]), ("sw", "pre", ["camelyon17"]), ("sw_r", "pre", ["camelyon17"]),
         ("sw", "sw_r", ["mean", "camelyon17"]),
         ("fc", "uw", ["mean", "iwildcam"])]


def units(b, folder):
    """{(channel, budget): (U, 4) changes, caught, false alarms, exposed per cluster}, the cluster names."""
    C = pd.read_csv(folder / b / "changes.csv.gz", dtype={"from": str, "to": str})
    S = pd.read_csv(folder / b / "stretches.csv.gz", dtype={"domain": str})
    seg = S.drop_duplicates(["order", "segment"]).set_index(["order", "segment"])["domain"].to_dict()
    doms = sorted(json.loads((LF / b / "manifest.json").read_text())["groups"])     # every domain of the benchmark
    n_seg = S.groupby("order")["segment"].max().to_dict()
    for o, last in n_seg.items():                     # a stretch never scored (Terra: the pool camera) is inferred
        miss = [j for j in range(last + 1) if (o, j) not in seg]
        if miss:
            left = sorted(set(doms) - {seg[(o, j)] for j in range(last + 1) if (o, j) in seg})
            assert len(miss) == 1 and len(left) == 1, (b, o, miss, left)
            seg[(o, miss[0])] = left[0]
    if UNIT[b] == "pair":
        key = (lambda x, y: x + ">" + y) if MODE == "ordered" else (lambda x, y: "|".join(sorted([x, y])))
        C["unit"] = [key(x, y) for x, y in zip(C["from"], C["to"])]
        j = np.maximum(S["segment"].values, 1)
        S["unit"] = [key(seg[(o, i - 1)], seg[(o, i)]) for o, i in zip(S["order"].values, j)]
        ok = C.merge(S[S.segment > 0][["order", "preceding change", "unit"]].drop_duplicates(),
                     left_on=["order", "change"], right_on=["order", "preceding change"], how="inner", suffixes=("", "_s"))
        assert (ok["unit"] == ok["unit_s"]).all()
    else:
        C["unit"] = C["to"]
        S["unit"] = S["domain"]
    names = sorted(set(C["unit"]) | set(S["unit"]))
    pos = {u: i for i, u in enumerate(names)}
    out = {}
    for (ch, A), c in C.groupby(["channel", "budget"]):
        m = np.zeros((len(names), 4))
        ui = c["unit"].map(pos).values
        np.add.at(m[:, 0], ui, 1)
        np.add.at(m[:, 1], ui, c["caught"].values)
        out[(ch, int(A))] = m
    for (ch, A), s in S.groupby(["channel", "budget"]):
        ui = s["unit"].map(pos).values
        np.add.at(out[(ch, int(A))][:, 2], ui, s["false alarms"].values)
        np.add.at(out[(ch, int(A))][:, 3], ui, s["exposed"].values)
    return out, names, int(C.groupby(["channel", "budget"]).size().iloc[0])


def at_fa(fa, rec, level):
    order = np.argsort(fa)
    x = np.r_[0.0, fa[order]]
    y = np.maximum.accumulate(np.r_[0.0, rec[order]])
    return float(np.interp(level, x, y))


def stats(cells, ch, W):
    """Strict recall, strict false alarms per 1 000 and matched recall: point values and per draw (W: (draws, U))."""
    tot_s = sum(cells[(ch, t)] for t in STRICT)
    point = (tot_s[:, 1].sum() / tot_s[:, 0].sum(), 1000 * tot_s[:, 2].sum() / tot_s[:, 3].sum())
    d = W @ tot_s
    with np.errstate(invalid="ignore", divide="ignore"):
        rec_d, fa_d = d[:, 1] / d[:, 0], 1000 * d[:, 2] / d[:, 3]
        curves = np.stack([W @ cells[(ch, t)] for t in TARGETS], 1)        # (draws, 6, 4)
        fr, rr = 1000 * curves[..., 2] / curves[..., 3], curves[..., 1] / curves[..., 0]
    tot = np.array([cells[(ch, t)].sum(0) for t in TARGETS])
    m_point = at_fa(1000 * tot[:, 2] / tot[:, 3], tot[:, 1] / tot[:, 0], LEVEL)
    m_d = np.array([at_fa(f, r, LEVEL) if np.isfinite(r).all() else np.nan for f, r in zip(fr, rr)])
    return point + (m_point,), (rec_d, fa_d, m_d)


def ci(x):
    x = x[np.isfinite(x)]
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def main():
    started = time.time()
    rng = np.random.default_rng(SEED)
    data, info = {}, {}
    for b in BENCH:
        cells, names, n_changes = units(b, BASE)
        W = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=DRAWS).astype(float)
        sh = None
        if (BASE / "shuffled" / b / "changes.csv.gz").exists():
            sh, names_sh, _ = units(b, BASE / "shuffled")
            assert names_sh == names
        data[b] = (cells, W, sh)
        any_ch = next(iter(cells))
        info[b] = {"unit": UNIT[b] if MODE == "ordered" or UNIT[b] == "domain" else "exclusion set",
                   "clusters": len(names), "clusters with scored changes": int((cells[any_ch][:, 0] > 0).sum()),
                   "changes scored": n_changes}
    # paired differences
    rows, means = [], {}
    for a, r in PAIRS:
        for b in BENCH:
            cells, W, _ = data[b]
            if (a, STRICT[0]) not in cells or (r, STRICT[0]) not in cells:
                continue
            pa, da = stats(cells, a, W)
            pr, dr = stats(cells, r, W)
            diff = [x - y for x, y in zip(da, dr)]
            bad = int((~np.isfinite(diff[0])).sum())
            row = {"benchmark": NAME[b], "key": b, "unit": UNIT[b], "clusters": info[b]["clusters"],
                   "monitor": MON[a], "reference": MON[r], "a": a, "r": r, "degenerate draws": bad,
                   "recall diff": pa[0] - pr[0], "fa diff": pa[1] - pr[1], "matched diff": pa[2] - pr[2]}
            for col, x in zip(("recall", "fa", "matched"), diff):
                row[f"{col} lo"], row[f"{col} hi"] = ci(x)
            rows.append(row)
            means.setdefault((a, r), []).append((row, diff))
    for (a, r), xs in means.items():
        row = {"benchmark": f"mean of {len(xs)}", "key": "mean", "unit": "per benchmark", "clusters": np.nan,
               "monitor": MON[a], "reference": MON[r], "a": a, "r": r,
               "degenerate draws": int(sum(x[0]["degenerate draws"] for x in xs))}
        for col, i in (("recall", 0), ("fa", 1), ("matched", 2)):
            row[f"{col} diff"] = np.mean([x[0][f"{col} diff"] for x in xs])
            row[f"{col} lo"], row[f"{col} hi"] = ci(np.mean([x[1][i] for x in xs], 0))
        rows.append(row)
    P = pd.DataFrame(rows)
    # the stream-bootstrap intervals of the paper (leakfree_analyse.py) beside them
    old = pd.read_csv(LF / "paired.csv")
    P = P.merge(old.rename(columns={"lo": "stream lo", "hi": "stream hi", "m lo": "stream m lo", "m hi": "stream m hi",
                                    "recall diff": "stream recall diff", "matched diff": "stream matched diff"})[
        ["benchmark", "monitor", "reference", "stream recall diff", "stream lo", "stream hi", "stream matched diff",
         "stream m lo", "stream m hi"]], on=["benchmark", "monitor", "reference"], how="left")
    have = P["stream recall diff"].notna()              # SW-R minus PRE is not a row of paired.csv
    assert set(zip(P.a[~have], P.r[~have])) <= {("sw_r", "pre")}, P[~have][["a", "r"]].drop_duplicates()
    assert np.allclose(P["recall diff"][have], P["stream recall diff"][have]) and \
        np.allclose(P["matched diff"][have], P["stream matched diff"][have])
    P.to_csv(OUT / f"paired_cluster{SUF}.csv", index=False)
    # shuffle gain, held out: shuffled minus intact, same clusters and draws
    g_rows, g_means = [], {}
    for b in BENCH:
        cells, W, sh = data[b]
        if sh is None:
            continue
        for ch in MON:
            if (ch, STRICT[0]) not in sh:
                continue
            pi, di = stats(cells, ch, W)
            ps, ds = stats(sh, ch, W)
            d = ds[0] - di[0]
            dm = ds[2] - di[2]
            lo, hi = ci(d)
            mlo, mhi = ci(dm)
            g_rows.append({"benchmark": NAME[b], "key": b, "unit": UNIT[b], "monitor": MON[ch], "channel": ch,
                           "intact": pi[0], "shuffled": ps[0], "gain": ps[0] - pi[0], "lo": lo, "hi": hi,
                           "matched intact": pi[2], "matched shuffled": ps[2], "matched gain": ps[2] - pi[2],
                           "m lo": mlo, "m hi": mhi, "degenerate draws": int((~np.isfinite(d)).sum())})
            g_means.setdefault(ch, []).append((g_rows[-1], d, dm))
    for ch, xs in g_means.items():
        if len(xs) < len(BENCH):
            continue
        row = {"benchmark": "mean of six", "key": "mean", "unit": "per benchmark", "monitor": MON[ch], "channel": ch}
        for col in ("intact", "shuffled", "gain", "matched intact", "matched shuffled", "matched gain"):
            row[col] = np.mean([x[0][col] for x in xs])
        row["lo"], row["hi"] = ci(np.mean([x[1] for x in xs], 0))
        row["m lo"], row["m hi"] = ci(np.mean([x[2] for x in xs], 0))
        row["degenerate draws"] = int(sum(x[0]["degenerate draws"] for x in xs))
        g_rows.append(row)
    G = pd.DataFrame(g_rows)
    if len(G):
        G.to_csv(OUT / f"shuffle_gain_cluster{SUF}.csv", index=False)
    if MODE == "ordered":
        write_tex(P, G, info)
    (OUT / f"MANIFEST_boot{SUF}.json").write_text(json.dumps({
        "script": "scripts/review_dec14_cluster_boot.py", "unit mode": MODE, "seed": SEED, "draws": DRAWS, "level": LEVEL,
        "strict budgets": STRICT, "budgets": TARGETS, "units": info,
        "inputs": ["results/review_dec14/cluster_boot/<benchmark>/{changes,stretches}.csv.gz",
                   "results/review_dec14/cluster_boot/shuffled/<benchmark>/{changes,stretches}.csv.gz",
                   "results/leakfree_dec06/t100/paired.csv"],
        "outputs": [f"paired_cluster{SUF}.csv", f"shuffle_gain_cluster{SUF}.csv"]
        + (["PAPER_DIR/review_dec14_cluster.tex"] if MODE == "ordered" else []),
        "seconds": round(time.time() - started)}, indent=1))
    print(P[P.key == "mean"][["monitor", "reference", "recall diff", "recall lo", "recall hi", "stream lo", "stream hi",
                              "matched diff", "matched lo", "matched hi", "stream m lo", "stream m hi"]].round(3).to_string())
    print(P[P.key != "mean"].query("a in ['uw','sw','fc'] and r in ['pre','sw_r','uw']")[
        ["benchmark", "monitor", "reference", "matched diff", "matched lo", "matched hi", "stream m lo", "stream m hi"]
    ].round(3).to_string())
    if len(G):
        print(G[["benchmark", "monitor", "gain", "lo", "hi", "matched gain", "m lo", "m hi", "degenerate draws"]].round(3)
              .to_string())
        print("strict gains with cluster interval clear of 0:", int((G["lo"] > 0).sum()), "of", len(G))
        print("matched gains with cluster interval clear of 0:", int((G["m lo"] > 0).sum()), "of", len(G))
    print(json.dumps(info))


def f3(x):
    return f"{x:+.3f}"                                  # the style of tab:lfpaired


def side(lo, hi):
    return np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


def exclusion_notes(P, G, info):
    """Caption clauses on the unit, read from the BOOT_UNIT=exclusion run (which must exist in OUT)."""
    E = pd.read_csv(OUT / "paired_cluster_exclusion.csv")
    GE = pd.read_csv(OUT / "shuffle_gain_cluster_exclusion.csv")
    shown = pd.DataFrame([(a, r, b) for a, r, bs in SHOWN for b in bs], columns=["a", "r", "key"])
    m = shown.merge(P, on=["a", "r", "key"]).merge(E, on=["a", "r", "key"], suffixes=("", " exclusion"))
    assert len(m) == len(shown)
    mean = m[m.key == "mean"]
    for col in ("recall", "matched"):                 # no mean row of the table changes whether its interval clears 0
        assert (side(mean[f"{col} lo"], mean[f"{col} hi"]) ==
                side(mean[f"{col} lo exclusion"], mean[f"{col} hi exclusion"])).all(), col
    one = m[(m.key != "mean")]
    moved = one[(side(one["matched lo"], one["matched hi"]) != side(one["matched lo exclusion"], one["matched hi exclusion"]))]
    ex = moved.iloc[0]                                  # first single-benchmark row that crosses 0 at the matched rate
    ge = GE[GE.key == "mean"]
    g0 = G[G.key == "mean"]
    assert (ge["lo"] > 0).all() and (ge["m lo"] > 0).all() and (g0["lo"] > 0).all() and (g0["m lo"] > 0).all()
    t = info["terra"]
    deg = int(E[E.key == "terra"]["degenerate draws"].max())
    a = (f". The pairs $(C, D)$ and $(D, C)$ share the monitor fitted and tuned for the exclusion set $\\{{C, D\\}}$, so they "
         f"are not independent; on Terra Incognita {t['clusters with scored changes']} of the {t['clusters']} ordered "
         f"pairs carry scored changes. With the exclusion set as unit (RxRx1 unchanged; on Terra Incognita {deg} of the "
         f"2\\,000 draws hold no scored change and are left out), no mean row changes whether its intervals clear 0, and "
         f"single-benchmark rows near 0 can cross it: {ex['monitor']} minus {ex['reference']} on {NAME[ex['key']]} at 0.5 "
         f"becomes [{f3(ex['matched lo exclusion'])}, {f3(ex['matched hi exclusion'])}]")
    b = "; with the exclusion set as unit (Table~\\ref{tab:lfcluster}) every mean stays clear of 0"
    return a, b


def write_tex(P, G, info):
    note, gnote = exclusion_notes(P, G, info)
    head = ("monitor & reference & benchmark & unit & strict recall & recall at 0.5 \\\\")
    lines = ["\\begin{table}[h]", "\\centering\\footnotesize",
             "\\caption{Leak-free paired differences of the rows that Section~\\ref{sec:rq3b} reads, monitor minus "
             "reference, with 95\\% intervals from a cluster bootstrap over ordered pairs of domains (2\\,000 draws): a "
             "draw resamples the ordered pairs of a benchmark and keeps every presentation of each, its change and the "
             "stretch that follows; on RxRx1 the unit is the arriving domain. Strict recall pools the strict budgets; "
             "recall at 0.5: at a realised rate of 0.5 false alarms per 1\\,000 samples. Point values are those of "
             "Table~\\ref{tab:lfpaired}; SW-R minus PRE, not in that table, is the difference of their rows in the "
             "article's Table~3 and in Table~\\ref{tab:lfmatched05}. Mean: over six benchmarks, independent draws per benchmark. Seed 0 only, so "
             "the intervals leave out the variation between seeds" + note + "}\\label{tab:lfcluster}",
             "\\begin{tabular}{@{}llllcc@{}}", "\\toprule", head, "\\midrule"]
    for a, r, bs in SHOWN:
        for b in bs:
            x = P[(P.a == a) & (P.r == r) & (P.key == b)]
            if x.empty:
                continue
            x = x.iloc[0]
            unit = {"pair": "pairs", "domain": "domains"}.get(x["unit"], "")
            bn = "mean of six" if b == "mean" else NAME[b]
            lines.append(f"{x['monitor']} & {x['reference']} & {bn} & {unit} & {f3(x['recall diff'])} "
                         f"[{f3(x['recall lo'])}, {f3(x['recall hi'])}] & {f3(x['matched diff'])} "
                         f"[{f3(x['matched lo'])}, {f3(x['matched hi'])}] \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out = ["\n".join(lines)]
    if len(G):
        g = ["\\begin{table}[h]", "\\centering\\footnotesize",
             "\\caption{Leak-free shuffle gain (shuffled minus intact) in strict recall and in recall at a realised rate "
             "of 0.5 false alarms per 1\\,000 samples, with 95\\% intervals from the cluster bootstrap over ordered pairs "
             "of domains of Table~\\ref{tab:lfcluster} (RxRx1: arriving domains); point values as in "
             "Table~\\ref{tab:lfshuffle}" + gnote + "}\\label{tab:lfshufflecluster}",
             "\\begin{tabular}{@{}llcc@{}}", "\\toprule", "benchmark & monitor & strict recall & recall at 0.5 \\\\",
             "\\midrule"]
        for _, x in G.iterrows():
            g.append(f"{x['benchmark']} & {x['monitor']} & {f3(x['gain'])} [{f3(x['lo'])}, {f3(x['hi'])}] & "
                     f"{f3(x['matched gain'])} [{f3(x['m lo'])}, {f3(x['m hi'])}] \\\\")
        g += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        out.append("\n".join(g))
    (PAPER / "review_dec14_cluster.tex").write_text("\n\n".join(out) + "\n")


if __name__ == "__main__":
    main()
