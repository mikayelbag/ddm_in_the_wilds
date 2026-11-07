"""RQ3 tables for the paper, from results/rq3/ (written by notebooks/rq3.ipynb).

    python scripts/paper_rq3_tables.py

Writes, next to the paper sources:
  14_t_rq3_summary.tex   mean recall over the strict budgets, mean false alarms at high recall
  15_rq3_tables.tex      every budget and recall target, detector ANY, paired marks;
                         random against contiguous cross-fitting folds (results/rq3/random/);
                         robustness over seeds and backbones (results/rq3/<variant>/);
                         ahead and behind counts per run; budget adherence; the whitening ablation;
                         published online detectors (results/rq3/online/);
                         leave-domain-out and domain-level inference (results/rq3/domain_checks/);
                         UW's settings, other selection rules, online detectors at other seeds and
                         latency (results/rq3/sensitivity/, selection_checks.csv, seed<n>/online/,
                         latency.csv)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("RQ3_RESULTS", ROOT / "results" / "rq3"))
PAPER = ROOT.parent / "writing" / "paper"
ORDER = ["Camelyon17", "RxRx1", "Terra Incognita", "CivilComments", "iWildCam", "fMoW"]
SHORT = {"Terra Incognita": "Terra Inc.", "CivilComments": "CivilComm."}
BASELINES = ["ks", "mmd", "bbsd"]
FIVE = ORDER[:5]
CHANNELS = ["uw", "pu", "cpu", "px", "c2stfg", "c2st"] + BASELINES + ["error"]
INLINE = CHANNELS
ONLINE = ["jang", "mmd", "scanb", "conformal"]
ONLINE_NAME = {"jang": "Jang", "mmd": "Cobb", "scanb": "scan B", "conformal": "conformal"}
REFS = ["c2st", "c2stfg"]
STRICT = [2000, 5000, 10000]
HIGH = [0.8, 0.9]
VARIANTS = [("", "seed 0"), ("seed1", "seed 1"), ("seed2", "seed 2"), ("dinov2", "DINOv2")]
# result files keep the notebook's channel ids; the paper prints these names
NAME = {"error": "error", "c2st": "C2ST", "c2stfg": "C2ST-G", "ks": "KS", "mmd": "MMD", "bbsd": "BBSD",
        "px": "CF", "uw": "UW", "pu": "UA", "cpu": "UA+R"}
ALPHA = 0.05


def holm(p):
    """Holm-adjusted p-values of one family."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def load(d):
    r, p = pd.read_csv(d / "results.csv"), pd.read_csv(d / "paired.csv")
    r, p = r[r["detector"] == "ANY"], p[p["detector"] == "ANY"].copy()
    if "recall p" in p:
        # family: one channel against one reference in one run and one mode, over benchmarks and targets
        p["p"] = np.where(p["mode"] == "budget", p["recall p"], p["fa p"])
        p["p holm"] = p.groupby(["channel", "vs", "mode"])["p"].transform(holm)
    return r, p


def ahead_behind(p):
    """+1 / -1 / 0 per paired row: Holm-adjusted when p-values exist, else the raw 95% interval."""
    better = np.where(p["mode"] == "budget", p["recall diff"] > 0, p["fa diff"] < 0)
    if "p holm" in p:
        return np.where(p["p holm"] < ALPHA, np.where(better, 1, -1), 0)
    lo = np.where(p["mode"] == "budget", p["recall diff lo"], -p["fa diff hi"])
    hi = np.where(p["mode"] == "budget", p["recall diff hi"], -p["fa diff lo"])
    return np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


anyr, anyp = load(RES)
BENCH = [b for b in ORDER if b in set(anyr["benchmark"])]


def value(b, ch, mode, t, col, r=None):
    r = anyr if r is None else r
    s = r[(r["benchmark"] == b) & (r["channel"] == ch) & (r["mode"] == mode) & (r["target"] == t)]
    return float(s[col].iloc[0]) if len(s) else np.nan


def mark(b, ch, mode, t, ref, pp=None):
    pp = anyp if pp is None else pp
    p = pp[(pp["benchmark"] == b) & (pp["channel"] == ch) & (pp["vs"] == ref) & (pp["mode"] == mode)
           & (pp["target"] == t)]
    if p.empty:
        return ""
    s = int(ahead_behind(p.iloc[:1])[0])
    return "+" if s > 0 else ("-" if s < 0 else "")


def sup(b, ch, mode, t, pp=None):
    if ch in ["error"] + REFS:
        return ""
    m = [mark(b, ch, mode, t, ref, pp) for ref in REFS]
    return f"$^{{{''.join(x or '.' for x in m)}}}$" if any(m) else ""


def fmt(v):
    return "--" if not np.isfinite(v) else f"{v:.3f}"


def strict_recall(b, ch, r=None):
    return np.nanmean([value(b, ch, "budget", t, "recall", r) for t in STRICT])


def high_fa(b, ch, r=None):
    v = [value(b, ch, "recall", t, "fa per 1000", r) for t in HIGH]
    return np.mean(v) if all(np.isfinite(v)) else np.nan


def bold(vals, best):
    return [(r"\textbf{%s}" % fmt(v)) if np.isfinite(v) and np.isclose(v, best) else fmt(v) for v in vals]


def thousands(t):
    return f"{int(t):,}".replace(",", r"\,")


def tally(s):
    """ahead/behind from an array of +1, 0, -1."""
    return f"{int((np.asarray(s) > 0).sum())}/{int((np.asarray(s) < 0).sum())}"


def complete_csv(path, benchmarks):
    """A run's file, which must hold every benchmark."""
    table = pd.read_csv(path)
    assert set(benchmarks) <= set(table["benchmark"]), f"{path} lacks a benchmark"
    return table


# ------------------------------------------------------------------ inline summary
cols = len(INLINE) + 1
lines = ["% generated by ddm_in_the_wilds/scripts/paper_rq3_tables.py -- do not edit",
         r"\begin{table*}[t]",
         r"\caption{RQ3, detector ANY, held-out folds. Recall: mean over the budgets of one false alarm per"
         r" 2\,000, 5\,000 and 10\,000 samples. Skill: the same mean of recall minus the rotated recall. False alarms:"
         r" mean per 1\,000 samples over the recall targets"
         r" 0.8 and 0.9 (-- where a channel does not reach both). KS, MMD and a reduced BBSD follow"
         r" Rabanser et~al.; CF, UW, UA and UA+R use contiguous folds. fMoW enters RQ3 only and was added after the method was fixed."
         r" Best per row in bold.}",
         r"\label{tab:rq3summary}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{l" + "c" * len(INLINE) + "}", r"\toprule",
         " & " + " & ".join(NAME[c] for c in INLINE) + r" \\", r"\midrule",
         r"\multicolumn{" + str(cols) + r"}{l}{\emph{recall at a strict budget}} \\"]
for b in BENCH:
    vals = [strict_recall(b, ch) for ch in INLINE]
    lines.append(f"{SHORT.get(b, b)} & " + " & ".join(bold(vals, np.nanmax(vals))) + r" \\")
lines += [r"\midrule", r"\multicolumn{" + str(cols) + r"}{l}{\emph{skill at a strict budget}} \\"]
for b in BENCH:
    vals = [np.nanmean([value(b, ch, "budget", t, "skill") for t in STRICT]) for ch in INLINE]
    lines.append(f"{SHORT.get(b, b)} & " + " & ".join(bold(vals, np.nanmax(vals))) + r" \\")
lines += [r"\midrule", r"\multicolumn{" + str(cols) + r"}{l}{\emph{false alarms per 1\,000 at high recall}} \\"]
for b in BENCH:
    vals = [high_fa(b, ch) for ch in INLINE]
    lines.append(f"{SHORT.get(b, b)} & " + " & ".join(bold(vals, np.nanmin(vals))) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(PAPER / "14_t_rq3_summary.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ appendix: full grid
budgets = sorted(anyr.loc[anyr["mode"] == "budget", "target"].unique())
recalls = sorted(anyr.loc[anyr["mode"] == "recall", "target"].unique())
out = ["% generated by ddm_in_the_wilds/scripts/paper_rq3_tables.py -- do not edit",
       r"\begin{table*}[p]",
       r"\caption{RQ3, detector ANY on the held-out folds. Left: recall at each budget, in samples per false alarm."
       r" Right: false alarms per 1\,000 samples at each recall target. Superscripts: the channel is ahead of (+) or"
       r" behind (-) C2ST (first) and C2ST-G (second) on the paired stream bootstrap, . where neither" +
       (r", at 5\% after Holm's correction over all cells of one channel against one"
       r" reference and one mode" if "p holm" in anyp else r", 95\% interval excluding 0") + ".}",
       r"\label{tab:rq3full}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
       r"\begin{tabular}{ll" + "c" * len(budgets) + "|" + "c" * len(recalls) + "}", r"\toprule",
       " & & " + " & ".join(thousands(t) for t in budgets) + " & " + " & ".join(f"{t:g}" for t in recalls)
       + r" \\", r"\midrule"]
for b in BENCH:
    for i, ch in enumerate(CHANNELS):
        cells = [SHORT.get(b, b) if i == 0 else "", NAME[ch]]
        for mode, targets, col in (("budget", budgets, "recall"), ("recall", recalls, "fa per 1000")):
            cells += [fmt(value(b, ch, mode, t, col)) + sup(b, ch, mode, t) for t in targets]
        out.append(" & ".join(cells) + r" \\")
    out.append(r"\midrule" if b != BENCH[-1] else r"\bottomrule")
out += [r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ appendix: random against contiguous folds
if (RES / "random" / "results.csv").exists():
    rr, rp = load(RES / "random")
    bench_r = [b for b in BENCH if b in set(rr["benchmark"])]
    out += [r"\begin{table}[t]",
            r"\caption{Random against contiguous cross-fitting folds for CF and UW, detector ANY, held-out folds."
            r" Recall at the strict budgets and false alarms per 1\,000 samples at recall 0.8 and 0.9; C2ST and"
            r" C2ST-G do not cross-fit and appear once. Superscripts as in Table~\ref{tab:rq3full}, each against"
            r" the references on the same streams.}",
            r"\label{tab:rq3blocked}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
            r"\begin{tabular}{lll" + "c" * len(STRICT) + "|" + "c" * len(HIGH) + "}", r"\toprule",
            " & folds & & " + " & ".join(thousands(t) for t in STRICT) + " & " + " & ".join(f"{t:g}" for t in HIGH)
            + r" \\", r"\midrule"]
    for b in bench_r:
        first = True
        for folds, r, pp in (("", None, None), ("random", rr, rp), ("contiguous", None, None)):
            chans = REFS if folds == "" else ["uw", "px", "pu", "cpu"]
            for i, ch in enumerate(chans):
                cells = [SHORT.get(b, b) if first else "", folds if i == 0 else "", NAME[ch]]
                first = False
                for mode, targets, col in (("budget", STRICT, "recall"), ("recall", HIGH, "fa per 1000")):
                    cells += [fmt(value(b, ch, mode, t, col, r)) + sup(b, ch, mode, t, pp) for t in targets]
                out.append(" & ".join(cells) + r" \\")
        out.append(r"\midrule" if b != bench_r[-1] else r"\bottomrule")
    out += [r"\end{tabular}", r"\end{table}", ""]

# ------------------------------------------------------------------ appendix: robustness
have = [(v, name) for v, name in VARIANTS if (RES / v / "results.csv").exists()]
if len(have) > 1:
    runs = {v: load(RES / v) for v, _ in have}
    out += [r"\begin{table*}[t]",
            r"\caption{Robustness, detector ANY, held-out folds: mean recall over the strict budgets for UW, UA+R,"
            r" C2ST-G and the best of the three shift tests, per seed and for the second backbone (DINOv2"
            r" ViT-S/14 on the images, all-mpnet-base-v2 on CivilComments). In brackets: strict budgets out of three at"
            r" which UW is ahead of / behind C2ST-G, as in Table~\ref{tab:rq3full}. The seeds are"
            r" run on the five benchmarks of RQ1 and RQ2 and fMoW at seed 0 only (--).}",
            r"\label{tab:rq3robust}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
            r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "cccc" * len(have) + "}", r"\toprule",
            " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{name}}}" for _, name in have) + r" \\",
            "".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(have))),
            " & " + " & ".join(["UW & UA+R & C2ST-G & test"] * len(have)) + r" \\", r"\midrule"]
    for b in BENCH:
        cells = [SHORT.get(b, b)]
        for v, _ in have:
            r, pp = runs[v]
            if b not in set(r["benchmark"]):
                cells += ["--"] * 4
                continue
            g = pp[(pp["benchmark"] == b) & (pp["channel"] == "uw") & (pp["vs"] == "c2stfg") & (pp["mode"] == "budget")
                    & pp["target"].isin(STRICT)]
            s = ahead_behind(g)
            win, loss = int((s > 0).sum()), int((s < 0).sum())
            best = max(strict_recall(b, ch, r) for ch in BASELINES)
            cells += [f"{strict_recall(b, 'uw', r):.3f} ({win}/{loss})", fmt(strict_recall(b, "cpu", r)),
                      fmt(strict_recall(b, "c2stfg", r)), fmt(best)]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]

# ------------------------------------------------------------------ budget adherence, strict budgets
ALL = CHANNELS
ratios = {(b, ch): np.array([1000.0 / value(b, ch, "budget", t, "fa per 1000") / t for t in STRICT]) for b in BENCH for ch in ALL}
every_ratio = np.concatenate(list(ratios.values()))
every_ratio = every_ratio[np.isfinite(every_ratio)]
out += [r"\begin{table*}[t]",
        r"\caption{Budget adherence, detector ANY, held-out folds: achieved samples per false alarm as a multiple of"
        r" the target, lowest to highest over the strict budgets. Below 1 is noisier than the budget, as "
        rf"{int((every_ratio < 1).sum())} of the {len(every_ratio)} channel-budget points are, the lowest at {every_ratio.min():.2f}.}}",
        r"\label{tab:rq3adherence}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l" + "c" * len(ALL) + "}", r"\toprule",
        " & " + " & ".join(NAME[c] for c in ALL) + r" \\", r"\midrule"]
for b in BENCH:
    cells = [SHORT.get(b, b)]
    for ch in ALL:
        v = ratios[(b, ch)]
        cells.append("--" if not np.all(np.isfinite(v)) else f"{v.min():.2f}--{v.max():.2f}")
    out.append(" & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]

# ------------------------------------------------------------------ what the whitening adds
if (RES / "ablation" / "results.csv").exists():
    ar, ap = load(RES / "ablation")
    ABL = [("uw", "UW"), ("sh", "placebo"), ("tw", "total"), ("pre", "PRE"), ("ax", "AX"), ("px", "CF")]
    out += [r"\begin{table*}[t]",
            r"\caption{What the whitening adds, detector ANY, held-out folds, window pairs with $T = 100$ only, so these"
            r" numbers are not those of Table~\ref{tab:rq3summary}. Recall: mean over the strict budgets. In brackets:"
            r" strict budgets out of three at which the channel is ahead of / behind UW. UW: the between-block covariance."
            r" Placebo: whitened by the between-block covariance with rows dealt to blocks at random. Total: whitened by"
            r" the total covariance on PRE. PRE: UW's features unwhitened. AX: 64 principal components of the activations."
            r" CF: as in Section~\ref{sec:unitaware}.}",
            r"\label{tab:rq3ablation}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{l" + "c" * len(ABL) + "}", r"\toprule",
            " & " + " & ".join(n for _, n in ABL) + r" \\", r"\midrule"]
    for b in BENCH:
        cells = [SHORT.get(b, b)]
        for ch, _ in ABL:
            v = strict_recall(b, ch, ar)
            g = ap[(ap["benchmark"] == b) & (ap["channel"] == ch) & (ap["vs"] == "uw") & (ap["mode"] == "budget")
                   & ap["target"].isin(STRICT)]
            s = ahead_behind(g) if len(g) else np.array([])
            cells.append(fmt(v) + (f" ({int((s > 0).sum())}/{int((s < 0).sum())})" if len(g) else ""))
        out.append(" & ".join(cells) + r" \\")
    means = [np.nanmean([strict_recall(b, ch, ar) for b in BENCH if b != "fMoW"]) for ch, _ in ABL]
    out += [r"\midrule", "mean of five & " + " & ".join(fmt(m) for m in means) + r" \\", r"\bottomrule",
            r"\end{tabular}", r"\end{table*}"]

# ------------------------------------------------------------------ ahead and behind, per run
if len(have) > 1:
    out += [r"\begin{table*}[t]",
            r"\caption{Ahead / behind counts, detector ANY, on the five benchmarks of RQ1 and RQ2, against each reference: the"
            r" stream bootstrap, Holm-adjusted over all cells of one channel against one reference and one mode of a run."
            r" Strict: of the 15 strict budgets. All: of the 30 budgets. Recall: of the 30 recall targets, ahead meaning fewer"
            r" false alarms.}",
            r"\label{tab:rq3counts}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular}{ll" + "ccc" * len(have) + "}", r"\toprule",
            " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for _, name in have) + r" \\",
            "".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(have))),
            "channel & reference & " + " & ".join(["strict & all & recall"] * len(have)) + r" \\", r"\midrule"]
    for ch in ("uw", "cpu"):
        for i, ref in enumerate(["c2st", "c2stfg"] + BASELINES):
            cells = [NAME[ch] if i == 0 else "", NAME[ref]]
            for v, _ in have:
                pp = runs[v][1]
                g = pp[pp["benchmark"].isin(FIVE) & (pp["channel"] == ch) & (pp["vs"] == ref)]
                bud, rec = g[g["mode"] == "budget"], g[g["mode"] == "recall"]
                cells += [tally(ahead_behind(bud[bud["target"].isin(STRICT)])), tally(ahead_behind(bud)),
                          tally(ahead_behind(rec))]
            out.append(" & ".join(cells) + r" \\")
        out.append(r"\midrule" if ch == "uw" else r"\bottomrule")
    out += [r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ published online detectors
online = {m: pd.read_csv(RES / "online" / f"{m}.csv") for m in ONLINE if (RES / "online" / f"{m}.csv").exists()}
if online:
    means = {ch: np.nanmean([strict_recall(b, ch) for b in BENCH]) for ch in ["c2st", "c2stfg"] + BASELINES}
    strongest = sorted(means, key=means.get, reverse=True)[:2]
    rows_on = [("uw", NAME["uw"]), ("cpu", NAME["cpu"])] + [(c, NAME[c]) for c in strongest] \
        + [(m, ONLINE_NAME[m]) for m in ONLINE if m in online]
    cells_on = [(b, t) for b in BENCH for t in STRICT]

    def on_value(row, b, mode, t, col):
        if row in online:
            x = online[row]
            x = x[(x["benchmark"] == b) & (x["mode"] == mode) & (x["target"] == t)]
            return float(x[col].iloc[0]) if len(x) else np.nan
        return value(b, row, mode, t, col)

    recall_on = {r: np.array([on_value(r, b, "budget", t, "recall") for b, t in cells_on]) for r, _ in rows_on}
    fa_on = {r: np.array([on_value(r, b, "budget", t, "fa per 1000") for b, t in cells_on]) for r, _ in rows_on}
    shared = np.all([np.isfinite(v) for v in recall_on.values()], axis=0)
    n_cols = 1 + len(cells_on) + 3
    head1 = " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{SHORT.get(b, b)}}}" for b in BENCH) \
        + r" & \multicolumn{3}{c}{all cells} \\"
    rule = "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(BENCH) + 1))
    head2 = " & " + " & ".join([r"2\,000 & 5\,000 & 10\,000"] * len(BENCH)) + rf" & reached & mean & {int(shared.sum())} shared \\"
    show = lambda v: "n.r." if not np.isfinite(v) else f"{v:.3f}"
    out += [r"\begin{table*}[t]",
            r"\caption{Published online detectors under this protocol against UW, UA+R and the two strongest references,"
            r" held-out folds, strict budgets. Top: recall. Bottom: false alarms per 1\,000 samples. Jang: sequential"
            r" classifier test; Cobb: kernel statistic of Cobb et al.; scan B: scan B-statistic; conformal: inductive"
            r" conformal test. n.r.: the method has no configuration in the band on every fold, so it has no value there."
            r" Mean: over the cells a row reaches, so rows with different counts are not comparable. Shared: the mean over"
            r" the cells every row reaches, which is the comparable column.}",
            r"\label{tab:rq3online}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
            r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "ccc" * (len(BENCH) + 1) + "}", r"\toprule",
            head1, rule, head2, r"\midrule"]
    for r, name in rows_on:
        v = recall_on[r]
        out.append(" & ".join([name] + [show(x) for x in v] + [f"{int(np.isfinite(v).sum())}/{len(v)}",
                                                               f"{np.nanmean(v):.3f}", f"{v[shared].mean():.3f}"]) + r" \\")
    out.append(r"\midrule")
    for r, name in rows_on:
        out.append(" & ".join([name] + [show(x) for x in fa_on[r]] + ["", "", ""]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
    out += [r"\begin{table*}[t]",
            r"\caption{Published online detectors at a fixed recall, held-out folds: false alarms per 1\,000 samples at"
            r" recall 0.8 and 0.9. n.r.: no configuration reaches the target on every fold.}",
            r"\label{tab:rq3onlinefa}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{l" + "cc" * len(BENCH) + "}", r"\toprule",
            " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SHORT.get(b, b)}}}" for b in BENCH) + r" \\",
            "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(BENCH))),
            " & " + " & ".join(["0.8 & 0.9"] * len(BENCH)) + r" \\", r"\midrule"]
    for r, name in rows_on:
        out.append(" & ".join([name] + [show(on_value(r, b, "recall", t, "fa per 1000")) for b in BENCH for t in HIGH]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ domain-level checks
CHECKS = RES / "domain_checks"
if (CHECKS / "leave_domain_out.csv").exists():
    lod = pd.read_csv(CHECKS / "leave_domain_out.csv")
    lod = lod[lod["target"].isin(STRICT)]
    out += [r"\begin{table*}[t]",
            r"\caption{Leave-domain-out selection, detector ANY, held-out folds, mean over the strict budgets. Each cell: recall"
            r" of the main run's pick (shared) and of the pick chosen without the scored domains (unseen), on the same changes"
            r" and stretches. Then means over the six benchmarks: recall and false alarms per 1\,000 samples. Ratio: unseen false"
            r" alarms at each budget over those it allows, mean over the benchmarks. Over: cells of 18 above the budget, unseen."
            r" Only selection withholds the domains: what UW fits on PRE does not.}",
            r"\label{tab:rq3lod}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
            r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "c" * len(BENCH) + "cccccccc}", r"\toprule",
            " & " + " & ".join(SHORT.get(b, b) for b in BENCH)
            + r" & \multicolumn{2}{c}{recall} & \multicolumn{2}{c}{false alarms} & \multicolumn{3}{c}{ratio} & over \\",
            " & " * len(BENCH) + r" & shared & unseen & shared & unseen & 2\,000 & 5\,000 & 10\,000 & \\", r"\midrule"]
    for ch in CHANNELS:
        g = lod[lod["channel"] == ch]
        cells = [NAME[ch]]
        for b in BENCH:
            x = g[g["benchmark"] == b]
            cells.append(f"{x['recall shared'].mean():.3f} / {x['recall unseen'].mean():.3f}")
        cells += [f"{g[c].mean():.3f}" for c in ("recall shared", "recall unseen", "fa per 1000 shared", "fa per 1000 unseen")]
        over = g["fa per 1000 unseen"] * g["target"] / 1000.0
        cells += [f"{over[g['target'] == t].mean():.2f}" for t in STRICT] + [str(int((over > 1).sum()))]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
if (CHECKS / "domain_inference.csv").exists():
    inf = pd.read_csv(CHECKS / "domain_inference.csv")
    for unit in ("pair", "domain"):
        inf[f"{unit} holm"] = inf.groupby(["channel", "vs"])[f"{unit} p"].transform(holm)
        inf[f"{unit} s"] = np.where(inf[f"{unit} holm"] < ALPHA, np.sign(inf["diff"]), 0)
    # 2,000 draws set the floor of the domain p-value: at the floor no draw had the other sign
    inf["same sign"] = np.where(inf["domain p"] < 1.5 * 2 / 2000, np.sign(inf["diff"]), 0)
    FEW = [b for b in FIVE if b != "RxRx1"]
    few = inf[inf["benchmark"].isin(FEW) & (inf["channel"] == "uw") & inf["vs"].isin(["c2st", "c2stfg"] + BASELINES)
              & inf["target"].isin(STRICT)]
    SHARE = float((1 - (few["domain p"] * 2001 / 2 - 1) / 2000).median())
    out += [r"\begin{table*}[t]",
            r"\caption{Ahead / behind counts at the strict budgets, seed 0, detector ANY, under the resampling units of"
            r" Section~\ref{sec:metrics}, each Holm-adjusted over all budgets of one channel against one reference. Domains:"
            r" the domain bootstrap as a test, on RxRx1 alone, which has 34. Same sign: on the benchmarks with four or five"
            r" domains and on fMoW, budgets at which the difference has one sign in every resample of at least two domains, which"
            r" describes and does not test. UW's median share of resamples with the sign of the mean difference over those"
            rf" comparisons is {SHARE:.2f}.}}",
            r"\label{tab:rq3domain}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{llccccccc}", r"\toprule",
            r" & & \multicolumn{2}{c}{five benchmarks, of 15} & RxRx1, of 3 & four others, of 12 & \multicolumn{3}{c}{fMoW, of 3} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-5}\cmidrule(lr){6-6}\cmidrule(lr){7-9}",
            r"channel & reference & streams & pairs & domains & same sign & streams & pairs & same sign \\", r"\midrule"]
    for ch in ("uw", "pu", "cpu"):
        for i, ref in enumerate(["c2st", "c2stfg", "px"] + BASELINES):
            if ref == ch:
                continue
            cells = [NAME[ch] if i == 0 else "", NAME[ref]]
            pick = lambda bench: inf[inf["benchmark"].isin(bench) & (inf["channel"] == ch) & (inf["vs"] == ref)
                                     & inf["target"].isin(STRICT)]
            stream = lambda bench: anyp[anyp["benchmark"].isin(bench) & (anyp["channel"] == ch) & (anyp["vs"] == ref)
                                        & (anyp["mode"] == "budget") & anyp["target"].isin(STRICT)]
            cells += [tally(ahead_behind(stream(FIVE))), tally(pick(FIVE)["pair s"]), tally(pick(["RxRx1"])["domain s"]),
                      tally(pick(FEW)["same sign"]), tally(ahead_behind(stream(["fMoW"]))), tally(pick(["fMoW"])["pair s"]),
                      tally(pick(["fMoW"])["same sign"])]
            out.append(" & ".join(cells) + r" \\")
        out.append(r"\midrule" if ch != "cpu" else r"\bottomrule")
    out += [r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ settings, selection, pairing, seeds, latency
sens = complete_csv(RES / "sensitivity" / "results.csv", BENCH)
SENS = [("uw", "UW"), ("s_p25", "PRE 25\\%"), ("s_p50", "PRE 50\\%"), ("s_e01", r"ridge $\times 0.1$"),
        ("s_e10", r"ridge $\times 10$"), ("s_k5", "$k = 5$"), ("s_k20", "$k = 20$")]
sens_caption = (r"UW's settings, detector ANY, held-out folds, window pairs with $T = 100$, seed 0. Recall: mean over the strict"
                r" budgets. In brackets: strict budgets out of three at which the variant is ahead of / behind UW.")
sr, sp = load(RES / "sensitivity")
out += [r"\begin{table*}[t]", rf"\caption{{{sens_caption}}}", r"\label{tab:rq3sens}", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "c" * len(SENS) + "}", r"\toprule",
        " & " + " & ".join(n for _, n in SENS) + r" \\", r"\midrule"]
for b in BENCH:
    cells = [SHORT.get(b, b)]
    for ch, _ in SENS:
        g = sp[(sp["benchmark"] == b) & (sp["channel"] == ch) & (sp["vs"] == "uw") & (sp["mode"] == "budget")
               & sp["target"].isin(STRICT)]
        cells.append(fmt(strict_recall(b, ch, sr)) + (f" ({tally(ahead_behind(g))})" if len(g) else ""))
    out.append(" & ".join(cells) + r" \\")
out += [r"\midrule", "mean of six & " + " & ".join(fmt(np.nanmean([strict_recall(b, ch, sr) for b in BENCH])) for ch, _ in SENS)
        + r" \\", r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

sel = complete_csv(RES / "selection_checks.csv", BENCH)
RULES = ["normal", "band 2", "band 5", "lower edge"]
sel_caption = (r"RQ3's joint selection under other rules, detector ANY, held-out folds, seed 0, mean over the strict budgets"
               r" and the benchmarks each rule reaches. Band 2 and 5: the band $[A, 2A]$ and $[A, 5A]$. Lower edge: no change"
               r" positions (Section~\ref{sec:references}). Each cell: recall / false alarms per 1\,000 samples, then the"
               r" cells reached out of 18.")
check = sel[sel["rule"] == "normal"].merge(anyr[anyr["mode"] == "budget"], on=["benchmark", "channel", "target"])
assert np.allclose(check["recall_x"], check["recall_y"]), "normal rows must match results.csv"
x = sel[sel["target"].isin(STRICT)]
out += [r"\begin{table*}[t]", rf"\caption{{{sel_caption}}}", r"\label{tab:rq3selection}", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "c" * len(RULES) + "}", r"\toprule",
        " & " + " & ".join(RULES) + r" \\", r"\midrule"]
for ch in CHANNELS:
    cells = [NAME[ch]]
    for rule in RULES:
        g = x[(x["channel"] == ch) & (x["rule"] == rule)]
        cells.append(f"{g['recall'].mean():.3f} / {g['fa per 1000'].mean():.3f}, {len(g)}" if len(g) else "--")
    out.append(" & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

edge = sel[sel["rule"] == "lower edge"]
edge_targets = sorted(edge["target"].unique())
out += [r"\begin{table*}[t]",
        r"\caption{RQ3's channels under the lower-edge rule at every budget, detector ANY, held-out folds, seed 0, mean over"
        r" the six benchmarks. Each cell: recall / false alarms per 1\,000 samples. Down a column the false alarms are"
        r" close, so channels compare there. The cap of Section~\ref{sec:nopositions} comes close only on RxRx1; in RQ3 $L$ varies by domain.}",
        r"\label{tab:rq3loweredge}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l" + "c" * len(edge_targets) + "}", r"\toprule",
        " & " + " & ".join(thousands(t) for t in edge_targets) + r" \\", r"\midrule"]
for ch in CHANNELS:
    cells = [NAME[ch]]
    for t in edge_targets:
        g = edge[(edge["channel"] == ch) & (edge["target"] == t)]
        assert len(g) == len(BENCH)
        cells.append(f"{g['recall'].mean():.3f} / {g['fa per 1000'].mean():.2f}")
    out.append(" & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

pair_caption = (r"UW, UA and UA+R against the published online detectors, change by change on the same streams, seed 0, strict"
                r" budgets. Cells: budgets both reach, out of 18. Difference: mean recall difference over those cells. Then"
                r" ahead / behind counts on the stream and on the domain bootstrap, each Holm-adjusted over all budgets of"
                r" one channel against one method. Outside RxRx1 the domain count describes and does not test"
                r" (Section~\ref{sec:metrics}).")
op = pd.read_csv(RES / "online" / "paired.csv")
op = op[op["target"].isin(STRICT)]
out += [r"\begin{table}[t]", rf"\caption{{{pair_caption}}}", r"\label{tab:rq3onlinepaired}", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llcccc}", r"\toprule",
        r"channel & method & cells & difference & streams & domains \\", r"\midrule"]
for ch in ("uw", "pu", "cpu"):
    for i, m in enumerate(ONLINE):
        g = op[(op["channel"] == ch) & (op["vs"] == m)]
        signed = lambda col: np.where(g[col] < ALPHA, np.sign(g["diff"]), 0)
        out.append(f"{NAME[ch] if i == 0 else ''} & {ONLINE_NAME[m]} & {len(g)} & {g['diff'].mean():+.3f} & "
                   f"{tally(signed('stream p holm'))} & {tally(signed('domain p holm'))} \\\\")
    out.append(r"\midrule" if ch != "cpu" else r"\bottomrule")
out += [r"\end{tabular}", r"\end{table}", ""]

seeds_caption = (r"Published online detectors at three seeds on the five benchmarks of RQ1 and RQ2, detector ANY for UW, held-out folds:"
                 r" mean recall over the strict budgets a method reaches, then the budgets reached out of 15.")
seed_runs = {"": "seed 0", "seed1": "seed 1", "seed2": "seed 2"}
seed_tables = {v: {m: complete_csv(RES / v / "online" / f"{m}.csv", FIVE) for m in ONLINE} for v in seed_runs}
out += [r"\begin{table}[t]", rf"\caption{{{seeds_caption}}}", r"\label{tab:rq3onlineseeds}", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "c" * len(seed_runs) + "}", r"\toprule",
        " & " + " & ".join(seed_runs.values()) + r" \\", r"\midrule"]
out.append("UW & " + " & ".join(
    f"{np.mean([strict_recall(b, 'uw', load(RES / v)[0]) for b in FIVE]):.3f}, 15" for v in seed_runs) + r" \\")
for m in ONLINE:
    cells = [ONLINE_NAME[m]]
    for v in seed_runs:
        t = seed_tables[v][m]
        g = t[t["benchmark"].isin(FIVE) & (t["mode"] == "budget") & t["target"].isin(STRICT)]
        cells.append(f"{g['recall'].mean():.3f}, {len(g)}")
    out.append(" & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

lat_caption = (r"Cost of one score update on one core, features already computed, milliseconds: median and 95th percentile of"
               r" 200 repetitions on synthetic rows of the channel's width.")
lat = pd.read_csv(RES / "latency.csv")
pairs = list(dict.fromkeys(zip(lat["reference"], lat["window"])))
out += [r"\begin{table}[t]", rf"\caption{{{lat_caption}}}", r"\label{tab:rq3latency}", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lc" + "c" * len(pairs) + "}", r"\toprule",
        "channel & features & " + " & ".join(f"$R = {r}$, $T = {t}$" for r, t in pairs) + r" \\", r"\midrule"]
for name in dict.fromkeys(lat["channel"]):
    g = lat[lat["channel"] == name]
    cells = [name, str(int(g["features"].iloc[0]))]
    for r, t in pairs:
        x = g[(g["reference"] == r) & (g["window"] == t)].iloc[0]
        cells.append(f"{x['median ms']:.2f} / {x['p95 ms']:.2f}")
    out.append(" & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

(PAPER / "15_rq3_tables.tex").write_text("\n".join(out) + "\n")
print(f"wrote 14_t_rq3_summary.tex and 15_rq3_tables.tex ({len(BENCH)} benchmarks, variants {[n for _, n in have]})")
