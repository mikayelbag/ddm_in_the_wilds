"""Small inline tables and the RQ2 appendix dump for the combined paper.

Writes paper/11_t_rq1_small.tex, paper/13_t_rq2_detector_paired.tex, paper/12_t_rq2_feeds.tex,
paper/09_rq2_tables.tex and paper/10_extra_tables.tex, all from results/rq1 and results/rq2. Summary numbers quoted in
the prose are printed at the end. Each table is a caption ("title || notes"), a label and a tabular;
paper_table_style.py sets the look and paper_table_order.py puts the tables in the paper's appendix or in the supplement.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from paper_table_style import DASH, save_csv, short

ROOT = Path(__file__).resolve().parents[1]
RQ1, RQ2 = ROOT / "results" / "rq1", ROOT / "results" / "rq2"
PAPER = ROOT.parent / "writing" / "paper"
DET = ["DDM", "EDDM", "RDDM", "ADWIN", "KSWIN"]
BENCH = ["Camelyon17", "RxRx1", "Terra Incognita", "CivilComments", "iWildCam"]
ARL0 = [250, 500, 1000, 2000, 5000, 10000]
ARMS = ["intact", "blocks-permuted", "shuffled"]


def f3(v):
    return DASH if pd.isna(v) else f"{v:.3f}"


def f2(v):
    return DASH if pd.isna(v) else f"{v:.2f}"


def budget(t):
    return f"{int(t):,}".replace(",", "\\,")


def table(caption, label, colspec, header, rows):
    """A caption ("title || notes"), a label and a tabular; paper_table_style.py sets size, spacing and width."""
    out = ["\\begin{table}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule"]
    out += rows
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


def by_benchmark(rows_for):
    """Rows grouped by benchmark with a midrule between groups."""
    rows = []
    for i, b in enumerate(BENCH):
        if i:
            rows.append("\\midrule")
        rows += [r.replace(f"{b} & ", f"{short(b) if j == 0 else ''} & ", 1) if r.startswith(f"{b} & ") else r
                 for j, r in enumerate(rows_for(b))]
    return rows


# ------------------------------------------------------------------ RQ1 summaries
ft = pd.read_csv(RQ1 / "fa_transfer.csv")
fi = ft[ft.arm == "intact"]
so = pd.read_csv(RQ1 / "selection_optimism.csv")
r1 = pd.read_csv(RQ1 / "results.csv")
b1 = r1[r1["mode"] == "budget"]
arr = b1.pivot_table(index=["benchmark", "target", "detector"], columns="arm",
                     values="episode recall")

# ------------------------------------------------------------------ RQ1: small-change subset
ev = pd.read_csv(RQ1 / "events.csv")
ev = ev[(ev.arm == "intact") & (ev["mode"] == "budget")]
ev["small"] = ev["delta p"].abs() < 0.02
small = ev[ev.small].groupby(["benchmark", "target", "detector"]).caught.mean()
allev = ev.groupby(["benchmark", "target", "detector"]).caught.mean()
nsmall = ev[ev.small].groupby("benchmark").apply(
    lambda d: d[d.detector == "EDDM"].groupby("target").size().max(), include_groups=False)


ss = pd.read_csv(RQ1 / "small_subset.csv").set_index(["benchmark", "arl0 target", "detector"])

rows = []
for d in DET:
    for t in ARL0:
        k = ("RxRx1", t, d)
        if k not in ss.index:
            cells = [DASH] * 4
        else:
            r = ss.loc[k]
            cells = [f"{r['recall']:.3f}", f"[{r['recall lo']:.3f}, {r['recall hi']:.3f}]", f"{r['skill']:+.3f}",
                     f"{r['all recall']:.3f}"]
        rows.append(f"{d if t == ARL0[0] else ''} & {budget(t)} & " + " & ".join(cells) + " \\\\")
    if d != DET[-1]:
        rows.append("\\midrule")
T_SMALL1 = table(
    f"Recall on small changes, RxRx1, error bit, fixed budget || Small: recall on the {int(nsmall['RxRx1'])} changes whose "
    "realised error-rate difference is below 0.02, with its interval and its skill. All: recall on all 6\\,000 changes.",
    "tab:small-rq1", "llcccc",
    "detector & budget & small & interval & skill & all \\\\", rows)
save_csv("tab:small-rq1", ss.reset_index())

# ------------------------------------------------------------------ RQ2 appendix dump
r2 = pd.read_csv(RQ2 / "results.csv")
hb = r2[(r2.feed == "held") & (r2["mode"] == "budget")].copy()
hb = hb.sort_values(["benchmark", "detector", "target", "channel"])
save_csv("tab:rq2-modeA", hb)


def _side(r):
    """One channel's cells at one benchmark, detector and budget; dashes where the detector cannot be calibrated."""
    if r is None:
        return [DASH] * 5
    delay = DASH if pd.isna(r["mean delay"]) else budget(round(r["mean delay"]))
    sm = f"{r['recall on small drifts']:.3f}" if r["small drift events"] >= 30 else DASH
    return [f"{r['episode recall']:.3f} [{r['recall lo']:.3f}, {r['recall hi']:.3f}]", delay,
            f"{r['achieved fa per 1000']:.3f}", f"{r['skill']:+.3f}", sm]


lines, seen = [], set()
for b in BENCH:
    for d in DET:
        both = {c: hb[(hb.benchmark == b) & (hb.detector == d) & (hb.channel == c)].set_index("target") for c in ("error", "c2st")}
        first = True
        for t in ARL0:
            sides = [both[c].loc[t] if t in both[c].index else None for c in ("error", "c2st")]
            if sides[0] is None and sides[1] is None:
                continue
            seen |= {(b, d, t, c) for c, x in zip(("error", "c2st"), sides) if x is not None}
            lines.append(f"{short(b) if first and d == DET[0] else ''} & {d if first else ''} & {budget(t)} & "
                         + " & ".join(_side(sides[0]) + _side(sides[1])) + " \\\\")
            first = False
assert len(seen) == len(hb), "a row of the held feed is missing from the table"
head = ("& & & \\multicolumn{5}{c}{error bit} & \\multicolumn{5}{c}{representation} \\\\\n"
        "\\cmidrule(lr){4-8}\\cmidrule(lr){9-13}\n"
        "benchmark & detector & budget & recall & delay & false alarms & skill & small & recall & delay & false alarms "
        "& skill & small \\\\")
A2 = ("% RQ2 result table, generated by ddm_in_the_wilds/scripts/paper_supplement_tables.py "
      "from results/rq2/results.csv.\n\n"
      "\\begin{longtable}{lllcrrrrcrrrr}\n"
      "\\caption{RQ2 at a fixed budget, held feed: every benchmark, detector and budget on both channels || "
      "Recall with its interval. Delay: mean, in samples. Small: on RxRx1 and Camelyon17, recall on the changes whose "
      "error-rate difference is below 0.02.}\\label{tab:rq2-modeA}\\\\\n"
      "\\toprule\n" + head + "\n\\midrule\n\\endfirsthead\n\\toprule\n" + head
      + "\n\\midrule\n\\endhead\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{longtable}\n")

# ------------------------------------------------------------------ inline: per-detector paired contrast
cc = pd.read_csv(RQ2 / "channel_contrast.csv")
unp = hb.groupby(["detector", "channel"])["episode recall"].agg(["mean", "size"])
rows = []
for d in DET:
    p = cc[cc.detector == d]
    wins, losses = int((p["c2st - error"] > 0).sum()), int((p["c2st - error"] < 0).sum())
    rows.append(f"{d} & {len(p)} & {f3(p.error.mean())} & {f3(p.c2st.mean())} & "
                f"{p['c2st - error'].mean():+.3f} & {wins}/{wins + losses} & "
                f"{f3(unp.loc[(d, 'error'), 'mean'])} ({int(unp.loc[(d, 'error'), 'size'])}) & "
                f"{f3(unp.loc[(d, 'c2st'), 'mean'])} ({int(unp.loc[(d, 'c2st'), 'size'])}) \\\\")
T_DETPAIR = table(
    "Channel contrast per detector, held feed, fixed budget || Paired: mean recall over the $n$ budgets at "
    "which the detector can be calibrated on both channels, the gain, and the decided "
    "comparisons won by the representation channel. Unpaired: mean over every budget each channel "
    "reaches, with that count in parentheses.",
    "tab:rq2detpair", "lc ccc c cc",
    "& & \\multicolumn{4}{c}{paired} & \\multicolumn{2}{c}{unpaired} \\\\\n"
    "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\n"
    "detector & $n$ & error bit & representation & gain & wins & error bit & representation \\\\", rows)

# ------------------------------------------------------------------ inline: the channel contrast by benchmark and change size
_h = r2[(r2.feed == "held") & (r2["mode"] == "budget")]
_e = _h[_h.channel == "error"].set_index(["benchmark", "detector", "target"])
_c = _h[_h.channel == "c2st"].set_index(["benchmark", "detector", "target"])
_k = _e.index.intersection(_c.index)
_E, _C = _e.loc[_k], _c.loc[_k]
_d = _C["episode recall"] - _E["episode recall"]


def _contrast(name, m):
    return (f"{name} & {int(m.sum())} & {_E['episode recall'][m].mean():.3f} & {_C['episode recall'][m].mean():.3f} & "
            f"{_d[m].mean():+.3f} & {int((_d[m] > 0).sum())}/{int((_d[m] != 0).sum())} & {_E['skill'][m].mean():.3f} & "
            f"{_C['skill'][m].mean():.3f} \\\\")


rows = [_contrast(short(b), _d.index.get_level_values(0) == b) for b in BENCH]
rows += ["\\midrule", _contrast("all", np.ones(len(_d), bool))]
_sm = (_E["small drift events"] >= 30) & (_C["small drift events"] >= 30)
_ds = _C["recall on small drifts"][_sm] - _E["recall on small drifts"][_sm]
_benches = " and ".join(sorted(set(_sm[_sm].index.get_level_values(0)), key=BENCH.index))
rows += ["\\midrule", f"\\multicolumn{{8}}{{l}}{{\\emph{{{_benches}, the {int(_sm.sum())} points with 30 or more changes below 0.02}}}} \\\\"]
for label, col in (("changes below 0.02", "recall on small drifts"), ("larger changes", "recall on large drifts"),
                   ("rotated alarms, all changes", "null recall")):
    wins = f"{int((_ds > 0).sum())}/{int((_ds != 0).sum())}" if col == "recall on small drifts" else ""
    rows.append(f"{label} & {int(_sm.sum())} & {_E[col][_sm].mean():.3f} & {_C[col][_sm].mean():.3f} & "
                f"{_C[col][_sm].mean() - _E[col][_sm].mean():+.3f} & {wins} & & \\\\")
T_BENCH2 = table(
    "Error bit and representation channel by benchmark and by change size, held feed, fixed budget || Over the points, "
    "one detector at one budget, at which both channels have a number. Wins: comparisons the representation channel wins, "
    "of those not tied. Skill: recall minus the rotated recall. Lower rows: recall on the changes whose error rate moves "
    "by less than 0.02 and on the others, and the recall of the same alarm trains rotated at random.",
    "tab:rq2bench", "lccc ccc c",
    "& & \\multicolumn{2}{c}{recall} & & & \\multicolumn{2}{c}{skill} \\\\\n"
    "\\cmidrule(lr){3-4}\\cmidrule(lr){7-8}\n"
    "benchmark & points & error bit & repr. & gain & wins & error bit & repr. \\\\", rows)
save_csv("tab:rq2bench", pd.concat([_E.add_prefix("error ").reset_index(), _C.add_prefix("c2st ").reset_index(drop=True)], axis=1))

# ------------------------------------------------------------------ inline: feeds
rows = []
for seed, d in (("0", RQ2), ("1", RQ2 / "seed1"), ("2", RQ2 / "seed2")):
    fc, rs = pd.read_csv(d / "feed_comparison.csv").set_index("feed"), pd.read_csv(d / "results.csv")
    if seed != "0":
        rows.append("\\midrule")
    for f in ["held", "point", "every"]:
        x = rs[(rs.feed == f) & (rs["mode"] == "budget")]
        u = x.groupby("channel")["episode recall"].agg(["mean", "size"])
        e, c = u.loc["error"], u.loc["c2st"]
        q = fc.loc[f]
        rows.append(f"{seed if f == 'held' else ''} & {f} & {int(q['cells'])} & {q['recall diff']:+.3f} & {q['recall wins']} & "
                    f"{f3(e['mean'])} ({int(e['size'])}) & {f3(c['mean'])} ({int(c['size'])}) & "
                    f"{c['mean'] - e['mean']:+.3f} & {q['small ratio']:.2f} & "
                    f"{int(round(q['delay error'] - q['delay c2st'])):+d} \\\\")
T_FEEDS = table(
    "The three feeds of the representation channel at three seeds, fixed budget || Repr.: the representation channel. Paired: the $n$ budgets where both channels have a "
    "number, the mean gain in recall and the decided comparisons the representation channel wins. Unpaired: mean recall "
    "over every budget each channel reaches, the count in parentheses, and their difference. Small: ratio of "
    "representation to error-bit recall on changes below 0.02 in error rate on RxRx1 and Camelyon17, paired. Delay: "
    "samples by which the representation channel leads on the paired budgets.",
    "tab:rq2-feeds", "llccc ccc cc",
    "& & \\multicolumn{3}{c}{paired} & \\multicolumn{3}{c}{unpaired} & & \\\\\n"
    "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
    "seed & feed & $n$ & gain & wins & error bit & repr. & gain & small & delay \\\\", rows)

# ------------------------------------------------------------------ A3: provenance tables
# budget holds: achieved / target samples per false alarm, held-out; per detector, the figures the text quotes
rat = fi.pivot_table(index=["benchmark", "arl0 target"], columns="detector", values="ratio")
cell_spread = fi.groupby(["benchmark", "arl0 target"]).ratio.agg(lambda s: s.max() / s.min() if len(s) > 1 else np.nan)
(sb, st) = cell_spread.idxmax()
rows = []
for d in DET:
    a, e = fi[fi.detector == d].ratio, ft[ft.detector == d].ratio
    rows.append(f"{d} & {len(a)} & {a.median():.2f} & {a.min():.2f} & {a.max():.2f} & {len(e)} & {int((e < 1).sum())}"
                f" & {e.min():.2f} \\\\")
T_TRANSFER = table(
    "Calibration transfer, error bit: achieved over target samples per false alarm || Over the fixed-budget points a "
    "detector reaches. Above 1 is quieter than the budget. Below 1: points noisier than their budget. The largest "
    f"spread inside one cell, the highest ratio of the five detectors over the lowest, is {cell_spread.max():.2f}, on "
    f"{short(sb)} at {budget(st)}.",
    "tab:transfer", "lrrrrrrr",
    "& \\multicolumn{4}{c}{\\texttt{intact}} & \\multicolumn{3}{c}{three arrangements} \\\\\n"
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\n"
    "detector & points & median & min & max & points & below 1 & min \\\\", rows)
save_csv("tab:transfer", rat.reset_index())

# skill per complete cell, RQ1
pi = pd.read_csv(RQ1 / "primary_intact.csv")
sk = pi.pivot_table(index=["benchmark", "arl0 target"], columns="detector", values="skill")
nl = pi.pivot_table(index=["benchmark", "arl0 target"], columns="detector", values="null recall")
def _skill(b):
    out = []
    for t in ARL0:
        if (b, t) not in sk.index:
            continue
        out.append(f"{b} & {budget(t)} & " + " & ".join(
            f"{sk.loc[(b, t), d]:+.3f} ({nl.loc[(b, t), d]:.3f})" for d in DET) + " \\\\")
    return out
T_SKILL = table(
    "Skill at a fixed budget, error bit, complete cells || In parentheses: the rotated recall that skill subtracts, "
    "the mean over 100 random rotations.",
    "tab:skill-rq1", "llccccc",
    "benchmark & budget & DDM & EDDM & RDDM & ADWIN & KSWIN \\\\",
    by_benchmark(_skill))
save_csv("tab:skill-rq1", pi)

# tuning-to-held-out gap per detector
g = so.groupby("detector").optimism
rows = [f"{d} & {int(g.size()[d])} & {g.median()[d]:+.3f} & {g.mean()[d]:+.3f} & "
        f"{g.quantile(0.9)[d]:+.3f} & {g.max()[d]:+.3f} \\\\" for d in DET]
T_OPT = table(
    "Tuning-fold minus held-out recall of the selected configuration, error bit || Per detector, over the $n$ "
    "fixed-budget points and folds. A positive value is optimism the grid bought on the tuning folds.",
    "tab:optimism", "lrrrrr",
    "detector & $n$ & median & mean & 90th pct. & max \\\\", rows)
save_csv("tab:optimism", so)

# arrangement contrast: sign counts by benchmark and budget group, the counts the text quotes
LOUD, STRICTB = [250, 500, 1000], [2000, 5000, 10000]
def _signs(b, arm, targets):
    d = (arr["intact"] - arr[arm]).loc[b]
    d = d[d.index.get_level_values(0).isin([float(t) for t in targets])].dropna()
    return d
rows = []
for b in BENCH:
    ls, sx, sp = _signs(b, "shuffled", LOUD), _signs(b, "shuffled", STRICTB), _signs(b, "blocks-permuted", STRICTB)
    rows.append(f"{short(b)} & {int((ls < 0).sum())} / {len(ls)} & {int((sx < 0).sum())} / {len(sx)} & "
                f"{sx.min():+.3f} & {sx.max():+.3f} & {int((sp < 0).sum())} / {len(sp)} & {sp.min():+.3f} & {sp.max():+.3f} \\\\")
T_TEXTURE = table(
    "The texture control, error bit: recall on \\texttt{intact} minus recall on another arrangement || Negative / "
    "all: contrasts, one per detector and budget, at which \\texttt{intact} catches fewer changes; each arrangement is "
    "calibrated to its own budget, and a detector that cannot be calibrated on one of them gives no contrast. Loud: "
    "250 to 1\\,000 samples per false alarm. Lowest and highest: the range of the strict contrasts.",
    "tab:texture", "l c ccc ccc",
    "& \\multicolumn{4}{c}{minus \\texttt{shuffled}} & \\multicolumn{3}{c}{minus \\texttt{blocks-permuted}, strict} \\\\\n"
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\n"
    "benchmark & loud & strict & lowest & highest & negative / all & lowest & highest \\\\", rows)
save_csv("tab:texture", arr.reset_index())

# RQ2 fixed-recall cost per detector
rr = r2[(r2.feed == "held") & (r2["mode"] == "recall")]
cost = rr.pivot_table(index=["benchmark", "target", "detector"], columns="channel",
                      values="achieved fa per 1000")
med = pd.read_csv(RQ2 / "iso_recall_cost.csv").set_index(["benchmark", "target"])
def _cost(b):
    out = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        cells = []
        for d in DET:
            k = (b, t, d)
            e = cost.loc[k, "error"] if k in cost.index else np.nan
            c = cost.loc[k, "c2st"] if k in cost.index else np.nan
            cells.append(f"{f3(e)} / {f3(c)}")
        m = med.loc[(b, t)]
        out.append(f"{b} & {t:.1f} & " + " & ".join(cells)
                   + f" & {m['error']:.3f} / {m['c2st']:.3f} \\\\")
    return out
T_COST2 = table(
    "Cost of a fixed recall on the two channels, held feed || False alarms per 1\\,000 samples spent to reach each "
    "target, on the error bit / on the representation channel, per detector and as the median over the five.",
    "tab:rq2cost", "ll ccccc c",
    "benchmark & recall & DDM & EDDM & RDDM & ADWIN & KSWIN & median \\\\",
    by_benchmark(_cost))
save_csv("tab:rq2cost", cost.reset_index())

# every window pair of the null check
nc = pd.read_csv(RQ2 / "null_check.csv")
ncp = nc.pivot_table(index=["benchmark", "R", "T"], columns="arrangement",
                     values="rejection rate")
cov = nc.groupby(["benchmark", "R", "T"]).coverage.first()
def _null(b):
    return [f"{b} & {R} & {T} & {100 * cov[(b, R, T)]:.1f}\\% & {row['intact']:.3f} & "
            f"{row['shuffled']:.3f} \\\\" for (bb, R, T), row in ncp.iterrows() if bb == b]
sh = nc[nc.arrangement == "shuffled"]
T_NULL = table(
    "Rejection rate between changes, every window pair || Share of in-domain positions at which the score clears "
    "$\\tau(T)$, against a nominal 0.05. Coverage: $(R + T)$ as a fraction of one domain. "
    "Intact uses every stream, shuffled twelve, or all of them where there are fewer.",
    "tab:null-full", "lrrrrr",
    "benchmark & $R$ & $T$ & coverage & intact & shuffled \\\\",
    by_benchmark(_null))
save_csv("tab:null-full", nc)

A3 = ("% Provenance tables, generated by ddm_in_the_wilds/scripts/paper_supplement_tables.py "
      "from results/rq1 and results/rq2.\n\n"
      + "\n".join([T_TRANSFER, T_SKILL, T_OPT, T_TEXTURE, T_COST2, T_NULL]))

# ------------------------------------------------------------------ write
GEN = "% Generated by ddm_in_the_wilds/scripts/paper_supplement_tables.py.\n"
(PAPER / "11_t_rq1_small.tex").write_text(GEN + T_SMALL1)
(PAPER / "13_t_rq2_detector_paired.tex").write_text(GEN + T_DETPAIR)
(PAPER / "12_t_rq2_feeds.tex").write_text(GEN + T_FEEDS + "\n" + T_BENCH2)
(PAPER / "09_rq2_tables.tex").write_text(A2)
(PAPER / "10_extra_tables.tex").write_text(A3)
print("wrote 11_t_rq1_small, 13_t_rq2_detector_paired, 12_t_rq2_feeds, 09_rq2_tables, 10_extra_tables")

# numbers quoted in the prose
print("transfer: points", len(ft), "below 1:", int((ft.ratio < 1).sum()), "worst", round(ft.ratio.min(), 2))
print("transfer intact median per detector", fi.groupby("detector").ratio.median().round(2).to_dict())
spread = fi.groupby(["benchmark", "arl0 target"]).ratio.agg(lambda s: s.max() / s.min())
print("largest within-cell spread, intact", round(spread.max(), 2), spread.idxmax())
print("gap pooled median", so.optimism.median(), "max", round(so.optimism.max(), 3))
d = arr["intact"] - arr["shuffled"]
strict = d[(d.index.get_level_values(1) >= 2000) & (d.index.get_level_values(0) != "RxRx1")]
print("intact-shuffled, strict budgets on Cam+Terra:", len(strict.dropna()), "negative", int((strict < 0).sum()))
loud = d[d.index.get_level_values(1) <= 1000]
print("intact-shuffled, loud budgets: n", len(loud.dropna()), "negative", int((loud < 0).sum()), "abs>0.1", int((loud.abs() > 0.1).sum()))
rx = d[d.index.get_level_values(0) == "RxRx1"]
print("RxRx1 intact-shuffled range", round(rx.min(), 3), round(rx.max(), 3))

print("per-detector gap median", g.median().round(3).to_dict(), "max", g.max().round(3).to_dict())
print(ss.loc["RxRx1"][["recall", "recall lo", "recall hi", "skill", "all recall"]].round(3).to_string())
pc = cost.dropna()
print("per-detector cost, activations cheaper:", {d: f"{int((pc.loc[(slice(None), slice(None), d), 'c2st'] < pc.loc[(slice(None), slice(None), d), 'error']).sum())}/{len(pc.loc[(slice(None), slice(None), d)])}" for d in DET})
