"""RQ3 tables for the paper, from results/rq3/ (written by notebooks/rq3.ipynb).

    python scripts/paper_rq3_tables.py

Each table is a caption ("title || notes"), a label and a tabular; paper_table_style.py sets the look and
paper_table_order.py puts the tables in the paper's appendix or in the supplement. Writes, next to the paper sources:
  14_t_rq3_summary.tex   mean recall over the strict budgets, mean false alarms at high recall
  15_rq3_tables.tex      every budget and recall target, detector ANY, paired marks;
                         random against contiguous cross-fitting folds (results/rq3/random/);
                         robustness over seeds and backbones (results/rq3/<variant>/);
                         ahead and behind counts per run; budget adherence; the whitening ablation;
                         published online detectors (results/rq3/online/; Cobb and Jang from online_low/,
                         their grids extended, where it exists);
                         leave-domain-out and domain-level inference (results/rq3/domain_checks/);
                         UW's settings, other selection rules, online detectors at other seeds and
                         latency (results/rq3/sensitivity/, selection_checks.csv, seed<n>/online/,
                         latency.csv);
                         UW refitted without the scored domain (domain_checks/uw_refit.csv), the ablation and
                         UW's settings on T = 200 (ablation_t200/, sensitivity_t200/), C2ST's accuracy on AX's
                         components (c2st_ax/), KS and MMD on UW's features (shift_features/), false alarms
                         against block boundaries (block_alarms.csv); THR alone against the online detectors.
                         Written when their files exist: distinct false alarms with intervals over blocks
                         (block_alarm_intervals.csv), paired intervals at leave-domain-out selection
                         (domain_checks/lod_paired.csv), accuracy or AUC against one split or cross-fitting
                         (statistic_split/) and UW's scale (uw_scale/); KS and MMD under the placebo and total
                         whitenings (shift_controls/), KS on parts of PRE's features (shift_groups/), the shift tests
                         under leave-domain-out with paired intervals (domain_checks_shift/), scan B and Cobb on
                         PRE's whitened features (online_uw/), the fixed-recall contrasts out of sample
                         (domain_checks_shift_recall/lod_paired.csv, domain_checks_refit/refit_paired_recall.csv) and UW
                         against CF with random folds paired over streams (random/paired_uw_main.csv).

RQ3_RESULTS=results/rq3_v2 reads the tree with the uncapped shift tests (scripts/rq3_v2_tree.py). A run's
paired_m20000.csv, when it exists, replaces the p-values of its paired.csv. RQ3_MAP=tuning reads the tail-mapped tests
under maps fitted on each fold's tuning streams (rq3_fold_map.py, rq3_map_switch.py) and writes tab:rq3foldmap when
fold_map/ exists in either mode.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from paper_table_style import DASH, SHORT, save_csv
from rq3_map_switch import MODE as MAP_MODE, TAIL_MAPPED, read as read_run, swap

ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("RQ3_RESULTS", ROOT / "results" / "rq3"))
PAPER = Path(os.environ.get("RQ3_PAPER", ROOT.parent / "writing" / "paper"))   # RQ3_PAPER: elsewhere, for a check
ORDER = ["Camelyon17", "RxRx1", "Terra Incognita", "CivilComments", "iWildCam", "fMoW"]
BASELINES = ["ks", "mmd", "bbsd"]
FIVE = ORDER[:5]
# UA+R ("cpu" in the result files) stays in the runs but not in the paper
CHANNELS = ["uw", "pu", "px", "c2stfg", "c2st"] + BASELINES + ["error"]
PIPELINE = ["ks_uw", "ks_pre"]                   # whitened KS and KS on PRE, from shift_features/
INLINE = CHANNELS[:3] + PIPELINE + CHANNELS[3:]   # UW and its relatives, then the plain tests on its features
ONLINE = ["jang", "mmd", "scanb", "conformal"]
ONLINE_NAME = {"jang": "Jang", "mmd": "Cobb", "scanb": "scan B", "conformal": "conformal"}
REFS = ["c2st", "c2stfg"]
STRICT = [2000, 5000, 10000]
HIGH = [0.8, 0.9]
VARIANTS = [("", "seed 0"), ("seed1", "seed 1"), ("seed2", "seed 2"), ("dinov2", "DINOv2")]
# result files keep the notebook's channel ids; the paper prints these names
NAME = {"error": "error bit", "c2st": "C2ST", "c2stfg": "C2ST-G", "ks": "KS", "mmd": "MMD", "bbsd": "BBSD",
        "px": "CF", "uw": "UW", "pu": "UA", "ks_uw": "KS, whitened", "ks_pre": "KS, PRE",
        "mmd_uw": "MMD, whitened", "mmd_pre": "MMD, PRE"}
ALPHA = 0.05


def holm(p):
    """Holm-adjusted p-values of one family."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def load(d, reader=read_run):
    r, p = reader(d, "results.csv"), reader(d, "paired.csv")
    r, p = r[r["detector"] == "ANY"], p[p["detector"] == "ANY"].copy()
    if (d / "paired_m20000.csv").exists():
        keys = ["benchmark", "channel", "vs", "detector", "mode", "target"]
        q = reader(d, "paired_m20000.csv")[keys + ["recall p", "fa p"]]
        p = p.drop(columns=["recall p", "fa p"]).merge(q, on=keys, how="left", validate="one_to_one")
        assert p["recall p"].notna().all()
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
ALL_DETECTORS = read_run(RES, "results.csv")
if (RES / "shift_features" / "results.csv").exists():
    # KS on UW's features joins the main run's rows: same streams, folds and protocol, seed 0
    _sr, _sp = load(RES / "shift_features")
    anyr = pd.concat([anyr, _sr[_sr["channel"].isin(PIPELINE)]], ignore_index=True)
    anyp = pd.concat([anyp, _sp[_sp["channel"].isin(PIPELINE) & _sp["vs"].isin(REFS)]], ignore_index=True)
    _all = read_run(RES / "shift_features", "results.csv")
    ALL_DETECTORS = pd.concat([ALL_DETECTORS, _all[_all["channel"].isin(PIPELINE)]], ignore_index=True)
else:
    INLINE = CHANNELS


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
# RDDM picks whose rebuild interval is at most one domain segment can lock onto the boundaries (as in RQ1): counted per
# channel over the strict fold-cells of detector ANY, from the saved picks.
_picks = pd.read_csv(RES / "chosen_configs.csv.gz")
_picks = _picks[(_picks["detector"] == "ANY") & (_picks["mode"] == "budget") & _picks["target"].isin(STRICT)]
_seg = pd.read_csv(RES / "inventory.csv").set_index("benchmark")["segment"]
_rddm = _picks[_picks["pick detector"] == "RDDM"]
_locked = _rddm[_rddm["config"].map(lambda c: json.loads(c)["max_concept"]) <= _rddm["benchmark"].map(_seg)]
LOCK = {ch: int((_locked["channel"] == ch).sum()) for ch in INLINE if ch in set(_picks["channel"])}
LOCK_OF = int(_picks.groupby("channel").size().max())
LOCK_NOTE = (rf" Strict fold picks, of {LOCK_OF} per channel, that are RDDM with a rebuild interval no longer than the shortest domain: "
             + ", ".join(f"{NAME[ch]} {n}" for ch, n in LOCK.items()) + ".")
# the same selection without RDDM's rebuild intervals no longer than the longest domain (rq3_fold_map.py and
# rq3_domain_checks.py with RDDM_LOCK=long), in sample over five benchmarks and out of sample over six, when run
LOCK_FREE = {}
_lf, _ld = RES / "fold_map_rddm_long", RES / "domain_checks_shift_rddm_long"
if (_lf / "manifest.json").exists() and (_ld / "leave_domain_out.csv").exists():
    assert json.loads((_lf / "manifest.json").read_text())["rddm lock"]["rule"] == "long"
    # its own folder holds every channel's rows under the tuning-only map: read without swap()
    _lr, _lp = load(_lf, lambda d, name: pd.read_csv(d / name))
    _lp = _lp[(_lp["mode"] == "budget") & _lp["target"].isin(STRICT) & _lp["benchmark"].isin(FIVE)]
    _lead = {ref: tally(ahead_behind(_lp[(_lp["channel"] == "uw") & (_lp["vs"] == ref)])) for ref in ("px", "c2stfg", "ks")}

    def _unseen(t):
        t = t[t["target"].isin(STRICT)]
        return t.groupby("channel")["recall unseen"].mean()
    _lod_main = pd.concat([_unseen(pd.read_csv(RES / "domain_checks" / "leave_domain_out.csv")),
                           _unseen(pd.read_csv(RES / "domain_checks_shift" / "leave_domain_out.csv"))])
    _lod_main = _lod_main[~_lod_main.index.duplicated()]
    _lod_free = _unseen(pd.read_csv(_ld / "leave_domain_out.csv"))
    assert np.isclose(_lod_main["uw"], 0.809, atol=5e-4), "main run's out-of-sample mean of UW"
    for ch in ["uw", "pu", "px", "c2stfg", "ks", "mmd", "ks_uw", "ks_pre"]:
        LOCK_FREE[ch] = (np.mean([strict_recall(b, ch) for b in FIVE]), np.mean([strict_recall(b, ch, _lr) for b in FIVE]),
                         _lod_main[ch], _lod_free[ch])
    save_csv("tab:rq3summary_lockfree", pd.DataFrame(
        [(NAME[ch],) + v for ch, v in LOCK_FREE.items()],
        columns=["channel", "in sample, main", "in sample, lock-free", "out of sample, main", "out of sample, lock-free"]))
    LOCK_NOTE += (r" Selected again without RDDM's rebuild intervals no longer than the longest domain, strict recall in sample"
                  r" (five benchmarks) / out of sample (six), main run in parentheses: "
                  + "; ".join(f"{NAME[ch]} {v[1]:.3f} / {v[3]:.3f} ({v[0]:.3f} / {v[2]:.3f})" for ch, v in LOCK_FREE.items())
                  + f". There, in sample, UW catches {strict_recall('fMoW', 'uw', _lr):.3f} on fMoW and is ahead of / behind "
                  + ", ".join(f"{NAME[ref]} at {n}" for ref, n in _lead.items()) + r" of the 15 strict cells ($M = 20\,000$, Holm).")
lines = ["% generated by ddm_in_the_wilds/scripts/paper_rq3_tables.py -- do not edit",
         r"\begin{table*}[t]",
         r"\caption{RQ3 summary: strict recall and false alarms at high recall || False alarms: -- where a channel does not"
         r" reach both targets. KS and MMD on 32 components of the activations and a reduced BBSD on the classifier's softmax"
         r" follow Rabanser et~al.; CF, UW and UA use contiguous folds. Bold: best of the row. Budget held: below 1, a"
         r" cell noisier than its budget. Skill: Table~\ref{tab:rq3skill}.}",
        r"\label{tab:rq3summary}",
         r"\begin{tabular}{l" + "c" * len(INLINE) + "}", r"\toprule",
         " & " + " & ".join(NAME[c] for c in INLINE) + r" \\", r"\midrule",
         r"\multicolumn{" + str(cols) + r"}{l}{\emph{recall at a strict budget}} \\"]
for b in BENCH:
    vals = [strict_recall(b, ch) for ch in INLINE]
    lines.append(f"{SHORT.get(b, b)} & " + " & ".join(bold(vals, np.nanmax(vals))) + r" \\")
lines += [r"\midrule", r"\multicolumn{" + str(cols) + r"}{l}{\emph{false alarms per 1\,000 at high recall}} \\"]
for b in BENCH:
    vals = [high_fa(b, ch) for ch in INLINE]
    lines.append(f"{SHORT.get(b, b)} & " + " & ".join(bold(vals, np.nanmin(vals))) + r" \\")
# budget adherence at the strict budgets, over the 18 cells of six benchmarks (it was a table of its own)
ratios = {(b, ch): np.array([1000.0 / value(b, ch, "budget", t, "fa per 1000") / t for t in STRICT]) for b in BENCH for ch in INLINE}
held = {ch: np.concatenate([ratios[(b, ch)] for b in BENCH]) for ch in INLINE}
held = {ch: v[np.isfinite(v)] for ch, v in held.items()}
lines += [r"\midrule", r"\multicolumn{" + str(cols) + r"}{l}{\emph{budget held: achieved over target samples per false alarm,"
          r" 18 strict cells}} \\",
          "lowest & " + " & ".join(f"{held[ch].min():.2f}" for ch in INLINE) + r" \\",
          "highest & " + " & ".join(f"{held[ch].max():.2f}" for ch in INLINE) + r" \\",
          "cells below 1 & " + " & ".join(str(int((held[ch] < 1).sum())) for ch in INLINE) + r" \\"]
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
save_csv("tab:rq3summary_held", pd.DataFrame([(NAME[ch], held[ch].min(), held[ch].max(), int((held[ch] < 1).sum())) for ch in INLINE],
                                             columns=["channel", "lowest", "highest", "below 1"]))
# the skill of the same picks: supplement
lines += [r"\begin{table*}[t]",
          r"\caption{RQ3 skill at the strict budgets || The same mean as the strict recall of Table~\ref{tab:rq3summary}, of"
          r" recall minus the mean recall of the same alarm train under random rotations. Bold: best of the row.}",
          r"\label{tab:rq3skill}",
          r"\begin{tabular}{l" + "c" * len(INLINE) + "}", r"\toprule",
          " & " + " & ".join(NAME[c] for c in INLINE) + r" \\", r"\midrule"]
for b in BENCH:
    vals = [np.nanmean([value(b, ch, "budget", t, "skill") for t in STRICT]) for ch in INLINE]
    lines.append(f"{SHORT.get(b, b)} & " + " & ".join(bold(vals, np.nanmax(vals))) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
# RDDM's locking configurations: how often they are picked, and the selection without them (supplement)
if LOCK_FREE:
    lines += [r"\begin{table}[t]",
              r"\caption{RQ3 without the RDDM configurations that can lock onto the boundaries, strict recall || Locking picks:"
              rf" strict fold picks, of {LOCK_OF} per channel, that are RDDM with a rebuild interval no longer than the shortest"
              r" domain. Without: selected again with every RDDM rebuild interval no longer than the longest domain taken out"
              r" of every grid. In sample: five benchmarks; out of sample: six, the scored domain withheld from selection."
              + f" Without them, in sample, UW catches {strict_recall('fMoW', 'uw', _lr):.3f} on fMoW and is ahead of / behind "
              + ", ".join(f"{NAME[ref]} at {n}" for ref, n in _lead.items()) + r" of the 15 strict cells ($M = 20\,000$, Holm).}",
              r"\label{tab:rq3lockfree}", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
              r" & & \multicolumn{2}{c}{in sample} & \multicolumn{2}{c}{out of sample} \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
              r" & locking picks & main & without & main & without \\", r"\midrule"]
    for ch, v in LOCK_FREE.items():
        lines.append(f"{NAME[ch]} & {LOCK.get(ch, '--')} & {v[0]:.3f} & {v[1]:.3f} & {v[2]:.3f} & {v[3]:.3f}" + r" \\")
    rest = [ch for ch in LOCK if ch not in LOCK_FREE]
    for ch in rest:
        lines.append(f"{NAME[ch]} & {LOCK[ch]} & -- & -- & -- & --" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(PAPER / "14_t_rq3_summary.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ appendix: full grid
budgets = sorted(anyr.loc[anyr["mode"] == "budget", "target"].unique())
recalls = sorted(anyr.loc[anyr["mode"] == "recall", "target"].unique())
out = ["% generated by ddm_in_the_wilds/scripts/paper_rq3_tables.py -- do not edit",
       r"\begin{table*}[p]",
       r"\caption{RQ3 at every budget and recall target || Left: recall by budget. Right: false alarms by recall target."
       r" Superscripts: ahead of (+) or behind (-) C2ST, then C2ST-G; a dot where neither"
       + ("" if "p holm" in anyp else r", 95\% interval excluding 0") + ".}",
        r"\label{tab:rq3full}",
       r"\begin{tabular}{ll" + "c" * len(budgets) + "|" + "c" * len(recalls) + "}", r"\toprule",
       " & & " + " & ".join(thousands(t) for t in budgets) + " & " + " & ".join(f"{t:g}" for t in recalls)
       + r" \\", r"\midrule"]
for b in BENCH:
    for i, ch in enumerate(INLINE):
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
            r"\caption{Random against contiguous cross-fitting folds || Left: recall at the strict budgets. Right: false alarms"
            r" per 1\,000 samples at recall 0.8 and 0.9. C2ST and C2ST-G do not cross-fit and appear once. Superscripts: ahead"
            r" of (+) or behind (-) C2ST (first) and C2ST-G (second) on the same streams, a dot (.) where neither.}",
        r"\label{tab:rq3blocked}",
            r"\begin{tabular}{ll" + "c" * len(STRICT) + "|" + "c" * len(HIGH) + "}", r"\toprule",
            "folds & & " + " & ".join(thousands(t) for t in STRICT) + " & " + " & ".join(f"{t:g}" for t in HIGH)
            + r" \\", r"\midrule"]
    for b in bench_r:
        out.append(rf"\multicolumn{{{2 + len(STRICT) + len(HIGH)}}}{{l}}{{\emph{{{SHORT.get(b, b)}}}}} \\")
        first = True
        for folds, r, pp in (("", None, None), ("random", rr, rp), ("contiguous", None, None)):
            chans = REFS if folds == "" else ["uw", "px", "pu"]
            for i, ch in enumerate(chans):
                cells = [folds if i == 0 else "", NAME[ch]]
                first = False
                for mode, targets, col in (("budget", STRICT, "recall"), ("recall", HIGH, "fa per 1000")):
                    cells += [fmt(value(b, ch, mode, t, col, r)) + sup(b, ch, mode, t, pp) for t in targets]
                out.append(" & ".join(cells) + r" \\")
        out.append(r"\midrule" if b != bench_r[-1] else r"\bottomrule")
    out += [r"\end{tabular}", r"\end{table}", ""]

    # the same runs, strict recall only: the means the text quotes, small enough for the paper
    folded = ["uw", "px", "pu"]
    # UW of the main run against CF with random folds, paired over streams (rq3_random_paired.py), when run
    rpu = RES / "random" / "paired_uw_main.csv"
    ru = pd.read_csv(rpu) if rpu.exists() else None
    if ru is not None:
        ru_strict = ru[(ru["mode"] == "budget") & ru["target"].isin(STRICT)]
        ru_mean = ru[ru["benchmark"] == "strict mean"].iloc[0]
        save_csv("tab:rq3folds", ru)
        signed_ru = lambda g: np.where(g["recall p holm"] < ALPHA, np.sign(g["recall diff"]), 0)
        assert np.isclose(ru_mean["ref recall"], np.mean([strict_recall(b, "px", rr) for b in bench_r]))
        assert np.isclose(ru_mean["recall"], np.mean([strict_recall(b, "uw") for b in bench_r]))
    extra = 0 if ru is None else 1
    out += [r"\begin{table}[t]",
            r"\caption{Strict recall with random and with contiguous cross-fitting folds || Mean over the three strict budgets"
            r" of the rows of the supplement's random-fold run; contiguous folds are the main run's. Median cosine similarity"
            r" of consecutive standardised activations within a domain: " + ", ".join(
                f"{SHORT.get(b, b)} {v:.3f}" for b, v in pd.read_csv(RES / "neighbour_similarity.csv").set_index("benchmark")
                ["median neighbour cosine"].items()) + "."
            + ("" if ru is None else
               r" Last column: strict budgets of three at which UW with contiguous folds is ahead of / behind CF with random"
               r" folds, paired over streams, $M = 20\,000$, Holm-adjusted over the 30 budgets. Difference of the means, UW"
               rf" minus CF: {ru_mean['recall diff']:+.3f} [{ru_mean['recall lo']:+.3f}, {ru_mean['recall hi']:+.3f}] in recall,"
               rf" {ru_mean['fa diff']:+.3f} [{ru_mean['fa lo']:+.3f}, {ru_mean['fa hi']:+.3f}] false alarms per 1\,000.") + "}",
            r"\label{tab:rq3folds}",
            r"\begin{tabular}{l" + "c" * len(folded) + "|" + "c" * len(folded) + "|c" * extra + "}", r"\toprule",
            r" & \multicolumn{%d}{c}{random} & \multicolumn{%d}{c}{contiguous}" % (len(folded), len(folded))
            + (r" & UW vs" if extra else "") + r" \\",
            r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (1 + len(folded), 2 + len(folded), 1 + 2 * len(folded)),
            " & " + " & ".join(NAME[c] for c in folded * 2) + (" & CF" if extra else "") + r" \\", r"\midrule"]
    for b in bench_r:
        cells = [SHORT.get(b, b)] + [fmt(strict_recall(b, ch, rr)) for ch in folded] + [fmt(strict_recall(b, ch))
                                                                                      for ch in folded]
        if extra:
            cells.append(tally(signed_ru(ru_strict[ru_strict["benchmark"] == b])))
        out.append(" & ".join(cells) + r" \\")
    cells = ["mean"] + [fmt(np.mean([strict_recall(b, ch, rr) for b in bench_r])) for ch in folded] + \
            [fmt(np.mean([strict_recall(b, ch) for b in bench_r])) for ch in folded]
    if extra:
        cells.append(tally(signed_ru(ru_strict)))
    out += [r"\midrule", " & ".join(cells) + r" \\", r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# ------------------------------------------------------------------ appendix: robustness
have = [(v, name) for v, name in VARIANTS if (RES / v / "results.csv").exists()]
if len(have) > 1:
    runs = {v: load(RES / v) for v, _ in have}

# ------------------------------------------------------------------ what the whitening adds
if (RES / "ablation" / "results.csv").exists():
    ar, ap = load(RES / "ablation")

# ------------------------------------------------------------------ published online detectors
# Cobb's and Jang's threshold grids extended towards the sensitive end (rq3_online_baselines.py with ONLINE_LOW=1) replace
# the first grids at seed 0 wherever online_low/ holds them; seeds 1 and 2 and the run on whitened features keep the first.
LOW = RES / "online_low"
ONLINE_DIR = {m: LOW if m in ("mmd", "jang") and (LOW / f"{m}.csv").exists() else RES / "online" for m in ONLINE}
EXTENDED = all(ONLINE_DIR[m] == LOW for m in ("mmd", "jang"))
GRID_NOTE = (r" Cobb's and Jang's threshold grids are extended towards the sensitive end (Section~\ref{sec:references})."
             if EXTENDED else "")
online = {m: pd.read_csv(ONLINE_DIR[m] / f"{m}.csv") for m in ONLINE if (ONLINE_DIR[m] / f"{m}.csv").exists()}
if online:
    means = {ch: np.nanmean([strict_recall(b, ch) for b in BENCH]) for ch in ["c2st", "c2stfg"] + BASELINES}
    strongest = sorted(means, key=means.get, reverse=True)[:2]
    rows_on = [("uw", NAME["uw"])] + [(c, NAME[c]) for c in strongest] \
        + [("online:" + m, ONLINE_NAME[m]) for m in ONLINE if m in online]
    cells_on = [(b, t) for b in BENCH for t in STRICT]

    def on_value(row, b, mode, t, col):
        # online rows carry a prefix: Cobb's id "mmd" is also the MMD channel's
        if row.startswith("online:"):
            x = online[row[len("online:"):]]
            x = x[(x["benchmark"] == b) & (x["mode"] == mode) & (x["target"] == t)]
            return float(x[col].iloc[0]) if len(x) else np.nan
        return value(b, row, mode, t, col)

    recall_on = {r: np.array([on_value(r, b, "budget", t, "recall") for b, t in cells_on]) for r, _ in rows_on}
    fa_on = {r: np.array([on_value(r, b, "budget", t, "fa per 1000") for b, t in cells_on]) for r, _ in rows_on}
    shared = np.all([np.isfinite(v) for v in recall_on.values()], axis=0)
    every_reached = bool(shared.all())     # then "reached" and "shared" would repeat "mean"
    show = lambda v: DASH if not np.isfinite(v) else f"{v:.3f}"
    names_on = " & ".join(name for _, name in rows_on)
    k = len(rows_on)
    out += [r"\begin{table*}[t]",
            r"\caption{Published online detectors against UW and the two strongest references, strict budgets || Jang:"
            r" sequential classifier test; Cobb: kernel statistic of Cobb et al.; scan B: scan B-statistic; conformal:"
            r" inductive conformal test, each selected under this protocol." + GRID_NOTE + " "
            + (rf"Every column reaches all {len(cells_on)} cells; mean: over them." if every_reached else
               r"Reached: cells with a value. Mean: over the cells a column reaches, so columns with different counts are not"
               r" comparable. Shared: over the cells every column reaches, which is the comparable row.")
            + r" Budget held: achieved over target samples per false alarm, lowest to highest over the cells; below 1 is"
              r" noisier than the budget.}",
            r"\label{tab:rq3online}", r"\begin{tabular}{ll" + "c" * k + "}", r"\toprule",
            f" & budget & {names_on} \\\\", r"\midrule"]
    for i, (b, t) in enumerate(cells_on):
        out.append(" & ".join([SHORT.get(b, b) if t == STRICT[0] else "", thousands(t)] + [show(recall_on[r][i]) for r, _ in rows_on])
                   + r" \\")
    blank = []
    # the false alarms behind each recall, as achieved over target samples per false alarm: that every method was held to the band
    held_on = {r: np.array([1000.0 / f / t if f > 0 else np.inf for f, (_, t) in zip(fa_on[r], cells_on)]) for r, _ in rows_on}
    held_row = " & ".join([r"\multicolumn{2}{l}{budget held}"] + [f"{held_on[r].min():.2f}--{held_on[r].max():.2f}"
                                                                 for r, _ in rows_on]) + r" \\"
    reached_row = " & ".join([r"\multicolumn{2}{l}{reached}"] + [f"{int(np.isfinite(recall_on[r]).sum())}/{len(cells_on)}"
                                                               for r, _ in rows_on] + blank) + r" \\"
    mean_row = " & ".join([r"\multicolumn{2}{l}{mean}"] + [f"{np.nanmean(recall_on[r]):.3f}" for r, _ in rows_on] + blank) + r" \\"
    shared_row = " & ".join([rf"\multicolumn{{2}}{{l}}{{{int(shared.sum())} shared}}"]
                            + [f"{recall_on[r][shared].mean():.3f}" for r, _ in rows_on] + blank) + r" \\"
    out += [r"\midrule"] + ([mean_row] if every_reached else [reached_row, mean_row, shared_row]) + [held_row] \
        + [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out += [r"\begin{table*}[t]",
            r"\caption{Published online detectors at a fixed recall || False alarms per 1\,000 samples at recall 0.8 and"
            r" 0.9, rows as in Table~\ref{tab:rq3online}.}",
        r"\label{tab:rq3onlinefa}",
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
    LOD_CH = list(CHANNELS)
    if (RES / "domain_checks_shift" / "leave_domain_out.csv").exists():
        # the tests on PRE's features, from their own run; it repeats UW, KS, MMD and C2ST-G, which must agree
        ls = pd.read_csv(RES / "domain_checks_shift" / "leave_domain_out.csv")
        ls = ls[ls["target"].isin(STRICT)]
        both = ls.merge(lod, on=["benchmark", "channel", "target"], suffixes=("", " old"))
        assert len(both) and all(np.allclose(both[c], both[c + " old"]) for c in ("recall shared", "recall unseen", "fa per 1000 unseen")), \
            "domain_checks_shift does not reproduce"
        extra = [c for c in ("ks_uw", "ks_pre", "mmd_uw", "mmd_pre") if c in set(ls["channel"])]
        lod = pd.concat([lod, ls[ls["channel"].isin(extra)]], ignore_index=True)
        LOD_CH[LOD_CH.index("px") + 1:LOD_CH.index("px") + 1] = extra
    _overlap = pd.read_csv(RES / "heldout_overlap.csv")
    assert (_overlap["pair in tuning folds"] == _overlap["held-out changes"]).all(), "a held-out pair missing from the tuning folds"
    out += [r"\begin{table*}[t]",
            r"\caption{Leave-domain-out selection, strict budgets || Per benchmark: strict recall of the main run's pick (shared, in sample) /"
            r" of the pick chosen without the scored domains (unseen, out of sample), on the same changes and stretches. Then means over the"
            r" six benchmarks. Ratio: unseen false alarms at each budget over those it allows, mean over the benchmarks. Over:"
            r" cells of 18 above the budget, unseen; UW's highest cell is "
            + "{:.2f} times the budget".format((lambda g: (g["fa per 1000 unseen"] * g["target"] / 1000.0).max())(lod[lod["channel"] == "uw"]))
            + r". Only selection withholds the domains: what UW and the tests on its features fit on the source pool does not.}",
        r"\label{tab:rq3lod}", r"\begin{tabular}{l" + "c" * len(BENCH) + "cccccccc}", r"\toprule",
            " & " + " & ".join(SHORT.get(b, b) for b in BENCH)
            + r" & \multicolumn{2}{c}{recall} & \multicolumn{2}{c}{false alarms} & \multicolumn{3}{c}{ratio} & over \\",
            "".join(rf"\cmidrule(lr){{{len(BENCH) + i}-{len(BENCH) + j}}}" for i, j in ((2, 3), (4, 5), (6, 8))),
            " & " * len(BENCH) + r" & shared & unseen & shared & unseen & 2\,000 & 5\,000 & 10\,000 & \\", r"\midrule"]
    for ch in LOD_CH:
        g = lod[lod["channel"] == ch]
        cells = [NAME[ch]]
        for b in BENCH:
            x = g[g["benchmark"] == b]
            cells.append(f"{x['recall shared'].mean():.3f} / {x['recall unseen'].mean():.3f}")
        cells += [f"{g[c].mean():.3f}" for c in ("recall shared", "recall unseen", "fa per 1000 shared", "fa per 1000 unseen")]
        over = g["fa per 1000 unseen"] * g["target"] / 1000.0
        cells += [f"{over[g['target'] == t].mean():.2f}" for t in STRICT] + [str(int((over > 1).sum()))]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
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
            r"\caption{Ahead / behind counts at the strict budgets under three resampling units || Units as in"
            r" Section~\ref{sec:metrics}, each Holm-adjusted over all budgets of one channel against one reference; streams on"
            r" the five benchmarks are in Table~\ref{tab:rq3counts}. Five: the five benchmarks; others: the four besides RxRx1."
            r" Pairs: ordered domain pairs. Domains:"
            r" the domain bootstrap as a test, on RxRx1 alone, which has 34. Sign: on the benchmarks with four or five"
            r" domains and on fMoW, budgets at which the difference has one sign in every resample of at least two domains, which"
            r" describes and does not test. UW's median share of resamples with the sign of the mean difference over those"
            rf" comparisons is {SHARE:.2f}.}}",
        r"\label{tab:rq3domain}",
            r"\begin{tabular}{llcccccc}", r"\toprule",
            r" & & five, of 15 & RxRx1, of 3 & others, of 12 & \multicolumn{3}{c}{fMoW, of 3} \\",
            r"\cmidrule(lr){3-3}\cmidrule(lr){4-4}\cmidrule(lr){5-5}\cmidrule(lr){6-8}",
            r" & & pairs & domains & sign & streams & pairs & sign \\", r"\midrule"]
    for ch in ("uw",):   # UA: supplement data in domain_inference.csv
        for i, ref in enumerate(["c2st", "c2stfg", "px"] + BASELINES):
            if ref == ch:
                continue
            cells = [NAME[ch] if i == 0 else "", NAME[ref]]
            pick = lambda bench: inf[inf["benchmark"].isin(bench) & (inf["channel"] == ch) & (inf["vs"] == ref)
                                     & inf["target"].isin(STRICT)]
            stream = lambda bench: anyp[anyp["benchmark"].isin(bench) & (anyp["channel"] == ch) & (anyp["vs"] == ref)
                                        & (anyp["mode"] == "budget") & anyp["target"].isin(STRICT)]
            cells += [tally(pick(FIVE)["pair s"]), tally(pick(["RxRx1"])["domain s"]),
                      tally(pick(FEW)["same sign"]), tally(ahead_behind(stream(["fMoW"]))), tally(pick(["fMoW"])["pair s"]),
                      tally(pick(["fMoW"])["same sign"])]
            out.append(" & ".join(cells) + r" \\")
        out.append(r"\bottomrule")
    out += [r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ settings, selection, pairing, seeds, latency
sens = complete_csv(RES / "sensitivity" / "results.csv", BENCH)
SENS = [("uw", "UW"), ("s_p25", "PRE 25\\%"), ("s_p50", "PRE 50\\%"), ("s_e01", r"ridge $\times 0.1$"),
        ("s_e10", r"ridge $\times 10$"), ("s_k5", "$k = 5$"), ("s_k20", "$k = 20$")]
sens_caption = (r"UW's settings, window pairs with $T = 100$ || PRE 25\% and 50\%: the source pool cut to a quarter and half of its"
                r" blocks. $k$: samples between recomputations of the test, 10 in UW. In parentheses: strict budgets of three at"
                r" which the variant is ahead of / behind UW.")
sr, sp = load(RES / "sensitivity")
out += [r"\begin{table*}[t]", rf"\caption{{{sens_caption}}}", r"\label{tab:rq3sens}", r"\begin{tabular}{l" + "c" * len(SENS) + "}", r"\toprule",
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
sel_caption = (r"RQ3's joint selection under other rules, strict budgets || Mean over the strict budgets and the benchmarks"
               r" each rule reaches. Band 2 and 5: the band $[A, 2A]$ and $[A, 5A]$. Lower edge: no change positions"
               r" (Section~\ref{sec:references}). Each cell: recall / false alarms per 1\,000 samples, then the cells"
               r" reached of 18.")
check = sel[(sel["rule"] == "normal") & ~(sel["channel"].isin(TAIL_MAPPED) & (MAP_MODE == "tuning"))].merge(
    anyr[anyr["mode"] == "budget"], on=["benchmark", "channel", "target"])
assert np.allclose(check["recall_x"], check["recall_y"]), "normal rows must match results.csv"
x = sel[sel["target"].isin(STRICT)]
n_sel = {(ch, rule): len(x[(x["channel"] == ch) & (x["rule"] == rule)]) for ch in CHANNELS for rule in RULES}
all_sel = len(set(n_sel.values())) == 1
sel_caption = sel_caption.replace(r", then the cells reached of 18.", ("; every cell reaches all 18." if all_sel else
                                                                       r", then the cells reached of 18."))
out += [r"\begin{table*}[t]", rf"\caption{{{sel_caption}}}", r"\label{tab:rq3selection}", r"\begin{tabular}{l" + "c" * len(RULES) + "}", r"\toprule",
        " & " + " & ".join(RULES) + r" \\", r"\midrule"]
for ch in CHANNELS:
    cells = [NAME[ch]]
    for rule in RULES:
        g = x[(x["channel"] == ch) & (x["rule"] == rule)]
        cells.append(f"{g['recall'].mean():.3f} / {g['fa per 1000'].mean():.3f}" + ("" if all_sel else f", {len(g)}")
                     if len(g) else "--")
    out.append(" & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

edge = sel[sel["rule"] == "lower edge"]
edge_targets = sorted(edge["target"].unique())
save_csv("tab:rq3loweredge", edge)
out += [r"\begin{table*}[t]",
        r"\caption{RQ3's channels under the lower-edge rule at every budget, mean over the six benchmarks || Each cell: recall /"
        r" false alarms per 1\,000 samples. Down a column the false alarms are close, so channels compare there. The cap of"
        r" Section~\ref{sec:nopositions} comes close only on RxRx1; in RQ3 $L$ varies by domain.}",
        r"\label{tab:rq3loweredge}",
        r"\begin{tabular}{l" + "c" * len(edge_targets) + "}", r"\toprule",
        " & " + " & ".join(thousands(t) for t in edge_targets) + r" \\", r"\midrule"]
for ch in CHANNELS:
    cells = [NAME[ch]]
    for t in edge_targets:
        g = edge[(edge["channel"] == ch) & (edge["target"] == t)]
        assert len(g) == len(BENCH)
        cells.append(f"{g['recall'].mean():.3f} / {g['fa per 1000'].mean():.3f}")
    out.append(" & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

pair_caption = (r"UW and UA against the published online detectors, change by change, strict budgets || Cells:"
                r" budgets both reach, of 18. Difference: mean recall difference over those cells. Streams, domains: ahead /"
                r" behind on the stream and on the domain bootstrap, each Holm-adjusted over all budgets of one channel"
                r" against one method. Outside RxRx1 the domain count describes and does not test"
                r" (Section~\ref{sec:metrics})." + GRID_NOTE)
op = pd.read_csv((LOW if EXTENDED and (LOW / "paired.csv").exists() else RES / "online") / "paired.csv")
op = op[op["target"].isin(STRICT)]
save_csv("tab:rq3onlinepaired", op)
out += [r"\begin{table}[t]", rf"\caption{{{pair_caption}}}", r"\label{tab:rq3onlinepaired}", r"\begin{tabular}{llcccc}", r"\toprule",
        r"channel & method & cells & difference & streams & domains \\", r"\midrule"]
for ch in ("uw", "pu"):
    for i, m in enumerate(ONLINE):
        g = op[(op["channel"] == ch) & (op["vs"] == m)]
        signed = lambda col: np.where(g[col] < ALPHA, np.sign(g["diff"]), 0)
        out.append(f"{NAME[ch] if i == 0 else ''} & {ONLINE_NAME[m]} & {len(g)} & {g['diff'].mean():+.3f} & "
                   f"{tally(signed('stream p holm'))} & {tally(signed('domain p holm'))} \\\\")
    out.append(r"\midrule" if ch != "pu" else r"\bottomrule")
out += [r"\end{tabular}", r"\end{table}", ""]

# strict recall over the five benchmarks at every run, the channels and the published online detectors
seed_runs = {"": "seed 0", "seed1": "seed 1", "seed2": "seed 2"}
seed_tables = {v: {m: complete_csv((ONLINE_DIR[m] if v == "" else RES / v / "online") / f"{m}.csv", FIVE) for m in ONLINE}
               for v in seed_runs}
ROBUST = ["uw", "pu", "px", "c2stfg", "c2st", "ks", "mmd", "bbsd", "error"]
robust_rows = [(NAME[ch], [np.mean([strict_recall(b, ch, runs[v][0]) for b in FIVE]) for v, _ in have]) for ch in ROBUST]
for m in ONLINE:
    vals = []
    for v, _ in have:
        if v not in seed_tables:
            vals.append(np.nan)
            continue
        t = seed_tables[v][m]
        g = t[t["benchmark"].isin(FIVE) & (t["mode"] == "budget") & t["target"].isin(STRICT)]
        assert len(g) == len(FIVE) * len(STRICT), (v, m)
        vals.append(g["recall"].mean())
    robust_rows.append((ONLINE_NAME[m], vals))
def passes_uw(v, m):
    """Strict cells of the five benchmarks in which online method m catches more changes than UW under ANY."""
    t = seed_tables[v][m]
    t = t[t["benchmark"].isin(FIVE) & (t["mode"] == "budget") & t["target"].isin(STRICT)]
    return int(sum(x["recall"] > value(x["benchmark"], "uw", "budget", x["target"], "recall", runs[v][0]) + 1e-12
                   for _, x in t.iterrows()))


beats = {v: {m: passes_uw(v, m) for m in ONLINE} for v in seed_tables}
# leave-domain-out selection at every run, the same five benchmarks (scripts/rq3_lod_runs.py)
LOD_RUN = {"": "seed 0", "seed1": "seed 1", "seed2": "seed 2", "dinov2": "DINOv2"}
LOD_RUNS = RES / "lod_runs.csv"
lod_runs = pd.read_csv(LOD_RUNS, keep_default_na=False) if LOD_RUNS.exists() else None
n_inside = len(robust_rows)
GROUP_MAPPED = lod_runs is not None and lod_runs["run"].str.endswith(", group map").any()   # rq3_domain_checks.py LOD_MAP=group
if lod_runs is not None:
    for ch in ("uw", "pu", "px", "ks_uw", "ks_pre"):
        x = lod_runs[(lod_runs["channel"] == ch) & (lod_runs["vs"] == "") & (lod_runs["benchmarks"].astype(int) == 5)].set_index("run")
        robust_rows.append((NAME[ch], [float(x.loc[LOD_RUN[v], "recall"]) for v, _ in have]))
    if GROUP_MAPPED:                     # the KS tests with the tail map per fold and withheld group; nan where not run
        for ch in ("ks_uw", "ks_pre"):
            x = lod_runs[(lod_runs["channel"] == ch) & (lod_runs["vs"] == "") & (lod_runs["benchmarks"].astype(int) == 5)].set_index("run")
            robust_rows.append((NAME[ch] + ", group map", [float(x.loc[LOD_RUN[v] + ", group map", "recall"])
                                                           if LOD_RUN[v] + ", group map" in x.index else np.nan for v, _ in have]))
save_csv("tab:rq3robust", pd.DataFrame([[n] + v for n, v in robust_rows], columns=["channel"] + [n for _, n in have]))
out += [r"\begin{table}[t]",
        r"\caption{Strict recall at every run, five benchmarks || Mean over the strict budgets of the five benchmarks. DINOv2:"
        r" ViT-S/14 on the images and all-mpnet-base-v2 on CivilComments in place of the ResNet-50 activations. The"
        r" published online detectors are not run with DINOv2. Strict cells, of 15, in which an online detector catches"
        r" more changes than UW: " + "; ".join(f"{name}, " + ", ".join(f"{ONLINE_NAME[m]} {n}" for m, n in beats[v].items() if n)
                                                   for v, name in have if v in beats and any(beats[v].values())) + "."
        + (r" Their seed-0 column uses Cobb's and Jang's extended grids, as in Table~\ref{tab:rq3online}; seeds 1 and 2"
           r" use the first grids." if EXTENDED else "")
        + (r" Last block: the scored domain withheld from selection, as in Table~\ref{tab:rq3lod}, with the pooled tail"
           r" map; UW's paired differences in Table~\ref{tab:rq3lodpaired}." if lod_runs is not None else "")
        + (r" Group map: the KS tests' tail map built, for each fold and withheld group, from the tuning streams' positions"
           r" whose window pair holds no sample of the group." if GROUP_MAPPED else "") + "}",
        r"\label{tab:rq3robust}", r"\begin{tabular}{l" + "c" * len(have) + "}", r"\toprule",
        " & " + " & ".join(n for _, n in have) + r" \\", r"\midrule"]
for i, (name, vals) in enumerate(robust_rows):
    if i == len(ROBUST):
        out.append(r"\midrule")
    if i == n_inside:
        out += [r"\midrule", r"\multicolumn{" + str(len(have) + 1) + r"}{l}{\emph{scored domain withheld}} \\"]
    out.append(name + " & " + " & ".join(fmt(x) for x in vals) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

lat_caption = (r"Cost of one score update on one core, milliseconds || Window pairs $(R, T)$. Features already computed."
               r" Median of 200 repetitions on synthetic rows of the channel's width.")
lat = pd.read_csv(RES / "latency.csv")
if (RES / "latency_pipeline.csv").exists():   # KS and MMD on the pipeline's 99 features, timed later on the same machine
    lat = pd.concat([lat, pd.read_csv(RES / "latency_pipeline.csv")], ignore_index=True)
pairs = list(dict.fromkeys(zip(lat["reference"], lat["window"])))
save_csv("tab:rq3latency", lat)
out += [r"\begin{table}[t]", rf"\caption{{{lat_caption}}}", r"\label{tab:rq3latency}", r"\begin{tabular}{lc" + "c" * len(pairs) + "}", r"\toprule",
        "channel & features & " + " & ".join(f"$({r}, {t})$" for r, t in pairs) + r" \\", r"\midrule"]
for name in dict.fromkeys(lat["channel"]):
    g = lat[lat["channel"] == name]
    cells = [name, str(int(g["features"].iloc[0]))]
    for r, t in pairs:
        x = g[(g["reference"] == r) & (g["window"] == t)].iloc[0]
        cells.append(f"{x['median ms']:.2f}")
    out.append(" & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# ------------------------------------------------------------------ UW refitted without the scored domain
refit = complete_csv(CHECKS / "uw_refit.csv", ["Camelyon17", "Terra Incognita", "CivilComments", "fMoW"])
refit = refit[refit["target"].isin(STRICT)]
full_refit = pd.read_csv(CHECKS / "uw_refit.csv")
lod_all = pd.read_csv(CHECKS / "leave_domain_out.csv")
lod_uw = lod_all[lod_all["channel"] == "uw"]


def group_exposure(b):
    """Each group's share of the exposure. uw_refit.csv keeps rates per group, and the exposure of a group is the same in
    every column, so the rates that leave_domain_out.csv pooled fix it, up to rounding error."""
    g, y = full_refit[full_refit["benchmark"] == b], lod_uw[lod_uw["benchmark"] == b].set_index("target")
    rates = [g.pivot(index="target", columns="group", values=f"fa per 1000 {c}") for c in ("unseen", "shared")]
    A = np.vstack([r.values for r in rates])
    pooled = np.r_[y.loc[rates[0].index, "fa per 1000 unseen"].values, y.loc[rates[0].index, "fa per 1000 shared"].values]
    w = np.linalg.lstsq(np.vstack([A, 100 * np.ones(A.shape[1])]), np.r_[pooled, 100], rcond=None)[0]
    assert np.abs(A @ w - pooled).max() < 1e-9, f"{b}: exposures do not reproduce leave_domain_out.csv"
    return pd.Series(w, index=rates[0].columns)


def pooled_refit(b, t, keep=lambda g: g):
    """Recall and false alarms per 1,000, unseen and refit, at one budget. A benchmark with no domain in PRE needs no
    refit: its selection-only numbers stand."""
    g = keep(refit[(refit["benchmark"] == b) & (refit["target"] == t)])
    if g.empty:
        y = lod_uw[(lod_uw["benchmark"] == b) & (lod_uw["target"] == t)].iloc[0]
        return y["recall unseen"], y["recall unseen"], y["fa per 1000 unseen"], y["fa per 1000 unseen"]
    w = group_exposure(b)[g["group"]].values
    y = lod_uw[(lod_uw["benchmark"] == b) & (lod_uw["target"] == t)].iloc[0]
    if len(g) == (full_refit["benchmark"] == b).sum() / full_refit["target"].nunique():
        assert np.isclose(np.average(g["recall unseen"], weights=g["changes"]), y["recall unseen"])
    return (np.average(g["recall unseen"], weights=g["changes"]), np.average(g["recall refit"], weights=g["changes"]),
            np.average(g["fa per 1000 unseen"], weights=w), np.average(g["fa per 1000 refit"], weights=w))


cells_rf = {(b, t): pooled_refit(b, t) for b in BENCH for t in STRICT}
n_domains = pd.read_csv(RES / "inventory.csv").set_index("benchmark")["domains"]
source_camera = lambda g: g[g["group"] != 0] if len(g) and g["benchmark"].iloc[0] == "Terra Incognita" else g
no_camera = np.mean([[pooled_refit(b, t, source_camera)[i] for i in (0, 1)] for b in BENCH for t in STRICT], axis=0)
over_rf = lambda i: sum(cells_rf[c][i] * c[1] / 1000 > 1 for c in cells_rf)
lod_shared = lod_uw[lod_uw["target"].isin(STRICT)]

# ------------------------------------------------------------------ the ablation and UW's settings on T = 200
at, atp = load(RES / "ablation_t200")
ABL_T200 = [("uw", "UW"), ("sh", "placebo"), ("tw", "total"), ("pre", "PRE"), ("ax", "AX"), ("px", "CF"), ("c2stfg", "C2ST-G")]
T200 = [b for b in BENCH if b in set(at["benchmark"])]


def against(rows, r, p, ref, benchmarks, means, totals=False):
    """Table body: mean strict recall per benchmark, ahead / behind `ref` in brackets, then the mean rows; with `totals`,
    the ahead / behind counts summed over the benchmarks, at the strict budgets and at the recall targets."""
    body = []
    for b in benchmarks:
        cells = [SHORT.get(b, b)]
        for ch, _ in rows:
            g = p[(p["benchmark"] == b) & (p["channel"] == ch) & (p["vs"] == ref) & (p["mode"] == "budget")
                  & p["target"].isin(STRICT)]
            cells.append(fmt(strict_recall(b, ch, r)) + (f" ({tally(ahead_behind(g))})" if len(g) else ""))
        body.append(" & ".join(cells) + r" \\")
    body.append(r"\midrule")
    for name, bench in means:
        body.append(name + " & " + " & ".join(fmt(np.mean([strict_recall(b, ch, r) for b in bench])) for ch, _ in rows) + r" \\")
    if totals:
        for mode, label in (("budget", "strict budgets"), ("recall", "recall targets")):
            g = p[p["benchmark"].isin(benchmarks) & (p["vs"] == ref) & (p["mode"] == mode)]
            if mode == "budget":
                g = g[g["target"].isin(STRICT)]
            n = {ch: len(g[g["channel"] == ch]) for ch, _ in rows if ch != ref}
            if len(set(n.values())) != 1 or not min(n.values()):
                continue
            body.append(f"{label}, of {next(iter(n.values()))} & "
                        + " & ".join("" if ch == ref else tally(ahead_behind(g[g["channel"] == ch])) for ch, _ in rows) + r" \\")
    return body


t200_means = [("mean, five with $T = 200$", T200), ("without fMoW", [b for b in T200 if b != "fMoW"])]
abl_cols = len(ABL_T200) + 1
out += [r"\begin{table*}[t]",
        r"\caption{What the whitening adds: UW against its controls, by window length || Top: the window pairs with $T = 100$"
        r" only, so these numbers are not those of Table~\ref{tab:rq3summary}. Bottom: the pairs $(200, 200)$, $(400, 200)$"
        r" and $(800, 200)$; RxRx1 has no such pair, so its five benchmarks are not the five of RQ1 and RQ2. UW: whitened by the"
        r" between-block covariance. Placebo: the same with each domain's rows permuted among its own blocks, block sizes kept, so it keeps the grouping by domain; on Camelyon17 and RxRx1, whose pools hold fewer blocks than features, it is a random low-rank whitening. Total: whitened by the total"
        r" covariance on the source pool. PRE: UW's features unwhitened. AX: 64 principal components of the activations. CF: as in"
        r" Section~\ref{sec:rq3protocol}. In parentheses: strict budgets of three at which the channel is ahead of / behind UW;"
        r" the rows of strict budgets and recall targets sum these counts over the benchmarks, and at a recall target ahead"
        r" means fewer false alarms. The logistic penalty is fixed and whitened features are not restandardised: PRE and total"
        r" have unit variance on the pool and UW and the placebo do not, so the steps from PRE or total to UW mix direction and"
        r" scale, and only the placebo is near-matched to UW. UW's strict mean on the full grid over the four benchmarks"
        r" without fMoW: " + f"{np.mean([strict_recall(b, 'uw') for b in T200 if b != 'fMoW']):.3f}" + ".}",
        r"\label{tab:rq3ablation}",
        r"\begin{tabular}{l" + "c" * len(ABL_T200) + "}", r"\toprule", " & " + " & ".join(n for _, n in ABL_T200) + r" \\", r"\midrule",
        rf"\multicolumn{{{abl_cols}}}{{l}}{{\emph{{window pairs with $T = 100$}}}} \\"]
out += against(ABL_T200, ar, ap, "uw", BENCH, [("mean of five", FIVE)], totals=True)
out += [r"\midrule", rf"\multicolumn{{{abl_cols}}}{{l}}{{\emph{{window pairs with $T = 200$}}}} \\"]
out += against(ABL_T200, at, atp, "uw", T200, t200_means, totals=True) + [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

st, stp = load(RES / "sensitivity_t200")
assert np.allclose(st[st["channel"] == "uw"].sort_values(["benchmark", "mode", "target"])["recall"].values,
                   at[at["channel"] == "uw"].sort_values(["benchmark", "mode", "target"])["recall"].values)
out += [r"\begin{table*}[t]",
        r"\caption{UW's settings on the window pairs with $T = 200$ || Columns as in Table~\ref{tab:rq3sens}; pairs and"
        r" benchmarks as in the lower panel of Table~\ref{tab:rq3ablation}.}",
        r"\label{tab:rq3senst200}",
        r"\begin{tabular}{l" + "c" * len(SENS) + "}", r"\toprule", " & " + " & ".join(n for _, n in SENS) + r" \\", r"\midrule"]
out += against(SENS, st, stp, "uw", T200, t200_means[:1]) + [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ C2ST's accuracy on AX's components
xr, xp = load(RES / "c2st_ax")
XCH = [("c2stfg", "C2ST-G"), ("axacc", "accuracy on AX"), ("ax", "AX"), ("uw", "UW")]
out += [r"\begin{table}[t]",
        r"\caption{The step from C2ST-G to AX, window pairs with $T = 100$ || Accuracy on AX: C2ST's held-out accuracy,"
        r" with its thinning, on AX's 64 components, under the flag grid and THR. In parentheses: strict budgets of three at"
        r" which the channel is ahead of / behind AX.}",
        r"\label{tab:rq3c2stax}",
        r"\begin{tabular}{l" + "c" * len(XCH) + "}", r"\toprule", " & " + " & ".join(n for _, n in XCH) + r" \\", r"\midrule"]
out += against(XCH, xr, xp, "ax", BENCH, [("mean of five", FIVE)]) + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# ------------------------------------------------------------------ the shift tests on PRE's features, every run
HCH = [("uw", "UW"), ("ks", "KS"), ("ks_pre", "KS, PRE"), ("ks_uw", "KS, whitened"),
       ("mmd", "MMD"), ("mmd_pre", "MMD, PRE"), ("mmd_uw", "MMD, whitened")]
shift_runs = [(v, name) for v, name in VARIANTS if (RES / v / "shift_features" / "results.csv").exists()]


def shift_pairs(d):
    """Paired rows of a shift_features run with ahead / behind signs: from paired_m20000.csv when it carries the point
    differences (it then also pairs each whitened test with its unwhitened twin), else from paired.csv."""
    q = d / "paired_m20000.csv"
    if q.exists() and "recall diff" in pd.read_csv(q, nrows=1):
        p = read_run(d, "paired_m20000.csv")
        p["p"] = np.where(p["mode"] == "budget", p["recall p"], p["fa p"])
        p["p holm"] = p.groupby(["channel", "vs", "mode"])["p"].transform(holm)
        return p
    return load(d)[1]


shift = {v: (load(RES / v / "shift_features")[0], shift_pairs(RES / v / "shift_features")) for v, _ in shift_runs}
hr0 = shift[""][0]
for v, _ in shift_runs:
    base = runs[v][0] if v else anyr
    for ch in ("uw", "ks", "mmd"):
        bench = sorted(set(shift[v][0]["benchmark"]))
        assert np.allclose([strict_recall(b, ch, shift[v][0]) for b in bench], [strict_recall(b, ch, base) for b in bench]), (v, ch)
cols = len(HCH) + 1
# The paper keeps seed 0 by benchmark and every run's means; the supplement has every run by benchmark.
iw = [strict_recall("iWildCam", "ks_uw", shift[v][0]) - strict_recall("iWildCam", "ks_pre", shift[v][0]) for v, _ in shift_runs]
dino_fmow = {ch: strict_recall("fMoW", ch, shift["dinov2"][0]) for ch in ("uw", "ks_uw", "ks_pre")} if "dinov2" in shift else None
for label, full in (("tab:rq3shift", False), ("tab:rq3shiftall", True)):
    note = (r"Activations: 32 components, as in Table~\ref{tab:rq3summary}. PRE: UW's features unwhitened. Whitened: UW's"
            r" features. " + (r"Rows: strict recall, then the false alarms at high recall, mean over the five benchmarks, which"
            r" every channel reaches." if full else r"False alarms per 1\,000 at high recall, mean over the five benchmarks,"
            r" which every channel reaches."))
    if not full:
        note += (r" Strict recall, seed 0 by benchmark: Table~\ref{tab:rq3summary}; means of every run:"
                 r" Tables~\ref{tab:rq3robust} (UW, KS, MMD) and~\ref{tab:rq3shiftcontrolsruns} (PRE, whitened); every run"
                 r" by benchmark: Table~\ref{tab:rq3shiftall}.")
    out += [r"\begin{table*}[t]" if full else r"\begin{table}[t]",
            (r"\caption{KS and MMD on the activations and on UW's features, every run, by benchmark || " if full else
             r"\caption{False alarms at high recall of KS and MMD on the activations and on UW's features, every run || ")
            + note + "}",
            rf"\label{{{label}}}",
            r"\begin{tabular}{@{}l" + "c" * len(HCH) + "@{}}", r"\toprule",
            r" & & \multicolumn{3}{c}{KS} & \multicolumn{3}{c}{MMD} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r" & UW & activations & PRE & whitened & activations & PRE & whitened \\"]
    assert [c for c, _ in HCH] == ["uw", "ks", "ks_pre", "ks_uw", "mmd", "mmd_pre", "mmd_uw"]
    for v, name in shift_runs:
        if not full:
            continue
        r = shift[v][0]
        bench = [b for b in ORDER if b in set(r["benchmark"])]
        out += [r"\midrule", rf"\multicolumn{{{cols}}}{{l}}{{\emph{{{name}}}}} \\"]
        if full or not v:
            for b in bench:
                out.append(f"{SHORT.get(b, b)} & " + " & ".join(fmt(strict_recall(b, ch, r)) for ch, _ in HCH) + r" \\")
        for lab, bb in [("mean of five", FIVE)] + ([("mean of six", bench)] if len(bench) == 6 else []):
            out.append(lab + " & " + " & ".join(fmt(np.mean([strict_recall(b, ch, r) for b in bb])) for ch, _ in HCH) + r" \\")
        out.append("false alarms, five & "
                   + " & ".join(fmt(np.mean([high_fa(b, ch, r) for b in FIVE])) for ch, _ in HCH) + r" \\")
    if not full:
        out += [r"\midrule"]
        for v, name in shift_runs:
            out.append(f"{name} & " + " & ".join(fmt(np.mean([high_fa(b, ch, shift[v][0]) for b in FIVE])) for ch, _ in HCH)
                       + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}" if full else r"\end{table}", ""]

# ------------------------------------------------------------------ ahead and behind, per run: UW, then the tests on PRE's features
# UW against UA is read from their rows against UW, with the sign turned: the family and its p-values are the same.
UW_REFS = ["c2st", "c2stfg", "px", "pu"] + BASELINES
SHIFT_COUNTS = [("ks_uw", "ks"), ("ks_uw", "ks_pre"), ("ks_uw", "uw"), ("ks_pre", "ks"),
                ("mmd_uw", "mmd"), ("mmd_uw", "mmd_pre"), ("mmd_uw", "uw"), ("mmd_pre", "mmd")]
SHIFT_NAME = dict(HCH)


def counts(pp, ch, ref):
    """ahead / behind at the strict budgets and at the recall targets of the five benchmarks."""
    g = pp[pp["benchmark"].isin(FIVE) & (pp["channel"] == ch) & (pp["vs"] == ref)]
    flip = 1
    if g.empty:
        g, flip = pp[pp["benchmark"].isin(FIVE) & (pp["channel"] == ref) & (pp["vs"] == ch)], -1
    assert len(g), (ch, ref)
    bud, rec = g[g["mode"] == "budget"], g[g["mode"] == "recall"]
    return [tally(flip * ahead_behind(bud[bud["target"].isin(STRICT)])), tally(flip * ahead_behind(rec))]


out += [r"\begin{table}[t]",
        r"\caption{Ahead / behind counts, five benchmarks, every run || Strict: of the 15 strict budgets. Recall: of the 30"
        r" recall targets, where ahead means fewer false alarms. $M = 20\,000$ replicates in every run.}",
        r"\label{tab:rq3counts}",
        r"\begin{tabular}{@{}ll" + "cc" * len(have) + "@{}}", r"\toprule",
        " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{name}}}" for _, name in have) + r" \\",
        "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(have))),
        "channel & reference & " + " & ".join(["strict & recall"] * len(have)) + r" \\", r"\midrule"]
for i, ref in enumerate(UW_REFS):
    out.append(" & ".join([NAME["uw"] if i == 0 else "", NAME[ref]] + sum((counts(runs[v][1], "uw", ref) for v, _ in have), []))
               + r" \\")
out.append(r"\midrule")
prev = None
for c, ref in SHIFT_COUNTS:
    out.append(" & ".join([SHIFT_NAME[c] if c != prev else "", SHIFT_NAME[ref]]
                          + sum((counts(shift[v][1], c, ref) for v, _ in shift_runs), [])) + r" \\")
    prev = c
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
assert [v for v, _ in shift_runs] == [v for v, _ in have]

# ------------------------------------------------------------------ is the whitening's gain block-specific (written when run)
if (RES / "shift_controls" / "results.csv").exists():
    cr, cp = load(RES / "shift_controls")
    for ch in ("ks_uw", "ks_pre", "mmd_uw", "mmd_pre"):
        assert np.allclose([strict_recall(b, ch, cr) for b in BENCH], [strict_recall(b, ch, hr0) for b in BENCH]), ch
    CTRL = [("ks_uw", "KS, whitened", "ks_uw"), ("ks_sh", "KS, placebo", "ks_uw"), ("ks_tw", "KS, total", "ks_uw"),
            ("ks_pre", "KS, PRE", "ks_uw"), ("mmd_uw", "MMD, whitened", "mmd_uw"), ("mmd_sh", "MMD, placebo", "mmd_uw"),
            ("mmd_tw", "MMD, total", "mmd_uw"), ("mmd_pre", "MMD, PRE", "mmd_uw")]
    out += [r"\begin{table*}[t]",
            r"\caption{KS and MMD on UW's features under the whitenings of the ablation || Whitened: by the"
            r" between-block covariance, as in UW. Placebo: the same with each domain's rows permuted among its own blocks, block sizes kept, so it keeps the grouping by domain; on Camelyon17 and RxRx1, whose pools hold fewer blocks than features, it is a random low-rank whitening. Total: by the total"
            r" covariance on the source pool. PRE: unwhitened. In parentheses: strict budgets of three at which the channel is ahead of /"
            r" behind the same test on UW's features, $M = 2\,000$ replicates. Last rows: counts of the 15 strict budgets and the 30 recall targets"
            r" of the five.}",
        r"\label{tab:rq3shiftcontrols}",
            r"\begin{tabular}{l" + "c" * len(CTRL) + "}", r"\toprule", " & " + " & ".join(n for _, n, _ in CTRL) + r" \\", r"\midrule"]
    for b in BENCH:
        cells = [SHORT.get(b, b)]
        for ch, _, ref in CTRL:
            g = cp[(cp["benchmark"] == b) & (cp["channel"] == ch) & (cp["vs"] == ref) & (cp["mode"] == "budget")
                   & cp["target"].isin(STRICT)]
            cells.append(fmt(strict_recall(b, ch, cr)) + (f" ({tally(ahead_behind(g))})" if len(g) else ""))
        out.append(" & ".join(cells) + r" \\")
    out.append(r"\midrule")
    for label, bb in (("mean of five", FIVE), ("mean of six", BENCH)):
        out.append(label + " & " + " & ".join(fmt(np.mean([strict_recall(b, ch, cr) for b in bb])) for ch, _, _ in CTRL) + r" \\")
    five = cp[cp["benchmark"].isin(FIVE)]
    for label, mode, keep in (("strict, five", "budget", lambda g: g[g["target"].isin(STRICT)]), ("recall, five", "recall", lambda g: g)):
        cells = [label]
        for ch, _, ref in CTRL:
            g = keep(five[(five["channel"] == ch) & (five["vs"] == ref) & (five["mode"] == mode)])
            cells.append(tally(ahead_behind(g)) if len(g) else "")
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ the whitenings at every run (written when the further runs exist)
CTRL_RUNS = [(v, n) for v, n in VARIANTS if (RES / v / "shift_controls" / "results.csv").exists()]
if len(CTRL_RUNS) > 1:
    out += [r"\begin{table*}[t]",
            r"\caption{The whitenings under KS and MMD at every run, five benchmarks || Whitened, placebo, total and PRE as in"
            r" Table~\ref{tab:rq3ablation}: strict recall. Gain over: strict recall of the whitened test minus that of the"
            r" same test unwhitened (PRE) and whitened against random blocks within each domain (placebo). Ahead / behind: strict budgets of 15 at"
            r" which the placebo and the total whitening are ahead of / behind the between-block one, $M = 2\,000$ replicates.}",
        r"\label{tab:rq3shiftcontrolsruns}",
            r"\begin{tabular}{ll" + "c" * 8 + "}", r"\toprule",
            r" & & \multicolumn{4}{c}{strict recall} & \multicolumn{2}{c}{gain over} & \multicolumn{2}{c}{ahead / behind} \\",
            r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
            r"test & run & whitened & placebo & total & PRE & PRE & placebo & placebo & total \\", r"\midrule"]
    for i, test in enumerate(("ks", "mmd")):
        if i:
            out.append(r"\midrule")
        for j, (v, run_name) in enumerate(CTRL_RUNS):
            vr, vp = load(RES / v / "shift_controls")
            m = {w: np.mean([strict_recall(b, f"{test}_{w}", vr) for b in FIVE]) for w in ("uw", "sh", "tw", "pre")}
            five = vp[vp["benchmark"].isin(FIVE) & (vp["vs"] == f"{test}_uw") & (vp["mode"] == "budget") & vp["target"].isin(STRICT)]
            cells = [test.upper() if j == 0 else "", run_name, fmt(m["uw"]), fmt(m["sh"]), fmt(m["tw"]), fmt(m["pre"]),
                     f"{m['uw'] - m['pre']:+.3f}", f"{m['uw'] - m['sh']:+.3f}"]
            cells += [tally(ahead_behind(five[five["channel"] == f"{test}_{w}"])) for w in ("sh", "tw")]
            out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ which of PRE's features carry KS (written when run)
if (RES / "shift_groups" / "results.csv").exists():
    gr, gp = load(RES / "shift_groups")
    GCH = [("ks", "KS"), ("ks_ax", "KS, AX"), ("ks_act", "KS, PRE activations"), ("ks_hand", "KS, PRE statistics"),
           ("ks_pre", "KS, PRE"), ("ks_uw", "KS, whitened")]
    out += [r"\begin{table*}[t]",
            r"\caption{KS on parts of UW's features || All unwhitened but the last. AX: the 64 principal components of"
            r" the activations fitted on the warm-up prefix. PRE activations: the 64 components fitted on the source pool. PRE"
            r" statistics: the other features, colour or text, acquisition and early-layer statistics. In parentheses: strict budgets of"
            r" three at which the channel is ahead of / behind KS on all of UW's features unwhitened, $M = 2\,000$ replicates. Last rows: counts of"
            r" the 15 strict budgets of the five, against KS on PRE and against KS.}",
        r"\label{tab:rq3shiftgroups}",
            r"\begin{tabular}{l" + "c" * len(GCH) + "}", r"\toprule", " & " + " & ".join(n for _, n in GCH) + r" \\", r"\midrule"]
    out += against(GCH, gr, gp, "ks_pre", BENCH, [("mean of five", FIVE), ("mean of six", BENCH)])
    five = gp[gp["benchmark"].isin(FIVE) & (gp["mode"] == "budget") & gp["target"].isin(STRICT)]
    for label, ref in (("against KS, PRE", "ks_pre"), ("against KS", "ks")):
        cells = [label]
        for ch, _ in GCH:
            g = five[(five["channel"] == ch) & (five["vs"] == ref)]
            cells.append(tally(ahead_behind(g)) if len(g) else "")
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ the whitened tests under leave-domain-out (written when run)
if (RES / "domain_checks_shift" / "leave_domain_out.csv").exists():
    ls = pd.read_csv(RES / "domain_checks_shift" / "leave_domain_out.csv")
    ls = ls[ls["target"].isin(STRICT)]
    LNAME = NAME
    lsp = pd.read_csv(RES / "domain_checks_shift" / "lod_paired.csv")
    lsp = lsp[lsp["scope"] == "strict mean"]
    save_csv("tab:rq3lodshiftpaired", lsp)
# ------------------------------------------------------------------ KS on PRE refitted without the scored domain (written when run)
if (RES / "domain_checks_shift" / "shift_refit.csv").exists():
    sf = pd.read_csv(RES / "domain_checks_shift" / "shift_refit.csv")
    sf = sf[sf["target"].isin(STRICT)]
    RCH = [("ks_uw", "KS, whitened"), ("ks_pre", "KS, PRE")]

    def refit_cells(ch, b):
        """Per strict budget: recall and false alarms, unseen and refit. Without a refit the selection-only rows stand."""
        x = sf[(sf["benchmark"] == b) & (sf["channel"] == ch)]
        if len(x):
            y = ls[(ls["benchmark"] == b) & (ls["channel"] == ch)].set_index("target")
            assert np.allclose(x["recall unseen"], y.loc[x["target"], "recall unseen"]), (ch, b)
            return x[["target", "recall unseen", "recall refit", "fa per 1000 unseen", "fa per 1000 refit"]], bool(x["groups refitted"].max())
        y = ls[(ls["benchmark"] == b) & (ls["channel"] == ch)]
        return pd.DataFrame({"target": y["target"], "recall unseen": y["recall unseen"], "recall refit": y["recall unseen"],
                             "fa per 1000 unseen": y["fa per 1000 unseen"], "fa per 1000 refit": y["fa per 1000 unseen"]}), False

    marks = {b: refit_cells("ks_uw", b)[1] for b in BENCH}
    parts = {ch: {b: refit_cells(ch, b)[0] for b in BENCH} for ch, _ in RCH}
    ks_every = {ch: pd.concat(parts[ch].values(), ignore_index=True) for ch, _ in RCH}
    ks_note = "; ".join(
        f"{name}, {ks_every[ch]['fa per 1000 unseen'].mean():.3f} / {ks_every[ch]['fa per 1000 refit'].mean():.3f} false alarms"
        f" per 1\\,000 and " + " / ".join(str(int((ks_every[ch][f'fa per 1000 {c}'] * ks_every[ch]['target'] / 1000.0 > 1).sum()))
                                           for c in ("unseen", "refit")) + " cells over" for ch, name in RCH)
    out += [r"\begin{table*}[t]",
            r"\caption{UW and the KS tests on its features with the scored domain withheld from selection and from every fit"
            r" on the source pool, strict budgets || Refitted: domains whose group was refitted on the pool's rows outside it, of the domains on"
            r" the stream. The scored domain is withheld from selection, as in Table~\ref{tab:rq3lod}, and from every fit that"
            r" reads the pool; Table~\ref{tab:rq3lod} gives the same picks without the refit (unseen). RxRx1, iWildCam and the"
            r" domains of Camelyon17 and Terra Incognita outside the pool need no refit, and there the refit repeats unseen. Terra Incognita's source camera is the whole of its pool and cannot be refitted; without that"
            rf" domain UW's mean recall is {no_camera[0]:.3f} unseen and {no_camera[1]:.3f} refit. Ratio: UW's false alarms over"
            r" those each budget allows. Cells of 18 above the budget, unseen / refit: UW"
            rf" {over_rf(2)} / {over_rf(3)}. The KS tests, unseen / refit, means over six benchmarks: {ks_note}.}}",
            r"\label{tab:rq3refit}",
            r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
            r" & & \multicolumn{5}{c}{UW} & \multicolumn{2}{c}{recall} \\",
            r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}",
            r" & refitted & recall & false alarms & ratio, 2\,000 & 5\,000 & 10\,000 & KS, whitened & KS, PRE \\", r"\midrule"]
    for b in BENCH:
        v = np.array([cells_rf[(b, t)] for t in STRICT])
        done = refit[(refit["benchmark"] == b) & refit["refitted"]]["group"].nunique()
        ratio = lambda t: f"{cells_rf[(b, t)][3] * t / 1000:.2f}"
        out.append(" & ".join([SHORT.get(b, b), f"{done} of {n_domains[b]}", fmt(v[:, 1].mean()), fmt(v[:, 3].mean())]
                              + [ratio(t) for t in STRICT]
                              + [f"{parts[ch][b]['recall refit'].mean():.3f}" for ch, _ in RCH]) + r" \\")
    every = np.array(list(cells_rf.values()))
    ratio_mean = lambda t, i: np.mean([cells_rf[(b, t)][i] * t / 1000 for b in BENCH])
    out += [r"\midrule", " & ".join(["mean of six", "", fmt(every[:, 1].mean()), fmt(every[:, 3].mean())]
                                    + [f"{ratio_mean(t, 3):.2f}" for t in STRICT]
                                    + [f"{ks_every[ch]['recall refit'].mean():.3f}" for ch, _ in RCH]) + r" \\",
            r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    assert all(marks[b] == (b in ("Camelyon17", "CivilComments", "fMoW")) for b in BENCH), marks

# ------------------------------------------------------------------ online detectors on PRE's features (written when run)
online_uw = {m: pd.read_csv(RES / "online_uw" / f"{m}.csv") for m in ONLINE if (RES / "online_uw" / f"{m}.csv").exists()}
if online_uw:
    def online_strict(frame, b):
        """Mean recall over the strict budgets reached; nan when none is."""
        g = frame[(frame["benchmark"] == b) & (frame["mode"] == "budget") & frame["target"].isin(STRICT)]
        return g["recall"].mean() if len(g) else np.nan

    def online_cell(frame, b):
        g = frame[(frame["benchmark"] == b) & (frame["mode"] == "budget") & frame["target"].isin(STRICT)]
        return fmt(online_strict(frame, b)) + ("" if len(g) == len(STRICT) else f"$^{{{len(g)}}}$")

    def online_mean(frame, bb):
        full = all(len(frame[(frame["benchmark"] == b) & (frame["mode"] == "budget") & frame["target"].isin(STRICT)]) == len(STRICT)
                   for b in bb)
        return fmt(np.mean([online_strict(frame, b) for b in bb])) + ("" if full else "$^{*}$")
    base_online = {m: pd.read_csv(RES / "online" / f"{m}.csv") for m in online_uw}
    cols_on = [(f"{ONLINE_NAME[m]}, 32 components", base_online[m]) for m in online_uw] + \
              [(f"{ONLINE_NAME[m]}, whitened", online_uw[m]) for m in online_uw]
    out += [r"\begin{table}[t]",
            r"\caption{Published online detectors on 32 components of the activations and on UW's whitened features ||"
            r" Selected as in Table~\ref{tab:rq3online}. Recall: mean over the strict budgets reached; a superscript gives"
            r" their number where fewer than three are, and $^{*}$ marks a mean over such a cell. UW and whitened KS: Tables"
            r"~\ref{tab:rq3summary} and~\ref{tab:rq3robust}."
            + (r" Cobb with its first threshold grid in both columns." if EXTENDED else "") + "}",
        r"\label{tab:rq3onlineuw}",
            r"\begin{tabular}{l" + "c" * len(cols_on) + "}", r"\toprule",
            " & " + " & ".join(n for n, _ in cols_on) + r" \\", r"\midrule"]
    for b in BENCH:     # UW and whitened KS: Tables rq3summary and rq3robust
        out.append(f"{SHORT.get(b, b)} & " + " & ".join(online_cell(f, b) for _, f in cols_on) + r" \\")
    out.append(r"\midrule")
    for label, bb in (("mean of five", FIVE), ("mean of six", BENCH)):
        out.append(label + " & " + " & ".join(online_mean(f, bb) for _, f in cols_on) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# ------------------------------------------------------------------ the p-value ceiling, first run only
UNCAPPED = (RES / "map_camelyon17.csv").exists()
if not UNCAPPED:
    cap = pd.read_csv(RES / "cap_shares.csv")
    CCH = [("ks", "KS"), ("mmd", "MMD"), ("bbsd", "BBSD"), ("ks_uw", "KS, whitened"), ("mmd_uw", "MMD, whitened"), ("c2st", "C2ST"), ("uw", "UW")]
    out += [r"\begin{table*}[t]",
            r"\caption{Share of quiet positions, outside the detection windows, at the top of the score, lowest to highest over the window pairs"
            r" with the benchmark's largest $T$: 200, and 100 on RxRx1. On KS, MMD and BBSD that top is the ceiling of Eq.~\eqref{eq:pscore}; C2ST and UW take no"
            r" $p$-value and reach 1 only when the windows separate fully.}",
            r"\label{tab:rq3cap}",
            r"\begin{tabular}{l" + "c" * len(CCH) + "}", r"\toprule", " & " + " & ".join(n for _, n in CCH) + r" \\", r"\midrule"]
    for b in BENCH:
        g = cap[(cap["benchmark"] == b) & (cap["T"] == cap[cap["benchmark"] == b]["T"].max())]
        cells = [SHORT.get(b, b)]
        for ch, _ in CCH:
            x = g[g["channel"] == ch]["share at ceiling"]
            cells.append(f"{x.min():.3f} to {x.max():.3f}")
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ false alarms against block boundaries
blocks = complete_csv(RES / "block_alarms.csv", BENCH)
save_csv("tab:rq3blocks", blocks[blocks["channel"].isin(["c2stfg", "uw"]) & blocks["target"].isin(STRICT)])
BCH = [("c2stfg", "C2ST-G"), ("uw", "UW")]
head = " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{n}}}" for _, n in BCH) + r" \\"


def block_rows(a, c, digits):
    rows = []
    for b in BENCH:
        for i, zone in enumerate(("T+R", "T")):
            cells = [SHORT.get(b, b) if i == 0 else "", "$T + R$" if zone == "T+R" else "$T$"]
            for ch, _ in BCH:
                for t in STRICT:
                    x = blocks[(blocks["benchmark"] == b) & (blocks["channel"] == ch) & (blocks["target"] == t)
                               & (blocks["zone"] == zone)].iloc[0]
                    cells.append(f"{x[a]:.{digits}f} / {x[c]:.{digits}f}")
            rows.append(" & ".join(cells) + r" \\")
    return rows


out += [r"\begin{table*}[t]",
        r"\caption{False alarms against block boundaries at the main run's picks, strict budgets || A position is in a zone"
        r" when a block boundary lies in the $T + R$ or the $T$ samples before it, with the pick's $T$ and $R$; domain"
        r" boundaries are not block boundaries here, and detection windows are left out. Top: share of false alarms / share"
        r" of positions in the zone. Bottom: mean number of block boundaries in the same samples, at false alarms / at all"
        r" positions.}",
        r"\label{tab:rq3blocks}",
        r"\begin{tabular}{ll" + "c" * 6 + "}", r"\toprule", head, r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        " & zone & " + " & ".join([thousands(t) for t in STRICT] * 2) + r" \\", r"\midrule"]
out += block_rows("share of false alarms", "share of positions", 2)
out += [r"\midrule"] + block_rows("boundaries at false alarms", "boundaries at positions", 2)
out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ THR alone, the simplest form of a channel
every_detector = ALL_DETECTORS[ALL_DETECTORS["mode"] == "budget"]


def cell_means(ch, detector):
    """Mean strict recall per benchmark, and how many of the strict cells of all benchmarks have a value."""
    x = every_detector[(every_detector["channel"] == ch) & (every_detector["detector"] == detector)
                       & every_detector["target"].isin(STRICT)]
    return {b: x[x["benchmark"] == b]["recall"].mean() for b in BENCH}, len(x)


THR_ROWS = [("uw", "THR", "UW, THR"), ("px", "THR", "CF, THR"), ("c2stfg", "THR", "C2ST-G, THR")]   # ANY: Table rq3summary
if (RES / "map_camelyon17.csv").exists():
    THR_ROWS += [("ks", "THR", "KS, THR"), ("mmd", "THR", "MMD, THR")]
thr_lines = []
for ch, detector, name in THR_ROWS:
    means, reached = cell_means(ch, detector)
    thr_lines.append((name, means, reached))
# the online detectors' recall at the same budgets: Table rq3online (six benchmarks) and rq3robust (five)
n_strict = len(BENCH) * len(STRICT)
short_rows = [f"{name}, which reaches {reached}" for name, _, reached in thr_lines if reached < n_strict]
reached_note = (f"Every row reaches all {n_strict} strict cells" + (f" but {', '.join(short_rows)}" if short_rows else "") + ".")
out += [r"\begin{table*}[t]",
        r"\caption{THR alone, strict budgets || THR: one threshold on one window pair, chosen among 101 thresholds on each"
        r" pair, 909 configurations on nine pairs. The published online detectors are in"
        r" Tables~\ref{tab:rq3robust} and~\ref{tab:rq3online}. Recall: mean over the strict budgets a row reaches. "
        + reached_note + "}",
        r"\label{tab:rq3thr}",
        r"\begin{tabular}{l" + "c" * (len(BENCH) + 1) + "}", r"\toprule",
        " & " + " & ".join(SHORT.get(b, b) for b in BENCH) + r" & mean of five \\", r"\midrule"]
for name, means, reached in thr_lines:
    out.append(" & ".join([name] + [fmt(means[b]) for b in BENCH] + [fmt(np.mean([means[b] for b in FIVE]))]) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ pooled against tuning-only tail maps (written when run)
FOLD_RUNS = [(v, n) for v, n in VARIANTS if (RES / v / "fold_map" / "results.csv").exists()]
if FOLD_RUNS:
    FCH = [("ks_uw", "KS, whitened"), ("ks_pre", "KS, PRE"), ("ks", "KS"), ("mmd_uw", "MMD, whitened"), ("mmd_pre", "MMD, PRE"),
           ("mmd", "MMD"), ("bbsd", "BBSD")]
    out += [r"\begin{table*}[t]",
            r"\caption{The tail map of KS, MMD and BBSD: pooled over all streams against each fold's tuning streams || Pooled:"
            r" fitted on all streams of a benchmark" + ("" if MAP_MODE == "tuning" else ", as in every other table unless stated")
            + r". Tuning: on each fold's tuning streams alone" + (", as in every table but those of leave-domain-out, the refit"
            " and the selection rules" if MAP_MODE == "tuning" else "") + r". Recall and false alarms: means over the strict"
            r" budgets of the five benchmarks, and recall over six where the run has fMoW. Ahead / behind: tuning against"
            r" pooled, $M = 20\,000$ replicates, Holm-adjusted over all cells of one channel and mode, on the five: of 15 strict"
            r" budgets, then of 30 recall targets. Cut: largest shift, in steps of THR's grid, of the threshold or flag level"
            r" of a pooled strict pick when read through the tuning-only map.}",
        r"\label{tab:rq3foldmap}",
            r"\begin{tabular}{llcccccccc}", r"\toprule",
            r" & & \multicolumn{2}{c}{recall, five} & \multicolumn{2}{c}{recall, six} & \multicolumn{2}{c}{false alarms} & ahead / behind & cut \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
            r"run & channel & pooled & tuning & pooled & tuning & pooled & tuning & strict, recall & steps \\"]
    for v, run_name in FOLD_RUNS:
        fm = RES / v / "fold_map"
        tuned = pd.read_csv(fm / "results.csv")
        pooled_rows = pd.concat([pd.read_csv(RES / v / "results.csv")] + [pd.read_csv(RES / v / s_ / "results.csv")
                                 for s_ in ("shift_features",) if (RES / v / s_ / "results.csv").exists()], ignore_index=True)
        fp = pd.read_csv(fm / "paired_m20000.csv")
        fp = fp[fp["vs"] == fp["channel"] + ":pooled"].copy()
        fp["p"] = np.where(fp["mode"] == "budget", fp["recall p"], fp["fa p"])
        fp["p holm"] = fp.groupby(["channel", "mode"])["p"].transform(holm)
        gaps = pd.read_csv(fm / "pick_gaps.csv")
        gaps = gaps[(gaps["mode"] == "budget") & gaps["target"].isin(STRICT)]
        out.append(r"\midrule")
        for i, (ch, name) in enumerate(c for c in FCH if c[0] in set(tuned["channel"])):
            pr = pooled_rows[(pooled_rows["channel"] == ch) & (pooled_rows["detector"] == "ANY")].drop_duplicates(
                ["benchmark", "mode", "target"])
            tr = tuned[(tuned["channel"] == ch) & (tuned["detector"] == "ANY")]
            bench = [b for b in ORDER if b in set(tr["benchmark"])]
            mean = lambda r, bb, col="recall": np.mean([strict_recall(b, ch, r) if col == "recall" else
                                                        np.nanmean([value(b, ch, "budget", t, col, r) for t in STRICT]) for b in bb])
            g = fp[(fp["channel"] == ch) & fp["benchmark"].isin(FIVE)]
            bud, rec = g[g["mode"] == "budget"], g[g["mode"] == "recall"]
            shift_steps = gaps.loc[gaps["channel"] == ch, "gap in THR steps"].abs()
            cells = [run_name if i == 0 else "", name, fmt(mean(pr, FIVE)), fmt(mean(tr, FIVE)),
                     fmt(mean(pr, bench)) if len(bench) == 6 else "--", fmt(mean(tr, bench)) if len(bench) == 6 else "--",
                     fmt(mean(pr, FIVE, "fa per 1000")), fmt(mean(tr, FIVE, "fa per 1000")),
                     f"{tally(ahead_behind(bud[bud['target'].isin(STRICT)]))}, {tally(ahead_behind(rec))}",
                     f"{shift_steps.max():.1f}" if len(shift_steps) else "--"]
            out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# ------------------------------------------------------------------ tables that wait for their run
if (RES / "block_alarm_intervals.csv").exists():
    sites = pd.read_csv(RES / "block_alarm_intervals.csv")
    sites = sites[sites["share of positions"] < 0.9]
    save_csv("tab:rq3blocksites", sites)
    out += [r"\begin{table*}[t]",
            r"\caption{False alarms against block boundaries with each stream copy of a position counted once || The cells"
            r" of Table~\ref{tab:rq3blocks} where the zone leaves room to differ. Ratio: the zone's share of distinct false"
            r" alarms over its share of distinct quiet positions, with a 95\% percentile interval from 2\,000 bootstrap draws"
            r" over blocks, left out (--) where the false alarms fall in fewer than five blocks.}",
        r"\label{tab:rq3blocksites}",
            r"\begin{tabular}{llrcrrrrc}", r"\toprule",
            r" & & budget & zone & copies & distinct & blocks & ratio & interval \\", r"\midrule"]
    for _, x in sites.iterrows():
        zone = "$T + R$" if x["zone"] == "T+R" else "$T$"
        out.append(f"{SHORT.get(x['benchmark'], x['benchmark'])} & {NAME[x['channel']]} & {thousands(x['target'])} & {zone} & {int(x['copies'])}"
                   f" & {int(x['distinct false alarms'])} & {int(x['blocks with false alarms'])} & {x['ratio']:.2f}"
                   + (f" & [{x['ratio lo']:.2f}, {x['ratio hi']:.2f}] \\\\" if x["blocks with false alarms"] >= 5 else " & -- \\\\"))
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

if (CHECKS / "lod_paired.csv").exists():
    lp = pd.read_csv(CHECKS / "lod_paired.csv")
    lp = lp[(lp["scope"] == "strict mean") & lp["vs"].isin(NAME)]     # not UA+R
    save_csv("tab:rq3lodpaired", lp)
    out += [r"\begin{table}[t]",
            r"\caption{UW against each channel with the scored domain withheld, paired || Differences, UW minus the channel,"
            r" with paired 95\% intervals from a bootstrap over streams, 2\,000 draws per benchmark. Selection: the scored"
            r" domain withheld from selection only. Refit: also from every fit on the source pool (Table~\ref{tab:rq3refit})."
            r" Fixed budget: mean over the strict budgets of the benchmarks both reach. Fixed recall: mean over the six recall"
            r" targets, 0.5 to 0.95, of six benchmarks; each channel takes the quietest configuration whose tuning recall"
            r" reaches the target, so the recall it reaches on the withheld domain can differ. Whitening: the whitened test"
            r" minus the same test on UW's features unwhitened, selection only, six benchmarks."
            + (r" Five benchmarks: each run on the five benchmarks that all runs hold, without fMoW, with the same"
               r" bootstrap draws per benchmark as in that run's own selection rows." if lod_runs is not None else "")
            + (r" Group map: the KS tests' tail map built, for each fold and withheld group, only from the positions of the"
               r" tuning streams whose window pair holds no sample of the group; elsewhere the map is pooled over all streams."
               if GROUP_MAPPED else "") + "}",
        r"\label{tab:rq3lodpaired}",
            r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"UW against & recall & interval & false alarms & interval \\", r"\midrule",
            r"\multicolumn{5}{l}{\emph{selection, fixed budget}} \\"]
    row = lambda name, d, lo, hi, fd, flo, fhi: (f"{name} & {d:+.3f} & [{lo:+.3f}, {hi:+.3f}] & {fd:+.3f} & [{flo:+.3f}, {fhi:+.3f}]"
                                                 r" \\")
    for _, x in lp.iterrows():
        out.append(row(NAME[x["vs"]], x["recall diff"], x["recall lo"], x["recall hi"], x["fa diff"], x["fa lo"], x["fa hi"]))
    if (RES / "domain_checks_shift" / "lod_paired.csv").exists():
        pick = lambda ch, ref: lsp[(lsp["channel"] == ch) & (lsp["vs"] == ref)].iloc[0]
        x = pick("ks_uw", "uw")      # turned round: UW minus whitened KS
        out.append(row(NAME["ks_uw"], -x["recall diff"], -x["recall hi"], -x["recall lo"], -x["fa diff"], -x["fa hi"], -x["fa lo"]))
        x = pick("uw", "ks_pre")
        out.append(row(NAME["ks_pre"], x["recall diff"], x["recall lo"], x["recall hi"], x["fa diff"], x["fa lo"], x["fa hi"]))
    # the refit and the fixed-recall contrasts against the KS tests on UW's features (domain_checks_refit/)
    _rp = RES / "domain_checks_refit" / "refit_paired.csv"
    _rq = RES / "domain_checks_refit" / "refit_paired_recall.csv"
    if _rp.exists() and _rq.exists():
        a = pd.read_csv(_rp)
        a = a[(a["scope"] == "strict mean") & (a["selection"] == "refit")]
        b = pd.read_csv(_rq)
        b = b[b["scope"] == "recall mean"]
        assert list(a["vs"]) == ["ks_uw", "ks_pre"], list(a["vs"])
        out.append(r"\multicolumn{5}{l}{\emph{refit, fixed budget}} \\")
        for _, x in a.iterrows():
            out.append(row(NAME[x["vs"]], x["recall diff"], x["recall lo"], x["recall hi"], x["fa diff"], x["fa lo"], x["fa hi"]))
        out.append(r"\multicolumn{5}{l}{\emph{fixed recall, selection and refit}} \\")
        for sel, label in (("unseen", "selection"), ("refit", "refit")):
            frame = b[b["selection"] == sel]
            assert list(frame["vs"]) == ["ks_uw", "ks_pre"], (sel, list(frame["vs"]))
            for _, x in frame.iterrows():
                out.append(row(f"{NAME[x['vs']]}, {label}", x["recall diff"], x["recall lo"], x["recall hi"], x["fa diff"],
                               x["fa lo"], x["fa hi"]))
    if (RES / "domain_checks_shift" / "lod_paired.csv").exists():
        out.append(r"\midrule")
        out.append(r"\multicolumn{5}{l}{\emph{whitening, selection, fixed budget}} \\")
        for ch, ref, name in (("ks_uw", "ks_pre", "KS: whitening"), ("mmd_uw", "mmd_pre", "MMD: whitening")):
            x = pick(ch, ref)
            out.append(row(name, x["recall diff"], x["recall lo"], x["recall hi"], x["fa diff"], x["fa lo"], x["fa hi"]))
    if lod_runs is not None:     # every run on the five benchmarks that all hold (scripts/rq3_lod_runs.py)
        out.append(r"\midrule")
        for v, name in have:
            out.append(rf"\multicolumn{{5}}{{l}}{{\emph{{selection, fixed budget, five benchmarks, {name}}}}} \\")
            for run, refs, suffix in ((LOD_RUN[v], ("pu", "px", "ks_uw", "ks_pre"), ""),
                                      (LOD_RUN[v] + ", group map", ("ks_uw", "ks_pre"), ", group map")):
                for ref in refs:
                    x = lod_runs[(lod_runs["run"] == run) & (lod_runs["channel"] == "uw") & (lod_runs["vs"] == ref)
                                 & (lod_runs["benchmarks"].astype(int) == 5)]
                    if len(x):
                        x = x.iloc[0]
                        out.append(row(NAME[ref] + suffix, *(float(x[c]) for c in ("recall diff", "recall lo", "recall hi",
                                                                                   "fa diff", "fa lo", "fa hi"))))
        six = lod_runs[lod_runs["run"].str.endswith(", group map") & (lod_runs["benchmarks"].astype(int) == 6)
                       & (lod_runs["channel"] == "uw") & lod_runs["vs"].isin(["ks_uw", "ks_pre"])]
        for run, g in six.groupby("run", sort=False):
            out.append(rf"\multicolumn{{5}}{{l}}{{\emph{{selection, fixed budget, six benchmarks, {run}}}}} \\")
            for _, x in g.iterrows():
                out.append(row(NAME[x["vs"]], *(float(x[c]) for c in ("recall diff", "recall lo", "recall hi", "fa diff",
                                                                      "fa lo", "fa hi"))))
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

def paired_row(x):
    """against, both means and the paired difference with its interval, for recall and false alarms."""
    return (f"{NAME[x['vs']]} & {x['recall']:.3f} & {x['ref recall']:.3f} & {x['recall diff']:+.3f}"
            f" [{x['recall lo']:+.3f}, {x['recall hi']:+.3f}] & {x['fa per 1000']:.3f} & {x['ref fa per 1000']:.3f}"
            f" & {x['fa diff']:+.3f} [{x['fa lo']:+.3f}, {x['fa hi']:+.3f}] \\\\")


if (RES / "domain_checks_refit" / "refit_paired.csv").exists():
    rp = pd.read_csv(RES / "domain_checks_refit" / "refit_paired.csv")
    rp = rp[(rp["scope"] == "strict mean") & (rp["selection"] == "refit")]
    assert list(rp["vs"]) == ["ks_uw", "ks_pre"], list(rp["vs"])
    # the same contrasts at the fixed recall targets (LOD_MODE=recall), selection alone and refitted, when run
    rq_path = RES / "domain_checks_refit" / "refit_paired_recall.csv"
    rq = pd.read_csv(rq_path) if rq_path.exists() else None
    if rq is not None:
        rq = rq[rq["scope"] == "recall mean"]
        assert list(zip(rq["selection"], rq["vs"])) == [(s, v) for s in ("unseen", "refit") for v in ("ks_uw", "ks_pre")]
    save_csv("tab:rq3refitpaired", rp if rq is None else pd.concat([rp.assign(mode="budget"), rq.assign(mode="recall")]))
    # the out-of-sample estimate in one place: UW and the KS tests on its features, in sample and with the domain withheld
    if rq is not None:
        OOS = [("uw", "UW"), ("ks_uw", "KS, whitened"), ("ks_pre", "KS, PRE")]
        lod_mean = lambda ch, c: lod[lod["channel"] == ch][c].mean()
        refit_mean = {"uw": (np.mean([v[1] for v in cells_rf.values()]), np.mean([v[3] for v in cells_rf.values()]))}
        refit_mean.update({ch: (ks_every[ch]["recall refit"].mean(), ks_every[ch]["fa per 1000 refit"].mean()) for ch, _ in RCH})

        def at_recall(ch, sel):
            x = rq[rq["selection"] == sel]
            if ch == "uw":
                assert np.allclose(x["recall"], x["recall"].iloc[0])
                return x["recall"].iloc[0], x["fa per 1000"].iloc[0]
            x = x[x["vs"] == ch].iloc[0]
            return x["ref recall"], x["ref fa per 1000"]
        SETTINGS = [("in sample", lambda ch: (lod_mean(ch, "recall shared"), lod_mean(ch, "fa per 1000 shared"))),
                    ("unseen", lambda ch: (lod_mean(ch, "recall unseen"), lod_mean(ch, "fa per 1000 unseen"))),
                    ("refit", lambda ch: refit_mean[ch]),
                    ("unseen, fixed recall", lambda ch: at_recall(ch, "unseen")),
                    ("refit, fixed recall", lambda ch: at_recall(ch, "refit"))]
        oos = pd.DataFrame([[name, ch] + list(f(ch)) for name, f in SETTINGS for ch, _ in OOS],
                           columns=["setting", "channel", "recall", "fa per 1000"])
        save_csv("tab:rq3oos", oos)
        out += [r"\begin{table}[t]",
                r"\caption{UW and the KS tests on its features out of sample at fixed recall, six benchmarks, seed 0 || Recall /"
                r" false alarms per 1\,000, mean over the recall targets 0.5 to 0.95. Unseen and refit as in"
                r" Tables~\ref{tab:rq3lod} and~\ref{tab:rq3refit}; paired intervals in Table~\ref{tab:rq3lodpaired}. Held-out"
                r" traces at the window pair $(200, 200)$ that are bit-identical to a tuning copy of the same ordered pair: "
                + ", ".join(f"{SHORT.get(x['benchmark'], x['benchmark'])} {int(x['trace identical'])} of {int(x['held-out changes'])}"
                            for _, x in pd.read_csv(RES / "heldout_overlap.csv").iterrows()) + " changes.}",
                r"\label{tab:rq3oos}",
                r"\begin{tabular}{@{}l" + "c" * len(OOS) + "@{}}", r"\toprule",
                " & " + " & ".join(n for _, n in OOS) + r" \\", r"\midrule"]
        for name, f in SETTINGS:
            if "fixed recall" in name:   # the strict-budget rows repeat Tables rq3lod and rq3refit: in the CSV only
                out.append(name.replace(", fixed recall", "") + " & "
                           + " & ".join("{:.3f} / {:.3f}".format(*f(ch)) for ch, _ in OOS) + r" \\")
        out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# ------------------------------------------------------------------ UW against every channel at fixed recall, selection alone
if (RES / "domain_checks_shift_recall" / "lod_paired.csv").exists():
    lr = pd.read_csv(RES / "domain_checks_shift_recall" / "lod_paired.csv")
    lr = lr[(lr["scope"] == "recall mean") & (lr["channel"] == "uw") & lr["vs"].isin(NAME)]     # not UA+R
    save_csv("tab:rq3lodpairedrecall", lr)
    out += [r"\begin{table}[t]",
            r"\caption{UW against each channel at fixed recall with the scored domain withheld from selection || Mean over"
            r" the six recall targets, 0.5 to 0.95, of the benchmarks both reach; each channel takes the quietest"
            r" configuration whose tuning recall reaches the target. UW and the channel: their means on the withheld"
            r" domains; difference: UW minus the channel, with a paired 95\% interval from a bootstrap over streams, 2\,000"
            r" draws. False alarms per 1\,000.}",
            r"\label{tab:rq3lodpairedrecall}",
            r"\begin{tabular}{lcccccc}", r"\toprule",
            r" & \multicolumn{3}{c}{recall} & \multicolumn{3}{c}{false alarms} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"against & UW & channel & difference & UW & channel & difference \\", r"\midrule"]
    for _, x in lr.iterrows():
        out.append(paired_row(x))
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

if (RES / "statistic_split" / "results.csv").exists():
    yr, yp = load(RES / "statistic_split")
    YCH = [("axacc", "acc., split"), ("axauc1", "AUC, split"), ("axcfa", "acc., cross"), ("ax", "AUC, cross (AX)")]
    out += [r"\begin{table}[t]",
            r"\caption{Accuracy or AUC, on one split or cross-fitted, on AX's 64 components, window pairs with $T = 100$ ||"
            r" Acc.: accuracy. Split: one split, C2ST's held-out fifth, with its thinning; the accuracy on it is C2ST's own"
            r" statistic on AX's components. Cross: cross-fitted on three contiguous folds, no thinning. In"
            r" parentheses: strict budgets of three at which the channel is ahead of / behind AX. The thinning was not forced on"
            r" C2ST-G, which could choose the unthinned pairs $(T, T)$.}",
        r"\label{tab:rq3split}",
            r"\begin{tabular}{l" + "c" * len(YCH) + "}", r"\toprule", " & " + " & ".join(n for _, n in YCH) + r" \\", r"\midrule"]
    out += against(YCH, yr, yp, "ax", BENCH, [("mean of five", FIVE)]) + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

if (RES / "uw_scale" / "results.csv").exists():
    zr, zp = load(RES / "uw_scale")
    ZCH = [("uw", "UW"), ("uws", "UW, unit variance")]
    out += [r"\begin{table}[t]",
            r"\caption{UW with its features scaled to unit mean variance on the source pool || The features are divided by one number."
            r" Window pairs with $T = 100$ and $T = 200$. In parentheses: strict budgets of three at which the variant is ahead"
            r" of / behind UW. On the five benchmarks UW's headline picks lie on these pairs, so its column equals"
            r" Table~\ref{tab:rq3summary}; on fMoW some use $T = 50$.}",
        r"\label{tab:rq3scale}",
            r"\begin{tabular}{l" + "c" * len(ZCH) + "}", r"\toprule", " & " + " & ".join(n for _, n in ZCH) + r" \\", r"\midrule"]
    out += against(ZCH, zr, zp, "uw", BENCH, [("mean of five", FIVE)]) + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

CEILING_NOTE = r" KS, MMD and BBSD stop at the ceiling of Eq.~\eqref{eq:pscore}."
CEILING_TABLES = "rq3summary|rq3full|rq3counts|rq3online|rq3onlinefa|rq3lod|rq3domain|rq3selection|rq3loweredge|rq3shift|rq3robust"


def note_ceiling(text):
    """Until the corrected tree is read, every table with a shift test says so in its caption."""
    if UNCAPPED:
        return text
    return re.sub(r"\}\n\\label\{tab:(" + CEILING_TABLES + r")\}", lambda m: CEILING_NOTE.replace("\\", "\\\\") + m.group(0), text)



(PAPER / "14_t_rq3_summary.tex").write_text(note_ceiling((PAPER / "14_t_rq3_summary.tex").read_text()))
# the tables that keep the pooled tail map are named once, in READING of paper_table_style.py
(PAPER / "15_rq3_tables.tex").write_text(note_ceiling("\n".join(out) + "\n"))
print(f"wrote 14_t_rq3_summary.tex and 15_rq3_tables.tex ({len(BENCH)} benchmarks, variants {[n for _, n in have]})")
