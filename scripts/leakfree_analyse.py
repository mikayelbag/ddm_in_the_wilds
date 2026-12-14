"""Tables and figure of the leak-free RQ3 run (scripts/leakfree.py).

    python scripts/leakfree_analyse.py [run]        # run: t100 (default) or smoke

Reads results/leakfree_dec06/<run>/<benchmark>/{results.csv, per_stream.npz} and, for the in-sample comparison, the
seed-0 runs with the same window pairs: results/batch_claim/full/<benchmark>/arrange/intact (error, c2st, c2stfg, px, uw,
ks, ks_uw, ks_pre) and notebooks/results/framing_dec04/<benchmark>/labelfree{,_random} (uw_lf50, uw_lr50).
Writes to results/leakfree_dec06/<run>/:
  summary.csv      benchmark x monitor: strict recall (pooled over the budgets 2000, 5000, 10000), false alarms per 1000,
                   strict cells over budget (achieved samples per false alarm below the target), changes scored
  by_target.csv    every budget
  paired.csv       paired stream-bootstrap differences in strict recall and false alarms, per benchmark and the mean over
                   benchmarks (2000 draws; streams resampled within each benchmark)
  insample.csv     the same monitors in sample (same window pairs, seed 0), all changes
and the LaTeX for the paper, into PAPER_DIR (default ../writing/paper_jiis): leakfree_tables.tex (Online Resource) and leakfree_main.tex (Table 3
body), and Fig5.pdf.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUN = sys.argv[1] if len(sys.argv) > 1 else "t100"
LF = ROOT / "results" / "leakfree_dec06" / RUN
PAPER = Path(os.environ.get("PAPER_DIR", ROOT.parent / "writing" / "paper_jiis"))
PAPER.mkdir(parents=True, exist_ok=True)
STRICT = (2000, 5000, 10000)
TARGETS = (250, 500, 1000, 2000, 5000, 10000)
BENCH = ["camelyon17", "rxrx1", "terra", "civil", "iwildcam", "fmow"]
NAME = {"camelyon17": "Camelyon17", "rxrx1": "RxRx1", "terra": "Terra Inc.", "civil": "CivilCom.", "iwildcam": "iWildCam",
        "fmow": "fMoW"}
MON = {"error": "error bit", "c2st": "C2ST", "c2stfg": "C2ST-G", "px": "CF", "ks": "KS", "pre": "PRE", "uw": "UW",
       "uw_lf50": "UW, label-free", "ks_pre": "KS on PRE", "ks_uw": "whitened KS", "sw": "SW", "sw_r": "SW-R", "fc": "FC",
       "uw_lr50": "UW, random chunks"}
ORDER = ["error", "c2st", "c2stfg", "ks", "px", "pre", "ks_pre", "uw", "ks_uw", "uw_lf50", "sw", "sw_r", "fc"]
PAIRS = [("uw", "error"), ("uw", "c2st"), ("uw", "c2stfg"), ("uw", "ks"), ("uw", "px"), ("uw", "pre"), ("ks_uw", "ks_pre"),
         ("ks_uw", "ks"), ("uw_lf50", "uw"), ("uw_lf50", "pre"), ("sw", "sw_r"), ("sw", "pre"), ("sw", "uw"), ("fc", "uw"),
         ("px", "c2stfg"), ("fc", "error"), ("fc", "c2stfg"), ("fc", "ks"), ("fc", "px"), ("fc", "pre"), ("fc", "ks_uw"),
         ("uw_lf50", "sw_r"), ("ks_uw", "error"), ("ks_uw", "c2stfg"), ("ks_uw", "px"), ("pre", "px"), ("ks_pre", "ks")]
DRAWS = 2000


def load_lf():
    """{benchmark: {(channel, target): (orders, 4) changes, caught, fa, exposed}}"""
    out = {}
    for b in BENCH:
        p = LF / b / "per_stream.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            out[b] = {(n.rsplit("|", 1)[0], int(n.rsplit("|", 1)[1])): z[n] for n in z.files}
    return out


def load_insample():
    out = {}
    for b in BENCH:
        c = {}
        paths = [ROOT / "results" / "batch_claim" / "full" / b / "arrange" / "intact",
                 ROOT / "notebooks" / "results" / "framing_dec04" / b / "labelfree",
                 ROOT / "notebooks" / "results" / "framing_dec04" / b / "labelfree_random"]
        for p in paths:
            if not (p / "per_stream.npz").exists():
                continue
            with np.load(p / "per_stream.npz") as z:
                for n in z.files:
                    _, ch, det, t = n.split("|")
                    if det == "ANY" and ch not in c:
                        a = z[n]
                        c.setdefault((ch, int(t)), a[:, [1, 2, 6, 7]].astype(float))
        if c:
            out[b] = c
    return out


def strict(cells, ch, idx=None):
    """Pooled strict recall and false alarms per 1000 (idx: bootstrap rows of streams, (draws, n))."""
    ks = [(ch, t) for t in STRICT]
    if not all(k in cells for k in ks):
        return None
    if idx is None:
        tot = sum(cells[k].sum(0) for k in ks)
        return tot[1] / tot[0], 1000 * tot[2] / tot[3] / 1  # fa pooled over the three budgets' streams
    tot = sum(cells[k][idx].sum(1) for k in ks)          # (draws, 4)
    return tot[:, 1] / tot[:, 0], 1000 * tot[:, 2] / tot[:, 3]


MATCH = (0.2, 0.5, 1.0)                 # false alarms per 1000 at which recall is read off the operating curve


def curve(cells, ch, idx=None):
    """(fa, recall) at the six budgets, per bootstrap draw if idx: arrays (draws, 6) or (6,)."""
    ks = [(ch, t) for t in TARGETS]
    if not all(k in cells for k in ks):
        return None
    if idx is None:
        tot = np.array([cells[k].sum(0) for k in ks])                # (6, 4)
        return 1000 * tot[:, 2] / tot[:, 3], tot[:, 1] / tot[:, 0]
    tot = np.stack([cells[k][idx].sum(1) for k in ks], 1)            # (draws, 6, 4)
    return 1000 * tot[..., 2] / tot[..., 3], tot[..., 1] / tot[..., 0]


def at_fa(fa, rec, level):
    """Recall at a realised false-alarm rate: the six budgets' (fa, recall) points and (0, 0), recall made non-decreasing
    in fa (a noisier operating point is never credited with less than a quieter one), linear between points, flat past
    the noisiest point."""
    order = np.argsort(fa)
    x = np.r_[0.0, fa[order]]
    y = np.maximum.accumulate(np.r_[0.0, rec[order]])
    return float(np.interp(level, x, y))


def matched(cells, ch, level, idx=None):
    c = curve(cells, ch, idx)
    if c is None:
        return None
    if idx is None:
        return at_fa(c[0], c[1], level)
    return np.array([at_fa(f, r, level) for f, r in zip(c[0], c[1])])


def summarise(data, label):
    rows = []
    for b, cells in data.items():
        for ch in ORDER + ["uw_lr50"]:
            s = strict(cells, ch)
            if s is None:
                continue
            over = 0
            for t in STRICT:
                x = cells[(ch, t)].sum(0)
                if x[2] > 0 and x[3] / x[2] < t:
                    over += 1
            rows.append({"benchmark": NAME[b], "key": b, "monitor": MON[ch], "channel": ch, "setting": label,
                         "strict recall": s[0], "fa per 1000": s[1], "strict cells over budget": over,
                         "changes": int(cells[(ch, STRICT[0])][:, 0].sum()),
                         **{f"recall at fa {m}": matched(cells, ch, m) for m in MATCH}})
    return pd.DataFrame(rows)


def by_target(data):
    rows = []
    for b, cells in data.items():
        for (ch, t), x in cells.items():
            tot = x.sum(0)
            rows.append({"benchmark": NAME[b], "monitor": MON.get(ch, ch), "channel": ch, "budget": t,
                         "changes": int(tot[0]), "recall": tot[1] / max(tot[0], 1), "fa per 1000": 1000 * tot[2] / tot[3],
                         "samples per false alarm / budget": (tot[3] / tot[2]) / t if tot[2] else np.inf})
    return pd.DataFrame(rows)


def paired(data):
    rng = np.random.default_rng(0)
    rows, means = [], {}
    for b, cells in data.items():
        n = len(next(iter(cells.values())))
        idx = rng.integers(0, n, (DRAWS, n))
        for a, r in PAIRS:
            sa, sr = strict(cells, a), strict(cells, r)
            if sa is None or sr is None:
                continue
            ba, br = strict(cells, a, idx), strict(cells, r, idx)
            d, dfa = ba[0] - br[0], ba[1] - br[1]
            ma, mr = matched(cells, a, 0.5), matched(cells, r, 0.5)
            dm = matched(cells, a, 0.5, idx) - matched(cells, r, 0.5, idx)
            rows.append({"benchmark": NAME[b], "monitor": MON[a], "reference": MON[r], "recall diff": sa[0] - sr[0],
                         "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "fa diff": sa[1] - sr[1],
                         "fa lo": np.percentile(dfa, 2.5), "fa hi": np.percentile(dfa, 97.5),
                         "matched diff": ma - mr, "m lo": np.percentile(dm, 2.5), "m hi": np.percentile(dm, 97.5)})
            means.setdefault((a, r), []).append((sa[0] - sr[0], d, sa[1] - sr[1], dfa, ma - mr, dm))
    for (a, r), xs in means.items():
        d = np.mean([x[1] for x in xs], 0)
        dfa = np.mean([x[3] for x in xs], 0)
        rows.append({"benchmark": f"mean of {len(xs)}", "monitor": MON[a], "reference": MON[r],
                     "recall diff": np.mean([x[0] for x in xs]), "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                     "fa diff": np.mean([x[2] for x in xs]), "fa lo": np.percentile(dfa, 2.5), "fa hi": np.percentile(dfa, 97.5),
                     "matched diff": np.mean([x[4] for x in xs]), "m lo": np.percentile(np.mean([x[5] for x in xs], 0), 2.5),
                     "m hi": np.percentile(np.mean([x[5] for x in xs], 0), 97.5)})
    return pd.DataFrame(rows)


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.2f}"


def latex_summary(s, label, caption, with_fa=True):
    benches = [NAME[b] for b in BENCH if NAME[b] in set(s["benchmark"])]
    chans = [c for c in ORDER if c in set(s["channel"])]
    lines = ["\\begin{table}[h]", "\\centering\\footnotesize", f"\\caption{{{caption}}}\\label{{{label}}}",
             "\\begin{tabular}{@{}l" + "c" * (len(benches) + 1) + "@{}}", "\\toprule",
             "monitor & " + " & ".join(benches) + " & mean \\\\", "\\midrule"]
    for ch in chans:
        cells = []
        r = s[s["channel"] == ch].set_index("benchmark")
        for b in benches:
            if b in r.index:
                x = r.loc[b]
                cells.append(f3(x["strict recall"]) + (f" ({f3(x['fa per 1000'])})" if with_fa else ""))
            else:
                cells.append("--")
        m = r.reindex(benches)
        mean = m["strict recall"].mean() if m["strict recall"].notna().all() else np.nan
        mfa = m["fa per 1000"].mean() if m["fa per 1000"].notna().all() else np.nan
        cells.append(f3(mean) + (f" ({f3(mfa)})" if with_fa else ""))
        lines.append(MON[ch] + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def latex_paired(p):
    head = "monitor & reference & benchmark & strict recall & false alarms & recall at 0.5 \\\\"
    lines = ["{\\footnotesize", "\\begin{longtable}{@{}lllccc@{}}",
             "\\caption{Leak-free paired differences in strict recall and false alarms per 1\\,000 samples, monitor minus "
             "reference, with 95\\% stream-bootstrap intervals (2\\,000 draws), and in recall at a realised rate of 0.5 false "
             "alarms per 1\\,000 samples read off each monitor's operating curve. Mean: over the benchmarks where both run}"
             "\\label{tab:lfpaired}\\\\",
             "\\toprule", head, "\\midrule", "\\endfirsthead",
             "\\toprule", head, "\\midrule", "\\endhead",
             "\\bottomrule", "\\endlastfoot"]
    for _, r in p.iterrows():
        lines.append(f"{r['monitor']} & {r['reference']} & {r['benchmark']} & {r['recall diff']:+.3f} [{r['lo']:+.3f}, "
                     f"{r['hi']:+.3f}] & {r['fa diff']:+.3f} [{r['fa lo']:+.3f}, {r['fa hi']:+.3f}] & {r['matched diff']:+.3f} "
                     f"[{r['m lo']:+.3f}, {r['m hi']:+.3f}] \\\\")
    lines += ["\\end{longtable}}"]
    return "\n".join(lines)


def latex_targets(t):
    out = []
    for b in [NAME[x] for x in BENCH]:
        sub = t[t["benchmark"] == b]
        if sub.empty:
            continue
        chans = [c for c in ORDER if c in set(sub["channel"])]
        lines = ["\\begin{table}[h]", "\\centering\\footnotesize",
                 f"\\caption{{Leak-free recall (false alarms per 1\\,000 samples) at every budget, {b}, detector ANY, seed "
                 f"0, window pairs with $T = 100$}}\\label{{tab:lfbudget:{b.split()[0].lower().rstrip('.')}}}",
                 "\\begin{tabular}{@{}l" + "c" * len(TARGETS) + "@{}}", "\\toprule",
                 "monitor & " + " & ".join(f"{x:,}".replace(",", "\\,") for x in TARGETS) + " \\\\", "\\midrule"]
        for ch in chans:
            r = sub[sub["channel"] == ch].set_index("budget")
            cells = [f"{f3(r.loc[x, 'recall'])} ({f3(r.loc[x, 'fa per 1000'])})" if x in r.index else "--" for x in TARGETS]
            lines.append(MON[ch] + " & " + " & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        out.append("\n".join(lines))
    return "\n\n".join(out)


def figure(s):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from figstyle import PAPER_WIDTH, panel_letter, plt, use_paper
    use_paper()
    chans = [c for c in ORDER if c in set(s["channel"])]
    benches = [NAME[b] for b in BENCH if NAME[b] in set(s["benchmark"])]
    marks = ["o", "s", "^", "D", "v", "P"]
    panels = (("strict recall", "share of changes caught,\nstrict budgets", (0, 1)),
              ("fa per 1000", "false alarms per 1 000\nsamples, strict budgets", None),
              ("recall at fa 0.5", "share caught at 0.5 false\nalarms per 1 000 samples", (0, 1)))
    fig, axes = plt.subplots(1, 3, figsize=(PAPER_WIDTH, 3.2), sharey=True)
    y = np.arange(len(chans))[::-1]
    for ax, (col, xlab, lim), tag in zip(axes, panels, "abc"):
        for i, ch in enumerate(chans):
            r = s[s["channel"] == ch].set_index("benchmark").reindex(benches)
            ax.barh(y[i], r[col].mean(), color="#3b6ea8" if ch in ("uw", "ks_uw", "uw_lf50", "sw", "fc") else "#a7b1bc",
                    height=0.62, edgecolor="white", linewidth=1.5)
            for j, b in enumerate(benches):
                if not pd.isna(r.loc[b, col]):
                    ax.plot(r.loc[b, col], y[i], marks[j], ms=3.4, mfc="white", mec="#222222", mew=0.7,
                            label=b if i == 0 else None)
        ax.set_xlabel(xlab)
        ax.grid(axis="x", color="#e2e2e2", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if lim:
            ax.set_xlim(*lim)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
        else:
            ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "", "0.4", "", "0.8"])
        panel_letter(ax, tag, x=0.0, y=1.01)
        ax.texts[-1].set_ha("left")
    axes[1].axvline(1000 * np.mean([1 / t for t in STRICT]), color="#444444", ls="--", lw=0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([MON[c] for c in chans])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.8)
    fig.savefig(PAPER / "Fig5.pdf")
    fig.savefig(LF / "Fig5.png", dpi=150)


def shuffle_gain(lf):
    """Leak-free strict recall, intact against shuffled within each domain (t100_shuffled), paired by stream."""
    sh_dir = LF.parent / f"{RUN}_shuffled"
    rng = np.random.default_rng(1)
    rows = []
    for b, cells in lf.items():
        p = sh_dir / b / "per_stream.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            sh = {(n.rsplit("|", 1)[0], int(n.rsplit("|", 1)[1])): z[n] for n in z.files}
        n = len(next(iter(cells.values())))
        idx = rng.integers(0, n, (DRAWS, n))
        for ch in ORDER:
            a, c = strict(cells, ch), strict(sh, ch)
            if a is None or c is None:
                continue
            d = strict(sh, ch, idx)[0] - strict(cells, ch, idx)[0]
            rows.append({"benchmark": NAME[b], "monitor": MON[ch], "channel": ch, "intact": a[0], "shuffled": c[0],
                         "gain": c[0] - a[0], "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                         "fa intact": a[1], "fa shuffled": c[1],
                         "matched intact": matched(cells, ch, 0.5), "matched shuffled": matched(sh, ch, 0.5)})
    return pd.DataFrame(rows)


def latex_shuffle(g):
    lines = ["\\begin{table}[h]", "\\centering\\footnotesize",
             "\\caption{Leak-free strict recall on the recorded (intact) streams and on the same streams shuffled within "
             "each domain, with the paired gain and its 95\\% stream-bootstrap interval; false alarms per 1\\,000 samples "
             "in parentheses}\\label{tab:lfshuffle}",
             "\\begin{tabular}{@{}llccc@{}}", "\\toprule", "benchmark & monitor & intact & shuffled & gain \\\\", "\\midrule"]
    for _, r in g.iterrows():
        lines.append(f"{r['benchmark']} & {r['monitor']} & {f3(r['intact'])} ({f3(r['fa intact'])}) & {f3(r['shuffled'])} "
                     f"({f3(r['fa shuffled'])}) & {r['gain']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def main():
    lf = load_lf()
    assert lf, f"no finished benchmark in {LF}"
    s = summarise(lf, "leak-free")
    s.to_csv(LF / "summary.csv", index=False)
    t = by_target(lf)
    t.to_csv(LF / "by_target.csv", index=False)
    p = paired(lf)
    p.to_csv(LF / "paired.csv", index=False)
    ins = summarise(load_insample(), "in sample")
    ins.to_csv(LF / "insample.csv", index=False)
    print(f"benchmarks done: {sorted(lf)}")
    piv = s.pivot_table(index="monitor", columns="benchmark", values="strict recall")
    piv["mean"] = piv.mean(1)
    print(piv.round(3).sort_values("mean").to_string())
    print(s.groupby("monitor")[["fa per 1000", "strict cells over budget"]].mean().round(3).to_string())
    print(p[p["benchmark"].str.startswith("mean")].round(3).to_string())
    if RUN != "t100":
        return
    both = s.merge(ins, on=["benchmark", "channel"], suffixes=("", " in sample"))
    both.to_csv(LF / "leak_vs_insample.csv", index=False)
    main_tab = latex_summary(s, "tab:leakfree", "x")
    body = main_tab.split("\\begin{tabular}")[1].split("\\end{tabular}")[0]
    (PAPER / "leakfree_main.tex").write_text("\\begin{tabular}" + body + "\\end{tabular}\n")
    esm = [latex_summary(s, "tab:lfsummary", "Leak-free strict recall (false alarms per 1\\,000 samples) by benchmark, "
                         "detector ANY, seed 0, window pairs with $T = 100$, budgets of one false alarm per 2\\,000, "
                         "5\\,000 and 10\\,000 samples pooled. Terra Incognita: 36 of 72 changes"),
           latex_paired(p),
           latex_summary(ins, "tab:lfinsample", "In sample, for comparison: strict recall (false alarms per 1\\,000 "
                         "samples) of the same monitors with the same window pairs and seed, selection on other orders of "
                         "the same domains and the pool fitted on all its domains; every change scored"),
           latex_targets(t)]
    for m in reversed(MATCH):
        sm = s.copy()
        sm["strict recall"] = sm[f"recall at fa {m}"]
        esm.insert(1, latex_summary(sm, f"tab:lfmatched{str(m).replace('.', '')}",
                                    f"Leak-free recall at a realised rate of {m} false alarms per 1\\,000 samples, read off "
                                    "each monitor's operating curve over the six budgets (Section~\\ref{sec:scoring}), by "
                                    "benchmark, detector ANY, seed 0, window pairs with $T = 100$", with_fa=False))
    g = shuffle_gain(lf)
    if len(g):
        g.to_csv(LF / "shuffle_gain.csv", index=False)
        print(g.round(3).to_string())
        esm.insert(2, latex_shuffle(g))
    (PAPER / "leakfree_tables.tex").write_text("\n\n".join(esm) + "\n")
    figure(s)
    print("wrote tables and Fig4")


if __name__ == "__main__":
    main()
