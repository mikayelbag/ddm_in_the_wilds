"""The batch-claim table (E1 and E3) and figure (E2), from results/batch_claim/<run>/ (scripts/batch_claim.py analyse).

    BC_RUN=full python scripts/paper_batch_claim.py

Writes <out>/26_t_batch_claim.tex, one table in the generators' form (caption "title || notes", label, tabular), for
paper_table_order.py: add "26_t_batch_claim" to its SOURCES and "tab:batchclaim" to a list there, and copy or point the
file into the paper's folder. <out> is results/batch_claim/<run>/paper/ unless BC_TEX_DIR names another folder; the
paper's folder is never written by default. The figure goes to figures/batch_claim/<run>/paper_dose.pdf (and .png).
The numbers behind both are written as CSV next to the table. BC_SEED (default 0) picks the seed of the table; the
figure shows that seed and, where the run holds other seeds, their range as a band.

Table, upper panel (E1): strict recall of each channel, detector ANY, on intact streams and on the same streams shuffled
within each domain, and the paired gain with its 95% stream-bootstrap interval. Lower panel (E3): UW and KS with
PRE's blocks merged into super-batches, real against random super-batches of the same sizes (mean of the draws), the
paired difference with its interval.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from paper_table_style import DASH, BENCH, short

ROOT = Path(__file__).resolve().parents[1]
RUN = os.environ.get("BC_RUN", "full")
BASE = ROOT / "results" / "batch_claim" / RUN
OUT = Path(os.environ.get("BC_TEX_DIR", BASE / "paper"))
FIG = ROOT / "figures" / "batch_claim" / RUN
SEED = int(os.environ.get("BC_SEED", 0))
CHANNELS = ["uw", "ks_uw", "px", "c2stfg", "c2st", "ks", "ks_pre", "error"]
LABEL = {"error": "error bit", "c2st": "C2ST", "c2stfg": "C2ST-G", "ks": "KS", "uw": "UW", "px": "CF",
         "ks_uw": "whitened KS", "ks_pre": "KS, PRE"}
COLOUR = {"error": "#2a78d6", "c2st": "#eb6834", "c2stfg": "#a13d12", "ks": "#c0399a", "uw": "#2e8b57", "px": "#7b52ab",
          "ks_uw": "#1b1b1b", "ks_pre": "#9a9a9a"}


def read(name):
    """all_<name> of the run (several roots) or <name> of a single-root run, with run, seed and backbone columns."""
    path = BASE / f"all_{name}"
    if path.exists():
        frame = pd.read_csv(path)
    else:
        frame = pd.read_csv(BASE / name)
        frame.insert(0, "run", ".")
        frame.insert(1, "seed", SEED)
        frame.insert(2, "backbone", "rn50")
    return frame


def f3(v):
    return DASH if pd.isna(v) else f"{v:.3f}"


def fdiff(v, lo, hi):
    return DASH if pd.isna(v) else f"{v:+.3f} [{lo:+.2f}, {hi:+.2f}]"


def table(caption, label, colspec, header, rows):
    out = ["\\begin{table}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule"]
    return "\n".join(out + rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def pairs_note():
    """The window pairs of the run, from its manifests."""
    import json
    grids = set()
    for m in BASE.rglob("manifest.json"):
        meta = json.loads(m.read_text())
        for pairs in meta.get("grid", {}).values():
            grids.add(", ".join(f"({r}, {t})" for r, t in pairs))
    return "; ".join(sorted(grids)) if grids else DASH


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    strict = read("e1_strict.csv")
    strict = strict[(strict.seed == SEED) & (strict.backbone == "rn50") & (strict.detector == "ANY")]
    con = read("e1_contrasts.csv")
    con = con[(con.seed == SEED) & (con.backbone == "rn50") & (con.detector == "ANY")]
    benches = [b for b in BENCH if b in set(strict.benchmark)]
    chans = [c for c in CHANNELS if c in set(strict.channel)]
    rows, frame = [], []
    for b in benches:
        rows.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{b}}}}} \\\\")
        for ch in chans:
            get = lambda arr: strict[(strict.benchmark == b) & (strict.channel == ch) & (strict.arrangement == arr)]
            i, s = get("intact"), get("shuffled")
            g = con[(con.benchmark == b) & (con.channel == ch) & (con.contrast == "shuffled - intact")]
            iv = i.recall.iloc[0] if len(i) else np.nan
            sv = s.recall.iloc[0] if len(s) else np.nan
            gv = g.iloc[0] if len(g) else None
            rows.append(f"\\quad {LABEL[ch]} & {f3(iv)} & {f3(sv)} & "
                        + (fdiff(gv['diff'], gv['diff lo'], gv['diff hi']) if gv is not None else DASH) + " \\\\")
            frame.append({"benchmark": b, "channel": ch, "intact": iv, "shuffled": sv,
                          "gain": gv["diff"] if gv is not None else np.nan,
                          "gain lo": gv["diff lo"] if gv is not None else np.nan,
                          "gain hi": gv["diff hi"] if gv is not None else np.nan})
    e3_files = sorted(BASE.glob("all_e3_contrasts_B*.csv")) or sorted(BASE.glob("e3_contrasts_B*.csv"))
    e3 = pd.concat([read(f.name.replace("all_", "")) for f in e3_files], ignore_index=True) if e3_files else pd.DataFrame()
    if len(e3):
        e3 = e3[(e3.seed == SEED) & (e3.backbone == "rn50")]
        rows += ["\\midrule", "super-batches & real & random & real minus random \\\\", "\\midrule"]
        for b in [x for x in BENCH if x in set(e3.benchmark)]:
            for test, name in (("uw", "UW"), ("ks", "KS")):
                r = e3[(e3.benchmark == b) & (e3.test == test)]
                if not len(r):
                    continue
                r = r.iloc[0]
                rows.append(f"{short(b)}, {name} & {f3(r['real'])} & {f3(r['random mean'])} & "
                            f"{fdiff(r['diff'], r['diff lo'], r['diff hi'])} \\\\")
        e3.to_csv(OUT / "batchclaim_e3.csv", index=False)
    tex = table(
        "Inner batches removed: strict recall on intact streams and on the same streams shuffled within each domain, "
        "detector ANY, seed 0; and the whitening from real against random super-batches || Strict: the three strict "
        "budgets pooled. Each arrangement is calibrated to the budget on its own tuning folds. Gain: shuffled minus "
        "intact on the same streams, 95\\% stream-bootstrap interval. Super-batches: PRE's blocks of a domain merged in "
        "acquisition order, about 22 in all; random: rows dealt to super-batches of the same sizes, mean of the draws, "
        f"at equal rank, UW and KS on PRE's features whitened by each. Window pairs: {pairs_note()}.",
        "tab:batchclaim", "l c c c",
        "channel & intact & shuffled & gain \\\\", rows)
    (OUT / "26_t_batch_claim.tex").write_text("% Generated by ddm_in_the_wilds/scripts/paper_batch_claim.py -- do not edit.\n" + tex)
    pd.DataFrame(frame).to_csv(OUT / "batchclaim_e1.csv", index=False)
    print(f"wrote {OUT / '26_t_batch_claim.tex'}")
    dose_figure()


def dose_figure():
    path = BASE / "all_e2_dose.csv"
    if not path.exists() and not (BASE / "e2_dose.csv").exists():
        print("no e2_dose.csv: no figure")
        return
    from figstyle import plt, tidy, use_serif
    use_serif(base=7)
    dose = read("e2_dose.csv")
    dose = dose[dose.backbone == "rn50"]
    benches = [b for b in BENCH if b in set(dose.benchmark)]
    fig, axes = plt.subplots(1, len(benches), figsize=(1.15 * len(benches) + 0.6, 2.2), sharey=True, squeeze=False)
    for ax, b in zip(axes[0], benches):
        for ch in [c for c in CHANNELS if c in set(dose.channel)]:
            d = dose[(dose.benchmark == b) & (dose.channel == ch)]
            main = d[d.seed == SEED].sort_values("shuffled share")
            if not len(main):
                continue
            ax.plot(main["shuffled share"], main.recall, color=COLOUR[ch], lw=1.6 if ch == "uw" else 1.0, marker="o",
                    ms=2.2, label=LABEL[ch])
            if d.seed.nunique() > 1:
                band = d.groupby("shuffled share").recall.agg(["min", "max"]).reset_index()
                ax.fill_between(band["shuffled share"], band["min"], band["max"], color=COLOUR[ch], alpha=0.12, lw=0)
        ax.set_title(short(b))
        ax.set_xticks([0, 0.5, 1])
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("share shuffled")
        tidy(ax)
    axes[0][0].set_ylabel("strict recall")
    handles, labels = axes[0][0].get_legend_handles_labels()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.3, rect=(0, 0.17, 1, 1))
    fig.legend(handles, labels, frameon=False, fontsize=6, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0))
    fig.savefig(FIG / "paper_dose.pdf", bbox_inches="tight")
    fig.savefig(FIG / "paper_dose.png", dpi=200, bbox_inches="tight")
    dose.to_csv(OUT / "batchclaim_dose.csv", index=False)
    print(f"wrote {FIG / 'paper_dose.pdf'}")


if __name__ == "__main__":
    main()
