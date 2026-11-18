"""The batch-claim table (E1 and E3) and figure (E2), from results/batch_claim/<run>/ (scripts/batch_claim.py analyse).

    BC_RUN=full python scripts/paper_batch_claim.py

Writes <out>/26_t_batch_claim.tex, one table in the generators' form (caption "title || notes", label, tabular), for
paper_table_order.py: add "26_t_batch_claim" to its SOURCES and "tab:batchclaim" to a list there, and copy or point the
file into the paper's folder. <out> is results/batch_claim/<run>/paper/ unless BC_TEX_DIR names another folder; the
paper's folder is never written by default. The figure goes to figures/batch_claim/<run>/paper_dose.pdf (and .png).
The numbers behind both are written as CSV next to the table. BC_SEED (default 0) picks the seed of the table; the
figure shows that seed and, where the run holds other seeds, their range as a band.

Table, one panel per part, channels as rows and benchmarks as columns. E1: strict recall of each channel, detector ANY,
on intact streams and on the same streams shuffled within each domain; then the paired gain with its 95% stream-bootstrap
interval. E3, only when the run holds it for every benchmark: UW and KS with PRE's blocks merged into super-batches,
real minus random super-batches of the same sizes (mean of the draws), paired, with its interval. E4, on Camelyon17
(the one benchmark whose blocks are longer than every window): each channel's false alarms against slide changes, the
ratio of their share in a zone to the share of quiet positions in it, pooled over the strict budgets and at 1/2000 with
its interval over blocks.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from paper_table_style import DASH, BENCH, short

ROOT = Path(__file__).resolve().parents[1]
PRETTY = {"camelyon17": "Camelyon17", "rxrx1": "RxRx1", "terra": "Terra Incognita", "civil": "CivilComments",
          "iwildcam": "iWildCam", "fmow": "fMoW"}
RUN = os.environ.get("BC_RUN", "full")
BASE = ROOT / "results" / "batch_claim" / RUN
OUT = Path(os.environ.get("BC_TEX_DIR", BASE / "paper"))
FIG = ROOT / "figures" / "batch_claim" / RUN
SEED = int(os.environ.get("BC_SEED", 0))
CHANNELS = ["uw", "px", "ks_uw", "ks_pre", "c2stfg", "c2st", "ks", "error"]
E4_BENCH = "Camelyon17"   # the one benchmark whose blocks (slides) are longer than every window
LABEL = {"error": "error bit", "c2st": "C2ST", "c2stfg": "C2ST-G", "ks": "KS", "uw": "UW", "px": "CF",
         "ks_uw": "KS, whitened", "ks_pre": "KS, PRE"}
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
    """The window pairs of the run, from its manifests: their union, and the benchmarks whose grid lacks some."""
    import json
    grids = {}
    for m in BASE.rglob("manifest.json"):
        meta = json.loads(m.read_text())
        for k, pairs in meta.get("grid", {}).items():
            grids[k] = {tuple(p) for p in pairs}
    if not grids:
        return DASH
    union = sorted(set().union(*grids.values()), key=lambda p: (p[1], p[0]))
    text = ", ".join(f"({r}, {t})" for r, t in union)
    lack = sorted(k for k, g in grids.items() if g != set(union))
    if lack:
        text += "; " + ", ".join(PRETTY.get(k, k) for k in lack) + " " + ("lacks" if len(lack) == 1 else "lack") + " " + \
                ", ".join(f"({r}, {t})" for r, t in union if (r, t) not in set().union(*(grids[k] for k in lack)))
    return text


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    strict = read("e1_strict.csv")
    strict = strict[(strict.seed == SEED) & (strict.backbone == "rn50") & (strict.detector == "ANY")]
    con = read("e1_contrasts.csv")
    con = con[(con.seed == SEED) & (con.backbone == "rn50") & (con.detector == "ANY")]
    benches = [b for b in BENCH if b in set(strict.benchmark)]
    chans = [c for c in CHANNELS if c in set(strict.channel)]
    ncol = 1 + 2 * len(benches)
    groups = " & ".join(f"\\multicolumn{{2}}{{c}}{{{short(b)}}}" for b in benches)
    rules = "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(benches)))
    rows, frame = [], []
    for ch in chans:
        cells = []
        for b in benches:
            get = lambda arr: strict[(strict.benchmark == b) & (strict.channel == ch) & (strict.arrangement == arr)]
            i, s = get("intact"), get("shuffled")
            g = con[(con.benchmark == b) & (con.channel == ch) & (con.contrast == "shuffled - intact")]
            iv = i.recall.iloc[0] if len(i) else np.nan
            sv = s.recall.iloc[0] if len(s) else np.nan
            gv = g.iloc[0] if len(g) else None
            cells += [f3(iv), f3(sv)]
            frame.append({"benchmark": b, "channel": ch, "intact": iv, "shuffled": sv,
                          "gain": gv["diff"] if gv is not None else np.nan,
                          "gain lo": gv["diff lo"] if gv is not None else np.nan,
                          "gain hi": gv["diff hi"] if gv is not None else np.nan})
        rows.append(f"{LABEL[ch]} & " + " & ".join(cells) + " \\\\")
    e1 = pd.DataFrame(frame)
    rows += ["\\midrule", f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{gain from shuffling: shuffled minus intact, paired}}}} \\\\"]
    for ch in chans:
        cells = []
        for b in benches:
            r = e1[(e1.benchmark == b) & (e1.channel == ch)].iloc[0]
            cells.append(f"\\multicolumn{{2}}{{c}}{{{fdiff(r['gain'], r['gain lo'], r['gain hi'])}}}")
        rows.append(f"{LABEL[ch]} & " + " & ".join(cells) + " \\\\")
    rows += e3_rows(benches, ncol) + e4_rows(chans, ncol)
    tex = table(
        "Blocks removed: strict recall on intact streams and on the same streams shuffled within each domain, "
        f"detector ANY, seed {SEED}, every channel recomputed on each arrangement; and where the false alarms fall on "
        "Camelyon17 || Each arrangement is selected and calibrated afresh on its own tuning folds. "
        f"Window pairs: {pairs_note()}. False alarms: the distinct false alarms of each channel's pick on the intact "
        "held-out streams, away from domain changes, summed over the three strict budgets; ratio: their share in the zone "
        "over the share of quiet positions in it (1 is chance), pooled over the budgets, and at 2\\,000 with a "
        f"bootstrap interval over slides. Zones: a slide boundary inside the current window ({e4_share('T')} of quiet "
        f"positions), and one slide that the reference window does not hold filling at least half the current window "
        f"({e4_share('h>=0.5')}).",
        "tab:batchclaim", "l" + "cc" * len(benches),
        f" & {groups} \\\\\n{rules}\n" + " & intact & shuffled" * len(benches) + " \\\\", rows)
    (OUT / "26_t_batch_claim.tex").write_text("% Generated by ddm_in_the_wilds/scripts/paper_batch_claim.py -- do not edit.\n" + tex)
    e1.to_csv(OUT / "batchclaim_e1.csv", index=False)
    print(f"wrote {OUT / '26_t_batch_claim.tex'}")
    dose_figure()


def e3_rows(benches, ncol):
    """E3, real against random super-batches, only when the run holds it for every benchmark of E1."""
    e3_files = sorted(BASE.glob("all_e3_contrasts_B*.csv")) or sorted(BASE.glob("e3_contrasts_B*.csv"))
    e3 = pd.concat([read(f.name.replace("all_", "")) for f in e3_files], ignore_index=True) if e3_files else pd.DataFrame()
    if len(e3):
        e3 = e3[(e3.seed == SEED) & (e3.backbone == "rn50")]
    if not len(e3) or set(benches) - set(e3.benchmark):
        print("E3 not on every benchmark: left out of the table")
        return []
    rows = ["\\midrule", f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{whitening by real minus random super-batches, paired}}}} \\\\"]
    for test, name in (("uw", "UW"), ("ks", "KS")):
        cells = []
        for b in benches:
            r = e3[(e3.benchmark == b) & (e3.test == test)]
            cells.append(f"\\multicolumn{{2}}{{c}}{{{fdiff(r.iloc[0]['diff'], r.iloc[0]['diff lo'], r.iloc[0]['diff hi']) if len(r) else DASH}}}")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    e3.to_csv(OUT / "batchclaim_e3.csv", index=False)
    return rows


def e4_frame():
    e4 = read("e4_alarms.csv")
    e4 = e4[(e4.seed == SEED) & (e4.backbone == "rn50") & (e4.benchmark == E4_BENCH)].copy()
    e4["zone positions"] = e4["share of positions"] * e4["quiet positions"]
    return e4


def e4_share(zone):
    e4 = e4_frame()
    e4 = e4[e4.zone == zone]
    return f"{e4['zone positions'].sum() / e4['quiet positions'].sum():.1%}".replace("%", "\\%")


def e4_rows(chans, ncol):
    """E4 on Camelyon17: false alarms against slide changes, pooled over the strict budgets and at the loosest of them."""
    e4 = e4_frame()
    if not len(e4):
        return []
    rows = ["\\midrule", f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{E4_BENCH}, intact: false alarms at slide changes}}}} \\\\",
            " & \\multicolumn{2}{c}{false alarms} & \\multicolumn{2}{c}{ratio, boundary} & \\multicolumn{2}{c}{ratio, half}"
            " & \\multicolumn{2}{c}{half, at 2\\,000} & " + " & ".join([""] * (ncol - 9)) + " \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}"]
    frame = []
    for ch in chans:
        d = e4[e4.channel == ch]
        if not len(d):
            continue
        out = {"channel": ch}
        for zone in ("T", "h>=0.5"):
            z = d[d.zone == zone]
            out[f"ratio {zone}"] = (z["in zone"].sum() / z["distinct false alarms"].sum()) / (
                z["zone positions"].sum() / z["quiet positions"].sum())
        out["false alarms"] = int(d[d.zone == "T"]["distinct false alarms"].sum())
        one = d[(d.zone == "h>=0.5") & (d.target == 2000)].iloc[0]
        out.update({"ratio h 2000": one["ratio"], "lo": one["ratio lo"], "hi": one["ratio hi"]})
        frame.append(out)
        rows.append(f"{LABEL[ch]} & \\multicolumn{{2}}{{c}}{{{out['false alarms']}}} & "
                    f"\\multicolumn{{2}}{{c}}{{{out['ratio T']:.2f}}} & \\multicolumn{{2}}{{c}}{{{out['ratio h>=0.5']:.2f}}} & "
                    f"\\multicolumn{{2}}{{c}}{{{one['ratio']:.2f} [{one['ratio lo']:.2f}, {one['ratio hi']:.2f}]}} & "
                    + " & ".join([""] * (ncol - 9)) + " \\\\")
    pd.DataFrame(frame).to_csv(OUT / "batchclaim_e4.csv", index=False)
    return rows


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
