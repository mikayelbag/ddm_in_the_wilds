"""The three RQ1 figures for the paper, read from results/rq1/.

Figure 1: episode recall against the false-alarm budget (fixed budget), a cross for each budget a detector cannot reach;
          the paper's RQ1 figure (the fixed-recall costs are its tables tab:cheapest and, in the supplement, tab:iso).
Figure 2: what a fixed recall costs, as samples per false alarm (up = quieter) and
          mean delay in samples (down = faster).
Figure 3: the arrangement control, intact minus shuffled recall at every budget.

Both axes are arranged so that the better detector sits higher on recall and on
quietness, and lower on delay; the budget runs from loud on the left to strict on
the right.
"""
import numpy as np
import pandas as pd

from figstyle import INK, INK2, plt, tidy, use_serif
from paths import FIGURES, RESULTS

use_serif(base=7)

RQ1 = RESULTS / "rq1"
OUT = FIGURES / "rq1"

BENCHMARKS = ["Camelyon17", "RxRx1", "Terra Incognita", "CivilComments", "iWildCam"]
DETECTORS = ["DDM", "EDDM", "RDDM", "ADWIN", "KSWIN"]

# Fixed slot per detector. Pairwise OKLab distances: worst normal-vision 16.3,
# worst simulated-CVD 6.9 (deutan, EDDM vs RDDM), which is why every detector also
# carries its own marker and the DDM family its own dash pattern.
COLOUR = {
    "DDM": "#1baf7a",
    "EDDM": "#eda100",
    "RDDM": "#4a3aa7",
    "ADWIN": "#2a78d6",
    "KSWIN": "#e34948",
}
MARKER = {"DDM": "o", "EDDM": "s", "RDDM": "^", "ADWIN": "D", "KSWIN": "v"}
DASH = {"DDM": (3, 1.5), "EDDM": (1.2, 1.2), "RDDM": (4, 1.5, 1.2, 1.5),
        "ADWIN": (), "KSWIN": ()}

ARL0 = [250, 500, 1000, 2000, 5000, 10000]
FA_PER_1000 = [1000 / a for a in ARL0]          # 4, 2, 1, 0.5, 0.2, 0.1


def series(ax, x, y, det, filled=None, yerr=None):
    """One detector's curve: line, markers, optional thin error bars."""
    kw = dict(color=COLOUR[det], lw=1.3, zorder=3)
    if DASH[det]:
        kw["dashes"] = DASH[det]
    ax.plot(x, y, **kw)
    if yerr is not None:
        ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=COLOUR[det], elinewidth=0.6,
                    capsize=1.5, capthick=0.6, alpha=0.8, zorder=2)
    if filled is None:
        filled = np.ones(len(x), dtype=bool)
    filled = np.asarray(filled)
    x, y = np.asarray(x), np.asarray(y)
    ax.plot(x[filled], y[filled], MARKER[det], ms=4, color=COLOUR[det],
            mec="white", mew=0.5, zorder=4)
    ax.plot(x[~filled], y[~filled], MARKER[det], ms=4, mfc="white",
            mec=COLOUR[det], mew=0.9, zorder=4)


def legend(fig, y):
    """One legend row under the panels, so it never sits on data."""
    handles = [plt.Line2D([], [], color=COLOUR[d], marker=MARKER[d], ms=4, lw=1.3,
                          mec="white", mew=0.5,
                          **({"dashes": DASH[d]} if DASH[d] else {}))
               for d in DETECTORS]
    fig.legend(handles, DETECTORS, frameon=False, loc="lower center", ncol=5,
               bbox_to_anchor=(0.53, y), handlelength=2.6, columnspacing=1.8)


# ---------------------------------------------------------------- figure 1
def recall_vs_budget():
    df = pd.read_csv(RQ1 / "results.csv")
    df = df[(df.arm == "intact") & (df["mode"] == "budget")].rename(
        columns={"target": "arl0 target"})
    cells = pd.read_csv(RQ1 / "cells.csv")[["benchmark", "arl0 target", "complete"]]
    df = df.merge(cells, on=["benchmark", "arl0 target"], how="left")
    reach = pd.read_csv(RQ1 / "reachable.csv")
    reach = reach[(reach.arm == "intact") & (reach["mode"] == "budget")]
    fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(7.0, 2.55), sharey=True)
    for ax, bench in zip(axes, BENCHMARKS):
        for det in DETECTORS:
            # a cross on the baseline: the detector cannot be calibrated to that budget
            gone = reach[(reach.benchmark == bench) & (reach.detector == det) & (reach["folds reachable"] < 4)]
            if not gone.empty:
                nudge = 1.0 + 0.09 * (DETECTORS.index(det) - 2)   # crosses side by side
                ax.plot(nudge * 1000 / gone["target"].to_numpy(), np.zeros(len(gone)),
                        "x", ms=3.5, color=COLOUR[det], mew=1.0, zorder=4)
            sub = (df[(df.benchmark == bench) & (df.detector == det)]
                   .sort_values("arl0 target"))
            if sub.empty:
                continue
            x = 1000 / sub["arl0 target"].to_numpy()
            y = sub["episode recall"].to_numpy()
            err = np.vstack([y - sub["recall lo"], sub["recall hi"] - y])
            series(ax, x, y, det, filled=sub["complete"].fillna(False).to_numpy(dtype=bool), yerr=err)
        ax.set_xscale("log")
        ax.invert_xaxis()                      # loud on the left, strict on the right
        ax.set_xticks(FA_PER_1000)
        ax.set_xticklabels(["4", "2", "1", "0.5", "0.2", "0.1"])
        ax.set_xlim(5.2, 0.077)
        ax.set_ylim(-0.02, 1.04)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(bench, color=INK, pad=4)
        tidy(ax)
        ax.tick_params(axis="x", which="minor", bottom=False)
    axes[0].set_ylabel("share of domain changes caught\n(higher is better)")
    axes[1].set_xlabel("false alarms allowed per 1,000 samples\n"
                       "(lenient budget on the left, strict on the right)")
    legend(fig, 0.01)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.29, top=0.9, wspace=0.08)
    fig.savefig(OUT / "paper_recall_vs_budget.pdf")
    fig.savefig(OUT / "paper_recall_vs_budget.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fixed_recall():
    df = pd.read_csv(RQ1 / "iso_recall.csv")
    fig, axes = plt.subplots(2, len(BENCHMARKS), figsize=(7.0, 4.1), sharex=True)
    for col, bench in enumerate(BENCHMARKS):
        sub = df[df.benchmark == bench].sort_values("target recall")
        r = sub["target recall"].to_numpy()
        top, bot = axes[0, col], axes[1, col]
        for det in DETECTORS:
            fa = sub[f"{det} fa"].to_numpy(dtype=float)
            delay = sub[f"{det} delay"].to_numpy(dtype=float)
            ok = ~np.isnan(fa)
            if not ok.any():
                continue
            series(top, r[ok], 1000 / fa[ok], det)      # samples per false alarm
            series(bot, r[ok], delay[ok], det)
        top.set_yscale("log")
        top.set_title(bench, color=INK, pad=4)
        bot.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        for ax in (top, bot):
            tidy(ax)
        top.tick_params(axis="y", which="minor", left=False)
    ymax = max(ax.get_ylim()[1] for ax in axes[0])
    ymin = min(ax.get_ylim()[0] for ax in axes[0])
    for ax in axes[0]:
        ax.set_ylim(ymin, ymax)
        ax.set_yticks([100, 1000, 10000])
        ax.set_yticklabels(["100", "1,000", "10,000"])
    for ax in axes[1]:                        # delay scales with the window, so per panel
        ax.set_ylim(0, ax.get_ylim()[1])
    for ax in axes[0, 1:]:
        ax.tick_params(labelleft=False)
    axes[1, 1].set_xlabel("target share of domain changes caught")
    axes[0, 0].set_ylabel("samples per false alarm\n(higher is quieter)")
    axes[1, 0].set_ylabel("delay in samples\n(lower is faster)")
    legend(fig, 0.0)
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.15, top=0.95,
                        wspace=0.14, hspace=0.12)
    fig.savefig(OUT / "paper_fixed_recall.pdf")
    fig.savefig(OUT / "paper_fixed_recall.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def arrangements():
    """intact minus shuffled recall, each arrangement calibrated to its own budget."""
    df = pd.read_csv(RQ1 / "results.csv")
    df = df[df["mode"] == "budget"]
    wide = df.pivot_table(index=["benchmark", "detector", "target"], columns="arm",
                          values="episode recall").reset_index()
    wide["diff"] = wide["intact"] - wide["shuffled"]
    fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(7.0, 2.45), sharey=True)
    for ax, bench in zip(axes, BENCHMARKS):
        ax.axhline(0, color=INK2, lw=0.7, zorder=1)
        for det in DETECTORS:
            sub = wide[(wide.benchmark == bench) & (wide.detector == det)].dropna(
                subset=["diff"]).sort_values("target")
            if sub.empty:
                continue
            series(ax, 1000 / sub["target"].to_numpy(), sub["diff"].to_numpy(), det)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks(FA_PER_1000)
        ax.set_xticklabels(["4", "2", "1", "0.5", "0.2", "0.1"])
        ax.set_xlim(5.2, 0.077)
        ax.set_ylim(-0.45, 0.32)
        ax.set_yticks([-0.4, -0.2, 0, 0.2])
        ax.set_title(bench, color=INK, pad=4)
        tidy(ax)
        ax.tick_params(axis="x", which="minor", bottom=False)
    axes[0].set_ylabel("recall, intact minus shuffled\n(below zero: shuffled catches more)")
    axes[1].set_xlabel("false alarms allowed per 1,000 samples\n"
                       "(lenient budget on the left, strict on the right)")
    legend(fig, 0.01)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.30, top=0.9, wspace=0.08)
    fig.savefig(OUT / "paper_arrangements.pdf")
    fig.savefig(OUT / "paper_arrangements.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- figures 1+2 joined
def two_calibrations():
    """One figure for RQ1: fixed budget on top (recall against the budget), fixed recall
    below (what a target recall costs in false alarms, then in delay)."""
    df = pd.read_csv(RQ1 / "results.csv")
    df = df[(df.arm == "intact") & (df["mode"] == "budget")].rename(
        columns={"target": "arl0 target"})
    cells = pd.read_csv(RQ1 / "cells.csv")[["benchmark", "arl0 target", "complete"]]
    df = df.merge(cells, on=["benchmark", "arl0 target"], how="left")
    iso = pd.read_csv(RQ1 / "iso_recall.csv")
    reach = pd.read_csv(RQ1 / "reachable.csv")
    reach = reach[(reach.arm == "intact") & (reach["mode"] == "budget")]
    fig = plt.figure(figsize=(7.0, 6.0))
    gs = fig.add_gridspec(4, len(BENCHMARKS), height_ratios=[1, 0.22, 1, 1], hspace=0.22, wspace=0.28,
                          left=0.085, right=0.995, bottom=0.10, top=0.94)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(len(BENCHMARKS))] for r in (0, 2, 3)])
    for col, bench in enumerate(BENCHMARKS):
        top, mid, bot = axes[:, col]
        for det in DETECTORS:
            sub = (df[(df.benchmark == bench) & (df.detector == det)]
                   .sort_values("arl0 target"))
            if not sub.empty:
                x = 1000 / sub["arl0 target"].to_numpy()
                y = sub["episode recall"].to_numpy()
                err = np.vstack([y - sub["recall lo"], sub["recall hi"] - y])
                series(top, x, y, det,
                       filled=sub["complete"].fillna(False).to_numpy(dtype=bool), yerr=err)
            # a cross on the baseline: the detector cannot be calibrated to that budget
            gone = reach[(reach.benchmark == bench) & (reach.detector == det)
                         & (reach["folds reachable"] < 4)]
            if not gone.empty:
                nudge = 1.0 + 0.09 * (DETECTORS.index(det) - 2)   # crosses side by side
                top.plot(nudge * 1000 / gone["target"].to_numpy(), np.zeros(len(gone)),
                         "x", ms=3.5, color=COLOUR[det], mew=1.0, zorder=4)
            isub = iso[iso.benchmark == bench].sort_values("target recall")
            r = isub["target recall"].to_numpy()
            fa = isub[f"{det} fa"].to_numpy(dtype=float)
            delay = isub[f"{det} delay"].to_numpy(dtype=float)
            ok = ~np.isnan(fa)
            if ok.any():
                series(mid, r[ok], 1000 / fa[ok], det)
                series(bot, r[ok], delay[ok], det)
        top.set_xscale("log")
        top.invert_xaxis()
        top.set_xticks(FA_PER_1000)
        top.set_xticklabels(["4", "2", "1", "0.5", "0.2", "0.1"])
        top.set_xlim(5.2, 0.077)
        top.set_ylim(-0.02, 1.04)
        top.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        top.set_title(bench, color=INK, pad=4)
        top.tick_params(axis="x", which="minor", bottom=False)
        mid.set_yscale("log")
        mid.tick_params(axis="y", which="minor", left=False)
        mid.tick_params(labelbottom=False)
        bot.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        for ax in (mid, bot):
            ax.set_xlim(0.27, 0.83)
        for ax in (top, mid, bot):
            tidy(ax)
    ymax = max(ax.get_ylim()[1] for ax in axes[1])
    ymin = min(ax.get_ylim()[0] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(ymin, ymax)
        ax.set_yticks([100, 1000, 10000])
        ax.set_yticklabels(["100", "1,000", "10,000"])
    for ax in axes[2]:
        ax.set_ylim(0, ax.get_ylim()[1])
    for ax in axes[0, 1:]:
        ax.tick_params(labelleft=False)
    for ax in axes[1, 1:]:
        ax.tick_params(labelleft=False)
    axes[0, 1].set_xlabel("false alarms allowed per 1,000 samples (lenient on the left, strict on the right)")
    axes[2, 1].set_xlabel("target share of domain changes caught")
    axes[0, 0].set_ylabel("share of changes caught\n(higher is better)")
    axes[1, 0].set_ylabel("samples per false alarm\n(higher is quieter)")
    axes[2, 0].set_ylabel("delay in samples\n(lower is faster)")
    # row labels for the two calibrations
    y_top = axes[0, 0].get_position().y1
    y_mid = axes[1, 0].get_position().y1
    fig.text(0.54, y_top + 0.035, "held to a false-alarm budget", ha="center", va="bottom",
             color=INK2, fontsize=7.5, style="italic")
    fig.text(0.54, y_mid + 0.012, "held to a recall", ha="center", va="bottom",
             color=INK2, fontsize=7.5, style="italic")
    legend(fig, 0.0)
    fig.savefig(OUT / "paper_two_calibrations.pdf")
    fig.savefig(OUT / "paper_two_calibrations.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    recall_vs_budget()
    fixed_recall()
    arrangements()
    two_calibrations()
    print("wrote", OUT / "paper_recall_vs_budget.pdf", OUT / "paper_fixed_recall.pdf",
          "and", OUT / "paper_arrangements.pdf")
