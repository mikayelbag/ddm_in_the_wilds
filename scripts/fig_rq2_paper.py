"""The two RQ2 figures for the paper, read from results/rq2/.

Figure 1: share of domain changes caught against the false-alarm budget, the error bit
          against the representation channel, every benchmark.
Figure 2: what a fixed recall costs on each channel, per detector and benchmark, as samples
          per false alarm (up = quieter).
Figure 3 (not in the paper): mean recall per detector on the paired budgets.

Both use RQ1's arrangement: higher is better, and the budget runs from lenient on the left
to strict on the right. Figure 1 draws the points where both channels have a number, and its
line is the paired mean over the detectors at that budget.
"""
import numpy as np
import pandas as pd

from figstyle import INK, INK2, PAPER_WIDTH, paper_dir, plt, tidy, use_paper, use_serif
from paths import FIGURES, RESULTS

use_serif(base=7)

RQ2 = RESULTS / "rq2"
OUT = FIGURES / "rq2"

BENCHMARKS = ["Camelyon17", "RxRx1", "Terra Incognita", "CivilComments", "iWildCam"]
DETECTORS = ["DDM", "EDDM", "RDDM", "ADWIN", "KSWIN"]
CHANNELS = ["error", "c2st"]
LABEL = {"error": "error bit", "c2st": "representation channel"}

# Two series, so two hues that read as opposite: pairwise OKLab distance 33.6 normal
# vision, 24.7 under simulated protanopia.
COLOUR = {"error": "#2a78d6", "c2st": "#eb6834"}
MARKER = {"error": "o", "c2st": "s"}
DASH = {"error": (3, 1.5), "c2st": ()}

ARL0 = [250, 500, 1000, 2000, 5000, 10000]
FA_PER_1000 = [1000 / a for a in ARL0]


def points(feed="held", value="episode recall"):
    """Every scored operating point of one feed, one row per benchmark, detector, budget."""
    df = pd.read_csv(RQ2 / "results.csv")
    df = df[(df.feed == feed) & (df["mode"] == "budget")]
    return df.pivot_table(index=["benchmark", "detector", "target"], columns="channel",
                          values=value).reset_index()


def legend(fig, y, ncol=2):
    handles = [plt.Line2D([], [], color=COLOUR[c], marker=MARKER[c], ms=4, lw=1.3,
                          mec="white", mew=0.5,
                          **({"dashes": DASH[c]} if DASH[c] else {}))
               for c in CHANNELS]
    fig.legend(handles, [LABEL[c] for c in CHANNELS], frameon=False, loc="lower center",
               ncol=ncol, bbox_to_anchor=(0.53, y), handlelength=2.6, columnspacing=2.2)


# ---------------------------------------------------------------- figure 1
def recall_by_channel():
    """Journal figure: drawn at the printed width with 8 pt sans-serif lettering, 2 x 3 panels, legend in the sixth."""
    use_paper()
    short = {"Terra Incognita": "Terra Inc.", "CivilComments": "CivilCom."}
    w = points().dropna(subset=CHANNELS)      # paired: only points where both channels have a number
    fig, grid = plt.subplots(2, 3, figsize=(PAPER_WIDTH, 3.7), sharey=True)
    axes = grid.ravel()
    for ax, bench in zip(axes, BENCHMARKS):
        sub = w[w.benchmark == bench]
        for ch in CHANNELS:
            ok = sub[ch].notna().to_numpy()
            ax.plot(1000 / sub["target"].to_numpy()[ok], sub[ch].to_numpy()[ok],
                    MARKER[ch], ms=2.6, color=COLOUR[ch], alpha=0.35, mew=0,
                    zorder=2)                             # one mark per detector
            m = sub.groupby("target")[ch].mean()
            kw = dict(color=COLOUR[ch], lw=1.4, zorder=3)
            if DASH[ch]:
                kw["dashes"] = DASH[ch]
            ax.plot(1000 / m.index.to_numpy(), m.to_numpy(), **kw)
            ax.plot(1000 / m.index.to_numpy(), m.to_numpy(), MARKER[ch], ms=4.2,
                    color=COLOUR[ch], mec="white", mew=0.5, zorder=4)
        ax.set_xscale("log")
        ax.set_xticks(FA_PER_1000)
        ax.set_xticklabels(["4", "2", "1", "0.5", "0.2", "0.1"])
        ax.set_xlim(5.2, 0.077)
        ax.set_ylim(-0.02, 1.04)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(short.get(bench, bench), color=INK, pad=3)
        tidy(ax)
        ax.tick_params(axis="x", which="minor", bottom=False)
    for ax in grid[:, 0]:
        ax.set_ylabel("share of changes caught")
    for ax in grid[1, :2]:
        ax.set_xlabel("false alarms allowed\nper 1 000 samples")
    grid[0, 2].set_xlabel("false alarms allowed\nper 1 000 samples")
    last = axes[-1]
    last.axis("off")
    handles = [plt.Line2D([], [], color=COLOUR[c], marker=MARKER[c], ms=4, lw=1.3, mec="white", mew=0.5,
                          **({"dashes": DASH[c]} if DASH[c] else {})) for c in CHANNELS]
    last.legend(handles, [LABEL[c] for c in CHANNELS], frameon=False, loc="center", handlelength=2.6)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    fig.savefig(OUT / "paper_recall_by_channel.pdf")
    fig.savefig(OUT / "paper_recall_by_channel.png", dpi=200)
    fig.savefig(paper_dir() / "Fig2.pdf")
    plt.close(fig)
    use_serif(base=7)


# ---------------------------------------------------------------- figure 2
def recall_by_detector():
    w = points().dropna(subset=CHANNELS)      # paired: budgets where both channels have a number
    n = w.groupby("detector").size().reindex(DETECTORS)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    x = np.arange(len(DETECTORS))
    width = 0.36
    gap = 0.02                                   # surface gap between the two bars
    for i, ch in enumerate(CHANNELS):
        m = w.groupby("detector")[ch].mean().reindex(DETECTORS)
        ax.bar(x + (i - 0.5) * (width + gap), m.to_numpy(), width,
               color=COLOUR[ch], linewidth=0, label=LABEL[ch])
        for xi, v in zip(x + (i - 0.5) * (width + gap), m.to_numpy()):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6,
                    color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\nn={k}" for d, k in zip(DETECTORS, n)])
    ax.set_ylim(0, 0.95)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("share of domain changes caught\n(higher is better)")
    ax.legend(frameon=False, loc="upper center", ncol=2, borderaxespad=0.1,
              columnspacing=1.6, handlelength=1.4)
    tidy(ax)
    fig.subplots_adjust(left=0.165, right=0.99, bottom=0.11, top=0.99)
    fig.savefig(OUT / "paper_recall_by_detector.pdf")
    fig.savefig(OUT / "paper_recall_by_detector.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- figure: fixed-recall cost
def fixed_recall_cost():
    df = pd.read_csv(RQ2 / "results.csv")
    df = df[(df.feed == "held") & (df["mode"] == "recall")]
    targets = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    fig, axes = plt.subplots(len(BENCHMARKS), 5, figsize=(7.0, 1.55 * len(BENCHMARKS)), sharex=True, sharey=True)
    for row, bench in enumerate(BENCHMARKS):
        for col, det in enumerate(DETECTORS):
            ax = axes[row, col]
            sub = df[(df.benchmark == bench) & (df.detector == det)]
            for ch in CHANNELS:
                pts = sub[sub.channel == ch].sort_values("target")
                if pts.empty:
                    continue
                x = pts["target"].to_numpy()
                y = 1000 / pts["achieved fa per 1000"].to_numpy()
                kw = dict(color=COLOUR[ch], lw=1.2, zorder=3)
                if DASH[ch]:
                    kw["dashes"] = DASH[ch]
                ax.plot(x, y, **kw)
                ax.plot(x, y, MARKER[ch], ms=3.2, color=COLOUR[ch], mec="white", mew=0.4,
                        zorder=4)
            ax.set_yscale("log")
            tidy(ax)
            ax.tick_params(axis="y", which="minor", left=False)
            if row == 0:
                ax.set_title(det, color=INK, pad=3)
            if col == 4:
                ax.text(1.04, 0.5, bench, transform=ax.transAxes, rotation=270,
                        va="center", ha="left", color=INK, fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([0.3, 0.5, 0.8])
        ax.set_yticks([100, 1000, 10000, 100000])
        ax.set_yticklabels(["100", "1,000", "10,000", "100,000"])
    axes[2, 2].set_xlabel("target share of domain changes caught")
    axes[1, 0].set_ylabel("samples per false alarm (higher is quieter)")
    legend(fig, 0.0)
    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.14, top=0.95, wspace=0.1,
                        hspace=0.16)
    fig.savefig(OUT / "paper_fixed_recall_cost.pdf")
    fig.savefig(OUT / "paper_fixed_recall_cost.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    recall_by_channel()
    fixed_recall_cost()
    recall_by_detector()
    print("wrote", OUT / "paper_recall_by_channel.pdf", "and",
          OUT / "paper_recall_by_detector.pdf")
