"""The RQ3 figure for the paper, read from results/rq3/.

Top: share of domain changes caught against the false-alarm budget, detector ANY, held-out folds, for
UW, whitened KS (from shift_features/), UA+R, C2ST-G, C2ST, KS and the error bit. All channels run on the same streams, so every point is
paired. Below one false alarm per 1,000 only: at looser budgets every channel but the error bit saturates.
The paired differences are counted in the appendix tables (tab:rq3counts), which also hold MMD, BBSD, UA and CF. RQ3_MAP=tuning reads the tail-mapped
tests under the tuning-only map (rq3_map_switch.py).
"""
import os
from pathlib import Path

import pandas as pd

from figstyle import INK, plt, tidy, use_serif
from paths import FIGURES, RESULTS
from rq3_map_switch import read

use_serif(base=7)

RQ3 = Path(os.environ.get("RQ3_RESULTS", RESULTS / "rq3"))
OUT = FIGURES / "rq3"

BENCHMARKS = ["Camelyon17", "RxRx1", "Terra Incognita", "CivilComments", "iWildCam", "fMoW"]
CHANNELS = ["uw", "ks_uw", "cpu", "c2stfg", "c2st", "ks", "error"]
LABEL = {"error": "error bit", "c2st": "C2ST", "c2stfg": "C2ST-G", "ks": "KS", "uw": "UW", "cpu": "UA+R",
         "ks_uw": "whitened KS"}
# error bit and c2st keep their RQ2 colours; every adjacent pair passes the palette check
COLOUR = {"error": "#2a78d6", "c2st": "#eb6834", "c2stfg": "#a13d12", "ks": "#c0399a", "uw": "#2e8b57", "cpu": "#7b52ab",
          "ks_uw": "#1b1b1b"}
MARKER = {"error": "o", "c2st": "s", "c2stfg": "^", "ks": "v", "uw": "D", "cpu": "o", "ks_uw": "X"}
DASH = {"error": (3, 1.5), "c2st": (), "c2stfg": (3, 1.5), "ks": (1, 1.5), "uw": (), "cpu": (), "ks_uw": (5, 1.2, 1, 1.2)}
WIDTH = {"uw": 1.8, "cpu": 1.2, "ks_uw": 1.4}
ARL0 = [1000, 2000, 5000, 10000]
TICKS = [1000 / a for a in ARL0]


def axis(ax):
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xticks(TICKS)
    ax.set_xticklabels(["1", "0.5", "0.2", "0.1"])
    ax.set_xlim(1.35, 0.075)
    tidy(ax)
    ax.tick_params(axis="x", which="minor", bottom=False)


def recall_vs_budget():
    df = read(RQ3, "results.csv")
    shift = read(RQ3 / "shift_features", "results.csv")
    df = pd.concat([df, shift[shift.channel == "ks_uw"]])
    df = df[(df.detector == "ANY") & (df["mode"] == "budget") & df.target.isin(ARL0)]
    fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(7.0, 2.25), sharey=True)
    for top, bench in zip(axes, BENCHMARKS):
        sub = df[df.benchmark == bench]
        for ch in CHANNELS:
            pts = sub[sub.channel == ch].sort_values("target")
            kw = dict(color=COLOUR[ch], lw=WIDTH.get(ch, 1.0), zorder=3 if ch in WIDTH else 2)
            if DASH[ch]:
                kw["dashes"] = DASH[ch]
            x = 1000 / pts["target"].to_numpy()
            top.plot(x, pts["recall"].to_numpy(), **kw)
            top.plot(x, pts["recall"].to_numpy(), MARKER[ch], ms=3, color=COLOUR[ch], mec="white", mew=0.4,
                     zorder=kw["zorder"] + 1)
        axis(top)
        top.set_ylim(-0.02, 1.04)
        top.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        top.set_title(bench, color=INK, pad=4)
    axes[0].set_ylabel("share of domain changes caught\n(higher is better)")
    axes[2].set_xlabel("false alarms allowed per 1,000 samples (strict budget on the right)", x=1.05)
    handles = [plt.Line2D([], [], color=COLOUR[c], marker=MARKER[c], ms=3.5, lw=WIDTH.get(c, 1.0),
                          mec="white", mew=0.4, **({"dashes": DASH[c]} if DASH[c] else {}))
               for c in CHANNELS]
    fig.legend(handles, [LABEL[c] for c in CHANNELS], frameon=False, loc="lower center",
               ncol=len(CHANNELS), bbox_to_anchor=(0.53, 0.0), handlelength=2.6, columnspacing=1.6)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.27, top=0.91, wspace=0.08)
    fig.savefig(OUT / "paper_recall_vs_budget.pdf")
    fig.savefig(OUT / "paper_recall_vs_budget.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    recall_vs_budget()
    print("wrote", OUT / "paper_recall_vs_budget.pdf")
