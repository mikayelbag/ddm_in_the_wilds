"""The RQ3 figure for the paper, read from results/rq3/.

Share of domain changes caught against the false-alarm budget, detector ANY, held-out folds,
for the error bit, the representation channel (C2ST, and C2ST-G under the RQ3 flag grid), the
three shift tests and the two unit-aware channels (UA, UA+R), on the five benchmarks of RQ1 and RQ2 and on
fMoW, which enters RQ3 only. Same arrangement as the RQ1 and RQ2 figures: higher is better, and
the budget runs from lenient on the left to strict on the right.
"""
import pandas as pd

from figstyle import INK, plt, tidy, use_serif
from paths import FIGURES, RESULTS

use_serif(base=7)

RQ3 = RESULTS / "rq3"
OUT = FIGURES / "rq3"

BENCHMARKS = ["Camelyon17", "RxRx1", "Terra Incognita", "CivilComments", "iWildCam", "fMoW"]
CHANNELS = ["error", "c2st", "c2stfg", "ks", "mmd", "bbsd", "uw", "pu", "cpu"]
LABEL = {"error": "error bit", "c2st": "C2ST", "c2stfg": "C2ST-G", "ks": "KS", "mmd": "MMD",
         "bbsd": "BBSD", "uw": "UW", "pu": "UA", "cpu": "UA+R"}
# error bit and c2st keep their RQ2 colours; the shift tests are greys, the new channels strong
COLOUR = {"error": "#2a78d6", "c2st": "#eb6834", "c2stfg": "#f2a37a", "ks": "#9a9a9a",
          "mmd": "#6f6f6f", "bbsd": "#b8a36b", "uw": "#2e8b57", "pu": "#7b52ab", "cpu": "#2b2b2b"}
MARKER = {"error": "o", "c2st": "s", "c2stfg": "s", "ks": "v", "mmd": "^", "bbsd": "D",
          "uw": "D", "pu": "o", "cpu": "o"}
DASH = {"error": (3, 1.5), "c2st": (), "c2stfg": (3, 1.5), "ks": (1, 1.5), "mmd": (1, 1.5),
        "bbsd": (1, 1.5), "uw": (), "pu": (), "cpu": ()}
WIDTH = {"pu": 1.6, "cpu": 1.6}

ARL0 = [250, 500, 1000, 2000, 5000, 10000]
FA_PER_1000 = [1000 / a for a in ARL0]


def recall_vs_budget():
    df = pd.read_csv(RQ3 / "results.csv")
    df = df[(df.detector == "ANY") & (df["mode"] == "budget")]
    fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(7.0, 2.6), sharey=True)
    for ax, bench in zip(axes, BENCHMARKS):
        sub = df[df.benchmark == bench]
        for ch in CHANNELS:
            pts = sub[sub.channel == ch].sort_values("target")
            if pts.empty:
                continue
            kw = dict(color=COLOUR[ch], lw=WIDTH.get(ch, 1.0), zorder=3 if ch in WIDTH else 2)
            if DASH[ch]:
                kw["dashes"] = DASH[ch]
            x = 1000 / pts["target"].to_numpy()
            ax.plot(x, pts["recall"].to_numpy(), **kw)
            ax.plot(x, pts["recall"].to_numpy(), MARKER[ch], ms=2.8, color=COLOUR[ch],
                    mec="white", mew=0.4, zorder=kw["zorder"] + 1)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks(FA_PER_1000)
        ax.set_xticklabels(["4", "2", "1", "0.5", "0.2", "0.1"])
        ax.set_xlim(5.2, 0.077)
        ax.set_ylim(-0.02, 1.04)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(bench, color=INK, pad=4)
        tidy(ax)
        ax.tick_params(axis="x", which="minor", bottom=False)
    axes[0].set_ylabel("share of domain changes caught\n(higher is better)")
    axes[2].set_xlabel("false alarms allowed per 1,000 samples "
                       "(lenient budget on the left, strict on the right)", x=1.05)
    handles = [plt.Line2D([], [], color=COLOUR[c], marker=MARKER[c], ms=3.5, lw=WIDTH.get(c, 1.0),
                          mec="white", mew=0.4, **({"dashes": DASH[c]} if DASH[c] else {}))
               for c in CHANNELS]
    fig.legend(handles, [LABEL[c] for c in CHANNELS], frameon=False, loc="lower center",
               ncol=len(CHANNELS), bbox_to_anchor=(0.53, 0.0), handlelength=2.6, columnspacing=1.6)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.27, top=0.9, wspace=0.08)
    fig.savefig(OUT / "paper_recall_vs_budget.pdf")
    fig.savefig(OUT / "paper_recall_vs_budget.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    recall_vs_budget()
    print("wrote", OUT / "paper_recall_vs_budget.pdf")
