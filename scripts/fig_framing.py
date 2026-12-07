"""Figure for the blocks-first draft: (a) block-size dose, (b) label-free UW and its random-chunk control.
Seed 0, window pairs with T = 100, detector ANY, strict budgets pooled.
Reads results/framing_dec04/dose.csv and labelfree_seeds.csv; writes figures/framing/blocks_dose_labelfree.pdf."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import INK, INK2, plt, use_serif

R = Path(__file__).resolve().parent.parent
N = R / "results" / "framing_dec04"
use_serif(7)
COLOUR = {"error": "#2a78d6", "c2st": "#eb6834", "c2stfg": "#a13d12", "ks": "#c0399a", "uw": "#2e8b57", "px": "#7b52ab",
          "ks_uw": "#1b1b1b"}
MARKER = {"error": "o", "c2st": "s", "c2stfg": "^", "ks": "v", "uw": "D", "px": "o", "ks_uw": "X"}
DASH = {"error": (3, 1.5), "c2st": (), "c2stfg": (3, 1.5), "ks": (1, 1.5), "uw": (), "px": (), "ks_uw": (5, 1.2, 1, 1.2)}
LABEL = {"error": "error bit", "c2st": "C2ST", "c2stfg": "C2ST-G", "ks": "KS", "uw": "UW", "px": "CF",
         "ks_uw": "whitened KS"}
ORDER = ["shuffled", "piece5", "piece20", "piece50", "intact"]
XT = ["1\n(shuffled)", "5", "20", "50", "whole\nblocks"]
BENCH = ["camelyon17", "rxrx1", "terra", "civil", "iwildcam", "fmow"]
PRETTY = {"camelyon17": "Camelyon17", "rxrx1": "RxRx1", "terra": "Terra Inc.", "civil": "Civil",
          "iwildcam": "iWildCam", "fmow": "fMoW"}

dose = pd.read_csv(N / "dose.csv")
lf = pd.read_csv(N / "labelfree_seeds.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.35]})
x = np.arange(len(ORDER))
for ch in ["uw", "ks_uw", "px", "c2stfg", "c2st", "ks", "error"]:
    m = dose[dose.channel == ch].pivot_table(index="arrangement", columns="benchmark", values="recall")
    y = m.loc[ORDER].mean(1).to_numpy()
    a.plot(x, y, color=COLOUR[ch], marker=MARKER[ch], ms=3.5, mec="white", mew=0.4, dashes=DASH[ch],
           lw=1.8 if ch == "uw" else 1.1, label=LABEL[ch])
a.set_xticks(x, XT)
a.set_xlabel("samples per piece when each block is cut and the pieces permuted")
a.set_ylabel("share of changes caught")
a.set_ylim(0.3, 1.02)
a.grid(axis="y", color="#e6e6e6", lw=0.5)
a.set_axisbelow(True)
for s in ("top", "right"):
    a.spines[s].set_visible(False)
a.set_title("(a) Recall as blocks are cut smaller, mean over six benchmarks", color=INK, pad=4, fontsize=7.5)
a.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=6, handlelength=2.2)

s0 = lf[lf.seed == "seed0"]
vals = {c: [s0[(s0.benchmark == k) & (s0.channel == c)].recall.iloc[0] for k in BENCH] for c in ("uw_lf50", "uw_lr50")}
vals["uw"] = [s0[(s0.benchmark == k) & (s0.channel == "uw_lf50")]["ref recall"].iloc[0] for k in BENCH]
w = 0.26
xb = np.arange(len(BENCH))
specs = [("uw", "UW, real block labels", dict(color="#2e8b57")),
         ("uw_lf50", "UW, chunks of 50 in arrival order", dict(color="white", edgecolor="#2e8b57", hatch="//////", lw=0.8)),
         ("uw_lr50", "UW, chunks of 50 dealt at random", dict(color="#9e9e9e"))]
for i, (c, lab, kw) in enumerate(specs):
    b.bar(xb + (i - 1) * (w + 0.02), vals[c], w, label=lab, **kw)
b.set_xticks(xb, [PRETTY[k] for k in BENCH])
b.set_ylim(0, 1.02)
b.grid(axis="y", color="#e6e6e6", lw=0.5)
b.set_axisbelow(True)
for s in ("top", "right"):
    b.spines[s].set_visible(False)
b.set_title("(b) Source pool grouped without block labels", color=INK, pad=4, fontsize=7.5)
b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=6, ncol=3)
fig.tight_layout(w_pad=1.5)
out = R / "figures" / "framing"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "blocks_dose_labelfree.pdf", bbox_inches="tight")
fig.savefig(out / "blocks_dose_labelfree.png", dpi=200, bbox_inches="tight")
print("wrote", out / "blocks_dose_labelfree.pdf")
