"""Fig. 1 of the JIIS manuscript: one Camelyon17 stream, the two-window test (C2ST, window pair 100|100) on the
recorded stream and on the same stream shuffled within each domain, with domain changes and slide changes marked.
    RQ3_BENCH=camelyon17 python scripts/fig_blocks_example.py
Reads results/batch_claim/full/camelyon17/signals/{intact,shuffled}/paper/camelyon17_000.npz; slides from the notebook's
stream index. Writes Fig1.pdf into PAPER_DIR (default ../writing/paper_jiis) and results/leakfree_dec06/fig1_example.png."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq3_common import ROOT, load_notebook
load_notebook(globals())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
k, o, v = "camelyon17", 0, "c2st|100|100"
sig = ROOT / "results" / "batch_claim" / "full" / k / "signals"
with np.load(CACHE / f"{k}_cache.npz", allow_pickle=True) as z:
    units = z["unit"].astype(str)
ix = stream_index(k, o)
u = units[ix]
slide_changes = np.flatnonzero(u[1:] != u[:-1]) + 1
with np.load(sig / "intact" / "paper" / f"{k}_{o:03d}.npz") as z:
    a, b = z[v].astype(float), z["boundaries"]
with np.load(sig / "shuffled" / "paper" / f"{k}_{o:03d}.npz") as z:
    s = z[v].astype(float)
assert len(a) == len(u), (len(a), len(u))
n0 = WARMUP[k]
x = np.arange(len(a))
fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.4), sharex=True, sharey=True)
for ax, y, title in ((axes[0], a, "a  recorded order: slides arrive one after another"),
                     (axes[1], s, "b  the same samples shuffled within each domain")):
    ax.plot(x[n0:], y[n0:], color="#2a5d8f", lw=0.6)
    for c in b:
        ax.axvline(c, color="#c0392b", lw=1.2)
    ax.axhline(flag_threshold(100), color="#555555", ls=":", lw=0.8)
    ax.set_title(title, loc="left", fontsize=8)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_ylim(0.3, 1.02)
for c in slide_changes:
    axes[0].plot([c, c], [0.30, 0.36], color="#333333", lw=0.6)
axes[0].set_ylabel("test score", fontsize=8)
axes[1].set_ylabel("test score", fontsize=8)
axes[1].set_xlabel("sample in the stream", fontsize=8)
fig.tight_layout()
paper = Path(os.environ.get("PAPER_DIR", ROOT.parent / "writing" / "paper_jiis"))
paper.mkdir(parents=True, exist_ok=True)
out = paper / "Fig1.pdf"
fig.savefig(out)
fig.savefig(ROOT / "results" / "leakfree_dec06" / "fig1_example.png", dpi=150)
print("domains", ORDERS[k][o], "changes", b.tolist(), "slide changes", len(slide_changes), "written", out)
