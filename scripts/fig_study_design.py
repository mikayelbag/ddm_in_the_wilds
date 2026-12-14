"""Study-design figure for the paper: data, streams, monitors, evaluation and the questions they answer.

    python scripts/fig_study_design.py   -> Fig2.pdf in PAPER_DIR (default ../writing/paper_jiis)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from figstyle import PAPER_WIDTH, paper_dir, plt, use_paper

use_paper()
INK, GREY = "#1f2328", "#5b616b"
BLUE, ORANGE, TEAL, DTEAL, PURPLE, RED = "#3b6ea8", "#d9852b", "#2a9d8f", "#1f6b5e", "#6f5bb5", "#c8434f"
TINT = {BLUE: "#eef3fa", ORANGE: "#fdf3e7", TEAL: "#eaf6f4", DTEAL: "#e6f0ee", PURPLE: "#f1eefa", RED: "#fbeef0"}

W, H = 1280, 585                         # drawing units; the figure keeps this aspect
fig = plt.figure(figsize=(PAPER_WIDTH, PAPER_WIDTH * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

BW, STEP, X0 = 212, 265, 4               # box width, column step, left margin
col = [X0 + i * STEP for i in range(5)]
FS, FT, FH = 6.5, 7.0, 7.5               # body, box title and stage header sizes (pt)
LINE, TITLE, PAD = 25, 32, 14            # body line step, title bar height, padding below the text


def height(n):
    return TITLE + PAD + n * LINE


def box(x, y, title, lines, c, extra=0):
    """Rounded box with a filled title bar; returns dict of its edges."""
    h = height(len(lines)) + extra
    ax.add_patch(FancyBboxPatch((x, y), BW, h, boxstyle="round,pad=0,rounding_size=8", fc=TINT[c], ec=c, lw=0.8, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y), BW, TITLE, boxstyle="round,pad=0,rounding_size=8", fc=c, ec=c, lw=0.8, zorder=3))
    ax.add_patch(Rectangle((x + 0.4, y + TITLE - 9), BW - 0.8, 9, fc=c, ec="none", zorder=3))
    ax.text(x + BW / 2, y + TITLE / 2 + 1, title, ha="center", va="center", color="white", fontsize=FT, fontweight="bold",
            zorder=4)
    for i, t in enumerate(lines):
        style = "italic" if t.startswith("_") else "normal"
        ax.text(x + BW / 2, y + TITLE + PAD / 2 + 12 + i * LINE, t.lstrip("_"), ha="center", va="center",
                color=DTEAL if style == "italic" else INK, fontsize=FS - (0.5 if style == "italic" else 0), style=style,
                zorder=4)
    return {"l": x, "r": x + BW, "t": y, "b": y + h, "cx": x + BW / 2, "cy": y + h / 2}


def arrow(p, q, c, rad=0.0, ls="-"):
    q = (q[0] - 3, q[1]) if abs(q[0] - p[0]) > 20 else (q[0], q[1] - 3)     # stop short of the target's edge
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, ls=ls, mutation_scale=7, shrinkA=0, shrinkB=1,
                                connectionstyle=f"arc3,rad={rad}"))


def header(x, num, name, c):
    ax.text(x + 2, 18, num, color=c, fontsize=FH, fontweight="bold", va="center")
    ax.text(x + 36, 18, name, color=INK, fontsize=FH, fontweight="bold", va="center")
    ax.plot([x, x + BW], [36, 36], color=c, lw=2.0, solid_capstyle="butt")


for x, num, name, c in zip(col, ["01", "02", "03", "04", "05"], ["DATA", "STREAMS", "MONITORS", "EVALUATION", "QUESTIONS"],
                           [BLUE, ORANGE, TEAL, PURPLE, RED]):
    header(x, num, name, c)

# 01 data
bench = box(col[0], 58, "Benchmarks", ["Camelyon17", "RxRx1", "Terra Incognita", "CivilComments", "iWildCam", "fMoW"], BLUE)
per = box(col[0], bench["b"] + 40, "Per sample", ["error bit", "frozen activations", "domain ID", "block ID"], BLUE)
arrow((bench["cx"], bench["b"]), (per["cx"], per["t"]), BLUE)

# 02 streams
pool = box(col[1], 58, "Source pool", ["whole blocks,", "never streamed", "_fits whitening,", "_no class labels"], BLUE)
streams = box(col[1], pool["b"] + 24, "Streams", ["every domain order;", "each boundary is", "one change"], ORANGE, extra=34)
arr = box(col[1], streams["b"] + 24, "Arrangements", ["", "", ""], ORANGE, extra=22)
arrow((per["r"], per["cy"] - 10), (pool["l"], pool["cy"]), BLUE)
arrow((per["r"], per["cy"] + 10), (streams["l"], streams["cy"]), BLUE)
arrow((streams["cx"], streams["b"]), (arr["cx"], arr["t"]), ORANGE)

seg = [BLUE, ORANGE, "#3f9e5f", "#c0607a"]                       # one stream through four domains
bx, by, bw = streams["l"] + 36, streams["b"] - 22, (BW - 72) / 4
for i, c in enumerate(seg):
    ax.add_patch(Rectangle((bx + i * bw, by), bw, 12, fc=c, ec="none", zorder=4))
for i in (1, 2, 3):
    tx = bx + i * bw
    ax.add_patch(Polygon([(tx - 7, by - 15), (tx + 7, by - 15), (tx, by - 3)], closed=True, fc=INK, ec="none", zorder=4))

blues, oranges = ["#2f5f99", "#6f98c8", "#b4cbe6"], ["#c4741f", "#e9a659", "#f5cf9c"]
orders = {"intact": [0, 0, 1, 1, 2, 2], "permuted": [2, 2, 0, 0, 1, 1], "shuffled": [0, 2, 1, 0, 2, 1, 1, 0, 2, 0, 1, 2]}
for r, (name, idx) in enumerate(orders.items()):
    y = arr["t"] + TITLE + PAD / 2 + 12 + r * LINE
    ax.text(arr["l"] + 14, y, name, fontsize=FS, va="center", color=INK, zorder=4)
    x0, wbar, n = arr["l"] + 120, 80, len(idx)
    for half, pal in ((0, blues), (1, oranges)):
        for k, j in enumerate(idx):
            ax.add_patch(Rectangle((x0 + half * wbar / 2 + k * (wbar / 2) / n, y - 7), (wbar / 2) / n, 14, fc=pal[j],
                                   ec="none", zorder=4))
    ax.plot([x0 + wbar / 2] * 2, [y - 10, y + 10], color=INK, lw=0.8, zorder=5)
ax.text(arr["cx"], arr["b"] - 18, "+ pieces, partial mixes", fontsize=FS - 0.5, style="italic", color=GREY, ha="center",
        va="center", zorder=4)

# 03 monitors
aware = box(col[2], 58, "Block-aware", ["PRE · UW", "SW · FC"], DTEAL)
two = box(col[2], aware["b"] + 60, "Two-window", ["C2ST · KS", "MMD · BBSD · CF"], TEAL)
err = box(col[2], two["b"] + 60, "Error stream", ["DDM · EDDM", "RDDM · ADWIN", "KSWIN"], TEAL)
arrow((pool["r"], pool["cy"]), (aware["l"], aware["cy"]), DTEAL, ls=(0, (4, 3)))
arrow((arr["r"], arr["cy"] - 20), (aware["l"], aware["cy"] + 16), ORANGE)
arrow((arr["r"], arr["cy"] - 5), (two["l"], two["cy"]), ORANGE)
arrow((arr["r"], arr["cy"] + 10), (err["l"], err["cy"]), ORANGE)

# 04 evaluation
sel = box(col[3], 120, "Selection", ["budget A,", "band [A, 3A],", "3 tuning folds"], PURPLE)
score = box(col[3], sel["b"] + 60, "Scoring", ["held-out fold", "in sample and", "held-out domains", "matched FA rate"], PURPLE)
for b, dy in ((aware, -22), (two, 0), (err, 22)):
    arrow((b["r"], b["cy"]), (sel["l"], sel["cy"] + dy), TEAL)
arrow((sel["cx"], sel["b"]), (score["cx"], score["t"]), PURPLE)

# 05 questions
qs = [("RQ1", ["best error-stream", "detector"]), ("RQ2", ["label-free vs.", "error stream"]),
      ("RQ3a", ["what blocks", "cost"]), ("RQ3b", ["monitors that", "use blocks"])]
for i, (t, lines) in enumerate(qs):
    q = box(col[4], 58 + i * 122, t, lines, RED)
    arrow((score["r"], score["cy"]), (q["l"], q["cy"]), PURPLE)

out = paper_dir() / "Fig2.pdf"
fig.savefig(out)
print(f"wrote {out}")
