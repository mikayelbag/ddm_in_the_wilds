import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
INK2 = "#52514e"

SEEN, UNSEEN = BLUE, ORANGE
GREEN = "#2e8b57"   # third detector, distinguishable from BLUE/ORANGE in greyscale too
CNN, TRANSFORMER = BLUE, ORANGE


def use_serif(base=7):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],   # TrueType
        "font.size": base,
        "axes.labelsize": base + 0.5,
        "axes.titlesize": base + 1,
        "xtick.labelsize": base - 0.5,
        "ytick.labelsize": base - 0.5,
        "legend.fontsize": base,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.labelcolor": INK,
        "pdf.fonttype": 42,
    })


def use_screen(base=10):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base + 1,
        "xtick.labelsize": base - 1,
        "ytick.labelsize": base - 1,
        "legend.fontsize": base - 1,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.labelcolor": INK,
    })


def tidy(ax, grid_axis="y"):
    getattr(ax, f"{grid_axis}axis").grid(True, color=INK2, alpha=0.18, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# Journal figures: drawn at the final printed width (text width 372 pt = 5.17 in), sans-serif lettering of
# 8 pt as the publisher's artwork guidelines ask, panel letters instead of titles inside the figure.
PAPER_WIDTH = 372 / 72


def use_paper(base=8):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],   # TrueType: embeds cleanly with fonttype 42
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "xtick.labelsize": base,
        "ytick.labelsize": base,
        "legend.fontsize": base,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.labelcolor": INK,
        "pdf.fonttype": 42,
        "lines.linewidth": 1.0,
    })


def panel_letter(ax, letter, x=-0.02, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="right")


def paper_dir():
    import os
    from pathlib import Path
    p = Path(os.environ.get("PAPER_DIR", Path(__file__).resolve().parents[2] / "writing" / "paper_jiis"))
    p.mkdir(parents=True, exist_ok=True)
    return p
