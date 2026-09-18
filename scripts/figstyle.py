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
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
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
