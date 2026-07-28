"""Per-domain accuracy on both benchmarks, split by whether the model trained on that domain.

Writes a vector PDF for the paper and a PNG for the README.
"""
import numpy as np

from figstyle import INK2, SEEN, UNSEEN, plt, tidy, use_serif
from paths import FIGURES, load_cache

use_serif()


def per_domain(key, id_splits):
    c = load_cache(key)
    domain, split = c["domain"], c["split"]
    correct = (c["y"] == c["pred"]).astype(float)
    seen = np.isin(split, id_splits)
    domains = np.sort(np.unique(domain))
    acc = np.array([correct[domain == d].mean() for d in domains])
    is_seen = np.array([seen[domain == d].all() for d in domains])
    return acc, is_seen, correct[seen].mean(), correct[~seen].mean()


def panel(ax, key, id_splits, title, unit, ymax, annotate):
    acc, is_seen, mean_seen, mean_unseen = per_domain(key, id_splits)
    order = np.argsort(~is_seen, kind="stable")          # seen domains first
    acc, is_seen = acc[order], is_seen[order]
    x = np.arange(len(acc))

    ax.bar(x, acc, width=0.72, color=np.where(is_seen, SEEN, UNSEEN), linewidth=0)
    n_seen = int(is_seen.sum())
    ax.axhline(mean_seen, color=SEEN, ls="--", lw=0.9, dashes=(4, 2.5))
    ax.axhline(mean_unseen, color=UNSEEN, ls="--", lw=0.9, dashes=(4, 2.5))
    ax.axvline(n_seen - 0.5, color=INK2, lw=0.5, alpha=0.45)

    trans = ax.get_yaxis_transform()
    for value, color in ((mean_seen, SEEN), (mean_unseen, UNSEEN)):
        ax.text(1.01, value, f"{value:.2f}", transform=trans, color=color,
                va="center", ha="left", fontsize=6.5, clip_on=False)

    if annotate:
        for xi, a in zip(x, acc):
            ax.text(xi, a + ymax * 0.02, f"{a:.2f}", ha="center", va="bottom",
                    fontsize=6, color=INK2, bbox=dict(fc="white", ec="none", pad=0.6))

    drop = (mean_seen - mean_unseen) / mean_seen * 100
    ax.set_title(f"{title} - {drop:.0f}% relative accuracy lost", pad=4)
    ax.set_xlabel(unit)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.7, len(acc) - 0.3)
    ax.set_xticks([])
    tidy(ax)
    return n_seen, len(acc) - n_seen


fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.72))
cam = panel(axes[0], "camelyon17", ["id_val"], "Camelyon17 (H&E histopathology)",
            "hospital", 1.0, annotate=True)
rx = panel(axes[1], "rxrx1", ["id_test"], "RxRx1 (fluorescence microscopy)",
           "experiment (batch)", 0.55, annotate=False)

handles = [plt.Rectangle((0, 0), 1, 1, color=SEEN), plt.Rectangle((0, 0), 1, 1, color=UNSEEN)]
fig.legend(handles, ["domain seen in training", "unseen domain"], loc="lower center",
           ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.045),
           handlelength=1.1, handleheight=0.8, columnspacing=1.6)
fig.tight_layout(rect=(0, 0.055, 1, 1))

FIGURES.mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(FIGURES / f"accuracy_drop.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=200)
print(f"camelyon17 {cam[0]} seen / {cam[1]} unseen domains, rxrx1 {rx[0]} seen / {rx[1]} unseen")
