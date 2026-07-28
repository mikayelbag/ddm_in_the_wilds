"""How much drift signal each architecture exposes on RxRx1: CNN features against transformer features.

Left: cell-type probe confidence per experiment, training experiments then unseen ones.
Middle: how separable each unseen experiment is from the training experiments.
Right: how far the probe degrades on unseen experiments.

Signals come from signals.py, so these numbers match results/probe_cnn_vs_transformer.txt.
Requires cache/rxrx1_openphenom_emb.npz from featurize_openphenom.py.
"""
import numpy as np

from figstyle import CNN, INK2, TRANSFORMER, plt, tidy, use_screen
from paths import CACHE, FIGURES, load_cache
from signals import cell_type_probe, domain_auc

use_screen()

c = load_cache("rxrx1")
op = np.load(CACHE / "rxrx1_openphenom_emb.npz")
domain, cell_type, split = c["domain"], c["cell_type"], c["split"]
architectures = {"CNN (ResNet-50)": c["emb"], "Transformer (OpenPhenom)": op["emb"]}
colour = {"CNN (ResNet-50)": CNN, "Transformer (OpenPhenom)": TRANSFORMER}

seen = split == "id_test"
unseen = np.isin(split, ["val", "test"])
experiments = sorted(np.unique(domain))
unseen_experiments = [d for d in experiments if ((domain == d) & unseen).any()]
seen_experiments = [d for d in experiments if (domain == d)[seen].any()]

probes = {name: cell_type_probe(emb, cell_type, seen) for name, emb in architectures.items()}
aucs = {name: [domain_auc(emb, seen, (domain == d) & unseen) for d in unseen_experiments]
        for name, emb in architectures.items()}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
width = 0.42

# experiments in seen-then-unseen order, so the two groups read as blocks
ordered = seen_experiments + unseen_experiments
split_at = len(seen_experiments)

ax = axes[0]
for name, (_, conf, _, _) in probes.items():
    ax.plot(np.arange(len(ordered)), [conf[domain == d].mean() for d in ordered], "o-",
            ms=4, lw=1.6, color=colour[name], label=name)
ax.axvline(split_at - 0.5, color=INK2, lw=0.8, alpha=0.5)
lo, hi = ax.get_ylim()
label_y = hi - 0.04 * (hi - lo)
ax.text((split_at - 1) / 2, label_y, "training experiments", ha="center", fontsize=8, color=INK2)
ax.text((split_at + len(ordered) - 1) / 2, label_y, "unseen", ha="center", fontsize=8, color=INK2)
ax.set_title("Cell-type probe confidence per experiment")
ax.set_xlabel("experiment (training block, then unseen block)")
ax.set_ylabel("mean confidence")
ax.set_xticks([])
ax.legend(frameon=False, loc="lower left")
tidy(ax)

ax = axes[1]
for i, name in enumerate(architectures):
    ax.bar(np.arange(len(unseen_experiments)) + (i - 0.5) * width, aucs[name],
           width * 0.94, color=colour[name], label=name, linewidth=0)
ax.axhline(0.5, ls="--", lw=0.9, color=INK2)
ax.set_title("Separability of each unseen experiment")
ax.set_xlabel("unseen experiment (in order)")
ax.set_ylabel("domain-classifier AUC")
ax.set_ylim(0.5, 1.08)
ax.set_xticks([])
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
tidy(ax)

# probe degradation only: AUC lives on the middle panel and is 20x larger,
# so putting both on one axis would flatten these bars to nothing
ax = axes[2]
labels = ["probe accuracy drop", "probe confidence drop"]
summary = {}
for name, (pred, conf, _, iid_idx) in probes.items():
    summary[name] = [
        (pred[iid_idx] == cell_type[iid_idx]).mean() - (pred[unseen] == cell_type[unseen]).mean(),
        conf[iid_idx].mean() - conf[unseen].mean(),
    ]
x = np.arange(len(labels))
for i, name in enumerate(architectures):
    bars = ax.bar(x + (i - 0.5) * width, summary[name], width * 0.94,
                  color=colour[name], label=name, linewidth=0)
    for bar, value in zip(bars, summary[name]):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}",
                ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_title("Probe degradation on unseen experiments")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("drop, training to unseen")
ax.set_ylim(0, max(max(v) for v in summary.values()) * 1.3)
ax.legend(frameon=False)
tidy(ax)

fig.tight_layout()
FIGURES.mkdir(exist_ok=True)
fig.savefig(FIGURES / "cnn_vs_transformer.png", dpi=150)
for name, values in summary.items():
    print(f"{name}: acc drop {values[0]:.3f}  conf drop {values[1]:.3f}  "
          f"mean AUC {np.nanmean(aucs[name]):.3f}")
