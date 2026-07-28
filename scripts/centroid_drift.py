"""Nearest-centroid siRNA classification from frozen features, seen vs unseen experiments.

Removes the trained head from the comparison: both architectures are scored by cosine
distance to per-class centroids built on the training experiments, so the accuracy
drop reflects the features alone.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize

from paths import CACHE, load_cache

c = load_cache("rxrx1")
op = np.load(CACHE / "rxrx1_openphenom_emb.npz")
domain, split, y = c["domain"], c["split"], c["y"]
seen = split == "id_test"
unseen = np.isin(split, ["val", "test"])
architectures = {"ResNet-50 (CNN)": c["emb"], "OpenPhenom (transformer)": op["emb"]}


def nearest_centroid(emb):
    X = normalize(StandardScaler().fit(emb[seen]).transform(emb))
    classes = np.unique(y[seen])
    centroids = normalize(np.stack([X[seen & (y == k)].mean(0) for k in classes]))
    pred = classes[(X @ centroids.T).argmax(1)]

    per_domain = {int(d): float((pred[domain == d] == y[domain == d]).mean()) for d in np.unique(domain)}
    acc_seen = np.mean([a for d, a in per_domain.items() if (domain == d)[seen].any()])
    acc_unseen = np.mean([a for d, a in per_domain.items() if ((domain == d) & unseen).any()])
    return per_domain, acc_seen, acc_unseen


for name, emb in architectures.items():
    per_domain, acc_seen, acc_unseen = nearest_centroid(emb)
    drop = acc_seen - acc_unseen
    print(f"{name}: nearest-centroid siRNA  seen {acc_seen:.3f}  unseen {acc_unseen:.3f}  "
          f"drop {drop:+.3f} ({drop / acc_seen * 100:.0f}% relative)")
    worst = sorted((a, d) for d, a in per_domain.items() if ((domain == d) & unseen).any())[:3]
    print(f"   worst unseen experiments: {[(d, round(a, 3)) for a, d in worst]}")

print(f"\nCNN trained head, same task: seen {(c['pred'][seen] == y[seen]).mean():.3f}  "
      f"unseen {(c['pred'][unseen] == y[unseen]).mean():.3f}")
