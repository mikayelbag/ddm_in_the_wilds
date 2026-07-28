"""Compare a CNN and a transformer as the model behind the same drift signals, on RxRx1.

Three measurements per architecture:
  1. a cell-type linear probe, fitted on training experiments, evaluated on unseen ones
     (accuracy and confidence drop are the label-free signals a monitor would watch);
  2. domain-classifier AUC between the training experiments and each unseen experiment;
  3. the CNN's native 1139-class siRNA accuracy, as the reference for what drift costs.

Requires cache/rxrx1_openphenom_emb.npz from featurize_openphenom.py.
"""
import csv

import numpy as np

from paths import CACHE, DATA, load_cache
from signals import cell_type_probe, domain_auc, entropy

c = load_cache("rxrx1")
op = np.load(CACHE / "rxrx1_openphenom_emb.npz")
assert np.array_equal(c["row"], op["row"]), "embedding rows do not align with the cache"

domain, cell_type, split = c["domain"], c["cell_type"], c["split"]
y_sirna, pred_sirna = c["y"], c["pred"]
architectures = {"ResNet-50 (CNN)": c["emb"], "OpenPhenom (transformer)": op["emb"]}

seen = split == "id_test"
unseen = np.isin(split, ["val", "test"])
unseen_experiments = sorted(np.unique(domain[unseen]))

meta = list(csv.DictReader(open(DATA / "rxrx1_v1.0" / "metadata.csv")))
cell_type_name = {}
for row, code in zip(c["row"].astype(int), cell_type):
    cell_type_name.setdefault(int(code), meta[row]["cell_type"])

probe_rows = {}
for name, emb in architectures.items():
    pred, conf, proba, iid_idx = cell_type_probe(emb, cell_type, seen)

    acc_iid = (pred[iid_idx] == cell_type[iid_idx]).mean()
    conf_iid = conf[iid_idx].mean()
    rows = []
    for d in unseen_experiments:
        m = (domain == d) & unseen
        rows.append((int(d), cell_type_name[int(cell_type[m][0])], str(split[m][0]),
                     float((pred[m] == cell_type[m]).mean()), float(conf[m].mean()),
                     float(entropy(proba[m]).mean())))
    acc_unseen = np.mean([r[3] for r in rows])
    conf_unseen = np.mean([r[4] for r in rows])
    probe_rows[name] = rows

    print(f"\n{name} - cell-type linear probe")
    print(f"  held-out training experiments  acc {acc_iid:.3f}  conf {conf_iid:.3f}")
    print(f"  unseen experiments (mean)      acc {acc_unseen:.3f}  conf {conf_unseen:.3f}")
    print(f"  drop                           acc {acc_iid - acc_unseen:+.3f}  "
          f"conf {conf_iid - conf_unseen:+.3f}")

print("\ndomain-classifier AUC, training experiments vs each unseen experiment (1.0 = fully separable)")
for name, emb in architectures.items():
    aucs = [domain_auc(emb, seen, (domain == d) & unseen) for d in unseen_experiments]
    print(f"  {name:<26} mean AUC {np.nanmean(aucs):.3f}")

acc_seen = (pred_sirna[seen] == y_sirna[seen]).mean()
acc_unseen = (pred_sirna[unseen] == y_sirna[unseen]).mean()
print("\nCNN native 1139-class siRNA task (the accuracy a monitor protects)")
print(f"  training experiments {acc_seen:.3f}  unseen {acc_unseen:.3f}  "
      f"drop {acc_seen - acc_unseen:+.3f} ({(acc_seen - acc_unseen) / acc_seen * 100:.0f}% relative)")

np.savez(CACHE / "rxrx1_probe_results.npz",
         **{k.split()[0].lower(): np.array(v, dtype=object) for k, v in probe_rows.items()})
