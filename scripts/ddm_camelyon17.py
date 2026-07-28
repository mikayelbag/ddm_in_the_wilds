"""DDM on the Camelyon17 error stream, in-distribution hospitals then a held-out one.

Absolute accuracy here runs below the published WILDS figures for this checkpoint
(see README); the seen-to-unseen gap the detector reacts to is unaffected.
"""
import numpy as np

from ddm import prefix_stream, run_stream
from paths import load_cache

REF_SIZE = 1500

d = load_cache("camelyon17")
split, y, pred = d["split"], d["y"], d["pred"]
error = (pred != y).astype(int)

seen_idx = np.where(split == "id_val")[0]
print(f"error rate on in-distribution hospitals {error[seen_idx].mean():.2f}\n")

for target in ["val", "test"]:
    target_idx = np.random.default_rng(0).permutation(np.where(split == target)[0])
    stream, tau = prefix_stream(error, seen_idx, target_idx, REF_SIZE)
    delay, false_alarms = run_stream(stream, tau)
    print(f"target {target:>4}  err {error[target_idx].mean():.2f}  "
          f"detected {delay is not None}  delay {delay} samples  "
          f"false alarms in the prefix {false_alarms}")
