"""DDM on the RxRx1 error stream, one unseen experiment at a time.

Each stream is 1500 images from the training experiments followed by every image
of one unseen experiment. The switch point is the ground-truth changepoint.
"""
import numpy as np

from ddm import prefix_stream, run_stream
from paths import load_cache

REF_SIZE = 1500

c = load_cache("rxrx1")
domain, split, y, pred = c["domain"], c["split"], c["y"], c["pred"]
error = (pred != y).astype(int)

seen = split == "id_test"
unseen = np.isin(split, ["val", "test"])
seen_idx = np.where(seen)[0]
unseen_experiments = [d for d in np.unique(domain) if ((domain == d) & unseen).any()]

print(f"error rate on training experiments {error[seen].mean():.2f}")
print(f"error rate on unseen experiments   {error[unseen].mean():.2f}\n")
print(f"{'exp':>4} {'err':>6} {'detected':>9} {'delay':>7} {'false alarms':>13}")

delays = []
for d in unseen_experiments:
    target_idx = np.where((domain == d) & unseen)[0]
    stream, tau = prefix_stream(error, seen_idx, target_idx, REF_SIZE)
    delay, false_alarms = run_stream(stream, tau)
    if delay is not None:
        delays.append(delay)
    print(f"{d:>4} {error[target_idx].mean():>6.2f} {str(delay is not None):>9} "
          f"{'-' if delay is None else delay:>7} {false_alarms:>13}")

print(f"\ndetected {len(delays)}/{len(unseen_experiments)} unseen experiments"
      f" (~{int(np.mean([((domain == d) & unseen).sum() for d in unseen_experiments]))} images each)")
if delays:
    print(f"median delay {int(np.median(delays))} samples, range {min(delays)}-{max(delays)}")
