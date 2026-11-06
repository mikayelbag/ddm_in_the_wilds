"""Agreement between our cached RxRx1 predictions and the released ERM predictions.

The Camelyon17 accuracy discrepancy in Section VII is bounded by the fact that RxRx1,
run through the identical inference path, reproduces the WILDS release. That claim needs
a number someone can recompute, so it is computed here rather than asserted.

Needs the wilds package and the released ERM run directory:
    models/wilds_rxrx1_erm_seed0/{id_test,val,test}_pred.csv
Writes results/rxrx1_prediction_agreement.csv.
"""
import numpy as np
import pandas as pd
from wilds import get_dataset

from paths import CACHE, DATA, RESULTS

SPLITS = {"id_test": 3, "val": 1, "test": 2}
# data/ and cache/ are symlinks out of the repo; the released WILDS run directories sit
# beside their real location, so resolve the link before looking for them.
RUN_DIR = DATA.resolve().parent / "models" / "wilds_rxrx1_erm_seed0"


def main():
    ds = get_dataset("rxrx1", root_dir=str(DATA), download=False)
    split_array = np.asarray(ds.split_array)
    cache = np.load(CACHE / "rxrx1_cache.npz", allow_pickle=True)
    split, row, pred = cache["split"], cache["row"], cache["pred"]

    rows, total, agreed = [], 0, 0
    for name, code in SPLITS.items():
        released = pd.read_csv(RUN_DIR / f"{name}_pred.csv",
                               header=None)[0].values
        order = np.where(split_array == code)[0]
        if len(order) != len(released):
            raise SystemExit(f"{name}: {len(order)} rows against {len(released)} predictions")
        position = {int(r): i for i, r in enumerate(order)}
        mine = split == name
        keep = np.array([int(r) in position for r in row[mine]])
        idx = np.array([position[int(r)] for r in row[mine][keep]])
        same = pred[mine][keep] == released[idx]
        rows.append({"split": name, "samples": int(keep.sum()),
                     "agreement": round(float(same.mean()), 4)})
        total += int(keep.sum())
        agreed += int(same.sum())
    rows.append({"split": "overall", "samples": total,
                 "agreement": round(agreed / total, 4)})
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "rxrx1_prediction_agreement.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
