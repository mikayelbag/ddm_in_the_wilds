"""What the per-domain cap does to the design effect, computed rather than asserted.

Section VII argues that capping Camelyon17 at 4,000 samples per domain and RxRx1 at 400
LOWERS the mean block size and therefore, at fixed rho, lowers the design effect - so
Camelyon17's first rank on Deff is not an artifact of the cap. That argument quotes
uncapped sample counts, which have to come from somewhere a reader can rerun.

Holds rho fixed at its capped value, which is an approximation: uncapping changes the
mix of blocks and so changes rho too. Writes results/uncapped_design_effect.csv.
"""
import collections

import numpy as np
import pandas as pd
from wilds import get_dataset

from paths import DATA, RESULTS

# (key, in-distribution split, the metadata field that names the domain, rho measured on
# the capped stream, number of blocks in the capped stream)
SPECS = [("camelyon17", "id_val", "hospital", 0.193, 30),
         ("rxrx1", "id_test", "experiment", 0.098, 132)]


def main():
    rows = []
    for key, split, domain_field, rho, n_blocks_capped in SPECS:
        ds = get_dataset(key, root_dir=str(DATA), download=False)
        split_array = np.asarray(ds.split_array)
        meta = ds.metadata_array.numpy()
        domain = meta[:, ds.metadata_fields.index(domain_field)]
        idx = np.where(split_array == ds.split_dict[split])[0]
        counts = collections.Counter(domain[idx].tolist())
        sizes = sorted(counts.values())
        total = sum(sizes)
        # Blocks are nested inside domains and the cap does not change how many there are,
        # so the uncapped mean block size scales with the uncapped stream length.
        nb_uncapped = total / n_blocks_capped
        rows.append({"benchmark": key, "split": split,
                     "domain": domain_field, "domains": len(counts),
                     "per-domain min/median/max":
                         f"{sizes[0]}/{int(np.median(sizes))}/{sizes[-1]}",
                     "uncapped n": total,
                     "blocks": n_blocks_capped,
                     "uncapped mean block": round(nb_uncapped, 1),
                     "rho (capped)": rho,
                     "uncapped Deff at fixed rho": round(1 + (nb_uncapped - 1) * rho, 1)})
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "uncapped_design_effect.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
