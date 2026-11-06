"""Which of RDDM's three triggers actually fire on these streams.

Section VII claims RDDM is run outside the regime its defaults were tuned for. That claim
needs numbers rather than an argument from stream length, because the concept counter is
reset by every alarm: a stream can be far longer than `max` and still never reach it.

Writes results/rddm_regime.csv: alarms raised, how often the max-length recomputation
fired, and the largest the stored window ever grew, per benchmark, at the published
defaults.
"""
import numpy as np
import pandas as pd

import streams as S
from rddm import RDDM
from paths import RESULTS

KEYS = ["camelyon17", "rxrx1", "terra"]


def main():
    rows = []
    for key in KEYS:
        errors, _ = S.drift_free_stream(key)
        d, alarms, max_fired, peak = RDDM(), 0, 0, 0
        for e in errors:
            if d.num_inst_concept >= d.max_concept:
                max_fired += 1
            peak = max(peak, len(d.stored))
            if d.update(int(e)) == "drift":
                alarms += 1
                d.reset()
        rows.append({"benchmark": key, "n": len(errors), "alarms": alarms,
                     "mean concept length": round(len(errors) / max(alarms, 1), 1),
                     "max-recomputations": max_fired,
                     "largest stored window": peak,
                     "window cap": d.min_concept, "max cap": d.max_concept})
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "rddm_regime.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
