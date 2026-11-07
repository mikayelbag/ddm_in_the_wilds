"""Which tail map the RQ3 tables and figure read: the pooled one of the runs, or the tuning-only one of rq3_fold_map.py.

    RQ3_MAP=pooled   (default) every file as written by its run
    RQ3_MAP=tuning   rows of the remapped channels, and pairs that touch one, from <run>/fold_map/

KS, MMD, BBSD and the shift tests on PRE's features map their statistic by its tail share among scored positions; the
runs pool every stream of the benchmark, rq3_fold_map.py the tuning streams of each fold alone. With RQ3_MAP=tuning,
swap() replaces in results.csv every row of such a channel, and in paired.csv and paired_m20000.csv every pair that
touches one (detector ANY, the only one the tables read), by the rows of the same run's fold_map/. A run holding a
remapped channel then needs a finished fold_map/ that remapped it. Leave-domain-out, the refit and the online detectors
keep the pooled map: they make their own selection.
"""
import json
import os
from pathlib import Path

import pandas as pd

MODE = os.environ.get("RQ3_MAP", "pooled")
assert MODE in ("pooled", "tuning"), MODE
TAIL_MAPPED = {"ks", "mmd", "bbsd", "ks_uw", "ks_pre", "mmd_uw", "mmd_pre", "ks_sh", "ks_tw", "mmd_sh", "mmd_tw",
               "ks_ax", "ks_act", "ks_hand"}
SUITES = ("shift_features", "shift_controls", "shift_groups")


def run_of(d):
    """The run a result folder belongs to: results/rq3_v2/ or a variant, for itself and its shift suites."""
    d = Path(d)
    return d.parent if d.name in SUITES else d


def swap(frame, d, name):
    """`frame`, read from d/name, with the remapped rows of the run's fold_map/ when RQ3_MAP=tuning."""
    if MODE == "pooled" or frame.empty:
        return frame
    paired = "vs" in frame.columns
    touched = frame["channel"].isin(TAIL_MAPPED) | (frame["vs"].isin(TAIL_MAPPED) if paired else False)
    if not touched.any():
        return frame
    folder = run_of(d) / "fold_map"
    assert (folder / "manifest.json").exists(), f"RQ3_MAP=tuning: {folder} has no finished run"
    remapped = set(json.loads((folder / "manifest.json").read_text())["remapped"])
    need = set(frame.loc[touched, "channel"]) | (set(frame.loc[touched, "vs"]) if paired else set())
    assert need & TAIL_MAPPED <= remapped, f"{folder} lacks {sorted((need & TAIL_MAPPED) - remapped)}"
    new = pd.read_csv(folder / name)
    if paired:
        combos = set(zip(frame.loc[touched, "channel"], frame.loc[touched, "vs"]))
        new = new[[pair in combos for pair in zip(new["channel"], new["vs"])]]
    else:
        new = new[new["channel"].isin(set(frame.loc[touched, "channel"]))]
    columns = [c for c in frame.columns if c in new.columns]
    assert len(columns) == len(frame.columns) or name == "paired_m20000.csv", (name, set(frame.columns) - set(columns))
    return pd.concat([frame[~touched], new[columns]], ignore_index=True)


def read(d, name):
    """pd.read_csv(d / name) through swap()."""
    return swap(pd.read_csv(Path(d) / name), d, name)
