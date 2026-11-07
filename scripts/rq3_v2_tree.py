"""Finish results/rq3_v2/ so that it reads as a complete results/rq3/.

    python scripts/rq3_v2_tree.py

After the uncapped runs: results/rq3_v2/ holds the files those runs corrected. This script
- merges domain_checks/: rows without a shift test come from results/rq3/, rows with one from the rerun, whose counts
  for the other channels must equal the old ones;
- checks selection_checks.csv the same way, and that its normal rows of the other channels match;
- links every other result file of results/rq3/ into the same place under results/rq3_v2/, signals left out, and the
  notebook's headline summaries (headline.csv, rq3_headline_rows.tex), whose shift-test columns are the capped run's
  and which no table reads.

Then the tables and the figure read the corrected tree with no other change:

    RQ3_RESULTS=results/rq3_v2 python scripts/paper_rq3_tables.py
    RQ3_RESULTS=results/rq3_v2 python scripts/fig_rq3_paper.py

Nothing under results/rq3/ is written.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "results" / "rq3"
NEW = Path(os.environ.get("RQ3_OUT", ROOT / "results" / "rq3_v2"))
TESTS = ["ks", "mmd", "bbsd"]
STALE = {"headline.csv", "rq3_headline_rows.tex"}   # capped shift tests, not rebuilt from the uncapped run


def uncorrected(frame):
    mask = frame["channel"].isin(TESTS)
    if "vs" in frame:
        mask |= frame["vs"].isin(TESTS)
    return frame[~mask]


def merge_checks(name, keys, compare):
    """Rows of `name` under domain_checks/: the rerun's for the shift tests, the first run's for the rest."""
    path = NEW / "domain_checks" / name
    old, new = pd.read_csv(OLD / "domain_checks" / name), pd.read_csv(path)
    a, b = uncorrected(old).sort_values(keys).reset_index(drop=True), uncorrected(new).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[keys + compare], b[keys + compare])
    pd.concat([a, new[~new.index.isin(uncorrected(new).index)]], ignore_index=True).to_csv(path, index=False)
    print(f"{name}: {len(a):,} rows kept, {len(new) - len(b):,} new")


merge_checks("leave_domain_out.csv", ["benchmark", "channel", "target"], ["recall shared", "recall unseen", "fa per 1000 unseen"])
merge_checks("domain_inference.csv", ["benchmark", "channel", "vs", "target"], ["recall", "ref recall", "diff"])

selection = uncorrected(pd.read_csv(NEW / "selection_checks.csv"))
keys = ["benchmark", "channel", "target", "rule"]
pd.testing.assert_frame_equal(selection.sort_values(keys).reset_index(drop=True),
                              uncorrected(pd.read_csv(OLD / "selection_checks.csv")).sort_values(keys).reset_index(drop=True))
print(f"selection_checks.csv: {len(selection):,} rows of the other channels equal the first run")

linked = 0
for path in OLD.rglob("*"):
    relative = path.relative_to(OLD)
    if path.is_dir() or "signals" in relative.parts[:-1] or path.name in STALE:
        continue
    target = NEW / relative
    if target.exists() or target.is_symlink():
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.relpath(path, target.parent), target)
    linked += 1
print(f"{linked} files linked from results/rq3/")
