"""What a fixed clock phase does to ADWIN on equally long domains.

    python scripts/adwin_phase_check.py

Runs the code cells of notebooks/rq1.ipynb up to the fold split, then one configuration, the widest
clock at the strictest confidence and minimum window of 1,000, on every intact stream of each benchmark, with the
clock started at the same offset on all of them. Writes results/rq1/adwin_phase.csv: recall, false
alarms per 1,000 and the rotation null at each offset.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT / "notebooks")
nb = json.loads((ROOT / "notebooks" / "rq1.ipynb").read_text())
ns = {"__name__": "rq1_cells"}
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    exec(compile(source, "rq1_cell", "exec"), ns)
    if source.startswith("N_SAMPLED_ORDERS"):
        break
np, pd = ns["np"], ns["pd"]
DELTA_MAX = None
WINDOW = 500
adwin_run, build_stream, ORDERS, PRETTY = ns["adwin_run"], ns["build_stream"], ns["ORDERS"], ns["PRETTY"]
rows = []
for key in ("camelyon17", "terra", "civil"):
    for offset in (0, 256, 512, 1024, 1536, 1952):
        caught = drifts = false_alarms = exposed = 0
        null = 0.0
        rng = np.random.default_rng(1)
        for i in range(len(ORDERS[key])):
            errors, boundaries = build_stream(key, i, "intact", 0)
            alarms = adwin_run(np.ascontiguousarray(errors, dtype=np.int64), 1e-12, 5, 1000, 2048, 2048 - offset if offset else 0)
            j = np.searchsorted(alarms, boundaries)
            hit = sum(int(a < len(alarms) and alarms[a] < b + WINDOW) for a, b in zip(j, boundaries))
            caught += hit; drifts += len(boundaries); false_alarms += len(alarms) - hit; exposed += len(errors)
            for shift in rng.integers(0, len(errors), 100):
                r = np.sort((alarms + shift) % len(errors))
                j = np.searchsorted(r, boundaries)
                null += sum(int(a < len(r) and r[a] < b + WINDOW) for a, b in zip(j, boundaries)) / 100
        rows.append({"benchmark": PRETTY[key], "offset": offset, "recall": caught / drifts,
                     "fa per 1000": 1000 * false_alarms / exposed, "rotation null": null / drifts})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "rq1" / "adwin_phase.csv", index=False)
print(out.round(3).to_string(index=False))
