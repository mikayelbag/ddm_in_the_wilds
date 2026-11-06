"""Alarm rates of the five detectors at their published settings, on the intact streams.

    python scripts/published_settings.py

Runs the code cells of notebooks/rq1.ipynb up to the fold split. Writes
results/rq1/published_settings.csv: alarms per 1,000 samples per benchmark and detector.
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
PUBLISHED = {
    "DDM": {"drift_level": 3.0, "warn_level": 2.0, "min_instances": 30},
    "EDDM": {"drift_level": 0.90, "warn_level": 0.95, "min_errors": 30},
    "RDDM": {"drift_level": 2.258, "warn_level": 1.773, "min_instances": 129, "max_concept": 40000,
             "min_concept": 7000, "warn_limit": 1400},
    "ADWIN": {"delta": 0.002, "min_window": 10, "clock": 32},
    "KSWIN": {"alpha": 0.005, "window_size": 100, "stat_size": 30, "seed": 0},
}
rows = []
for key in ns["BENCHMARKS"]:
    for det, config in PUBLISHED.items():
        alarms = samples = 0
        for i in range(len(ns["ORDERS"][key])):
            errors, _ = ns["build_stream"](key, i, "intact", 0)
            alarms += len(ns["run_detector"](errors, (det, config), stream=i))
            samples += len(errors)
        rows.append({"benchmark": ns["PRETTY"][key], "detector": det, "alarms per 1000": 1000 * alarms / samples})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "rq1" / "published_settings.csv", index=False)
print(out.pivot(index="benchmark", columns="detector", values="alarms per 1000").round(2).to_string())
