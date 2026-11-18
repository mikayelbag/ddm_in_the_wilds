"""Recompute RQ3 channels with the current code, compare them with stored signals, and run the notebook on fewer cores.

    RQ3_SIGNALS_NEW=<dir> python scripts/rq3_recompute.py signals px,uw
    RQ3_SIGNALS_NEW=<dir> RQ3_SIGNALS_OLD=<dir> RECOMPUTE_DIFF=<csv> python scripts/rq3_recompute.py compare px,uw
    CHECK_WORKERS=8 python scripts/rq3_recompute.py notebook

signals   loads rq3.ipynb up to its evaluation, as the checks do (rq3_common.load_notebook), and runs the notebook's own
          compute_signals for the channels given, on RQ3_BENCH (default: every benchmark of the run). Signals go to
          RQ3_SIGNALS_NEW, or by default to the run's signal folder (results/rq3/signals/ or results/rq3/<variant>/signals/);
          a stream whose file exists there is not recomputed, so a stopped run resumes and an existing file is never
          rewritten. RQ3_SEED and RQ3_BACKBONE select the run as in the notebook. A smoke shrinks the work with
          RECOMPUTE_PAIRS=100|100,200|100 (window pairs) and RECOMPUTE_ORDERS=<n> (the first n domain orders).
compare   every file of RQ3_SIGNALS_NEW/<channel>/ against the file of the same name in RQ3_SIGNALS_OLD/<channel>/, series by
          series (one per window pair), over the positions from the first window on: largest and mean absolute difference
          and the share of positions that differ by more than 1e-6. Rows per benchmark, channel and window pair, written to
          RECOMPUTE_DIFF (csv), and a VALIDATION line per benchmark and channel; RQ3_BENCH limits the benchmarks
          compared. RECOMPUTE_EXACT=<benchmarks> names the benchmarks whose stored signals must be reproduced to 1e-6
          (those computed after the solver change); the stage exits 1 if one is not, if a new file has no stored twin
          or a different set of series, or if a stored file was not recomputed. RECOMPUTE_SUBSET=1 (a smoke) allows
          fewer files and series than the stored run.
notebook  executes every code cell of rq3.ipynb in order, as `jupyter nbconvert --execute` does, with CHECK_WORKERS worker
          processes (default 8) in place of one per core and a pool that raises when a worker dies
          (rq3_common.ExecutorPool). The code of the cells is not changed; the notebook file and its outputs are not
          rewritten. Every table and figure goes where the notebook sends it.
"""
import json
import os
import sys
import time
from pathlib import Path

from rq3_common import ROOT, ExecutorPool, load_notebook

STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
assert STAGE in ("signals", "compare", "notebook"), f"stage {STAGE!r}: signals, compare or notebook"
TOLERANCE = 1e-6
SUBSET = bool(os.environ.get("RECOMPUTE_SUBSET"))     # a smoke: fewer streams and pairs than the stored run


class Pool(ExecutorPool):
    """ExecutorPool with the unordered map the notebook's stream jobs use."""

    def imap_unordered(self, fn, jobs, chunksize=1):
        from concurrent.futures import as_completed
        futures = [self.executor.submit(fn, job) for job in jobs]
        return (f.result() for f in as_completed(futures))


def signals(channels):
    ns = globals()
    load_notebook(ns)
    ns["Pool"] = Pool
    if os.environ.get("RQ3_SIGNALS_NEW"):
        ns["SIGNAL_DIR"] = Path(os.environ["RQ3_SIGNALS_NEW"])
    if os.environ.get("RECOMPUTE_PAIRS"):
        wanted = [tuple(int(x) for x in p.split("|")) for p in os.environ["RECOMPUTE_PAIRS"].split(",")]
        ns["GRID"] = {k: [p for p in ns["GRID"][k] if p in wanted] for k in ns["GRID"]}
    if os.environ.get("RECOMPUTE_ORDERS"):
        n = int(os.environ["RECOMPUTE_ORDERS"])
        for k in ns["BENCHMARKS"]:
            ns["ORDERS"][k] = ns["ORDERS"][k][:n]
    print(f"signals {channels} of {ns['BENCHMARKS']} (seed {ns['SEED']}, {ns['BACKBONE']}) to {ns['SIGNAL_DIR']}, "
          f"{ns['NJ']} workers; pairs " + "; ".join(f"{k} {len(ns['GRID'][k])}" for k in ns["BENCHMARKS"]), flush=True)
    started = time.time()
    for channel in channels:
        assert ns["memo_ok"](channel), f"{channel} is not a cross-fitted channel with contiguous folds"
        ns["compute_signals"]([channel], ns["BENCHMARKS"])
        print(f"{channel}: done, {time.time() - started:.0f}s", flush=True)


def compare(channels):
    import numpy as np
    import pandas as pd
    new_root, old_root = Path(os.environ["RQ3_SIGNALS_NEW"]), Path(os.environ["RQ3_SIGNALS_OLD"])
    exact = [b for b in os.environ.get("RECOMPUTE_EXACT", "").split(",") if b]
    benches = [b for b in os.environ.get("RQ3_BENCH", "").split(",") if b]
    rows, failures = [], []
    for channel in channels:
        for path in sorted((new_root / channel).glob("*.npz")):
            benchmark, order = path.stem.rsplit("_", 1)
            if benches and benchmark not in benches:
                continue
            old_path = old_root / channel / path.name
            if not old_path.exists():
                failures.append(f"{channel}/{path.name}: no stored file")
                continue
            with np.load(path) as new, np.load(old_path) as old:
                series = [v for v in new.files if v != "seconds"]
                missing = [v for v in series if v not in old.files]
                if missing:
                    failures.append(f"{channel}/{path.name}: stored file lacks {missing}")
                lacking = [v for v in old.files if v != "seconds" and v not in series]
                if lacking and not SUBSET:
                    failures.append(f"{channel}/{path.name}: new file lacks {lacking}")
                for v in series:
                    if v in missing:
                        continue
                    _, R, T = v.split("|")
                    a, b = new[v][int(R) + int(T):].astype(np.float64), old[v][int(R) + int(T):].astype(np.float64)
                    assert len(a) == len(b), (channel, path.name, v)
                    d = np.abs(a - b)
                    rows.append({"benchmark": benchmark, "channel": channel, "R": int(R), "T": int(T), "order": int(order),
                                 "positions": len(d), "max": float(d.max()), "sum": float(d.sum()),
                                 "differ": int((d > TOLERANCE).sum())})
        if not SUBSET:
            failures += [f"{channel}/{p.name}: stored, not recomputed" for p in sorted((old_root / channel).glob("*.npz"))
                         if not (new_root / channel / p.name).exists() and (not benches or p.stem.rsplit("_", 1)[0] in benches)]
    if not rows:
        print("no series compared", flush=True)
        sys.exit(1)
    frame = pd.DataFrame(rows)
    keys = ["benchmark", "channel", "R", "T"]
    table = frame.groupby(keys).agg(streams=("order", "nunique"), positions=("positions", "sum"), max=("max", "max"),
                                    total=("sum", "sum"), differ=("differ", "sum")).reset_index()
    table["mean"] = table["total"] / table["positions"]
    table["share differing"] = table["differ"] / table["positions"]
    table = table[keys + ["streams", "positions", "max", "mean", "share differing"]]
    if os.environ.get("RECOMPUTE_DIFF"):
        Path(os.environ["RECOMPUTE_DIFF"]).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(os.environ["RECOMPUTE_DIFF"], index=False)
        print(f"wrote {os.environ['RECOMPUTE_DIFF']} ({len(table)} rows)", flush=True)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4g}"), flush=True)
    for (benchmark, channel), g in frame.groupby(["benchmark", "channel"]):
        worst, mean = g["max"].max(), g["sum"].sum() / g["positions"].sum()
        share = g["differ"].sum() / g["positions"].sum()
        print(f"VALIDATION {channel} {benchmark}: {g['order'].nunique()} streams, {len(g)} series, max |new - old| "
              f"{worst:.4g}, mean {mean:.4g}, {share:.1%} of positions differ", flush=True)
        if benchmark in exact and worst > TOLERANCE:
            failures.append(f"{channel} {benchmark}: stored signals postdate the solver change but differ by {worst:.4g}")
    for line in failures:
        print(f"FAILED {line}", flush=True)
    sys.exit(1 if failures else 0)


def notebook():
    import matplotlib
    matplotlib.use("Agg")
    workers = int(os.environ.get("CHECK_WORKERS", 8))
    notebook_file = ROOT / "notebooks" / "rq3.ipynb"
    os.chdir(notebook_file.parent)
    ns = globals()      # the module's namespace, as load_notebook does, so that worker processes find the functions
    cells = [c for c in json.loads(notebook_file.read_text())["cells"] if c["cell_type"] == "code"]
    for i, cell in enumerate(cells):
        started = time.time()
        exec(compile("".join(cell["source"]), f"rq3_cell_{i}", "exec"), ns)
        for name in ("N_JOBS", "NJ"):
            if name in ns:
                ns[name] = workers
        if "Pool" in ns:
            ns["Pool"] = Pool
        print(f"== cell {i + 1}/{len(cells)} done, {time.time() - started:.0f}s", flush=True)


if STAGE == "signals":
    signals(sys.argv[2].split(","))
elif STAGE == "compare":
    compare(sys.argv[2].split(","))
else:
    notebook()
