"""What the RQ3 checks share: the notebook's code, and a pool that fails when a worker dies.

Used by rq3_save_picks.py, rq3_block_alarms.py, rq3_extra_channels.py and rq3_uw_refit.py. `RQ3_OUT` sends a
check's output somewhere else, which is how the smoke runs keep clear of results/.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = Path(__file__).resolve().parent.parent


class ExecutorPool:
    """multiprocessing.Pool's calls on a ProcessPoolExecutor: a killed worker raises, Pool.map would hang."""

    def __init__(self, workers):
        self.executor = ProcessPoolExecutor(workers)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.executor.shutdown()

    def map(self, fn, jobs, chunksize=1):
        return list(self.executor.map(fn, jobs, chunksize=chunksize))

    def imap(self, fn, jobs, chunksize=1):
        return self.executor.map(fn, jobs, chunksize=chunksize)


def load_notebook(ns, patch=None):
    """Run rq3.ipynb's cells up to the main evaluation in the namespace `ns`, signals not recomputed. `patch` may
    rewrite a cell's source first. Workers come from CHECK_WORKERS and tables from `save_table` go to ns["RESULTS"]."""
    os.chdir(ROOT / "notebooks")
    for i, cell in enumerate(json.loads((ROOT / "notebooks" / "rq3.ipynb").read_text())["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or source.startswith("started = time.time()\ncompute_signals"):
            continue
        if source.startswith("RES, PAIRED = evaluate"):
            break
        exec(compile(patch(source) if patch else source, f"rq3_cell_{i}", "exec"), ns)
    ns["Pool"] = ExecutorPool
    ns["NJ"] = int(os.environ.get("CHECK_WORKERS", 8))

    def save_table(frame, name):
        frame.to_csv(ns["RESULTS"] / f"{name}.csv", index=False)
        print(f"wrote {ns['RESULTS'].name}/{name}.csv ({len(frame):,} rows)", flush=True)
        return frame

    ns["save_table"] = save_table


def out_dir(default):
    """`default`, or RQ3_OUT when a smoke run sets it."""
    path = Path(os.environ.get("RQ3_OUT", default))
    path.mkdir(parents=True, exist_ok=True)
    return path


def link_signals(signal_dir, source_dir, channels):
    """Make finished signals of `channels` visible in `signal_dir`, so a run reads them without a copy."""
    signal_dir.mkdir(parents=True, exist_ok=True)
    for channel in channels:
        link = signal_dir / channel
        if not link.exists():
            os.symlink(os.path.relpath(source_dir / channel, signal_dir), link)
