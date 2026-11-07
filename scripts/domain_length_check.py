"""RQ1 with unequal domain lengths.

    python scripts/domain_length_check.py

Every domain in the paper's streams has the same length, so changes arrive at equal intervals. This
reruns notebooks/rq1.ipynb, selection included, with each domain of each order resized by a factor drawn
log-uniformly from [1/2, 2]: rows are removed at random, or repeated in place, keeping their order. The
detection window stays as it is. Tables go to results/rq1/lengths/.

A last cell scores a memoryless alarm, each sample alarming with probability 1/L, on both layouts, to
separate what the even spacing of the periodic alarm buys from what its rate buys.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "notebooks" / "rq1_lengths.ipynb"

VARIANT = ('VARIANT = f"seed{SEED}" if SEED else ""', 'VARIANT = "lengths"')
PARTS = ("""    parts = [arrange_segment(SEGMENTS[benchmark][d], BLOCKS[benchmark][d], arm, rng)
             for d in domain_order]
""", """    parts = [arrange_segment(*resized(benchmark, order_index, j, d), arm, rng)
             for j, d in enumerate(domain_order)]
""")
RESIZED = '''RESIZE = True
LENGTH_RANGE = 2.0


def resized(benchmark, order_index, position, domain):
    """One domain's rows at a random length, the same in every arm and replicate of this order."""
    errors, blocks = SEGMENTS[benchmark][domain], BLOCKS[benchmark][domain]
    if not RESIZE:
        return errors, blocks
    rng = np.random.default_rng((SEED, 9173, BENCHMARKS.index(benchmark), order_index, position))
    n = int(round(len(errors) * LENGTH_RANGE ** rng.uniform(-1, 1)))
    if n <= len(errors):
        rows = rng.choice(len(errors), n, replace=False)
    else:
        rows = np.r_[np.arange(len(errors)), rng.integers(len(errors), size=n - len(errors))]
    rows = np.sort(rows)
    return errors[rows], blocks[rows]


'''
MEMORYLESS = r'''
def memoryless_job(job):
    benchmark, period, resize = job
    global RESIZE
    RESIZE = resize
    rng = np.random.default_rng(SEED + 811 + int(period))
    out = np.zeros(6)
    for i in range(len(ORDERS[benchmark])):
        errors, boundaries = build_stream(benchmark, i, "intact", 0)
        for _ in range(20):
            alarms = np.flatnonzero(rng.random(len(errors)) < 1.0 / period)
            r = score_alarms(alarms, boundaries, DELTA_MAX[benchmark], len(errors))
            out += (r["n_drifts"], r["n_caught"], 0, 0, r["false_alarms"], r["exposed"])
    return out


jobs = [(k, int(L), z) for k in BENCHMARKS for L in PERIODS for z in (False, True)]
with Pool(N_JOBS) as pool:
    stats = dict(zip(jobs, pool.map(memoryless_job, jobs, chunksize=4)))
RESIZE = True
rows = []
for key in BENCHMARKS:
    for resize in (False, True):
        s = np.array([stats[(key, int(L), resize)] for L in PERIODS])
        recall = s[:, 1] / s[:, 0]
        arl0 = s[:, 5] / np.maximum(s[:, 4], 1)
        for A in ARL0_TARGETS:
            ok = np.flatnonzero((arl0 >= A) & (arl0 <= BAND_WIDTH * A))
            if len(ok):
                j = ok[np.argmax(recall[ok])]
                rows.append({"benchmark": PRETTY[key], "layout": "varied" if resize else "equal", "target": A,
                             "period": int(PERIODS[j]), "recall": recall[j], "achieved arl0": arl0[j]})
save_table(pd.DataFrame(rows), "memoryless_reference")
'''


def lines(text):
    return text.splitlines(keepends=True)


nb = json.loads((ROOT / "notebooks" / "rq1.ipynb").read_text())
done = 0
for cell in nb["cells"]:
    cell.pop("outputs", None) if cell["cell_type"] != "code" else cell.update(outputs=[], execution_count=None)
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    for old, new in (VARIANT, PARTS):
        if old in source:
            source = source.replace(old, new)
            done += 1
    if "def build_stream" in source:
        source = source.replace("def stream_seed(", RESIZED + "def stream_seed(")
    cell["source"] = lines(source)
assert done == 2, done
nb["cells"].append({"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                    "source": lines(MEMORYLESS)})
TARGET.write_text(json.dumps(nb, indent=1))
subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                "--ExecutePreprocessor.timeout=-1", str(TARGET)], check=True, cwd=ROOT)
