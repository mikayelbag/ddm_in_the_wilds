"""The whitening ablation at T = 100 (ESM tab:rq3ablation, top panel) with UW and CF read from converged signals.

    PAPER_DIR=<paper folder> python scripts/review_dec14_ablation_converged.py          # run, then table
    ABL_OUT=<scratch> python scripts/review_dec14_ablation_converged.py run camelyon17              # smoke, one benchmark
    PAPER_DIR=... python scripts/review_dec14_ablation_converged.py table                           # table only

The stored ablation (results/rq3/ablation, rq3.ipynb section 9) read UW and CF signals written on 2026-10-28, when the
cross-fitted logistic regression was fitted by scikit-learn's lbfgs stopped at 200 iterations; its controls (PRE,
total, placebo, AX) were written on 2026-11-06 with the converged Newton solver. This script repeats that run with the
same notebook code, streams, window pairs (T = 100: (100, 100), (200, 100), (400, 100); two on RxRx1), folds, budgets,
selection (detector ANY and every single detector, band [A, 3A]), held-out scoring and paired stream bootstrap
(N_BOOTSTRAP of the notebook, generators per benchmark), with one change: the UW and CF signals are the converged ones
of the batch-claim run's intact arrangement (results/batch_claim/full/<benchmark>/signals/intact/{uw,px}; equal to the
leak-free run's uw@b and to the converged in-sample UW of tab:batchclaim and tab:lfinsample). The other channels read
the stored signals (results/rq3/signals/{pre,tw,sh,ax}; the paper's channels from results/rq3/signals/paper), so their
rows must reproduce the stored ablation exactly; `table` checks that, and checks UW's and CF's ANY rows against the
batch-claim intact results.

Ahead / behind UW: Holm over all benchmarks and targets of one channel against UW in one mode, at alpha 0.05, as
paper_rq3_tables.py does for tab:rq3ablation. Each benchmark runs in its own process (RQ3_BENCH=<benchmark>), which
loads that benchmark alone; the bootstrap generators are per benchmark, so the run equals a joint one.

Outputs in results/review_dec14/ablation_converged/: signals/ (relative links, no copies), runs/<benchmark>/,
results.csv, paired.csv, chosen_configs.csv.gz, holm.csv, checks.json, MANIFEST.json; PAPER_DIR/review_dec14_ablation.tex.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REV_HERE = Path(__file__).resolve().parent
REV_CODE = REV_HERE.parent
REV_OUT = Path(os.environ.get("ABL_OUT", REV_CODE / "results" / "review_dec14" / "ablation_converged"))
REV_BENCH = ["camelyon17", "rxrx1", "terra", "civil", "iwildcam", "fmow"]
REV_CONVERGED = REV_CODE / "results" / "batch_claim" / "full"
REV_STORED = REV_CODE / "results" / "rq3" / "signals"
REV_OLD = REV_CODE / "results" / "rq3" / "ablation"
REV_FIXED = ["pre", "tw", "sh", "ax"]
REV_SWAPPED = ["uw", "px"]
REV_WORKERS = int(os.environ.get("CHECK_WORKERS", 4))


def rel(p):
    return os.path.relpath(p, REV_CODE)


def stage_signals():
    """SIGNAL_DIR for the run: the stored controls as directory links, UW and CF as per-file links to the converged."""
    sig = REV_OUT / "signals"
    sig.mkdir(parents=True, exist_ok=True)
    for ch in REV_FIXED:
        link = sig / ch
        if not link.exists():
            os.symlink(os.path.relpath(REV_STORED / ch, sig), link)
    for ch in REV_SWAPPED:
        (sig / ch).mkdir(exist_ok=True)
        for b in REV_BENCH:
            src = REV_CONVERGED / b / "signals" / "intact" / ch
            for f in sorted(src.glob(f"{b}_*.npz")):
                link = sig / ch / f.name
                if not link.exists():
                    os.symlink(os.path.relpath(f, sig / ch), link)
    return sig


def run(key):
    os.environ["RQ3_BENCH"] = key
    os.environ["CHECK_WORKERS"] = str(REV_WORKERS)
    sys.path.insert(0, str(REV_HERE))
    from rq3_common import load_notebook
    ns = globals()
    load_notebook(ns)                      # functions must live in __main__ so the forked workers find them
    assert ns["BENCHMARKS"] == [key], ns["BENCHMARKS"]
    ns["SIGNAL_DIR"] = REV_OUT / "signals"
    ns["GRID"] = {k: [p for p in ns["GRID"][k] if p in ns["ABLATION_PAIRS"]] for k in ns["GRID"]}
    ns["RESULTS"] = REV_OUT / "runs" / key
    ns["RESULTS"].mkdir(parents=True, exist_ok=True)
    started = time.time()
    ns["evaluate"](["px", "uw"] + ns["ABLATIONS"])
    (ns["RESULTS"] / "run.json").write_text(json.dumps({
        "benchmark": key, "seed": int(ns["SEED"]), "grid": [list(p) for p in ns["GRID"][key]],
        "budgets": [float(a) for a in ns["ARL0_TARGETS"]], "recall targets": list(ns["RECALL_TARGETS"]),
        "bootstrap": int(ns["N_BOOTSTRAP"]), "folds": int(ns["N_FOLDS"]), "workers": REV_WORKERS,
        "seconds": round(time.time() - started)}, indent=1))


def holm(p):
    import numpy as np
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def signed(p):
    """+1 / -1 / 0 per paired ANY row against UW: Holm-adjusted, alpha 0.05."""
    import numpy as np
    better = np.where(p["mode"] == "budget", p["recall diff"] > 0, p["fa diff"] < 0)
    return np.where(p["p holm"] < 0.05, np.where(better, 1, -1), 0)


def with_holm(paired):
    import numpy as np
    p = paired[paired["detector"] == "ANY"].copy()
    p["p"] = np.where(p["mode"] == "budget", p["recall p"], p["fa p"])
    p["p holm"] = p.groupby(["channel", "vs", "mode"])["p"].transform(holm)
    p["sign"] = signed(p)
    return p


def table():
    import numpy as np
    import pandas as pd
    runs = REV_OUT / "runs"
    have = [b for b in REV_BENCH if (runs / b / "paired.csv").exists()]
    res = pd.concat([pd.read_csv(runs / b / "results.csv") for b in have], ignore_index=True)
    par = pd.concat([pd.read_csv(runs / b / "paired.csv") for b in have], ignore_index=True)
    cho = pd.concat([pd.read_csv(runs / b / "chosen_configs.csv") for b in have], ignore_index=True)
    res.to_csv(REV_OUT / "results.csv", index=False)
    par.to_csv(REV_OUT / "paired.csv", index=False)
    cho.to_csv(REV_OUT / "chosen_configs.csv.gz", index=False)
    names = sorted(set(res["benchmark"]))
    old_res = pd.read_csv(REV_OLD / "results.csv")
    old_res = old_res[old_res["benchmark"].isin(names)]
    key = ["benchmark", "channel", "detector", "mode", "target"]

    # 1. channels whose signals did not change reproduce the stored ablation
    checks = {}
    fixed = ["error", "c2st", "c2stfg"] + REV_FIXED
    a = res[res["channel"].isin(fixed)].merge(old_res[old_res["channel"].isin(fixed)], on=key, suffixes=("", " old"),
                                               validate="one_to_one")
    checks["unchanged channels: rows compared"] = int(len(a))
    checks["unchanged channels: rows in stored run"] = int(old_res["channel"].isin(fixed).sum())
    checks["unchanged channels: max |recall - stored|"] = float((a["recall"] - a["recall old"]).abs().max())
    checks["unchanged channels: max |FA/1000 - stored|"] = float((a["fa per 1000"] - a["fa per 1000 old"]).abs().max())
    checks["unchanged channels: picks differ"] = int((a["variants"] != a["variants old"]).sum()
                                                     + (a["detectors"] != a["detectors old"]).sum())

    # 2. UW and CF: ANY at the strict budgets against the batch-claim intact run (converged, same streams)
    strict = [2000.0, 5000.0, 10000.0]
    full_name = {"camelyon17": "Camelyon17", "rxrx1": "RxRx1", "terra": "Terra Incognita", "civil": "CivilComments",
                 "iwildcam": "iWildCam", "fmow": "fMoW"}
    rows = []
    for b in have:
        bc = pd.read_csv(REV_CONVERGED / b / "arrange" / "intact" / "results.csv")
        for ch in REV_SWAPPED:
            for t in strict:
                mine = res[(res["benchmark"] == full_name[b]) & (res["channel"] == ch) & (res["detector"] == "ANY")
                           & (res["mode"] == "budget") & (res["target"] == t)]
                assert len(mine) == 1
                theirs = bc[(bc["channel"] == ch) & (bc["detector"] == "ANY") & (bc["target"] == t)]
                if "mode" in bc:
                    theirs = theirs[theirs["mode"] == "budget"]
                assert len(theirs) == 1
                rows.append({"benchmark": b, "channel": ch, "target": t, "recall": float(mine["recall"].iloc[0]),
                             "batch-claim recall": float(theirs["recall"].iloc[0]) if len(theirs) else np.nan})
    bcc = pd.DataFrame(rows)
    checks["UW/CF strict ANY vs batch-claim intact: max |diff|"] = float((bcc["recall"] - bcc["batch-claim recall"]).abs().max())

    # 3. the stored ablation's counts, recomputed here, reproduce tab:rq3ablation (top panel)
    old_p = with_holm(pd.read_csv(REV_OLD / "paired.csv"))
    new_p = with_holm(par)
    new_p.to_csv(REV_OUT / "holm.csv", index=False)
    cols = [("uw", "UW"), ("sh", "placebo"), ("tw", "total"), ("pre", "PRE"), ("ax", "AX"), ("px", "CF"),
            ("c2stfg", "C2ST-G")]
    pretty = {"Camelyon17": "Camelyon17", "RxRx1": "RxRx1", "Terra Incognita": "Terra Inc.",
              "CivilComments": "CivilCom.", "iWildCam": "iWildCam", "fMoW": "fMoW"}
    order = [b for b in pretty if b in names]
    five = [b for b in order if b != "fMoW"]

    def strict_mean(r, b, ch):
        s = r[(r["benchmark"] == b) & (r["channel"] == ch) & (r["detector"] == "ANY") & (r["mode"] == "budget")
              & r["target"].isin(strict)]
        return float(s["recall"].mean())

    def tally(s):
        s = np.asarray(s)
        return f"{int((s > 0).sum())}/{int((s < 0).sum())}"

    def counts(p, b, ch, mode="budget"):
        g = p[(p["benchmark"] == b) & (p["channel"] == ch) & (p["vs"] == "uw") & (p["mode"] == mode)]
        if mode == "budget":
            g = g[g["target"].isin(strict)]
        return g["sign"].values

    summary = {"benchmark": [], "channel": [], "strict recall": [], "stored strict recall": [], "ahead/behind UW": [],
               "stored ahead/behind UW": []}
    for b in order:
        for ch, _ in cols:
            summary["benchmark"].append(b)
            summary["channel"].append(ch)
            summary["strict recall"].append(strict_mean(res, b, ch))
            summary["stored strict recall"].append(strict_mean(old_res, b, ch))
            summary["ahead/behind UW"].append("" if ch == "uw" else tally(counts(new_p, b, ch)))
            summary["stored ahead/behind UW"].append("" if ch == "uw" else tally(counts(old_p, b, ch)))
    summary = pd.DataFrame(summary)
    summary.to_csv(REV_OUT / "strict_summary.csv", index=False)

    # 4. the ESM table: as the top panel of tab:rq3ablation, UW and CF converged
    body = []
    for b in order:
        cells = [pretty[b]]
        for ch, _ in cols:
            v = f"{strict_mean(res, b, ch):.3f}"
            cells.append(v if ch == "uw" else f"{v} ({tally(counts(new_p, b, ch))})")
        body.append(" & ".join(cells) + r" \\")
    body.append(r"\midrule")
    body.append("mean of five & " + " & ".join(f"{np.mean([strict_mean(res, b, ch) for b in five]):.3f}"
                                               for ch, _ in cols) + r" \\")
    for mode, label, n in (("budget", "strict budgets", 3), ("recall", "recall targets", 6)):
        tot = {ch: np.concatenate([counts(new_p, b, ch, mode) for b in order]) for ch, _ in cols if ch != "uw"}
        sizes = {len(v) for v in tot.values()}
        if len(sizes) != 1:
            continue
        body.append(f"{label}, of {sizes.pop()} &  & " + " & ".join(tally(tot[ch]) for ch, _ in cols if ch != "uw")
                    + r" \\")
    d_pl = np.mean([strict_mean(res, b, "uw") - strict_mean(res, b, "sh") for b in five])
    lines = [r"\begin{table}[h]", r"\centering\footnotesize",
             r"\caption{What the whitening adds at $T = 100$, with UW and CF from the converged solver of"
             r" Tables~\ref{tab:batchclaim} and~\ref{tab:lfinsample}: strict recall, in sample, seed 0, the window pairs"
             r" with $T = 100$ (two on RxRx1). Streams, selection, scoring and the paired stream bootstrap are those of the"
             r" top panel of Table~\ref{tab:rq3ablation}, and the recalls in the placebo, total, PRE, AX and C2ST-G"
             r" columns are its recalls, with their counts tested against the converged UW; only UW's and CF's signals"
             r" differ. In parentheses: strict budgets of three at which the channel"
             r" is ahead of / behind UW, Holm-adjusted over all budgets of one channel against UW; the last two rows sum"
             r" them over the benchmarks, and at a recall target ahead means fewer false alarms. UW minus placebo, mean"
             r" of five: " + f"{d_pl:+.3f}" + r".}\label{tab:rq3ablationconv}",
             r"\begin{tabular}{@{}l" + "c" * len(cols) + r"@{}}", r"\toprule",
             " & " + " & ".join(n for _, n in cols) + r" \\", r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}",
                                                                                     r"\end{table}"]
    tex = "% generated by ddm_in_the_wilds/scripts/review_dec14_ablation_converged.py -- do not edit\n" + "\n".join(lines) + "\n"
    if os.environ.get("PAPER_DIR"):
        (Path(os.environ["PAPER_DIR"]) / "review_dec14_ablation.tex").write_text(tex)
    (REV_OUT / "review_dec14_ablation.tex").write_text(tex)
    checks["benchmarks"] = have
    (REV_OUT / "checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))
    print(summary.to_string())
    runs_meta = {b: json.loads((runs / b / "run.json").read_text()) for b in have}
    (REV_OUT / "MANIFEST.json").write_text(json.dumps({
        "script": "scripts/review_dec14_ablation_converged.py",
        "purpose": "tab:rq3ablation top panel (T = 100) with converged UW and CF signals",
        "inputs": {"uw, px (converged)": rel(REV_CONVERGED) + "/<benchmark>/signals/intact/{uw,px}",
                   "pre, tw, sh, ax (stored)": rel(REV_STORED) + "/{pre,tw,sh,ax}",
                   "error, c2st (stored)": rel(REV_STORED) + "/paper",
                   "stored ablation, for the checks": rel(REV_OLD),
                   "notebook": "notebooks/rq3.ipynb (rq3_common.load_notebook)"},
        "selection": "notebook evaluate(): detector ANY and each detector, tuning folds, band [A, 3A], held-out fold",
        "multiplicity": "Holm over benchmarks and targets per (channel, vs UW, mode), alpha 0.05",
        "runs": runs_meta,
        "outputs": ["signals/", "runs/<benchmark>/", "results.csv", "paired.csv", "chosen_configs.csv.gz",
                    "holm.csv", "strict_summary.csv", "checks.json", "review_dec14_ablation.tex",
                    "PAPER_DIR/review_dec14_ablation.tex"]}, indent=1))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage == "run":
        stage_signals()
        run(sys.argv[2])
    elif stage == "table":
        table()
    elif stage == "all":
        stage_signals()
        for b in REV_BENCH:
            if (REV_OUT / "runs" / b / "run.json").exists():
                continue
            t0 = time.time()
            subprocess.run([sys.executable, "-B", __file__, "run", b], check=True)
            print(f"== {b} done in {time.time() - t0:.0f}s", flush=True)
        table()
    else:
        raise ValueError(stage)
