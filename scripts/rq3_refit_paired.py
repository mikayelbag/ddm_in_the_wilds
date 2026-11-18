"""Paired stream-bootstrap intervals for the refit of leave-domain-out selection: UW against the KS tests on PRE's features.

    python scripts/rq3_refit_paired.py

Reads the stream rows that `REFIT_STREAMS=1 python scripts/rq3_uw_refit.py` and `REFIT_STREAMS=1 RQ3_V2=1 python
scripts/rq3_shift_refit.py` write to results/rq3_v2/domain_checks_refit/, which cover Camelyon17, Terra Incognita,
CivilComments and fMoW. RxRx1 and iWildCam need no refit (no stream domain is in their PRE), so their rows are the
selection-only ones of results/rq3_v2/domain_checks/lod_streams.csv.gz (UW) and domain_checks_shift/lod_streams.csv.gz
(the KS tests), as Table rq3refit reads them.

For each of "unseen" (withheld from selection) and "refit" (withheld from selection and from every fit on PRE), UW is
paired with ks_uw (whitened KS) and ks_pre (KS on PRE): the same streams are drawn for both channels, 2 000 draws per
benchmark, as rq3_domain_checks.paired_intervals does. Rows per benchmark and budget, and "strict mean": the mean over
the strict budgets of the six benchmarks, the number Table rq3refit gives.

Writes results/rq3_v2/domain_checks_refit/refit_paired.csv. Before that it checks that the point means of the strict
budgets equal the ones Table rq3refit is built from: UW's from domain_checks/uw_refit.csv (rates pooled over the groups by
their changes) where a benchmark was refitted and from domain_checks/leave_domain_out.csv where not, the KS tests' from
domain_checks_shift/shift_refit.csv and leave_domain_out.csv likewise.

LOD_MODE=recall pairs the fixed-recall runs instead (the *_recall stream files of rq3_uw_refit.py and rq3_shift_refit.py
with LOD_MODE=recall, and lod_streams.csv.gz of domain_checks_shift_recall/ for every benchmark not refitted) and writes
refit_paired_recall.csv. Its summary rows ("recall mean") are the mean over the six recall targets of the six
benchmarks; the difference to read there is in false alarms at matched targets. There are no table values to check
against yet, so the point means are printed, and each must equal the mean of the matching rows of uw_refit_recall.csv,
shift_refit_recall.csv and leave_domain_out.csv of domain_checks_shift_recall/.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "results" / "rq3_v2"
OUT = V2 / "domain_checks_refit"
N_DRAWS, SEED = 2000, 7003
MODE = os.environ.get("LOD_MODE", "budget")
assert MODE in ("budget", "recall"), MODE
SFX = "" if MODE == "budget" else "_recall"
STRICT = (2000, 5000, 10000) if MODE == "budget" else (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
SUMMARY = "strict mean" if MODE == "budget" else "recall mean"
COLS = ["changes", "caught", "false alarms", "exposed"]


def expected(covered, benches):
    """Strict-budget mean recall of each channel and selection, from the files Table rq3refit reads."""
    uw = pd.read_csv(V2 / "domain_checks" / "uw_refit.csv")
    shift = pd.read_csv(V2 / "domain_checks_shift" / "shift_refit.csv")
    lod = pd.concat([pd.read_csv(V2 / "domain_checks" / "leave_domain_out.csv").query("channel == 'uw'"),
                     pd.read_csv(V2 / "domain_checks_shift" / "leave_domain_out.csv").query("channel in ['ks_uw', 'ks_pre']")])
    out = {}
    for sel in ("unseen", "refit"):
        for ch in ("uw", "ks_uw", "ks_pre"):
            values = []
            for b in benches:
                for A in STRICT:
                    if ch == "uw" and b in covered:
                        g = uw[(uw["benchmark"] == b) & (uw["target"] == A)]
                        values.append((g["changes"] * g[f"recall {sel}"]).sum() / g["changes"].sum())
                        continue
                    g = shift[(shift["benchmark"] == b) & (shift["channel"] == ch) & (shift["target"] == A)] if ch != "uw" else shift.iloc[:0]
                    if len(g):
                        values.append(float(g[f"recall {sel}"].iloc[0]))
                    else:
                        g = lod[(lod["benchmark"] == b) & (lod["channel"] == ch) & (lod["target"] == A)]
                        assert len(g) == 1, (b, ch, A)
                        values.append(float(g["recall unseen"].iloc[0]))
            out[(ch, sel)] = float(np.mean(values))
    return out


def load():
    refit = pd.concat([pd.read_csv(OUT / f"uw_refit{SFX}_streams.csv.gz"), pd.read_csv(OUT / f"shift_refit{SFX}_streams.csv.gz")])
    covered = set(refit["benchmark"])
    if MODE == "budget":
        lod = pd.concat([pd.read_csv(V2 / "domain_checks" / "lod_streams.csv.gz").query("channel == 'uw'"),
                         pd.read_csv(V2 / "domain_checks_shift" / "lod_streams.csv.gz").query("channel in ['ks_uw', 'ks_pre']")])
    else:
        lod = pd.read_csv(V2 / "domain_checks_shift_recall" / "lod_streams.csv.gz").query("channel in ['uw', 'ks_uw', 'ks_pre']")
    lod = lod[~lod["benchmark"].isin(covered)]
    rest = pd.concat([lod.assign(selection=s) for s in ("unseen", "refit")])
    return pd.concat([refit, rest], ignore_index=True)


def main():
    assert not (OUT / f"refit_paired{SFX}.csv").exists(), f"{OUT} holds a finished run"
    streams = load()
    sums = streams.groupby(["selection", "benchmark", "channel", "target", "stream"])[COLS].sum()
    rng = np.random.default_rng(SEED)
    benches = sorted(streams["benchmark"].unique())
    ids = {b: np.sort(streams.loc[streams["benchmark"] == b, "stream"].unique()) for b in benches}
    draws = {b: rng.integers(0, len(ids[b]), size=(N_DRAWS, len(ids[b]))) for b in benches}
    if MODE == "budget":
        refitted = set(pd.read_csv(OUT / "uw_refit_streams.csv.gz", usecols=["benchmark"])["benchmark"])
        want = expected(refitted, benches)

    def replicate(sel, b, ch, A):
        t = sums.loc[(sel, b, ch, A)].reindex(ids[b], fill_value=0).to_numpy(float)
        pick = lambda x: x[draws[b]].sum(1)
        point = (t[:, 1].sum() / t[:, 0].sum(), 1000 * t[:, 2].sum() / t[:, 3].sum())
        return point, pick(t[:, 1]) / np.maximum(pick(t[:, 0]), 1), 1000 * pick(t[:, 2]) / np.maximum(pick(t[:, 3]), 1)

    two_sided = lambda x: min(1.0, 2 * (1 + min((x <= 0).sum(), (x >= 0).sum())) / (len(x) + 1))
    rows = []
    for sel in ("unseen", "refit"):
        cells = {(b, A) for (s, b, ch, A, _) in sums.index if s == sel}
        for ch in ("uw", "ks_uw", "ks_pre"):
            strict = [(b, A) for b, A in sorted(cells) if A in STRICT]
            mean = np.mean([replicate(sel, b, ch, A)[0][0] for b, A in strict])
            if MODE == "budget":
                assert abs(mean - want[(ch, sel)]) < 1e-9, (ch, sel, mean, want[(ch, sel)])
                print(f"VALIDATION {sel} {ch}: strict mean recall {mean:.3f} over {len(strict)} cells, as in the tables' files")
            else:
                fa = np.mean([replicate(sel, b, ch, A)[0][1] for b, A in strict])
                print(f"VALIDATION {sel} {ch}: recall mean {mean:.3f}, false alarms {fa:.3f} per 1000 over {len(strict)} cells")
        for ref in ("ks_uw", "ks_pre"):
            parts = []
            for b, A in sorted(cells):
                pa, a, fa = replicate(sel, b, "uw", A)
                pr, r, fr = replicate(sel, b, ref, A)
                d, dfa = a - r, fa - fr
                rows.append({"selection": sel, "scope": b, "target": A, "vs": ref, "recall": pa[0], "ref recall": pr[0],
                             "recall diff": pa[0] - pr[0], "recall lo": np.percentile(d, 2.5), "recall hi": np.percentile(d, 97.5),
                             "recall p": two_sided(d), "fa per 1000": pa[1], "ref fa per 1000": pr[1], "fa diff": pa[1] - pr[1],
                             "fa lo": np.percentile(dfa, 2.5), "fa hi": np.percentile(dfa, 97.5), "fa p": two_sided(dfa)})
                if A in STRICT:
                    parts.append((pa, a, fa, pr, r, fr))
            d = np.mean([p[1] - p[4] for p in parts], axis=0)
            dfa = np.mean([p[2] - p[5] for p in parts], axis=0)
            pa = np.mean([p[0] for p in parts], axis=0)
            pr = np.mean([p[3] for p in parts], axis=0)
            rows.append({"selection": sel, "scope": SUMMARY, "target": len(parts), "vs": ref, "recall": pa[0],
                         "ref recall": pr[0], "recall diff": pa[0] - pr[0], "recall lo": np.percentile(d, 2.5),
                         "recall hi": np.percentile(d, 97.5), "recall p": two_sided(d), "fa per 1000": pa[1],
                         "ref fa per 1000": pr[1], "fa diff": pa[1] - pr[1], "fa lo": np.percentile(dfa, 2.5),
                         "fa hi": np.percentile(dfa, 97.5), "fa p": two_sided(dfa)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"refit_paired{SFX}.csv", index=False)
    print(out[out["scope"] == SUMMARY].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
