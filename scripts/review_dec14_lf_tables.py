"""Online Resource tables of the leak-free run, with three additions:
  - tab:lfshuffle gains two columns: recall at a realised rate of 0.5 false alarms per 1 000 samples, intact and shuffled
    (the values leakfree_analyse.py already writes to shuffle_gain.csv as "matched intact" / "matched shuffled");
  - the caption of tab:lfmatched02 states how many operating curves have their quietest point above 0.2;
  - the caption of tab:lfmatched05 states how many, and which, curves have their quietest point above 0.5.

    PAPER_DIR=<paper folder> python scripts/review_dec14_lf_tables.py

Runs scripts/leakfree_analyse.py's main() unchanged otherwise, with its CSV outputs sent to a scratch mirror of the run
folder (the saved results/leakfree_dec06/t100/*.csv are not rewritten) and Fig5 not redrawn. Writes leakfree_tables.tex
and leakfree_main.tex into PAPER_DIR and results/review_dec14/lf_tables/{MANIFEST.json, curves_above_02.csv}.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
assert "PAPER_DIR" in os.environ, "set PAPER_DIR (the generators default to the agreed paper folder)"
sys.argv = [sys.argv[0]]                       # leakfree_analyse reads the run name from argv: t100
sys.path.insert(0, str(HERE))
import leakfree_analyse as la                  # noqa: E402

OUT = CODE / "results" / "review_dec14" / "lf_tables"
OUT.mkdir(parents=True, exist_ok=True)
SRC = CODE / "results" / "leakfree_dec06"


def latex_shuffle(g):
    lines = ["\\begin{table}[h]", "\\centering\\footnotesize",
             "\\caption{Leak-free strict recall on the recorded (intact) streams and on the same streams shuffled within "
             "each domain, with the paired gain and its 95\\% stream-bootstrap interval; false alarms per 1\\,000 samples "
             "in parentheses. Last two columns: recall at a realised rate of 0.5 false alarms per 1\\,000 samples, read "
             "off each arrangement's operating curve over the six budgets}\\label{tab:lfshuffle}",
             "\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
             "& & \\multicolumn{3}{c}{strict recall} & \\multicolumn{2}{c}{recall at 0.5} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
             "benchmark & monitor & intact & shuffled & gain & intact & shuffled \\\\", "\\midrule"]
    for _, r in g.iterrows():
        lines.append(f"{r['benchmark']} & {r['monitor']} & {la.f3(r['intact'])} ({la.f3(r['fa intact'])}) & "
                     f"{la.f3(r['shuffled'])} ({la.f3(r['fa shuffled'])}) & {r['gain']:+.3f} [{r['lo']:+.3f}, "
                     f"{r['hi']:+.3f}] & {la.f3(r['matched intact'])} & {la.f3(r['matched shuffled'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def main():
    t = la.by_target(la.load_lf())
    quiet = t.groupby(["benchmark", "monitor"])["fa per 1000"].min().rename("quietest fa per 1000").reset_index()
    quiet.to_csv(OUT / "curves_above_02.csv", index=False)
    n, above = len(quiet), int((quiet["quietest fa per 1000"] > 0.2).sum())
    clause = (f"; for {above} of the {n} curves the quietest point lies above 0.2, and recall there is read off the line "
              "to (0, 0)")
    hi = quiet[quiet["quietest fa per 1000"] > 0.5]
    above05 = len(hi)

    def names(ms):
        ms = list(ms)
        return ms[0] if len(ms) == 1 else ", ".join(ms[:-1]) + " and " + ms[-1]

    which = "; ".join(f"{names(g['monitor'])} on {b}" for b, g in hi.groupby("benchmark", sort=False))
    clause05 = (f"; for {above05} of the {n} curves ({which}) the quietest point lies above 0.5, and recall there is read "
                "off the line to (0, 0)") if above05 else ""
    summary = la.latex_summary

    def latex_summary(s, label, caption, with_fa=True):
        if label == "tab:lfmatched02":
            caption = caption + clause
        if label == "tab:lfmatched05":
            caption = caption + clause05
        return summary(s, label, caption, with_fa)

    la.latex_summary = latex_summary
    la.latex_shuffle = latex_shuffle
    la.figure = lambda s: None
    with tempfile.TemporaryDirectory() as tmp:
        mirror = Path(tmp)
        (mirror / "t100").mkdir()
        for b in la.BENCH:
            os.symlink(SRC / "t100" / b, mirror / "t100" / b)
        os.symlink(SRC / "t100_shuffled", mirror / "t100_shuffled")
        la.LF = mirror / "t100"
        la.main()
    (OUT / "MANIFEST.json").write_text(json.dumps({
        "script": "scripts/review_dec14_lf_tables.py", "runs": "scripts/leakfree_analyse.py main(), run t100",
        "inputs": ["results/leakfree_dec06/t100/<benchmark>/per_stream.npz", "results/leakfree_dec06/t100_shuffled/",
                   "results/batch_claim/full/<benchmark>/arrange/intact", "notebooks/results/framing_dec04/<benchmark>"],
        "seeds": {"paired": 0, "shuffle_gain": 1, "draws": la.DRAWS},
        "changes": ["tab:lfshuffle: columns recall at 0.5 intact / shuffled",
                    f"tab:lfmatched02 caption: {above} of {n} curves have their quietest point above 0.2",
                    f"tab:lfmatched05 caption: {above05} of {n} curves have their quietest point "
                    f"above 0.5 ({which})"],
        "outputs": ["PAPER_DIR/leakfree_tables.tex", "PAPER_DIR/leakfree_main.tex", "curves_above_02.csv"]}, indent=1))


if __name__ == "__main__":
    main()
