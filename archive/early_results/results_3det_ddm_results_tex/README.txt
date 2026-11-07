Outputs of notebooks/rq1_detectors.ipynb (three detectors: DDM, EDDM, RDDM, plus
Page-Hinkley, CUSUM and a frozen-reference DDM). These back Section IV of
onepager/ddm_results.tex as it stands today.

They are kept here because the production RQ1 notebook (notebooks/rq1.ipynb) writes to the
same rq1_*.csv names in results/ and would otherwise overwrite them.

Two defects found on 2026-09-03 apply to these numbers as well:
  - RDDM ran at its published reactive scale (40000/7000/1400), under which the reactive
    recomputation fires zero times on every one of these streams.
  - ADWIN discarded its whole window at a cut instead of dropping the oldest bucket, which
    turns it into a cold restart.
Section IV of ddm_results.tex has not been updated for either. onepager/rq1.tex is the
corrected replacement.

Also overwritten by the production run: figures/rq1/blocking_control.pdf, which
ddm_results.tex includes. The figure now carries five detectors and the corrected ADWIN.
ddm_results.tex will compile, but that figure no longer matches its caption.
