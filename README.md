# Blocks within domains and what they cost drift monitors

Code, results and figures for *Crying Wolf at Every Slide: How Blocks Within Domains Cost Drift Monitors Their
Recall* (M. Bagratuni, G. Hovakimyan, American University of Armenia; manuscript, 2026).

A deployed classifier loses accuracy when its inputs move to a domain it never saw: a new hospital, a new laboratory
batch, a new camera. Drift monitors watch the stream and alarm when the distribution changes. This repository compares
them on real domain changes from six public benchmarks, every monitor held to the same false-alarm budget, and documents
what the benchmarks of drift detection leave out: **inside each domain, data arrive in blocks**. A hospital sends one
slide at a time, a laboratory one plate, a camera trap one day of frames. Tests that assume independent samples flag
each new block as a change, and once they are tuned quiet enough to meet the budget, they miss the changes of domain.

<p align="center">
  <img src="figures/readme/blocks_example.png" width="820" alt="Two-window test score on one Camelyon17 stream: in the recorded order the score crosses the alarm threshold at almost every new slide; with the same samples shuffled within each hospital it crosses only at the four hospital changes">
</p>

*One Camelyon17 stream, two-window classifier test. (a) Recorded order: the score crosses the alarm line (dotted) at
nearly every new slide (ticks). (b) The same samples shuffled within each hospital: it crosses at the hospital changes
(vertical lines) and almost nowhere else.*

## Findings

- **Blocks cost recall.** Shuffling each domain's samples, which removes the blocks and nothing else, raises the recall
  of every representation monitor on every benchmark (48 of 48 monitor-benchmark pairs, 95% intervals above zero; 42 of
  48, and every mean over the six benchmarks, when the bootstrap resamples ordered pairs of domains). The loss grows with
  block size and follows a design effect.
- **Most false alarms are blocks.** On the recorded streams the monitors overspend their budget; on shuffled streams their false
  alarms fall to about the budget.
- **Source data help, separating the blocks only a little.** With every change scored by monitors fitted and tuned
  without either of its domains (leave-pair-out), monitors on fixed features catch about twice as many changes as
  detectors on the error stream. Whitening the features against the variation between source blocks (UW) pays clearly
  on Camelyon17 and adds little on average; a Fisher contrast of domain against block directions is ahead of UW by
  0.03 in recall at a matched false-alarm rate, mostly on iWildCam. Monitors built to tell a block from a domain are left open.

## Benchmarks

| | Camelyon17 | RxRx1 | Terra Incognita | CivilComments | iWildCam | fMoW |
|---|---|---|---|---|---|---|
| samples | 96x96 H&E tissue patches | 256x256 fluorescent cell images | camera-trap photographs | online comments | camera-trap photographs | 224x224 satellite images |
| task | tumour / normal | treatment (1,139 classes) | animal (10) | toxic / not | animal (182) | land use (62) |
| domain | hospital (5) | experiment (51) | camera (4) | publication (4) | location (4) | region (4) |
| block | slide | plate | camera-day | article | camera-day | site |
| classifier | DenseNet-121 (WILDS ERM) | ResNet-50 (WILDS ERM) | ResNet-50, trained here | linear probe on all-MiniLM-L6-v2 | linear probe on ImageNet ResNet-50 | linear probe on ImageNet ResNet-50 |

Within a domain, samples keep their acquisition order. Domains are capped to a common length by dropping whole blocks
and concatenated in permuted orders; every boundary between two domains is one change event. Orders are split into
four folds: a configuration is chosen on three and scored on the fourth.

## Quick start

Python 3.10 or later, about 1 GB of disk, no GPU.

```bash
git clone https://github.com/mikayelbag/ddm_in_the_wilds.git
cd ddm_in_the_wilds
make setup     # .venv from requirements.txt, then the cache archives (~490 MB) from the cache-v1 release
make eda       # notebooks/eda.ipynb, about a minute
make figures   # figures from the committed results, a few seconds
```

Without `make`:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name ddm-in-the-wilds --display-name "Python (ddm-in-the-wilds)"
bash scripts/fetch_cache.sh
cd notebooks && jupyter notebook     # pick the "Python (ddm-in-the-wilds)" kernel
```

Conda users can start from `environment.yml`. The versions in `requirements.txt` are the ones every committed result was
produced with.

## Reproducing the paper

The paper's three questions run on the same streams. RQ1 and RQ2 are the notebooks `rq1.ipynb` and `rq2.ipynb`
(`make rq1`, `make rq2`). RQ3, the blocks and the leak-free comparison, runs from `scripts/`:

```bash
# RQ3a: each domain intact, its blocks permuted, or shuffled; every monitor selected afresh
RQ3_BENCH=camelyon17 BC_PAIRS='100|100' BC_RUN=full python scripts/batch_claim.py arrange
BC_RUN=full python scripts/batch_claim.py analyse
python scripts/framing_icc.py && python scripts/framing_de_arrange.py && python scripts/framing_law.py   # design effect

# RQ3b without leaks: pool fit, tail map and selection exclude both domains of every scored change
RQ3_BENCH=camelyon17 LF_T=100 python scripts/leakfree.py                        # one benchmark; repeat for the six
RQ3_BENCH=camelyon17 LF_T=100 LF_ARRANGE=shuffled python scripts/leakfree.py    # the same on shuffled streams
python scripts/leakfree_analyse.py t100        # summary, matched false-alarm readout, paired intervals, Fig. 4

# Further Online Resource tables, from the saved picks and outcomes above
RQ3_BENCH=camelyon17 python scripts/review_dec14_cluster_rescore.py   # per-change outcomes; repeat for the six (docstring: shuffled run)
python scripts/review_dec14_cluster_boot.py          # bootstrap over ordered domain pairs; BOOT_UNIT=exclusion by exclusion set
python scripts/review_dec14_lf_tables.py             # leak-free tables with the matched-rate shuffle columns
python scripts/review_dec14_f5_error_variance.py     # error-rate variance between blocks and between domains
python scripts/review_dec14_ablation_converged.py    # whitening ablation at T = 100 with UW and CF from converged fits

RQ3_BENCH=camelyon17 python scripts/fig_blocks_example.py                       # Fig. 1
python scripts/fig_study_design.py                                              # Fig. 2, the study design
```

Each script's docstring lists its variables and outputs. Seeds, grids and every pick are saved with each run
(`manifest.json`, `picks.csv.gz`); `results.csv` and `per_stream.npz` hold the scored outcomes, so every table
regenerates without rerunning the monitors. Per-window signal caches (several GB) are not committed; the run scripts
rebuild them.

| folder | contents |
|---|---|
| `results/leakfree_dec06/` | leak-free RQ3, recorded (`t100/`) and shuffled (`t100_shuffled/`) streams, with `PLAN.md` |
| `results/batch_claim/full/` | RQ3a arrangements (intact, blocks permuted, shuffled) and super-batches, seeds 0 to 2 |
| `results/framing_dec04/` | block-size dose, design effect, label-free UW and its random-chunk control |
| `results/review_dec14/` | cluster bootstrap over ordered domain pairs, error-rate variance, converged ablation, leak-free table additions |
| `results/rq1/`, `results/rq2/`, `results/rq3_v2/` | the full-length RQ1 to RQ3 studies the paper's online resource reports |

## Layout

```
notebooks/   eda, rq1, rq2, rq3 (and their seed and backbone variants)
scripts/     RQ3 runs, analyses, paper figures and tables, cache download
results/     every table the notebooks and scripts write
figures/     every figure they write
builders/    scripts that generate the RQ notebooks

```

## License

All rights reserved. The code is public for manuscript review and transparency only; see `LICENSE`. The benchmarks keep their own licenses.

## Citation

```bibtex
@unpublished{bagratuni2026blocks,
  author = {Bagratuni, Mikayel and Hovakimyan, Gurgen},
  title  = {Crying Wolf at Every Slide: How Blocks Within Domains Cost Drift Monitors Their Recall},
  note   = {Manuscript},
  year   = {2026}
}
```

The rest of this file documents the full-length study (notebooks, checks, settings and inputs) in detail.

## The notebooks

`notebooks/eda.ipynb` — exploratory analysis before any detector runs. Inventory of the
caches, accuracy and confidence on seen and unseen domains, the per-domain error streams RQ1
builds, how much errors cluster inside a slide, plate or camera-day (ICC and design effect), one
full stream with its change points, and a cross-validated C2ST between domains on the frozen
activations. Writes `results/eda/` and `figures/eda/`.

`notebooks/rq1.ipynb` — the five detectors on the error bit, the baseline the rest of the study
is measured against. Fixed false-alarm budget (which detector catches the most domain changes?)
and fixed recall (what does each spend in false alarms and delay?). Three within-domain
arrangements (`intact`, `blocks-permuted`, `shuffled`), each calibrated separately, a rotation
null for every number, and a cluster bootstrap over whole streams. The detectors run compiled, and
the notebook asserts that they raise the same alarms as the readable classes. ADWIN's clock starts
at a random phase on each stream. Section 12a adds selection that
never saw the scored domain, selection that never saw a change position, and Page-Hinkley and HDDM-A.
Writes `results/rq1/` and `figures/rq1/`; ~10 min on 16 cores. `RQ1_SEED=1` or `2` redraws every
random choice (domain orders, the blocks kept in capping, folds, clock phases, rotation offsets,
bootstrap) and writes `results/rq1/seed<n>/` and `figures/rq1/seed<n>/`.
`scripts/domain_length_check.py` reruns it with unequal domain lengths into `results/rq1/lengths/`.

`notebooks/rq2.ipynb` — the same detectors reading a two-window C2ST score on the activations,
against the error bit re-scored under the same grid and span. Three feeds (`held`, `point`,
`every`), a null check on what the score does between changes, the per-detector channel
contrast and the rank change. Writes `results/rq2/`; the C2ST signals are cached under
`results/rq2/signals/` (not committed) and the first run computes them, once per distinct window.
`RQ2_SEED=1` or `2` does the same as `RQ1_SEED` and writes `results/rq2/seed<n>/` with its own
signal cache. `RQ2_FEEDS=held,point` skips the step-1 signals; the paper's seed runs keep all three feeds.

`notebooks/rq2_transfer.ipynb` — RQ2's two channels under selection that never saw the scored
domain and selection that never saw a change position, from the signals `rq2.ipynb` cached.

`notebooks/rq3.ipynb` — channels that are shown, on whole source units set aside from every
stream (PRE), what an ordinary change of unit looks like. The result files keep the short channel ids; the
paper's names are in brackets. px (CF) is a cross-fitted C2ST on 32 PCA
components of the activations plus colour statistics; uw (UW) the same test on PRE-fitted features
whitened by the between-unit covariance of PRE; pu (UA) their mean and cpu, kept in the result files only, the mean with
the RQ2 score.
Both cross-fit with contiguous folds. Error and c2st are recomputed on the same streams without the source pool,
c2stfg (C2ST-G) gives c2st the same flag grid and THR detector, and the KS, MMD and BBSD shift tests run
through the same protocol, so every comparison is paired. Runs on the five benchmarks and fMoW.
Writes `results/rq3/`; section 8 is the random-fold ablation (`results/rq3/random/`) and section 9
what the unit whitening adds (`results/rq3/ablation/`: pre, UW's features unwhitened; tw, whitened by
their total covariance; sh, a placebo with rows dealt to units at random; ax, 64 components of the
activations, all on the window pairs with T = 100). The signals
are cached under `results/rq3/signals/` (not committed); a window that recurs across domain orders
is computed once. Robustness variants run the same notebook with `RQ3_SEED=1` or `2`, or
`RQ3_BACKBONE=dinov2`, and write `results/rq3/<variant>/`; `RQ3_BENCH` restricts the benchmarks
(the seed variants run on the five, fMoW is run at seed 0 on both backbones) and at seed 0 writes no tables:

```
RQ3_SEED=1 RQ3_BENCH=camelyon17,rxrx1,terra,civil,iwildcam \
  jupyter nbconvert --to notebook --execute notebooks/rq3.ipynb --output rq3_seed1.ipynb
```

The notebooks are self-contained: they import nothing from `scripts/` and read nothing but the
caches. They are generated by the scripts in `builders/`, so edit the
builder, not the notebook.

## Tables and figures of the full-length study

```
python scripts/fig_rq1_paper.py            # figures/rq1/paper_*.pdf (Fig. 2: error-bit recall against budget)
python scripts/fig_rq2_paper.py            # figures/rq2/paper_*.pdf (Fig. 3: recall on both channels, paired means)
RQ3_RESULTS=results/rq3_v2 RQ3_MAP=tuning python scripts/fig_rq3_paper.py     # figures/rq3/paper_*.pdf (Fig. 4: recall against budget)
python scripts/paper_supplement_tables.py  # the paper's .tex tables, into ../writing/paper/
python scripts/paper_rq1_tables.py         # RQ1 appendix and pairwise tables
python scripts/paper_typed_tables.py       # unreached targets, null check, ranks, references, selection rules, published settings
RQ3_RESULTS=results/rq3_v2 RQ3_MAP=tuning python scripts/paper_rq3_tables.py  # RQ3 tables: UW, ablation, counts, online, domain checks
python scripts/paper_table_order.py        # the paper's appendix and the supplement, from the tables above
python scripts/check_paper_tables.py OLD.tex   # optional: no number of an earlier 24_appendix_tables.tex is missing
```

`paper_table_order.py` runs last. It cuts those files into tables and writes `24_appendix_tables.tex`, the tables the
paper keeps after its references (every table a claim of its text rests on), `supplement_tables.tex`, every other table, numbered S1, S2 and so on, and
`25_supplement_numbers.tex`, the S-numbers the text may cite for further detail. The two lists at its top say which table goes where and how
the tables sit on the page; `paper_table_style.py` holds the one style both files use (sizes, spacing, titles and notes,
the benchmark abbreviations, the paragraph on how to read the tables). The supplement is built with `pdflatex supplement.tex`, twice, after `main.tex`, whose numbers it reads. Where a
supplement table is drawn from one data frame, `results/paper_tables/` holds that frame as a CSV file. Without
`RQ3_RESULTS` the RQ3 generator and figure read `results/rq3/`, the run with the capped shift tests, which the paper no
longer reports.

Checks outside the notebooks. Each script's docstring gives its method and what it writes; all read the
caches and the signals the notebooks stored.

```
python scripts/adwin_phase_check.py        # what a fixed clock phase does (results/rq1/adwin_phase.csv)
python scripts/published_settings.py       # alarm rates at published settings (results/rq1/published_settings.csv)
python scripts/domain_length_check.py      # RQ1 with unequal domain lengths (results/rq1/lengths/)
python scripts/domain_size_extremes.py     # RQ1 with domains of 200 to 200,000 samples (results/rq1/wide/)
python scripts/rq2_null_selection.py       # selection rules lower edge, excess, null band (results/rq2/null_selection.csv)
python scripts/rq2_splice_selection.py     # selection rule joins (results/rq2/splice_selection.csv)
python scripts/rq3_domain_checks.py        # leave-domain-out and domain bootstrap (results/rq3/domain_checks/)
python scripts/rq3_online_baselines.py     # Jang, Cobb, scan B, conformal under this protocol (results/rq3/online/)
python scripts/rq3_online_paired.py        # UW, UA and cpu against them, change by change (results/rq3/online/paired.csv)
python scripts/rq3_selection_checks.py     # RQ3 selection with other bands and no positions (results/rq3/selection_checks.csv)
python scripts/rq3_uw_sensitivity.py       # PRE pool, ridge, refresh interval (results/rq3/sensitivity/); SENS_T=200 for the T = 200 pairs
python scripts/rq3_latency.py              # cost of one score update, on an idle machine (results/rq3/latency.csv)
RQ3_OUT=results/rq3_v2 LATENCY_ROWS=pipeline python scripts/rq3_latency.py  # KS and MMD on the 99 features (latency_pipeline.csv)
python scripts/rq3_heldout_overlap.py      # how much of a held-out fold the tuning folds saw (results/rq3/heldout_overlap.csv)
python scripts/rq3_save_picks.py           # the picks of a finished run (<run>/chosen_configs.csv)
python scripts/rq3_block_alarms.py         # false alarms against block boundaries (results/rq3/block_alarms.csv)
python scripts/rq3_uw_refit.py             # leave-domain-out with PRE refitted (results/rq3/domain_checks/uw_refit.csv)
RQ3_V2=1 python scripts/rq3_shift_refit.py # the same for KS on PRE's features, whitened and not (results/rq3_v2/domain_checks_shift/shift_refit.csv)
REFIT_STREAMS=1 python scripts/rq3_uw_refit.py             # both refits again, stream by stream, from the committed picks
REFIT_STREAMS=1 RQ3_V2=1 python scripts/rq3_shift_refit.py   # (results/rq3_v2/domain_checks_refit/*_streams.csv.gz)
python scripts/rq3_refit_paired.py         # UW against the KS tests after the refit, paired (results/rq3_v2/domain_checks_refit/refit_paired.csv)
# LOD_MODE=recall on rq3_domain_checks.py (with DOMAIN_EXTRA=ks_uw,ks_pre), both refits and rq3_refit_paired.py: the same
#   checks at the fixed recall targets, into *_recall files and folders beside the budget ones
ONLINE_LOW=1 RQ3_V2=1 python scripts/rq3_online_baselines.py mmd,jang   # Cobb's and Jang's grids extended downwards (online_low/)
ONLINE_LOW=1 RQ3_V2=1 python scripts/rq3_online_paired.py   # their change-by-change comparison (online_low/paired.csv); the tables
#   read Cobb and Jang at seed 0 from online_low/ when it exists
RQ3_V2=1 python scripts/rq3_random_paired.py   # UW against CF with random folds, paired (results/rq3_v2/random/paired_uw_main.csv)
RQ3_V2=1 python scripts/rq3_fold_map.py    # the tail-mapped tests with each fold's own map (<run>/fold_map/); RQ3_SEED, RQ3_BACKBONE
RDDM_LOCK=long RQ3_V2=1 FOLD_CHANNELS=ks,mmd,bbsd,ks_uw,ks_pre python scripts/rq3_fold_map.py   # every channel selected again without the RDDM rebuild intervals that
#   can lock onto domain boundaries (results/rq3_v2/fold_map_rddm_long/); RDDM_LOCK=none drops RDDM; seed 0 only
RDDM_LOCK=long RQ3_V2=1 DOMAIN_EXTRA=ks_uw,ks_pre python scripts/rq3_domain_checks.py   # the same for leave-domain-out
#   selection (results/rq3_v2/domain_checks_shift_rddm_long/)
python scripts/rq3_uncapped.py signals     # KS, MMD and BBSD without the p-value cap (results/rq3_v2/); then evaluate
python scripts/rq3_v2_tree.py              # results/rq3_v2/ as a complete tree: RQ3_RESULTS=results/rq3_v2 for the tables and figure
python scripts/rq3_paired_bootstrap.py     # the paired bootstrap of a run at 20,000 replicates (<run>/paired_m20000.csv)
python scripts/rq3_cap_shares.py           # share of quiet positions at the p-value ceiling (results/rq3/cap_shares.csv)
python scripts/rq3_extra_channels.py ablation_t200    # the ablation on T = 200 pairs (results/rq3/ablation_t200/)
python scripts/rq3_extra_channels.py c2st_ax          # C2ST's accuracy on AX's components (results/rq3/c2st_ax/)
python scripts/rq3_extra_channels.py shift_features   # KS and MMD on UW's features (results/rq3/shift_features/; RQ3_V2=1 for results/rq3_v2/)
RQ3_V2=1 python scripts/rq3_extra_channels.py shift_controls  # KS and MMD under the placebo and total whitenings (results/rq3_v2/shift_controls/)
RQ3_V2=1 python scripts/rq3_extra_channels.py shift_groups    # KS on parts of PRE's features (results/rq3_v2/shift_groups/)
RQ3_V2=1 DOMAIN_EXTRA=ks_uw,ks_pre,mmd_uw,mmd_pre python scripts/rq3_domain_checks.py  # leave-domain-out for them (results/rq3_v2/domain_checks_shift/)
RQ3_SEED=1 RQ3_BENCH=camelyon17,rxrx1,terra,civil,iwildcam RQ3_V2=1 DOMAIN_EXTRA=ks_uw,ks_pre python scripts/rq3_domain_checks.py  # leave-domain-out at seed 1 (results/rq3_v2/seed1/domain_checks_shift/);
#   RQ3_SEED=2 and RQ3_BACKBONE=dinov2 likewise; reads only that variant's signals, checks its saved picks and counts first,
#   refuses an existing folder; a subset (RQ3_BENCH) needs RQ3_OUT=<scratch>
LOD_MAP=group RQ3_V2=1 DOMAIN_EXTRA=ks_uw,ks_pre DOMAIN_CHANNELS=uw,px,pu,ks_uw,ks_pre python scripts/rq3_domain_checks.py
#   the same with the KS tests' tail map built per fold and withheld group, without the group's domains
#   (<root>/domain_checks_shift_groupmap/); RQ3_SEED / RQ3_BACKBONE as above; rq3_lod_runs.py then adds its rows
python scripts/rq3_lod_runs.py               # leave-domain-out of the four runs on the five benchmarks they share (results/rq3_v2/lod_runs.csv)
RQ3_V2=1 PAIRED_SUITE=shift_features python scripts/rq3_paired_bootstrap.py   # whitened against unwhitened tests at 20,000 replicates
RQ3_V2=1 ONLINE_FEATURES=uw python scripts/rq3_online_baselines.py scanb,mmd  # online detectors on PRE's features (results/rq3_v2/online_uw/)
python scripts/rq3_extra_channels.py statistic_split  # accuracy or AUC against one split or cross-fitting on AX (results/rq3/statistic_split/)
python scripts/rq3_extra_channels.py uw_scale         # UW's features at unit mean variance on PRE (results/rq3/uw_scale/)
RQ3_BENCH=<b> BC_PAIRS='100|100,200|100,400|100' BC_RUN=full/<b> python scripts/batch_claim.py arrange   # the streams with
#   each domain intact, its blocks permuted, shuffled, or a share shuffled (BC_ARRANGE), every channel computed and selected
#   afresh, and where the intact streams' false alarms fall against block boundaries (results/batch_claim/<run>/arrange/)
RQ3_BENCH=<b> BC_PAIRS=... BC_RUN=full/<b> python scripts/batch_claim.py superbatch   # whitening by real against random
#   super-batches of PRE's blocks at equal rank (results/batch_claim/<run>/superbatch/B22/)
BC_RUN=full python scripts/batch_claim.py analyse    # tables of every root of the run, paired by stream (e1_*, e2_*, e3_*, e4_*)
BC_RUN=full python scripts/paper_batch_claim.py      # its table (results/batch_claim/<run>/paper/) and figure (figures/batch_claim/)
```

The paper's RQ3 tables read `RQ3_RESULTS=results/rq3_v2 RQ3_MAP=tuning`; `results/rq3/` keeps the capped run. KS, MMD,
BBSD and the tests on PRE's features map their statistic by its tail share; the runs pool every stream of a benchmark, and
with `RQ3_MAP=tuning`, which the paper uses, the RQ3 generator and figure read instead the rows of `<run>/fold_map/`, where
each fold's map pools that fold's tuning streams alone (`scripts/rq3_fold_map.py`, `scripts/rq3_map_switch.py`).
Leave-domain-out, the refits and the selection rules keep the pooled map. The picks of
`results/rq3_v2/`, its seeds, backbone and `shift_features/`, and of `results/rq3/statistic_split/` and `uw_scale/` are
committed as `chosen_configs.csv.gz`: `gunzip -k` them before a script that reads `chosen_configs.csv`.

`RQ3_SEED=1` or `2` with `RQ3_BENCH=camelyon17,rxrx1,terra,civil,iwildcam` runs `rq3_online_baselines.py` at another
seed (results/rq3/seed<n>/online/). `rq3_online_paired.py` needs all four `*_events.npz` from seed 0.

### Rebuilding `results/rq3_v2/`, the full-length RQ3 tree

`make rq3` (the notebook alone) writes `results/rq3/`, the run with the capped shift tests. The paper's RQ3 numbers come
from `results/rq3_v2/`, which these steps build on top of it, in this order. Steps 1 to 3 and 5 are repeated for each
robustness run with `RQ3_SEED=1` or `2` and `RQ3_BENCH=camelyon17,rxrx1,terra,civil,iwildcam`, and with
`RQ3_BACKBONE=dinov2`; the run's root is then `results/rq3_v2/<variant>/`.

1. `make rq3`, or the notebook with the run's variables: signals, selection and `results/rq3/`.
2. `python scripts/rq3_uncapped.py signals`, then `python scripts/rq3_uncapped.py evaluate`: KS, MMD and BBSD without the
   p-value cap, into `results/rq3_v2/`.
3. `RQ3_V2=1 python scripts/rq3_extra_channels.py shift_features`, then `shift_controls` and (seed 0) `shift_groups`.
4. Seed 0 only: `python scripts/rq3_extra_channels.py ablation_t200`, `c2st_ax`, `statistic_split` and `uw_scale`;
   `RQ3_V2=1 python scripts/rq3_domain_checks.py`, and again with `DOMAIN_EXTRA=ks_uw,ks_pre,mmd_uw,mmd_pre` (at seeds 1
   and 2 and with DINOv2, `DOMAIN_EXTRA=ks_uw,ks_pre` alone, into `results/rq3_v2/<variant>/domain_checks_shift/`), then
   `python scripts/rq3_lod_runs.py`;
   `python scripts/rq3_uw_refit.py` and `RQ3_V2=1 python scripts/rq3_shift_refit.py`, both again with `REFIT_STREAMS=1`,
   then `python scripts/rq3_refit_paired.py`; `RQ3_V2=1 python
   scripts/rq3_online_baselines.py` (also at seeds 1 and 2) and `rq3_online_paired.py`; `rq3_selection_checks.py`,
   `rq3_uw_sensitivity.py`, `rq3_block_alarms.py`, `rq3_heldout_overlap.py` and `rq3_latency.py`.
5. `RQ3_V2=1 python scripts/rq3_paired_bootstrap.py`, and with `PAIRED_SUITE=shift_features`: the 20,000-replicate
   p-values.
6. `RQ3_V2=1 python scripts/rq3_fold_map.py`: the tuning-only tail map, which `RQ3_MAP=tuning` makes the main result.
7. `python scripts/rq3_v2_tree.py`: merges and links the rest of `results/rq3/` so that `results/rq3_v2/` is complete.
8. The tables and the RQ3 figure, as above, with `RQ3_RESULTS=results/rq3_v2 RQ3_MAP=tuning`.

Seeds, grids and every pick are saved with each run (`manifest.json`, `chosen_configs.csv.gz`), and each step checks the
counts it shares with an earlier one, so a step can be rerun alone.

Every number quoted in the paper is in `results/rq1/`, `results/rq2/` or `results/rq3_v2/`, which links the files of
`results/rq3/` that the uncapped runs did not replace. `events.csv` under
`results/rq1/` (1.8 M rows, one per scored change) is not committed; the notebook regenerates it.

## Settings

Constants, grids and lists that the paper states in words or leaves to this file. Symbols are the paper's.

**Splits.** The streams draw on held-out splits only: `id_val`, `val` and `test` on Camelyon17; `id_test`, `val` and `test`
on RxRx1; the source camera's `id_test` split and the other three cameras entire on Terra Incognita; `val` and `test` on
CivilComments and iWildCam; the validation split on fMoW, whose images are cropped to the labelled area and resized to
224 x 224.

**Domains.** CivilComments: the four publications with the most comments in the `val` and `test` splits; articles follow
the order of their identifier, comments their posting order. iWildCam: four out-of-distribution locations, the four with
the most images among the locations whose largest camera-day holds less than a quarter of their images, which removes
locations whose images are one or two bursts of activity. fMoW: the regions Africa, the Americas, Asia and Europe, from
the country code as in FMoW-WILDS, with whole sites up to about 3,300 images per region.

**Classifiers.** Camelyon17 and RxRx1: the ERM checkpoints published with WILDS. Terra Incognita: an ImageNet-pretrained
ResNet-50 fine-tuned by plain ERM on the largest camera's training split, 30 epochs of SGD, learning rate 3e-3, Nesterov
momentum 0.9, weight decay 1e-4, cosine schedule, batch size 48, selected on that camera's validation split (0.902 there).
CivilComments: a logistic-regression probe on the mean-pooled all-MiniLM-L6-v2 embedding (384 dimensions), fitted on 40,000
training-split comments, classes balanced. iWildCam: a probe on the frozen ImageNet ResNet-50 activations of 30,000 images
from training locations outside PRE. fMoW: the same on 30,000 training images from sites outside PRE. Inference and
embedding ran on one NVIDIA RTX 3060 Laptop GPU with 6 GB.

**In-control traffic.** 300,000 samples per benchmark per arrangement, built one domain at a time by resampling that domain's
blocks with replacement: from every domain on Camelyon17, Terra Incognita, CivilComments and iWildCam, and on RxRx1 from the
eight experiments at evenly spaced positions in the error-rate ranking. The detector restarts between domains.

**Detector grids, RQ1.** Every parameter that moves the alarm rate is swept.

| detector | published | swept | size |
|---|---|---|---|
| DDM | λ_d = 3, λ_w = 2, n_min = 30 | 20 values of λ_d from 1.5 to 20 against n_min ∈ {30, 100, 300, 1000, 3000}; λ_w/λ_d at its published value | 100 |
| EDDM | β = 0.90, warning 0.95, m_min = 30 errors | 20 values of β from 0.99 to 0.10 against the same five warm-ups; warning 0.05 above β | 100 |
| RDDM | n_concept = 40,000 | 20 values of λ_d from 1.5 to 20 against n_concept ∈ {0.25, 0.5, 1, 4, 16} domain segments; n_stable and n_warn at their published proportion to n_concept | 100 |
| ADWIN | δ_c = 0.002, n_win = 10, c = 32 | 10 values of δ_c, logarithmic from 0.9 to 1e-12, against n_win ∈ {10, 32, 100, 300, 1000} and c ∈ {8, 32, 128, 512, 2048} | 250 |
| KSWIN | α_K = 0.005, w = 100, r = 30 | 12 values of α_K, logarithmic from 0.5 to 1e-12, against (w, r) ∈ {(100, 30), (100, 50), (200, 60), (400, 100), (800, 200)} | 60 |

ADWIN drops the prefix W_0 of its window W and alarms when |mean(W_0) − mean(W_1)| > sqrt((2/m) σ²_W ln(2 ln|W| / δ_c)) +
(2/(3m)) ln(2 ln|W| / δ_c), with m = (1/n_0 + 1/n_1)^(-1) and σ²_W the variance of W; each stream starts the test interval
c at its own random phase. KSWIN draws its r reference values with replacement from the older w − r, and an alarm also needs
D > 0.1; RQ1 reads the tail probability from the exact two-sample Kolmogorov-Smirnov distribution for equal sample sizes,
tabulated once per r, and RQ2 and RQ3 use the asymptotic series.

**Detector grids, RQ2.** Coarser and laid out afresh over the same ranges: 16 thresholds instead of 20, 4 confidences
instead of 10, and for KSWIN 10 levels against 4 window sizes, (800, 200) dropped, which gives 80, 80, 80, 100 and 40
configurations. Under the point feed every parameter counted in samples is divided by 10.

**Feeds, RQ2.** The two-window test is recomputed every k = 10 samples. Held: every sample carries the latest value, so a
detector sees ten copies of one observation, which shrinks DDM's standard error by sqrt(10) for no new evidence. Point: the
detector sees one value per step; every parameter counted in samples is divided by k, and alarm indices are multiplied back
by k. Every: the test is recomputed at each sample, for one window pair per benchmark, the pair the held feed selects most
often across its four folds, so it is chosen with sight of every order. Consecutive values then overlap in all but one
sample, but none is a copy.

**Selection without change positions.** A fold's selection uses only streams from its tuning folds. Lower edge moves the
band from false alarms to total alarms and takes the configuration nearest A. Excess keeps that band and takes the
configuration with the largest alarm rate on the tuning streams minus its alarm rate on a shuffled copy, in which every row
after the warm-up is permuted, on two streams per fold. Joins keeps that band, cuts two streams per fold into chunks of twice
the detection window, reorders the chunks and takes the configuration that catches the most joins. Null band measures the
band on the shuffled copy, where every alarm is false, and among the configurations inside it takes the one with the most
alarms on the tuning streams.

**Resampling units, RQ3.** Streams: how far a result depends on which presentations of fixed domains were drawn. Ordered
domain pairs: each kind of change counts as one observation. Domains: a change weighs the product of its two domains'
bootstrap weights. Four domains allow at most 35 distinct resamples and five at most 126, and a difference of one sign in
every resample of at least two domains reaches the floor of the p-value whatever the number of domains, so on those
benchmarks only how often the sign holds is reported. Counts over pairs and over RxRx1's domains use the same Holm family
as streams.

**Detector code.** All five detectors are reimplemented in compiled Python (Numba) and validated against a direct
transcription of each published algorithm, on synthetic streams and on real streams at randomly drawn configurations, where
alarm indices must match exactly; KSWIN's tabulated exact p-values are checked against SciPy's two-sample test. On the
representation channel KSWIN reads the score quantised to 64 levels because the compiled implementation computes the
Kolmogorov-Smirnov statistic from bin counts.

**Two-sample classifier.** Logistic regression with L2 penalty at C = 1, a free intercept and balanced class weights, the
objective of scikit-learn's default, solved to convergence by damped Newton steps, on features standardised and projected
onto a PCA basis that keeps 95% of the variance. Scaler and basis are fitted on the stream's first n_w samples (1,000; 300
on RxRx1), the prefix excluded from scoring.

**PRE.** Camelyon17: the slides of the three `id_val` hospitals beyond the largest ones, which keep at least 2,200 rows of each hospital in the stream
(4,882 patches, 22 slides). RxRx1: every other `id_test` experiment (6,800 images, 68 plates). Terra Incognita: every other
camera-day of the source camera (5,186 images, 181 camera-days). CivilComments: training-split articles of the four stream
publications that never reach a stream (8,077 comments, 466 articles). iWildCam: every other camera-day of the eight largest
training locations (7,288 images, 150 camera-days). fMoW: every other training-split site of the four regions, up to 1,500
images each (5,993 images, 1,408 sites).

**UW's features.** Standardised and reduced on PRE, 99 in all (97 on CivilComments).
- 64 principal components of the frozen activations.
- 7 colour statistics: the mean and standard deviation of each colour channel and the colourfulness. On CivilComments, 7
  surface statistics of the text: its length, word count, word length and the shares of capitals, punctuation, digits and
  exclamation or question marks.
- 12 components of acquisition statistics: the noise level and its correlation across colour channels, wavelet energy
  ratios and kurtosis, radial power-spectrum bands and slope, locally normalised contrast, blockiness and clipping. On
  CivilComments, 10 further text statistics: the shares of non-ASCII characters, URLs, newlines, quotes, repeated characters
  and apostrophes, the sentence count, words per sentence, type-token ratio and longest word.
- 16 components of the channel means and standard deviations of the backbone's first two stages (the encoder's first two
  layers on CivilComments). With the second backbone these are left out: 83 features, 81 on CivilComments.

**Published online detectors.** Each method's thresholds enter as configurations, 24 to 48 per parameter setting, and are
chosen on the tuning folds for the same band. Jang et al.'s discriminator is logistic, updated online, and its accuracy is
taken over the last 2m predictions, m from 25 to 200. Reference and window sizes come from the benchmark's window-pair grid. In a first run on RxRx1, at one false alarm per 2,000 and per 5,000, all eight of Cobb's picks and six of Jang's eight sat at the lowest threshold. At seed 0 both grids are therefore extended at the sensitive end (`ONLINE_LOW=1`, results in `online_low/`): Cobb's by eight thresholds on the same geometric step, Jang's by the distances 0.02 and 0.04 below 0.06. With the extended grids no pick at a strict budget sits at the lowest threshold. Seeds 1 and 2 and the run on UW's features keep the first grids.

**Seeds.** In RQ1 and RQ2 one seed drives RxRx1's sampled orders, the blocks dropped in capping, the block bootstrap of the
in-control corpus, KSWIN's internal draw, the rotation offsets and the bootstrap replicates. The reported run uses seed 0;
seeds 1 and 2 redraw all of these.

**Software.** PyTorch 2.9 with torchvision 0.24 for inference and embedding, NumPy 2.2 and Numba for the detectors and
streams, SciPy 1.15, and scikit-learn 1.7 for the PCA.

## Inputs

`cache/`, `data/` and `models/` are not in the repository. The notebooks read two archives per
benchmark: `cache/<key>_cache.npz` (error bit, domain, block, split and row id for every
evaluation image) and `cache/<key>_feat.npz` (frozen ImageNet ResNet-50 activations for the same
rows). `scripts/fetch_cache.sh` downloads all six from the `cache-v1` release and checks them
against `scripts/cache.sha256`. The CivilComments, iWildCam and fMoW archives, and the `_phys` and
`_layers` archives RQ3 reads, are not in `cache-v1`; the steps below build them. Set `DDM_ROOT`
if the caches live elsewhere.

Rebuilding the caches from images needs a GPU and `pip install -r requirements-models.txt`:

1. Camelyon17 and RxRx1 and their ERM checkpoints came from WILDS. CodaLab has returned
   HTTP 500 since April 2026 (p-lambda/wilds#174, #175), so `wilds.get_dataset(download=True)`
   no longer works; existing local copies are the only route, and the published caches are the
   practical one. `notebooks/drift_detection.ipynb` writes the two caches from a local copy,
   and `python scripts/rebuild_camelyon17_cache.py` replaces the Camelyon17 model outputs on the same
   rows: the checkpoint expects patches resized to 224 pixels, and the script reports accuracy against
   the checkpoint's log.
2. Terra Incognita is built from Caltech Camera Traps: put `eccv_18_all_images_sm.tar.gz` and
   `caltech_camera_traps.json.zip` into `data/terra_incognita/_dl/` and run
   `python scripts/prepare_terra.py`, which keeps the four DomainBed locations and ten classes.
   Then `python scripts/train_backbone.py terra && python scripts/cache_predictions.py terra`.
3. `python scripts/features.py <key>` for each benchmark.
4. CivilComments: `all_data_with_identities.csv` of the WILDS v1.0 release in
   `data/civilcomments_v1.0/`, then `python scripts/build_civil_cache.py`. iWildCam:
   `iwildcam_v2.0.tar.gz` of the WILDS release in `data/` with its `metadata.csv` extracted to
   `data/iwildcam_v2.0/`, then `python scripts/build_iwildcam_cache.py`. Both write all four
   archives (`_cache`, `_feat`, `_phys`, `_layers`). For the second backbone,
   `python scripts/civil_second_encoder.py` puts all-mpnet-base-v2 in the CivilComments `dinov2`
   slot, and `python scripts/iwildcam_dinov2.py` fills the iWildCam slot of an existing cache.
5. fMoW: the RGB baseline crops (`jbourcier/fmow-rgb-baseline` on Hugging Face) in `data/fmow/`:
   `train-metadata.tar.gz`, `val-metadata.tar.gz`, `splits/`, and `country_code_mapping.csv`
   from lukes/ISO-3166-Countries-with-Regional-Codes. `python scripts/build_fmow_cache.py`
   streams the images it needs out of the image archives and writes all four archives.
6. RQ3 also reads `cache/<key>_phys.npz` (`python scripts/physics_feats.py <key>`) and
   `cache/<key>_layers.npz` (`python scripts/extract_layers.py <key>`) for the first three
   benchmarks.

## References

- J. Gama, P. Medas, G. Castillo, P. Rodrigues. Learning with drift detection. SBIA, 2004.
- M. Baena-García et al. Early drift detection method. ECML PKDD workshop, 2006.
- R. S. M. Barros et al. RDDM: reactive drift detection method. Expert Systems with Applications, 2017.
- A. Bifet, R. Gavaldà. Learning from time-changing data with adaptive windowing. SDM, 2007.
- C. Raab, M. Heusinger, F.-M. Schleif. Reactive soft prototype computing for concept drift streams. Neurocomputing, 2020.
- D. Lopez-Paz, M. Oquab. Revisiting classifier two-sample tests. ICLR, 2017.
- G. Hovakimyan, J. M. Bravo. When pixels lie: the hidden toll of concept drift. Journal of Operations Intelligence 4(1):65-94, 2026. https://doi.org/10.31181/jopi41202670
- P. W. Koh et al. WILDS: a benchmark of in-the-wild distribution shifts. ICML, 2021.
- S. Beery, G. Van Horn, P. Perona. Recognition in terra incognita. ECCV, 2018.
- D. Borkan et al. Nuanced metrics for measuring unintended bias with real data for text classification. WWW Companion, 2019.
- S. Beery, E. Cole, A. Gjoka. The iWildCam 2020 competition dataset. arXiv:2004.10340, 2020.
- G. Christie, N. Fendley, J. Wilson, R. Mukherjee. Functional map of the world. CVPR, 2018.
- S. Rabanser, S. Günnemann, Z. C. Lipton. Failing loudly: an empirical study of methods for detecting dataset shift. NeurIPS, 2019.
- A. Gretton et al. A kernel two-sample test. JMLR 13, 2012.
- M. Oquab et al. DINOv2: learning robust visual features without supervision. TMLR, 2024.
