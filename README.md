# DDMs in the Wild

Concept drift detection on error streams: five detectors, two calibrations and a label-free
channel, measured on three image benchmarks whose streams change domain at known points.

A deployed image classifier loses accuracy when its inputs start coming from a source it never
trained on: a new hospital, a new laboratory batch, a new camera. The standard monitor is a drift
detector reading the classifier's error bit. This repository runs DDM, EDDM, RDDM, ADWIN and
KSWIN on real image streams, holds every detector to the same false-alarm budget before
comparing them, and then replaces the error bit with a per-sample classifier two-sample test on a
frozen ResNet-50's penultimate-layer activations, leaving the rest of the protocol unchanged.

| | Camelyon17 | RxRx1 | Terra Incognita |
|---|---|---|---|
| images | 96x96 H&E tissue patches | 256x256 fluorescent cell images | camera-trap photographs |
| task | tumour / normal | which siRNA (1,139) | which animal (10) |
| domain | hospital (5) | experiment (51) | camera (4) |
| block | slide | plate | camera-day |
| order source | slide, patch coordinates | experiment, plate, well | capture time |
| classifier | DenseNet-121 (WILDS ERM) | ResNet-50 (WILDS ERM) | ResNet-50, trained here |

Within a domain, samples keep their acquisition order. Domains are capped to a common length by
dropping whole blocks, concatenated in permuted orders, and every boundary between two domains
is one change event. Orders are split into four folds; a configuration is chosen on three and
scored on the fourth.

## Quick start

Python 3.10 or later, about 1 GB of disk, no GPU. While the repository is private, the cache
download needs a GitHub login: run `gh auth login` first, or export `GITHUB_TOKEN`.

```bash
git clone https://github.com/mikayelbag/ddm_in_the_wilds.git
cd ddm_in_the_wilds
make setup     # .venv from requirements.txt, then the six cache archives (~490 MB)
make eda       # notebooks/eda.ipynb, about a minute
make figures   # paper figures from the committed results, a few seconds
```

`make rq1` and `make rq2` re-run the two studies end to end. Without `make`:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name ddm-in-the-wilds --display-name "Python (ddm-in-the-wilds)"
bash scripts/fetch_cache.sh
cd notebooks && jupyter notebook     # pick the "Python (ddm-in-the-wilds)" kernel
```

Conda users can start from `environment.yml` instead of the venv. The versions in
`requirements.txt` are the ones every committed result was produced with.

## Layout

```
notebooks/eda.ipynb   what the caches contain, accuracy on seen and unseen domains,
                      block structure of the errors, domain separability of the activations
notebooks/rq1.ipynb   RQ1: five detectors on the error bit
notebooks/rq2.ipynb   RQ2: the same detectors on a C2ST of the activations
scripts/              cache building, paper figures, cache download
results/              every table the notebooks write (rq1/, rq2/, eda/)
figures/              every figure the notebooks write
archive/              notebooks from earlier designs of the study, kept for provenance
```

## The notebooks

`notebooks/eda.ipynb` — exploratory analysis before any detector runs. Inventory of the three
caches, accuracy and confidence on seen and unseen domains, the per-domain error streams RQ1
builds, how much errors cluster inside a slide, plate or camera-day (ICC and design effect), one
full stream with its change points, and a cross-validated C2ST between domains on the frozen
activations. Writes `results/eda/` and `figures/eda/`.

`notebooks/rq1.ipynb` — the five detectors on the error bit, the baseline the rest of the study
is measured against. Fixed false-alarm budget (which detector catches the most domain changes?)
and fixed recall (what does each spend in false alarms and delay?). Three within-domain
arrangements (`intact`, `blocks-permuted`, `shuffled`), each calibrated separately, a rotation
null for every number, and a cluster bootstrap over whole streams. Writes `results/rq1/` and
`figures/rq1/`; ~70 min on 16 cores.

`notebooks/rq2.ipynb` — the same detectors reading a two-window C2ST score on the activations,
against the error bit re-scored under the same grid and span. Three feeds (`held`, `point`,
`every`), a null check on what the score does between changes, the per-detector channel
contrast and the rank change. Writes `results/rq2/`; the C2ST signals are cached under
`results/rq2/signals/` (not committed) and the first run computes them.

The notebooks are self-contained: they import nothing from `scripts/` and read nothing but the
caches. They are generated from builder scripts kept outside this repository, so edit the
builder, not the notebook.

## Reproducing the paper's tables and figures

```
python scripts/fig_rq1_paper.py            # figures/rq1/paper_*.pdf
python scripts/fig_rq2_paper.py            # figures/rq2/paper_*.pdf
python scripts/paper_supplement_tables.py  # the paper's .tex tables, into ../paper/
```

Every number quoted in the paper is in `results/rq1/` or `results/rq2/`. `events.csv` under
`results/rq1/` (1.8 M rows, one per scored change) is not committed; the notebook regenerates it.

## Inputs

`cache/`, `data/` and `models/` are not in the repository. The notebooks read two archives per
benchmark: `cache/<key>_cache.npz` (error bit, domain, block, split and row id for every
evaluation image) and `cache/<key>_feat.npz` (frozen ImageNet ResNet-50 activations for the same
rows). `scripts/fetch_cache.sh` downloads all six from the `cache-v1` release and checks them
against `scripts/cache.sha256`. Set `DDM_ROOT` if the caches live elsewhere.

Rebuilding the caches from images needs a GPU and `pip install -r requirements-models.txt`:

1. Camelyon17 and RxRx1 and their ERM checkpoints came from WILDS. CodaLab has returned
   HTTP 500 since April 2026 (p-lambda/wilds#174, #175), so `wilds.get_dataset(download=True)`
   no longer works; existing local copies are the only route, and the published caches are the
   practical one. `notebooks/drift_detection.ipynb` writes the two caches from a local copy.
2. Terra Incognita is built from Caltech Camera Traps: put `eccv_18_all_images_sm.tar.gz` and
   `caltech_camera_traps.json.zip` into `data/terra_incognita/_dl/` and run
   `python scripts/prepare_terra.py`, which keeps the four DomainBed locations and ten classes.
   Then `python scripts/train_backbone.py terra && python scripts/cache_predictions.py terra`.
3. `python scripts/features.py <key>` for each benchmark.

## References

- J. Gama, P. Medas, G. Castillo, P. Rodrigues. Learning with drift detection. SBIA, 2004.
- M. Baena-García et al. Early drift detection method. ECML PKDD workshop, 2006.
- R. S. M. Barros et al. RDDM: reactive drift detection method. Expert Systems with Applications, 2017.
- A. Bifet, R. Gavaldà. Learning from time-changing data with adaptive windowing. SDM, 2007.
- C. Raab, M. Heusinger, F.-M. Schleif. Reactive soft prototype computing for concept drift streams. Neurocomputing, 2020.
- D. Lopez-Paz, M. Oquab. Revisiting classifier two-sample tests. ICLR, 2017.
- G. Hovakimyan, J. M. Bravo. Label-free visual concept drift detection via classifier two-sample tests and characteristic function embeddings. Journal of Soft Computing and Decision Analytics 4(1), 2026.
- P. W. Koh et al. WILDS: a benchmark of in-the-wild distribution shifts. ICML, 2021.
- S. Beery, G. Van Horn, P. Perona. Recognition in terra incognita. ECCV, 2018.
