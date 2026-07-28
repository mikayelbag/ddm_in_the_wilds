# DDMs in the Wild

Drift detection on image streams, across detectors and across model architectures.

A deployed image classifier loses accuracy when its inputs start coming from a source it never
trained on: a new hospital, a new laboratory batch, a new camera. Stream-mining detectors such as
DDM (Gama et al., 2004) monitor the model's error rate and were designed on low-dimensional,
mostly synthetic streams. This repository runs them on real image streams from
[WILDS](https://wilds.stanford.edu/) and measures two things the original papers cannot: how the
detectors behave when the errors come from a deep network, and whether the choice of architecture
changes what they can see.

Two benchmarks so far, chosen to be unlike each other:

| | Camelyon17 | RxRx1 |
|---|---|---|
| images | 96x96 H&E tissue patches | 256x256 fluorescent cell images |
| task | tumour / normal (2 classes) | which siRNA (1,139 classes) |
| domain | hospital (5) | experiment / batch (51) |
| model | DenseNet-121 | ResNet-50 |
| in-distribution accuracy here | ~84% | ~36% |

## What drift costs

![Per-domain accuracy on both benchmarks](figures/accuracy_drop.png)

Same model, same weights, different data source: 23% of Camelyon17's accuracy and 24% of RxRx1's
is lost on domains absent from training. Each bar is one hospital or one experiment.

## DDM on the error stream

Streams are built by taking 1500 images from the training domains and then the whole of one unseen
domain, so the switch is a known changepoint. The detector resets after each alarm, as it would in
deployment where an alarm triggers retraining.

RxRx1, one stream per unseen experiment (`results/ddm_rxrx1.txt`):

| | |
|---|---|
| detected | 7 of 18 unseen experiments |
| median delay | 240 images after the switch (range 128-362) |
| experiment size | ~400 images |
| error rate | 0.64 on training experiments, 0.73 on unseen ones |

The eleven misses are experiments whose error rate sits close to the training baseline. With a base
error of 0.64 the binomial bound has little room left, which is the practical limit of monitoring a
1139-class task through a binary error stream.

Camelyon17 (`results/ddm_camelyon17.txt`): the held-out validation hospital (error 0.21 against
0.16 in-distribution) is never detected; the test hospitals (error 0.50) are detected 93 images
after the switch. One false alarm occurs in the in-distribution prefix in both runs.

## Architecture: CNN features against transformer features

![CNN and transformer drift signal on RxRx1](figures/cnn_vs_transformer.png)

The same label-free signals read off two architectures on RxRx1, the CNN's penultimate features against
[OpenPhenom](https://huggingface.co/recursionpharma/OpenPhenom) ViT-MAE embeddings
(`results/probe_cnn_vs_transformer.txt`):

| signal | ResNet-50 | OpenPhenom |
|---|---|---|
| cell-type probe accuracy drop | 0.002 | 0.027 |
| cell-type probe confidence drop | 0.001 | 0.012 |
| domain-classifier AUC, unseen mean | 0.953 | 0.981 |
| nearest-centroid siRNA accuracy drop | 0.320 (68% rel.) | 0.045 (88% rel.) |

Both architectures separate unseen batches almost perfectly (AUC 0.95 and 0.98), so batch identity is
recoverable from the features either way. The transformer separates them slightly better and its
probe degrades about ten times more, which is the kind of trade-off between robustness and
detectability this project is set up to measure. The cell-type probe is close to saturated on both
architectures, so its drop is a weak signal on this task; the nearest-centroid siRNA numbers
(`results/centroid_drift.txt`) are the sharper comparison, and there the CNN features carry far
more of the task to begin with (0.468 against 0.052 on training experiments).

## Layout

```
notebooks/drift_detection.ipynb   pipeline: one DatasetSpec per benchmark, inference, caching,
                                  static diagnostics, stream construction, detectors, scoring
scripts/ddm.py                    DDM and the stream helpers
scripts/signals.py                label-free signals, shared by the scripts and the figures
scripts/ddm_rxrx1.py              DDM per unseen RxRx1 experiment
scripts/ddm_camelyon17.py         DDM on held-out Camelyon17 hospitals
scripts/probe_cnn_vs_transformer.py   label-free signals off both architectures
scripts/centroid_drift.py         nearest-centroid accuracy from frozen features
scripts/featurize_openphenom.py   OpenPhenom embeddings for the cached RxRx1 images
scripts/fig_accuracy_drop.py      figures/accuracy_drop.{pdf,png}
scripts/fig_cnn_vs_transformer.py figures/cnn_vs_transformer.png
results/                          stdout of each script, as committed
```

`data/`, `models/` and `cache/` are not in the repository. Set `DDM_ROOT` if they live elsewhere.

## Running it

```bash
pip install -r requirements.txt
```

1. Download the benchmarks and the pretrained ERM checkpoints from WILDS into `data/` and
   `models/`.
2. Run `notebooks/drift_detection.ipynb`. Section 3 checks the inference path against the released
   WILDS predictions; section 4 writes `cache/{camelyon17,rxrx1}_cache.npz`, which everything else
   reads.
3. For the transformer comparison, produce the embeddings first:

   ```bash
   git clone https://github.com/recursionpharma/maes_microscopy
   pip install -e maes_microscopy
   python scripts/featurize_openphenom.py
   ```

   The OpenPhenom weights carry a non-commercial licence from Recursion; check it before use.
4. Then any of the scripts, for example `python scripts/ddm_rxrx1.py`.

## Caveats

- Camelyon17 accuracy runs below the published WILDS figures for the same checkpoint (id_val 0.84
  here against 0.975 published). Normalisation variants, fp16, key mapping and checkpoint epoch
  were ruled out; image decoding is the remaining suspect. The relative seen-to-unseen gap is
  unaffected, but the absolute numbers should not be read as a reproduction. RxRx1 agrees with the
  released per-sample predictions at 0.998, so the inference path itself is sound.
- RxRx1 drift is nested: cell type (coarse) on top of experimental batch (fine), and the OOD splits
  draw from all four cell types. Restricting to one cell type isolates batch drift; conditioning on
  cell type rather than filtering is the better fix and is not done yet.
- Images are capped per domain so no single hospital or experiment dominates.
- All streams have abrupt changepoints. Gradual drift, where DDM-style detectors classically
  struggle, is not covered yet.

## References

- J. Gama, P. Medas, G. Castillo, P. Rodrigues. Learning with drift detection. SBIA, 2004.
- M. Baena-Garcia et al. Early drift detection method. ECML PKDD workshop, 2006.
- G. Hovakimyan, J. M. Bravo. Evolving strategies in machine learning: a systematic review of
  concept drift detection. Information 15:786, 2024.
- Q.-T. Tran, N.-A. Le-Khac, M. Bertolotto. Concept drift detection in image data stream: a survey.
  Artificial Intelligence Review 59(1):33, 2025.
- P. W. Koh et al. WILDS: a benchmark of in-the-wild distribution shifts. ICML, 2021.
