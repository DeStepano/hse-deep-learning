INTRO_MD = """# HW3 — Mantis as a frozen feature extractor on AWR

**Author:** Демьянов Степан Тимофеевич, НИУ ВШЭ, 3 курс, 2026.

## Task

Mantis is a time-series classification foundation model.  The question of
this homework is narrower than “is Mantis good”: **do its pretrained
representations transfer to a new multivariate corpus, and which layer and
token aggregation should be used?**

We use the UEA **ArticularyWordRecognition (AWR)** corpus (9 channels,
length 144, 25 classes, 275 train / 300 test objects).  Mantis is kept
**frozen**: we extract features from several transformer layers, train a
linear classifier on top, and compare it with a compact Transformer trained
from scratch.

## Protocol

* Model selection uses **stratified 5-fold cross-validation on the 275
  training objects**.  The official 300-object test split is used for the
  final descriptive comparison only; it is not used to choose the layer,
  token aggregation or input length.
* AWR is parsed from the raw `.ts` files.  The supervised baseline uses
  per-fold channel normalization; Mantis receives raw series resized by
  linear interpolation (the model has its own per-series scaling).
* The Mantis checkpoint is `paris-noah/MantisV2` (ICML 2026).  Features are
  extracted independently for each channel and concatenated, exactly as in
  the official `MantisTrainer.transform` path.
* The classifier is `StandardScaler + LogisticRegression(C=1.0)`.
* Baseline: a patch-based Transformer trained from scratch (patch length 16,
  `d_model=128`, 2 layers, 4 heads), early-stopped on each CV fold.
* All computations are run on Kaggle.  This notebook is self-contained; the
  raw `.ts` files are attached as a Kaggle dataset or placed in `data/`.

## What is compared

1. Mantis layers 0–5 with the `combined` output token.
2. At the best layer: `cls_token`, `mean_token`, and `cls_token + mean_token`.
3. Temporal-scale ablation: input length 256, 512, and concatenation of both.
4. The from-scratch Transformer baseline on quality, parameters and runtime.

The resulting tables are written to `results/` and the figures to
`results/figures/`.
"""

DATA_MD = """## Data

AWR is part of the UEA Multivariate Time Series Classification Archive
(Bagnall et al., 2018).  It contains measurements of articulatory movement
from EMA sensors.  We use the official train/test split:

| Split | Objects | Channels | Length | Classes |
|---|---:|---:|---:|---:|
| train | 275 | 9 | 144 | 25 |
| test | 300 | 9 | 144 | 25 |

The raw files are included in `data/` for reproducibility.  They are not
relicensed; see `data/LICENSE.md` and the UEA archive page.
"""

METHOD_MD = """## Method details

The Mantis encoder is frozen.  For a chosen transformer layer and token
aggregation, every channel is encoded independently and the nine channel
embeddings are concatenated.  A linear probe is fitted on the resulting
vector.  This is the zero-shot feature-extraction regime from the Mantis
paper, not fine-tuning.

The from-scratch baseline is intentionally modest: it has to learn both
temporal patterns and channel interactions from 275 labelled objects.  It is
not a tuned state-of-the-art model; it is a controlled reference for the
question “do pretrained features help?”.

All selection is CV-based.  The test split is evaluated once for the selected
Mantis configuration and once for the baseline; the other rows are
descriptive and are labelled accordingly.
"""

RUN_MD = """## Experiment

The next cells load the data, train the baseline, extract frozen Mantis
features for the layer/token grid, run the ablations, and write all result
tables and figures.  On Kaggle CPU the run takes several minutes; most of the
time is spent in the frozen encoder forward passes.
"""
