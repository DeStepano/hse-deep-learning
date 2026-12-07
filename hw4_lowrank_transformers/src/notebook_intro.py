INTRO_MD = """# HW4 — Rank structure and low-rank compression of a time-series Transformer

**Author:** Демьянов Степан Тимофеевич, НИУ ВШЭ, 3 курс, 2026.

## Task

The paper *Understanding Transformers for Time Series: Rank Structure,
Flow-of-ranks, and Compressibility* (ICLR 2026) argues that time-series
representations have rapidly decaying singular spectra, that early layers are
more compressible than late layers, and that attention projections admit
accurate low-rank approximations.

This homework tests those claims on a concrete multivariate corpus with a
small Transformer trained from scratch.  We ask three questions:

1. How does the numerical rank of the representations change with depth?
2. How low-rank are the attention projection matrices?
3. How much can the trained model be compressed by truncated SVD, and does a
   depth-dependent rank schedule beat a uniform one at the same parameter
   budget?

## Corpus

We use the UEA **ArticularyWordRecognition (AWR)** corpus: 9 channels,
length 144, 25 classes, 275 training and 300 test objects.  It is a
multivariate sensor corpus, not a table of independent features.  The raw
`.ts` files are included in `data/`.

## Protocol

* The official 275 training objects are split into 220 train / 55 validation
  (stratified, fixed split seed 2026).  The 300 test objects are used only
  for descriptive final evaluation.
* A compact patch Transformer is trained from scratch: patch length 8,
  `d_model=96`, 3 encoder layers, 4 heads, `dim_feedforward=192`.
* Training uses AdamW, batch 32, learning rate 1e-3, weight decay 1e-4,
  at most 40 epochs with early stopping on validation.
* Three training seeds (42, 43, 44) are run; results are reported as
  mean ± std across seeds.  The split is the same for all seeds.
* Rank is the numerical rank
  `rank_epsilon(U) = |{j : sigma_j(U) / sigma_1(U) > epsilon}|`.
  We report both the corpus-level rank of all tokens and the mean per-sample
  rank.
* Compression is post-hoc: each Q/K/V projection and each attention output
  projection is replaced by a truncated-SVD factorization.  No fine-tuning
  is performed after compression.
* The equal-budget ablation compares `[16,16,16]` with `[8,16,24]` and the
  reverse schedule `[24,16,8]`; all three have the same total rank sum.

## What is measured

* Normalized singular spectra of the input embedding, layer inputs/outputs
  and the final normalized representation.
* Epsilon-ranks for epsilon in `{0.1, 0.01, 0.001, 0.0001}`.
* Singular spectra and epsilon-ranks of Q/K/V and output projection weights.
* Singular spectra and rank of the softmax attention maps, plus one explicit
  truncated-SVD reconstruction.
* Test accuracy, macro-F1, parameter count, model size and CPU inference time
  for the original model and all compressed variants.
"""

DATA_MD = """## Data

AWR is part of the UEA Multivariate Time Series Classification Archive
(Bagnall et al., 2018).  It contains measurements of articulatory movement
from EMA sensors.  We use the official train/test split:

| Split | Objects | Channels | Length | Classes |
|---|---:|---:|---:|---:|
| train | 275 | 9 | 144 | 25 |
| test | 300 | 9 | 144 | 25 |

The 275 training objects are further split into 220 train / 55 validation.
The raw files are included in `data/`; they are not relicensed.  See
`data/LICENSE.md` and `data/README.md`.
"""

METHOD_MD = """## Method details

### Representations and rank

For a trained model we run the 300 test objects through the encoder and
collect the input embedding, the input and output of every encoder layer, and
the final normalized representation.  Each state has shape
`(objects, tokens, d_model)`.  The corpus-level rank is computed after
flattening the first two dimensions; the per-sample rank is computed for each
object separately and averaged.  Singular values are always normalized by the
largest one.

### Attention maps vs attention projections

The softmax attention map is an `L x L` matrix.  It is useful for diagnosing
rank, but truncating it does not reduce the number of model parameters.  The
actual compression therefore targets the `d x d` Q/K/V and output projection
weights, as in the paper.  We report both objects and make the distinction
explicit.

### Compression

For a weight matrix `W = U S V^T`, the rank-r truncated SVD is
`W_r = U_r S_r V_r^T`.  We store it as two linear layers,
`down = S_r^{1/2} V_r^T` and `up = U_r S_r^{1/2}`, with the original bias.
This reduces both parameter count and inference work.  The MLP blocks are not
compressed in this experiment, so the reported total reduction is smaller
than the attention-only reduction.

### Selection

No hyperparameter search is performed.  The architecture and training recipe
are fixed before the test set is touched.  The test metrics of every
compression variant are descriptive; the compression schedule is not chosen
on test.
"""

RUN_MD = """## Experiment

The next cells load AWR, train the three seeds, collect the representations,
compute singular spectra and ranks, evaluate the SVD-compressed models, and
write the tables and figures to `results/`.  The run is CPU-only and is
executed on Kaggle; no training is run on the local Mac.
"""
