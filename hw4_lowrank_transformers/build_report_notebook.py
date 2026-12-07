"""Build the executed-report notebook from the result tables."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(True)}


CELLS = [
    md("""# HW4 — Rank structure and low-rank compression of a time-series Transformer

**Author:** Демьянов Степан Тимофеевич, НИУ ВШЭ, 3 курс, 2026.

This is the rendered report. The experimental notebook is
`hw4_lowrank_transformers.ipynb`; all numbers below were produced by it on
Kaggle CPU. The official 300-object test split is descriptive and was not
used to select the model or the compression schedule.
"""),
    md("""## Protocol

AWR: 9 channels, length 144, 25 classes; 220 train / 55 validation / 300
test objects. The model is a patch Transformer trained from scratch (patch 8,
`d_model=96`, 3 layers, 4 heads). Three seeds (42, 43, 44) are averaged.
Compression is post-hoc truncated SVD of Q/K/V and output projections; no
fine-tuning.

The rank is `rank_epsilon(U) = |{j : s_j(U)/s_1(U) > epsilon}|`.
"""),
    md("""## Baseline quality and cost

The table shows the three runs and their mean ± std. `fit_time_s` includes
training and validation passes until early stopping; inference is for all
300 test objects on CPU.
"""),
    code("""import pandas as pd
from IPython.display import display, Image

baseline = pd.read_csv('results/baseline_runs.csv')
summary = pd.read_csv('results/baseline_summary.csv')
display(baseline[['seed','best_epoch','val_accuracy','test_accuracy','test_macro_f1','fit_time_s','inference_ms']])
display(summary)
"""),
    md("""## Rank flow across depth

Corpus-level rank grows with depth at both thresholds. At `epsilon=0.01`
the first layer already saturates the rank at 96; at `epsilon=0.1` the growth
is gradual. Per-sample rank is not shown because it saturates at 19 tokens.
"""),
    code("""rank = pd.read_csv('results/layer_rank_summary.csv')
cols = ['state','layer','kind','epsilon','global_rank_mean','global_rank_std']
display(rank[cols].sort_values(['epsilon','layer']).to_string(index=False))
display(Image(filename='results/figures/fig01_layer_spectra.png'))
display(Image(filename='results/figures/fig02_layer_rank.png'))
"""),
    md("""## Attention maps vs attention projections

The softmax attention map is low-rank, but the Q/K/V and output projection
matrices are not. This is the central distinction of the experiment.
"""),
    code("""wrank = pd.read_csv('results/attention_weight_rank_summary.csv')
mrank = pd.read_csv('results/attention_map_rank_summary.csv')
display(wrank.sort_values(['matrix','layer','epsilon']).to_string(index=False))
display(mrank.sort_values(['layer','epsilon']).to_string(index=False))
display(Image(filename='results/figures/fig03_attention_weight_spectra.png'))
display(Image(filename='results/figures/fig06_attention_map_example.png'))
"""),
    md("""## Rank sweep

`uniform rank` is applied to every attention projection. Rank 48 is a
full-rank control with the same parameter count as the original model; ranks
4–40 are real compression. Accuracy drops sharply at low ranks, and CPU
inference does not improve.
"""),
    code("""sweep = pd.read_csv('results/rank_sweep_summary.csv')
display(sweep[['uniform_rank','total_params_mean','param_ratio_mean','attention_param_ratio_mean','test_accuracy_mean','test_accuracy_std','inference_ms_mean']].to_string(index=False))
display(Image(filename='results/figures/fig04_rank_sweep.png'))
"""),
    md("""## Equal-budget schedule ablation

`uniform 16`, `flow 8/16/24`, and `reverse 24/16/8` all have 162,169
parameters. The reverse schedule (stronger compression of later layers) is
best; the flow schedule predicted by the paper is worst. This small model
does not reproduce the early-layer compressibility claim.
"""),
    code("""comp = pd.read_csv('results/compression_summary.csv')
order = ['original','uniform_16','flow_8_16_24','reverse_24_16_8','uniform_8','flow_4_8_12']
comp = comp.set_index('schedule').loc[order].reset_index()
display(comp[['schedule','ranks','total_params_mean','param_ratio_mean','test_accuracy_mean','test_accuracy_std','inference_ms_mean']].to_string(index=False))
display(Image(filename='results/figures/fig05_schedule_comparison.png'))
"""),
    code("""import json
print(json.dumps(json.load(open('results/compression_sanity.json')), indent=2))
"""),
    md("""## Conclusions

1. Representation rank grows with depth: at `epsilon=0.1` the corpus-level
   rank goes from 18.7 at the embedding to 43.0 after the last layer. At
   `epsilon=0.01`, layer 0 already reaches rank 96.
2. Attention maps are low-rank (mean rank about 11 of 19 at
   `epsilon=0.01`); the Q/K/V weights are full-rank 96 even at
   `epsilon=0.1`. Low-rank attention maps do not imply low-rank attention
   weights.
3. Post-hoc SVD compression is not free: at 84.4% of the original total
   parameters (rank 32) test accuracy falls from 0.928 to 0.761; at 92.2%
   (rank 40) it is 0.880; even rank 48 (100% parameters) is 0.912.
4. With an equal budget of 162,169 parameters, reverse 24/16/8 (0.439) beats
   uniform 16 (0.284) and flow 8/16/24 (0.157). In this model early layers
   are more sensitive to compression, not more compressible.
5. CPU inference does not improve: the low-rank two-layer factorization is
   not faster than the original fused attention in this implementation.
6. The rank-flow phenomenon is visible at the representation level, but the
   practical compression schedule from the paper does not transfer to a small
   from-scratch model trained on 220 objects. This is a negative result for
   the universal-compressibility claim, not a failed implementation: a
   full-rank factorization reproduces logits to `1.3e-5`.

### Limitations

One corpus, three seeds, 220 training objects, three encoder layers, no
fine-tuning after compression, MLP blocks left uncompressed, CPU-only
timings, and descriptive test metrics. The per-sample rank saturates at the
number of tokens and is not used for the flow conclusion.
"""),
]


def main():
    nb = {"cells": CELLS, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"}},
        "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "report.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    print("wrote", out, "cells", len(CELLS))


if __name__ == "__main__":
    main()
