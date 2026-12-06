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
    md("""# HW3 — Mantis on AWR: executed report

**Author:** Демьянов Степан Тимофеевич, НИУ ВШЭ, 3 курс, 2026.

This notebook is the rendered report.  The experimental notebook is
`hw3_mantis.ipynb`; all numbers below were produced by that notebook on
Kaggle CPU.  Model selection used only 5-fold CV on the 275 training objects.
"""),
    md("""## Setup and results

The table below is the final comparison.  “Selected model” cost means:
for the Transformer, training on all 275 objects; for Mantis, frozen encoder
feature extraction for the selected configuration plus fitting the linear
probe.  End-to-end inference includes the encoder forward pass for Mantis.
"""),
    code("""import pandas as pd
from IPython.display import display, Image
summary = pd.read_csv('results/results_summary.csv')
display(summary)
"""),
    md("""## Layer sweep

CV accuracy is the selection criterion.  Layers 2 and 5 tie; layer 2 is
selected because it is earlier (and therefore cheaper to evaluate).
"""),
    code("""layer = pd.read_csv('results/layer_sweep.csv')
display(layer[['layer','cv_accuracy_mean','cv_accuracy_std','test_accuracy']])
display(Image(filename='results/figures/fig01_layer_sweep.png'))
"""),
    md("""## Token aggregation ablation

At layer 2, CLS and CLS+mean tie on CV; CLS is selected as the smaller
representation.  Test accuracy is identical for all three variants.
"""),
    code("""token = pd.read_csv('results/token_ablation.csv')
display(token[['token','feature_dim','cv_accuracy_mean','test_accuracy']])
display(Image(filename='results/figures/fig02_token_ablation.png'))
"""),
    md("""## Temporal-scale ablation

The 256 and 512 inputs are indistinguishable on CV; concatenating them
raises CV to 1.0 but does not change test accuracy.  This is descriptive,
not evidence of a robust multi-scale gain.
"""),
    code("""scale = pd.read_csv('results/scale_ablation.csv')
display(scale[['scale','feature_dim','cv_accuracy_mean','test_accuracy']])
display(Image(filename='results/figures/fig04_scale_ablation.png'))
"""),
    md("""## Cost and per-class behaviour

Mantis is not “lighter” than the baseline in this setup: the encoder has
4.19M parameters and its end-to-end CPU inference is much slower.  The gain
is accuracy with a frozen encoder and a linear probe.
"""),
    code("""display(Image(filename='results/figures/fig03_baseline_vs_mantis.png'))
display(Image(filename='results/figures/fig05_cost.png'))
display(Image(filename='results/figures/fig06_per_class_f1.png'))
"""),
    md("""## Conclusions

1. Frozen Mantis features improve AWR test accuracy from 0.960 to 0.993
   (CV 0.9855 → 1.000); 10 additional correct objects out of 300.
2. The useful representation is intermediate: layer 2 (tied with layer 5)
   is better than layer 0; the last layer is not uniquely best.
3. CLS and CLS+mean tie on CV; mean alone is slightly worse.  There is no
   evidence here that the combined token is necessary.
4. Multi-scale concatenation improves CV but not test; the result is
   descriptive and should not be over-interpreted.
5. Mantis helps when labelled data are scarce and a frozen encoder can
   provide a strong representation.  It is not a free lunch: 4.3M total
   parameters and ~17.7 s end-to-end CPU inference for 300 objects versus
   0.29M and ~0.04 s for the simple Transformer.

### Limitations

One corpus, one seed, 300 test objects, linear probe rather than
fine-tuning, and a deliberately simple baseline.  The McNemar check
(11 vs 1 discordant, p ≈ 0.006) is descriptive and uncorrected.  Absolute
timings are Kaggle-CPU-specific.
"""),
]


def main():
    nb = {"cells": CELLS, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "report.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "cells", len(CELLS))


if __name__ == "__main__":
    main()
