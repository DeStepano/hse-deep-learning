"""Build a self-contained Kaggle notebook from the src modules."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(True)}


def read(name):
    return (SRC / name).read_text(encoding="utf-8")


def main():
    import notebook_intro
    cells = [
        md(notebook_intro.INTRO_MD),
        md(notebook_intro.DATA_MD),
        code("!pip -q install mantis-tsfm==1.1.0\n"),
        md(notebook_intro.METHOD_MD),
        code("import sys, os, json, time, random\n"
             "from pathlib import Path\n"
             "import numpy as np\n"
             "import pandas as pd\n"
             "import torch\n"
             "import matplotlib\n"
             "matplotlib.use('Agg')\n"
             "import matplotlib.pyplot as plt\n"
             "from sklearn.model_selection import StratifiedKFold\n"
             "from sklearn.linear_model import LogisticRegression\n"
             "from sklearn.preprocessing import StandardScaler\n"
             "from sklearn.pipeline import make_pipeline\n"
             "from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score\n"
             "print('torch', torch.__version__, 'cuda', torch.cuda.is_available())\n"),
        code(read("data.py")),
        code(read("models.py")),
        code(read("experiment.py").replace(
            "from data import (SEED, apply_normalization, load_awr, make_folds,\n"
            "                  normalize_stats, resize_series)\n", "").replace(
            "from models import PatchTransformer, count_trainable\n", "")),
        md(notebook_intro.RUN_MD),
        code("ROOT = Path.cwd()\n"
             "set_seed(42)\n"
             "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
             "result = run_all(root=ROOT, device=device, seed=42)\n"),
        code(read("figures.py")),
        code("make_all_figures(ROOT / 'results', ROOT / 'results' / 'figures')\n"
             "print('figures saved')\n"),
        code("from sklearn.metrics import classification_report\n"
             "print(result['summary'].to_string(index=False))\n"
             "print('\\nLayer sweep:')\n"
             "print(result['layer_sweep'][['layer','cv_accuracy_mean','cv_accuracy_std','test_accuracy']].to_string(index=False))\n"
             "print('\\nToken ablation:')\n"
             "print(result['token_ablation'][['token','cv_accuracy_mean','test_accuracy']].to_string(index=False))\n"
             "print('\\nScale ablation:')\n"
             "print(result['scale_ablation'][['scale','cv_accuracy_mean','test_accuracy']].to_string(index=False))\n"),
    ]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "hw3_mantis.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "cells", len(cells))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(SRC))
    main()
