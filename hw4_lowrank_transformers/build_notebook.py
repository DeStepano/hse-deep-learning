"""Build the self-contained Kaggle notebook from the src modules."""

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


def strip_local_imports(text):
    text = text.replace(
        "from analysis import (EPSILONS, attention_map_example, attention_map_tables,\n"
        "                      attention_weight_tables, collect_states, global_spectra,\n"
        "                      rank_table)\n", "")
    text = text.replace(
        "from data import (SEED, apply_normalization, dataset_summary, load_awr,\n"
        "                  normalize_stats, split_train_val)\n", "")
    text = text.replace(
        "from models import (PatchTransformer, attention_parameter_count,\n"
        "                    compress_attention, count_trainable, model_size_bytes)\n", "")
    return text


def main():
    import notebook_intro
    cells = [
        md(notebook_intro.INTRO_MD),
        md(notebook_intro.DATA_MD),
        md(notebook_intro.METHOD_MD),
        code(
            "import json, os, platform, random, time\n"
            "from copy import deepcopy\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import torch\n"
            "import matplotlib\n"
            "matplotlib.use('Agg')\n"
            "import matplotlib.pyplot as plt\n"
            "from torch import nn\n"
            "from torch.utils.data import DataLoader, TensorDataset\n"
            "from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score\n"
            "print('torch', torch.__version__, 'cuda', torch.cuda.is_available())\n"
        ),
        code(read("data.py")),
        code(read("models.py")),
        code(read("analysis.py")),
        code(strip_local_imports(read("experiment.py"))),
        md(notebook_intro.RUN_MD),
        code(
            "ROOT = Path.cwd()\n"
            "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "result = run_all(root=ROOT, device=device, seeds=(42, 43, 44))\n"
        ),
        code(read("figures.py")),
        code(
            "make_all_figures(ROOT / 'results', ROOT / 'results' / 'figures')\n"
            "print('figures saved')\n"
        ),
        code(
            "print('\\nBaseline runs:')\n"
            "print(result['baseline'][['seed','val_accuracy','test_accuracy',"
            "'test_macro_f1','total_params','fit_time_s']].to_string(index=False))\n"
            "print('\\nLayer ranks (per-sample mean, epsilon=0.01):')\n"
            "lr = result['layer_rank_summary']\n"
            "print(lr[np.isclose(lr['epsilon'], 0.01)]["
            "['state','layer','kind','per_sample_rank_mean_mean',"
            "'per_sample_rank_mean_std']].to_string(index=False))\n"
            "print('\\nCompression summary:')\n"
            "print(result['compression_summary']["
            "['schedule','ranks','test_accuracy_mean','total_params_mean',"
            "'attention_params_mean','inference_ms_mean']].to_string(index=False))\n"
        ),
    ]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"}},
        "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "hw4_lowrank_transformers.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    print("wrote", out, "cells", len(cells))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(SRC))
    main()
