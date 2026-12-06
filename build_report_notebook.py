#!/usr/bin/env python3
"""Build report.ipynb from results/ (no training, no torch).

Without flags the builder writes the report source (code cells have no outputs).
Use ``--execute`` to run the report and save outputs, producing a ready-to-read
static report; this is how the committed report.ipynb was generated.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true",
                        help="execute the built notebook with nbconvert and save outputs")
    parser.add_argument("--timeout", type=int, default=300,
                        help="per-cell execution timeout in seconds")
    args = parser.parse_args()
    conclusion = (RES / "conclusion.md").read_text(encoding="utf-8") \
        if (RES / "conclusion.md").exists() else "_нет conclusion.md_"
    figures = sorted((RES / "figures").glob("fig*.png"))

    cells = [
        md("""# ДЗ 1. EdgeMTSC: отчёт о результатах

Это отрендеренный отчёт по результатам Kaggle-прогона.
Полный код экспериментов и обучения — в `hw1_edge_mtsc.ipynb` / `src/`.

Ссылки на Kaggle:
* [Финальный публичный CPU-прогон (1 seed)](https://www.kaggle.com/code/lisalizka/hw1-edge-mtsc-final-cpu)
* [Smoke-проверка финальной версии](https://www.kaggle.com/code/lisalizka/hw1-edge-mtsc-final-smoke)
"""),
        md("## Вычислительная конфигурация\n"),
        code("print(open('results/environment.txt').read())"),
        md("## Манифест воспроизводимости\n"),
        code("print(open('results/MANIFEST.json').read())"),
        md("## Сводная таблица\n"),
        md("Один seed (42); `std` не рассчитывался. `fit_time_s` — время train+validation.\n"),
        code("""import pandas as pd
pd.set_option('display.max_rows', 100)
summary = pd.read_csv('results/results_summary.csv')
summary[['corpus','model','acc_mean','f1_macro_mean',
         'params','fit_time_s_mean','peak_gpu_mem_gb_mean']].rename(
    columns={'fit_time_s_mean': 'fit_time_s'})"""),
        md("## Абляции\n"),
        code("pd.read_csv('results/ablation_deltas.csv')"),
        md("## Structural reparameterization\n"),
        code("pd.read_csv('results/srp_summary.csv')"),
        md("## SRP consistency check: accuracy(main) == accuracy(SRP before merge)\n"),
        code("pd.read_csv('results/srp_checks.csv')"),
        md("## SyntheticCorr: diagnostics (univariate stats vs channel correlations vs CI-CNN)\n"),
        code("pd.read_csv('results/syntheticcorr_baselines.csv')"),
        md("## Графики\n"),
    ]
    for p in figures:
        cells.append(md(f"### {p.stem}\n"))
        cells.append(code(
            f"from IPython.display import Image, display\n"
            f"display(Image(filename='results/figures/{p.name}'))"))
    cells.append(md("## Выводы\n\n" + conclusion))

    for i, c in enumerate(cells):
        c["id"] = f"cell_{i:04d}"
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = ROOT / "report.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(f"wrote {out} ({len(cells)} cells)")
    if args.execute:
        subprocess.run([
            sys.executable, "-m", "jupyter", "nbconvert",
            "--to", "notebook", "--execute", "--inplace",
            f"--ExecutePreprocessor.timeout={args.timeout}", str(out),
        ], check=True)
        print(f"executed and saved outputs: {out}")


if __name__ == "__main__":
    main()
