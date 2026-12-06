#!/usr/bin/env python3
"""Build and (optionally) execute report.ipynb from HW2 results."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": """# ДЗ 2. ChannelTokenFormer: отчёт

Результаты эксперимента на ETTh1. Код обучения и все конфигурации —
в `hw2_channel_token_former.ipynb`; здесь только таблицы, графики и выводы.
"""},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": """import pandas as pd
from IPython.display import Image, Markdown, display
pd.set_option('display.max_rows', 100)
runs = pd.read_csv('results/runs.csv')
runs[['name','model','cmse','cmae','params','wall_time_s']]"""},
        {"cell_type": "markdown", "metadata": {}, "source": "## Пропуски\n"},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": """missing = pd.read_csv('results/missing.csv')
missing"""},
        {"cell_type": "markdown", "metadata": {}, "source": "## Графики\n"},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": """for name in ['fig01_quality.png','fig02_params.png','fig03_time.png',
             'fig04_missing.png','fig05_ablation.png']:
    display(Image(filename=f'results/figures/{name}'))"""},
        {"cell_type": "markdown", "metadata": {}, "source": "## Итоговый отчёт\n"},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": "display(Markdown(open('README.md', encoding='utf-8').read()))"},
    ]
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "report.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print("wrote", out)
    if args.execute:
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert",
                        "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=300", str(out)], check=True)
        print("executed", out)


if __name__ == "__main__":
    main()
