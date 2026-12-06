#!/usr/bin/env python3
"""Build the self-contained Kaggle notebook for HW2."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
FILES = ["patch_nocross.py", "suite.py",
         "missing_eval.py", "figures.py", "make_report.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text}


def main():
    cells = [
        md("""# ДЗ 2. ChannelTokenFormer на ETT1-practical

**Автор:** Демьянов Степан Тимофеевич, НИУ ВШЭ, 3 курс, 2026.

Ноутбук запускает все эксперименты на Kaggle: клонирует официальный
ChannelTokenFormer, использует исходную 15-минутную сетку ETT1-practical
(загрузочные каналы — часовые, OT — 15 минут), обучает CTF и baseline'ы,
выполняет абляции, тест с блочными пропусками и собирает таблицы/графики.
"""),
        code("""import os, sys, json, shutil, subprocess
from pathlib import Path
repo = Path('/kaggle/working/ChannelTokenFormer')
if not repo.exists():
    subprocess.run(['git', 'clone', '--depth', '1',
                    'https://github.com/jinkwan1115/ChannelTokenFormer.git',
                    str(repo)], check=True)
os.chdir(repo)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'einops', 'patool', 'sktime', 'scikit-base'], check=False)
print('cwd:', os.getcwd())
import torch
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
"""),
    ]
    for name in FILES:
        text = (SRC / name).read_text(encoding="utf-8")
        cells.append(code(f"%%writefile {name}\n" + text))
    cells += [
        md("## 1. Патч абляции\n"),
        code("""!python patch_nocross.py --repo .
"""),
        md("## 2. Основные запуски\n"),
        code("""!python suite.py --repo . --out results --device auto
"""),
        md("## 3. Пропуски\n"),
        code("""!python missing_eval.py --repo . --runs results/runs.csv
"""),
        md("## 4. Графики и отчёт\n"),
        code("""!python figures.py --results results
!python make_report.py --results results --out README.md
"""),
        code("""import pandas as pd
from IPython.display import Markdown, Image, display
display(pd.read_csv('results/runs.csv'))
if Path('results/missing.csv').exists():
    display(pd.read_csv('results/missing.csv'))
for name in ['fig01_quality.png', 'fig02_params.png', 'fig03_time.png',
             'fig04_missing.png', 'fig05_ablation.png']:
    p = Path('results/figures') / name
    if p.exists():
        display(Image(filename=str(p)))
display(Markdown(open('README.md', encoding='utf-8').read()))
"""),
    ]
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
    out = ROOT / "hw2_channel_token_former.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(f"wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
