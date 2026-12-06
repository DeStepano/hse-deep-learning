# %% [markdown]
# # ДЗ 1. EdgeMTSC на многомерных временных рядах
#
# **Курс:** HSE Deep Learning
#
# **Задание:** изучить архитектуру EdgeMTSC и проверить её эффективность на собственных многомерных временных данных.
#
# ## Что сделано
# 1. Зафиксирована вычислительная конфигурация (Kaggle; GPU, если доступен, иначе CPU).
# 2. Выбран реальный корпус **ArticularyWordRecognition** (UEA: 9 каналов, 144 отсчёта, 25 классов) и построен контролируемый **синтетический корпус** с коррелированными каналами и мультимасштабными паттернами.
# 3. Обучены базовые модели: MLP и 1D-CNN.
# 4. Обучен EdgeMTSC и его абляции: без IMP-блока, без мультимасштабных ветвей LKB, а также варианты с K=5, 13, 47.
# 5. Сравнены качество, число параметров, время обучения и инференса; отдельно проверена структурная репараметризация (SRP).
# 6. Сделан вывод о пользе межканальных связей и разных временных масштабов.
#
# Ноутбук воспроизводим: фиксированные seed, единый split, единый протокол обучения.

# %%
import os, sys, json, time, math, random, copy, gc, warnings, platform, subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from IPython.display import display, Markdown

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# Глобальные настройки эксперимента
# ------------------------------------------------------------------
SEED_SPLIT = 1234
SEEDS = [42]
PILOT_EPOCHS = 60
EPOCHS = 200
BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4
PILOT_LRS = [1e-3, 1e-2]

OUT_DIR = Path("/kaggle/working")
FIG_DIR = OUT_DIR / "figures"
PRED_DIR = OUT_DIR / "preds"
for p in (FIG_DIR, PRED_DIR):
    p.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    "MLP", "CNN1D", "CI-CNN",
    "EdgeMTSC-K5", "EdgeMTSC-K13", "EdgeMTSC-K47",
    "EdgeMTSC-noIMP", "EdgeMTSC-noMS",
]
TRAINED_MODELS = MODEL_ORDER

MODEL_COLORS = {
    "MLP": "#7f7f7f",
    "CNN1D": "#1f77b4",
    "CI-CNN": "#17becf",
    "EdgeMTSC-K5": "#ff7f0e",
    "EdgeMTSC-K13": "#d62728",
    "EdgeMTSC-K47": "#9467bd",
    "EdgeMTSC-noIMP": "#2ca02c",
    "EdgeMTSC-noMS": "#bcbd22",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_TAG = "gpu" if device.type == "cuda" else "cpu"

# %% [markdown]
# ## 1. Вычислительная конфигурация
#
# Все запуски выполняются в Kaggle Notebook. Ниже — фактическая конфигурация среды
# (GPU, если доступен, иначе CPU).

# %%
def get_cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def get_ram_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return float(line.split()[1]) / 1024 ** 2
    except Exception:
        pass
    return None


env_info = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "cuda_available": bool(torch.cuda.is_available()),
    "cpu": get_cpu_name(),
    "cpu_count": os.cpu_count(),
    "ram_gb": get_ram_gb(),
}
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    env_info.update({
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(props.total_memory / 1024 ** 3, 1),
        "gpu_sms": props.multi_processor_count,
    })

for k, v in env_info.items():
    print(f"{k:>15}: {v}")

with open(OUT_DIR / "environment.txt", "w") as f:
    for k, v in env_info.items():
        f.write(f"{k}: {v}\n")
    f.write("\n--- nvidia-smi ---\n")
    try:
        f.write(subprocess.run(["nvidia-smi"], capture_output=True,
                               text=True, timeout=20).stdout)
    except Exception as e:
        f.write(f"nvidia-smi unavailable: {e}\n")

# %% [markdown]
# ## 2. Данные
#
# ### 2.1. ArticularyWordRecognition (UEA)
#
# Корпус содержит записи движения артикуляторов (EMA) при произнесении 25 английских слов.
# 9 каналов — это координаты сенсоров на языке, губах и челюсти; физически каналы сильно коррелируют.
# Длина ряда — 144 отсчёта, 275 объектов в train (из них 20% уходит в validation) и 300 в test.
#
# Почему этот корпус подходит для проверки идей EdgeMTSC:
# * **межканальные связи** — сенсоры описывают один и тот же артикуляционный процесс, поэтому полезно смешивать каналы;
# * **разные временные масштабы** — в слове есть быстрые артикуляционные переходы и медленная траектория всего слова.
#
# Данные берутся из **сырых** `ArticularyWordRecognition_TRAIN.ts` / `_TEST.ts`
# (они лежат в `data/` и в Kaggle dataset). Сначала выполняется стратифицированный
# split 80/20, и только затем нормализация по train — без утечки validation в статистики.
#
# ### 2.2. Синтетический корпус (контролируемый эксперимент)
#
# Чтобы проверить гипотезы причинно, а не только на одном реальном датасете, генерируется синтетический корпус:
# * 8 каналов, 256 отсчётов, 3 класса;
# * каждый канал — линейная смесь трёх латентных процессов (короткий период, длинный период, локальный всплеск);
# * класс задаёт амплитуды/частоты/положение всплеска;
# * смешивающая матрица фиксирована и имеет выраженную структуру, поэтому информация о классе распределена по каналам;
# * добавлены шум, случайный сдвиг и jitter амплитуды.
#
# Этот корпус проверяет именно **мультимасштабность** (K5 / K13 / K47 и noMS).
# Он не претендует на изоляцию межканальных связей: информация о классе есть и в отдельных каналах.
#
# ### 2.3. Синтетический корпус на межканальные корреляции
#
# Третий корпус устроен так, что **маргинальное распределение каждого канала одинаково во всех классах**, а различается только совместное распределение.
# Латентный процесс — стационарный гауссовский AR(1) с нулевым средним; поэтому `s` и `-s` имеют
# одинаковое симметричное распределение, а не только «похожее».
# * класс 0 — все каналы содержат один и тот же `s` (положительная корреляция);
# * класс 1 — чётные каналы содержат `+s`, нечётные `-s` (отрицательная корреляция);
# * класс 2 — у каждого канала свой независимый `s_i` (корреляции нет).
#
# Проверяем это двумя диагностическими baseline:
# * `UnivariateStatsLR` — логистическая регрессия только на одномерных статистиках каналов
#   (mean/std/skew/kurtosis/quantiles); должен быть около случайного уровня;
# * `ChannelCorrLR` — логистическая регрессия на попарных корреляциях каналов; должен решать задачу.
# Дополнительно обучается широкая `CI-CNN-wide` с числом параметров, сопоставимым с EdgeMTSC.

# %% [insert data.py]

# %% [markdown]
# ### 2.4. Загрузка корпусов и примеры рядов

# %%
awr = load_awr()
synth = make_synthetic_corpus()
corr = make_correlation_corpus()
CORPORA = {"AWR": awr, "Synthetic": synth, "SyntheticCorr": corr}

for name, d in CORPORA.items():
    print(f"\n[{name}] {d['title']}")
    print("  train:", d["X_tr"].shape, "val:", d["X_va"].shape,
          "test:", d["X_te"].shape)
    print("  classes:", d["num_classes"], "| C =", d["C"], "| L =", d["L"])
    print("  class counts train:", np.bincount(d["y_tr"]).tolist())
    print("  source:", d["source"])
    print("  normalized mean/std: %.3f / %.3f" % (
        float(d["X_tr"].mean()), float(d["X_tr"].std())))

plot_corpus_examples(awr["X_te"], awr["y_te"],
                     "ArticularyWordRecognition",
                     FIG_DIR / "fig01_dataset_awr.png")
plot_corpus_examples(synth["X_te"], synth["y_te"],
                     "Synthetic coupled multi-scale",
                     FIG_DIR / "fig01_dataset_synthetic.png")
plot_corpus_examples(corr["X_te"], corr["y_te"],
                     "Synthetic inter-channel dependency",
                     FIG_DIR / "fig01_dataset_synthetic_corr.png")
plot_class_distribution(CORPORA, FIG_DIR / "fig01_class_distribution.png")
print("Figures:", sorted(p.name for p in FIG_DIR.glob("fig01_*")))

# %% [markdown]
# ### 2.5. Проверка SyntheticCorr: маргиналы и диагностические baseline

# %%
diag = run_syntheticcorr_diagnostics(corr, seed=42)
diag.to_csv(OUT_DIR / "syntheticcorr_baselines.csv", index=False)
display(diag)

marg = marginal_stats_by_class(corr["X_te"], corr["y_te"])
marg.to_csv(OUT_DIR / "syntheticcorr_marginals.csv", index=False)
pivot = marg.groupby("class")[["mean", "std", "skew", "kurtosis"]].mean()
print("Средние одномерные статистики по классам:")
display(pivot)
print("Максимальное расхождение между классами:")
display((pivot.max() - pivot.min()).round(5).to_frame("max_abs_diff"))

# %% [markdown]
# ## 3. Модели
#
# ### 3.1. EdgeMTSC: ключевые блоки
#
# Архитектура адаптирована из официального репозитория
# [HokyeeJau/EdgeMTSC](https://github.com/HokyeeJau/EdgeMTSC) (файл `model.py`);
# математика блоков не менялась.
#
# * **IMP (Inter-channel Message Passing).** Для каждого временного шага обучается линейное смешивание каналов:
#   `H = ReLU(BN(X W + X))`, где `X` — матрица «время × каналы». Это позволяет сети комбинировать показания сенсоров,
#   а не обрабатывать каналы независимо.
# * **SKB (Small Kernel Block).** Depthwise-свёртки 3×1 и 1×1 плюс identity; в eval-режиме сворачиваются в одну
#   depthwise-свёртку 3×1 (structural reparameterization).
# * **LKB (Large Kernel Block).** Несколько параллельных depthwise-свёрток с разными размерами ядра и дилатациями;
#   они суммируются и в eval-режиме сворачиваются в одно большое depthwise-ядро (K = 5…47).
#   Это и есть «разные временные масштабы»: короткие и длинные паттерны обрабатываются параллельно.
# * **Классификатор.** Adaptive average pooling + два параллельных выхода (линейный и 1×1 conv), затем усреднение.
#
# ### 3.2. Базовые модели
#
# * **MLP** — flatten всех каналов и времени, два скрытых слоя. Не использует локальную временную структуру.
# * **1D-CNN** — три обычные Conv1d-слоя (каналы смешиваются уже в первой свёртке), BatchNorm, ReLU,
#   global average pooling. Это честный «обычный» CNN-бейзлайн для MTS.
# * **CI-CNN** — shared channel-wise encoder + mean pooling: одна и та же CNN применяется к каждому
#   каналу отдельно, признаки усредняются, затем линейный классификатор. У модели нет явных обучаемых
#   межканальных преобразований, но mean pooling не доказывает математическую невозможность использовать
#   совместную структуру каналов; это приближённая нижняя граница, а не строгий тест.
# * **CI-CNN-wide** — та же идея с шириной 160 и ~130K параметров; вспомогательная проверка capacity.
#   LR для неё берётся из pilot-политики CI-CNN; отдельный pilot для wide в архивном прогоне не проводился.
#
# ### 3.3. Абляции
#
# * `EdgeMTSC-noIMP` — IMP-блок отключён, но 1×1 `up_sample` продолжает смешивать каналы. Это абляция
#   именно IMP, а не модель без межканального смешивания.
# * `EdgeMTSC-noMS` — в LKB остаётся только одна depthwise-свёртка K=13 без мультимасштабных дилатированных ветвей.
# * `EdgeMTSC-K5`, `EdgeMTSC-K13`, `EdgeMTSC-K47` — разные размеры большого ядра.
#
# Набор не позволяет полностью разделить вклад межканальных связей и временных масштабов:
# для этого нужен baseline без каких-либо обучаемых межканальных преобразований и `K47-noMS`.
# Поэтому выводы по этим механизмам формулируются как ограниченные, а не как доказанные.

# %% [insert edgemtsc_models.py]

# %% [markdown]
# ## 4. Протокол обучения и метрики
#
# * Единый стратифицированный split: 80% train / 20% validation, seed 1234; тест не используется для выбора модели.
# * Нормализация по train (mean по времени и объектам, std = max по объектам — как в репозитории EdgeMTSC).
# * Оптимизатор AdamW, weight decay 1e-4, batch size 16, 200 эпох.
# * Learning rate выбирается на validation по сетке `{1e-3, 1e-2}` на AWR (pilot, 60 эпох); выбранный LR переносится на оба корпуса.
# * Основной прогон — 1 seed (42), как в основной таблице EdgeMTSC; это позволяет сравнивать с paper-числами.
#   CPU-прогон: GPU-очередь Kaggle не отдала T4, поэтому latency измерена на CPU.
# * Метрики: test accuracy, balanced accuracy, macro-F1; число обучаемых параметров; время обучения;
#   latency инференса (median; GPU или CPU — по фактической конфигурации); peak GPU memory (если есть GPU).
# * Дополнительно: структурная репараметризация EdgeMTSC (SRP) — проверка эквивалентности выходов, параметров и latency до/после merge.

# %% [insert train_utils.py]
