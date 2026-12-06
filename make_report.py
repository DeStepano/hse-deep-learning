#!/usr/bin/env python3
"""Build README.md from the Kaggle experiment artifacts."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(x, nd=4):
    if x is None or (isinstance(x, str) and x.strip() == ""):
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != v:  # NaN
        return "—"
    return f"{v:.{nd}f}"


def fmt_int(x):
    try:
        return f"{int(float(x)):,}"
    except (TypeError, ValueError):
        return str(x)


def md_table(rows, columns):
    if not rows:
        return "_нет данных_\n"
    head = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    body = []
    for r in rows:
        body.append("| " + " | ".join(str(r.get(c, "")) for c in columns) + " |")
    return "\n".join([head, sep] + body) + "\n"


def main():
    summary = read_csv(RES / "results_summary.csv")
    ablation = read_csv(RES / "ablation_deltas.csv")
    srp = read_csv(RES / "srp_summary.csv")
    pilot = read_csv(RES / "pilot_lr.csv") if (RES / "pilot_lr.csv").exists() else []

    # summary table
    model_order = [
        "MLP", "CNN1D", "CI-CNN",
        "EdgeMTSC-K5", "EdgeMTSC-K13", "EdgeMTSC-K47",
        "EdgeMTSC-noIMP", "EdgeMTSC-noMS",
    ]
    corpus_order = ["AWR", "Synthetic", "SyntheticCorr"]
    summary_sorted = sorted(
        summary,
        key=lambda r: (corpus_order.index(r["corpus"])
                       if r["corpus"] in corpus_order else 99,
                       model_order.index(r["model"])
                       if r["model"] in model_order else 99),
    )
    summary_rows = []
    for r in summary_sorted:
        std = r["acc_std"]
        acc_text = fmt(r["acc_mean"]) + (" (1 seed)" if std in ("", None) else f" ± {fmt(std)}")
        summary_rows.append({
            "Корпус": r["corpus"],
            "Модель": r["model"],
            "Accuracy": acc_text,
            "Macro-F1": fmt(r["f1_macro_mean"]),
            "Параметры": fmt_int(r["params"]),
            "Fit time (train+val), с": fmt(r["fit_time_s_mean"], 1),
            "Пик GPU, ГБ": fmt(r["peak_gpu_mem_gb_mean"], 2),
        })

    ablation_sorted = sorted(
        ablation,
        key=lambda r: (corpus_order.index(r["corpus"])
                       if r["corpus"] in corpus_order else 99,
                       model_order.index(r["model"])
                       if r["model"] in model_order else 99),
    )
    ablation_rows = []
    for r in ablation_sorted:
        ablation_rows.append({
            "Корпус": r["corpus"],
            "Модель": r["model"],
            "Accuracy": fmt(r["acc_mean"]),
            "Δ vs full": fmt(r["delta_vs_full"]),
            "Δ macro-F1": fmt(r["f1_delta_vs_full"]),
            "Параметры": fmt_int(r["params"]),
        })

    def pick(r, names, default=""):
        for n in names:
            if n in r and r[n] not in ("", None):
                return r[n]
        return default

    srp_rows = []
    for r in srp:
        lat_b = pick(r, ["lat_bs1_before_ms", "gpu_bs1_before_ms",
                         "cpu_bs1_before_ms"])
        lat_a = pick(r, ["lat_bs1_after_ms", "gpu_bs1_after_ms",
                         "cpu_bs1_after_ms"])
        cpu_b = pick(r, ["cpu_bs1_before_ms", "lat_bs1_before_ms"])
        cpu_a = pick(r, ["cpu_bs1_after_ms", "lat_bs1_after_ms"])
        srp_rows.append({
            "Корпус": r["corpus"],
            "Параметры (train)": fmt_int(r["train_params"]),
            "Параметры (SRP)": fmt_int(r["merged_params"]),
            "Сжатие, %": fmt(r["param_reduction_pct"], 1),
            "CPU latency bs=1, мс": f"{fmt(cpu_b, 3)} → {fmt(cpu_a, 3)}",
            "max|Δout|": f"{float(r['max_abs_output_diff']):.1e}",
            "Accuracy": f"{fmt(r['test_acc_before'])} → {fmt(r['test_acc_after'])}",
        })

    diag_rows = []
    diag_path = RES / "syntheticcorr_baselines.csv"
    if diag_path.exists():
        for r in read_csv(diag_path):
            note = ""
            if r.get("n_features") not in ("", None):
                note = f"{fmt_int(r['n_features'])} признаков"
            if r.get("n_params") not in ("", None):
                note = f"{fmt_int(r['n_params'])} параметров"
            diag_rows.append({
                "Модель": r["model"],
                "Accuracy": fmt(r["acc"]),
                "Что использует": note,
            })

    conclusion = ""
    cpath = RES / "conclusion.md"
    if cpath.exists():
        conclusion = cpath.read_text(encoding="utf-8")
        # drop the duplicated top heading; README has its own structure
        conclusion = conclusion.replace("## 11. Выводы", "").strip()

    env = (RES / "environment.txt").read_text(encoding="utf-8") \
        if (RES / "environment.txt").exists() else ""

    readme = f"""# ДЗ 1. EdgeMTSC на многомерных временных рядах

**Курс:** HSE Deep Learning  
**Задание:** изучить архитектуру EdgeMTSC и проверить её эффективность на собственных многомерных временных данных.

## Что лежит в репозитории

| Путь | Что это |
|---|---|
| `hw1_edge_mtsc.ipynb` | Ноутбук с кодом всех экспериментов (training + evaluation) |
| `report.ipynb` | Отрендеренный отчёт: таблицы, графики и выводы без повторного обучения |
| `src/` | Исходники ноутбука (модели, данные, обучение, отчёт) |
| `build_notebook.py` | Сборка self-contained ноутбука из `src/` |
| `results/` | CSV-таблицы и PNG-графики, полученные на Kaggle |
| `results/checkpoints/` | веса EdgeMTSC-K13, на которых проверялся SRP |
| `results/MANIFEST.json` | commit кода, seed, SHA256 notebook/checkpoint'ов, ссылка на запуск |
| `results/srp_checks.csv` | доказательство `accuracy(main) == accuracy(SRP before merge)` |
| `data/` | сырые `ArticularyWordRecognition_TRAIN.ts` / `_TEST.ts` и заметка о лицензии |
| `kaggle/` | Runner-ядро и metadata для воспроизведения запуска на Kaggle |

## Вычислительная конфигурация

```
{env.strip()}
```

## Данные

1. **ArticularyWordRecognition (UEA)** — реальный корпус: 9 каналов EMA-сенсоров,
   144 отсчёта, 25 классов; 275 объектов train (20% validation) и 300 test.
   Каналы физически коррелируют, а в словах есть быстрые и медленные компоненты —
   это прямой тест идей EdgeMTSC.
2. **Synthetic coupled multi-scale** — контролируемый корпус: 8 каналов, 256 отсчётов,
   3 класса; каждый канал — смесь короткого, длинного и локального процессов.
   Позволяет проверить вклад мультимасштабных ветвей.
3. **Synthetic inter-channel dependency** — контролируемый корпус, где маргинальные
   распределения каналов одинаковы, а класс задаётся только межканальной корреляцией
   (общий сигнал / знакопеременные каналы / независимые каналы). Модель без явных
   обучаемых межканальных преобразований (CI-CNN) здесь сильно проигрывает.

Источник AWR: UEA Multivariate Time Series Archive; Bagnall, A., Dau, H. A., Lines, J.,
Flynn, M., Large, J., Bostrom, A., Southam, P., Keogh, E. (2018). *The UEA multivariate
time series classification archive, 2018*. arXiv:1811.00075.
<https://www.timeseriesclassification.com/>. Лицензия исходного корпуса — см.
`data/LICENSE.md`; данные не перелицензируются как CC0.

## Модели и протокол

* **Базовая модель:** MLP (flatten) и 1D-CNN; дополнительно **CI-CNN** —
  shared channel-wise encoder + mean pooling, без явных обучаемых межканальных
  преобразований (не «полностью channel-independent» в строгом смысле).
* **EdgeMTSC:** официальная архитектура (IMP + SKB + LKB + structural reparameterization),
  адаптированная для абляций.
* **Абляции:** `EdgeMTSC-noIMP` (отключает IMP-блок; 1×1 `up_sample` всё ещё
  смешивает каналы, поэтому это не полностью channel-independent модель),
  `EdgeMTSC-noMS` (без мультимасштабных дилатированных ветвей LKB),
  `EdgeMTSC-K5` / `K13` / `K47`.
* Единый split 80/20 (seed 1234), нормализация по train, AdamW, 200 эпох,
  batch 16, LR выбирается на validation, 1 seed (42) — как в основной таблице EdgeMTSC.
* Метрики: test accuracy, balanced accuracy, macro-F1, число параметров,
  время fit (train+validation), latency (median; в этом прогоне — CPU), peak GPU memory (— на CPU).
* Прогон выполнен на Kaggle CPU (4 ядра): GPU-очередь Kaggle не отдала T4 за несколько часов,
  поэтому latency измерена на CPU; это не меняет сравнение качества и числа параметров.
* **SRP:** проверка эквивалентности выходов до/после merge, сжатие параметров
  и ускорение; в этом прогоне измерялся CPU, GPU не использовался.

## Результаты

### Качество, параметры и время

{md_table(summary_rows, ["Корпус", "Модель", "Accuracy", "Macro-F1", "Параметры", "Fit time (train+val), с", "Пик GPU, ГБ"])}

### Абляции

`Δ vs full` — разница с полным EdgeMTSC-K13 (положительная = абляция лучше).

{md_table(ablation_rows, ["Корпус", "Модель", "Accuracy", "Δ vs full", "Δ macro-F1", "Параметры"])}

### SyntheticCorr: диагностические baseline

{md_table(diag_rows, ["Модель", "Accuracy", "Что использует"]) if diag_rows else "_нет данных_"}

`UnivariateStatsLR` — логистическая регрессия на **конкатенированных** одномерных
статистиках каналов (88 признаков; это не восемь независимых моделей). `ChannelCorrLR`
видит только попарные корреляции; `CI-CNN`/`CI-CNN-wide` — shared channel-wise CNN
с mean pooling, без явных обучаемых межканальных преобразований. `UnivariateStatsLR = 0.39`
выше случайного 0.333, но намного ниже `ChannelCorrLR = 1.0`; основной сигнал о классе
сосредоточен в межканальных корреляциях. Mean pooling не доказывает невозможность
использовать совместную структуру — это ограничение интерпретации.

`CI-CNN-wide` в архивном прогоне обучен с `lr=1e-3` без отдельного pilot; его 0.45 —
вспомогательная диагностика и **не используется как решающий контроль capacity**.
В текущем коде добавлен pilot-подбор LR по validation SyntheticCorr; для окончательного
числа нужен новый прогон.

### Structural reparameterization (EdgeMTSC-K13)

Замеры latency в этом прогоне сделаны на CPU; после SRP параметры и latency уменьшаются,
а выходы совпадают с точностью до 1e-6.

{md_table(srp_rows, ["Корпус", "Параметры (train)", "Параметры (SRP)", "Сжатие, %", "CPU latency bs=1, мс", "max|Δout|", "Accuracy"])}

`results/srp_checks.csv` показывает, что accuracy основной модели, accuracy checkpoint'а
и accuracy до/после SRP совпадают (все `match=True`). `results/MANIFEST.json` фиксирует
commit кода, seed, SHA256 notebook'а и checkpoint'ов и ссылку на Kaggle-запуск.
`max|Δout|` в таблице — из финального прогона, где он считался на 64 тестовых примерах;
в текущем коде `analyse_srp` использует весь test и требует `max_diff <= 1e-5`.

## Графики

![Accuracy](results/figures/fig02_accuracy.png)

![Params vs accuracy](results/figures/fig03_params_vs_accuracy.png)

![Time and latency](results/figures/fig04_time_latency.png)

![Learning curves](results/figures/fig05_learning_curves.png)

![Confusion matrices](results/figures/fig06_confusion.png)

![Ablations](results/figures/fig07_ablation.png)

![SRP](results/figures/fig08_srp.png)

![Per-class F1](results/figures/fig09_per_class_f1.png)

## Выводы

{conclusion}

## Воспроизведение на Kaggle

1. Данные лежат в `data/` (сырые `.ts`); ноутбук ищет их в `/kaggle/input`, `data/` или cwd.
2. Основной прогон: `lisalizka/hw1-edge-mtsc-final-cpu` (публичное Kaggle-ядро, CPU).
   Оно обучает все модели, сохраняет checkpoint'ы EdgeMTSC-K13, выполняет SRP на этих же
   checkpoint'ах с проверкой `accuracy(SRP) == accuracy(main)`. Smoke-проверка:
   `lisalizka/hw1-edge-mtsc-final-smoke`. Metadata финальных ядер лежат в
   `kaggle/final_cpu/` и `kaggle/final_smoke/`; старые metadata помечены как исторические.
   Сырые данные лежат в `data/`; приватный Kaggle dataset не обязателен для проверки.
3. Локальная сборка ноутбука: `python build_notebook.py`; рендер отчёта:
   `python build_report_notebook.py --execute` (без `--execute` создаётся только исходник без outputs).
4. Обучение выполняется только на Kaggle (в этом прогоне — CPU; GPU-очередь была недоступна);
   локально никакой torch-код не запускался.

Ссылки на Kaggle:
* [основной CPU-прогон (публичный)](https://www.kaggle.com/code/lisalizka/hw1-edge-mtsc-final-cpu)
* [smoke-проверка (публичная)](https://www.kaggle.com/code/lisalizka/hw1-edge-mtsc-final-smoke)
"""

    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print("wrote README.md", len(readme), "chars")


if __name__ == "__main__":
    main()
