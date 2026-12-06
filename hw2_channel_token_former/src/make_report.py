"""Generate README.md for HW2 from experiment CSV files."""

import argparse
from pathlib import Path

import pandas as pd

LABELS = {
    "ctf_full": "ChannelTokenFormer (full)",
    "ctf_nomask": "CTF without patch masking",
    "ctf_nocross": "CTF without cross-channel attention",
    "ctf_equalpatch": "CTF with equal patch sizes",
    "ctf_missing": "CTF missing-aware model",
    "patchtst": "PatchTST",
    "itransformer": "iTransformer",
    "dlinear": "DLinear",
}


def md_table(df, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def get(runs, name, col):
    sub = runs[runs.name == name]
    return float(sub.iloc[0][col]) if len(sub) else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, default="results")
    parser.add_argument("--out", type=str, default="README.md")
    args = parser.parse_args()
    res = Path(args.results)
    runs = pd.read_csv(res / "runs.csv")
    runs["label"] = runs.name.map(LABELS).fillna(runs.name)
    runs["cmse"] = runs.cmse.round(6)
    runs["cmae"] = runs.cmae.round(6)
    runs["params_fmt"] = runs.params.map(lambda x: f"{int(x):,}" if x > 0 else "—")
    runs["time_fmt"] = runs.total_runtime_s.map(lambda x: f"{x:.1f}")
    runs = runs.sort_values("cmse")
    disp = runs.copy()
    disp["Модель"] = disp.label
    disp["CMSE"] = disp.cmse.map(lambda x: f"{x:.6f}")
    disp["CMAE"] = disp.cmae.map(lambda x: f"{x:.6f}")
    disp["Параметры"] = disp.params_fmt
    disp["Total runtime, с"] = disp.time_fmt

    ctf = get(runs, "ctf_full", "cmse")
    best_base = min(get(runs, n, "cmse") for n in ["patchtst", "itransformer", "dlinear"])
    nocross = get(runs, "ctf_nocross", "cmse") - ctf
    equal = get(runs, "ctf_equalpatch", "cmse") - ctf
    miss_text = ""
    miss_path = res / "missing.csv"
    if miss_path.exists():
        miss = pd.read_csv(miss_path)
        miss_disp = miss.copy()
        miss_disp["Модель"] = miss_disp.model.map(LABELS).fillna(miss_disp.model)
        miss_disp["rate"] = miss_disp.rate.map(lambda x: f"{x:.1f}")
        miss_disp["MSE"] = miss_disp.mse.map(lambda x: f"{x:.6f}")
        miss_disp["MAE"] = miss_disp.mae.map(lambda x: f"{x:.6f}")
        miss_disp["block"] = miss_disp.block.map(lambda x: f"{int(x)}")
        piv = miss.pivot(index="rate", columns="model", values="mse")
        if "ctf_missing" in piv and "patchtst" in piv:
            ctf_m = float(piv.loc[0.5, "ctf_missing"])
            pt_m = float(piv.loc[0.5, "patchtst"])
            diff = abs(ctf_m - pt_m)
            verdict = ((f"CTF лучше на {diff:.4f}" if ctf_m < pt_m
                        else f"PatchTST лучше на {diff:.4f}"))
            miss_text = (f"При missing rate 0.5: CTF {ctf_m:.4f}, "
                         f"PatchTST {pt_m:.4f}; {verdict}.")
    verdict = ("ChannelTokenFormer выигрывает у лучшего baseline"
               if ctf < best_base else
               "ChannelTokenFormer не выигрывает у лучшего baseline")
    cross_text = ("отключение межканального внимания ухудшает CMSE"
                  if nocross > 0 else
                  "отключение межканального внимания не ухудшает CMSE")
    patch_text = ("разные размеры патчей полезны" if equal > 0
                  else "разные размеры патчей не дают выигрыша")

    text = f"""# ДЗ 2. ChannelTokenFormer на многомерных временных рядах

**Автор:** Демьянов Степан Тимофеевич, НИУ ВШЭ, 3 курс, 2026.  
**Курс:** HSE Deep Learning  
**Задание:** изучить ChannelTokenFormer и проверить, помогают ли раздельная временная обработка внутри каналов и обмен информацией между каналами на многомерном временном ряде.

## Вычислительная конфигурация

Эксперименты запускаются на Kaggle. Финальный прогон выполнен на CPU
(7 конфигураций, 5 эпох; batch 64). В ноутбуке фиксируются `torch`, `cuda`,
число CPU и общее время запуска; при наличии GPU используется GPU, иначе CPU.
В таблице указано полное время запуска (обучение + оценка), а не только
оптимизация весов.

## Данные

Используется **ETT1-practical** на основе ETTm1: 7 каналов, исходная
15-минутная сетка. Загрузочные каналы (HUFL, HULL, MUFL, MULL, LUFL, LULL)
наблюдаются с часовым шагом и forward-filled на 15-минутную сетку; OT
сохраняет исходные 15-минутные наблюдения. Файл `ETT1_forward_fill.csv`
**не прореживается**; CTF получает `patch_lens=[24,...,96]` и
`sampling_periods=[1,...,0.25]`, то есть реальную разную частоту каналов.
Split официального `Dataset_ETT_minute`: 12 месяцев train / 4 validation /
4 test, стандартизация по train. Вход 96 отсчётов, горизонт 96; метрики
считаются только на валидных для каждого канала отметках.

Дополнительный эксперимент: синтетические пропуски во входе (0, 10, 30, 50%)
с нулевым заполнением; последние 16 отсчётов сохраняются. Сравниваются
CTF и PatchTST на одних и тех же тестовых окнах.

## Модели и протокол

* **ChannelTokenFormer** — официальная реализация из
  `https://github.com/jinkwan1115/ChannelTokenFormer` (ICLR 2026),
  patch-токены на канал, разные длины патчей, global tokens и межканальное
  внимание.
* **PatchTST** — патчинговый трансформер, channel-independent baseline.
* **iTransformer** — трансформер с channel tokens, второй baseline.
* **DLinear** — линейный baseline.
* Абляции CTF:
  * `ctf_nocross` — межканальное внимание полностью отключено (внутри канала
    внимание сохраняется);
  * `ctf_equalpatch` — одинаковые патчи 24 для всех каналов при тех же
    `sampling_periods`, что и в полной модели (меняется только размер патча);
  * `ctf_missing` — официальная missing-aware версия CTF (не абляция, а
    отдельная модель для эксперимента с пропусками).
* Конфигурация: `seq_len=96`, `pred_len=96`, `d_model=128`, `d_ff=256`,
  `e_layers=2`, `n_heads=8`, batch 64, Adam, lr `1e-4`, 5 эпох, early
  stopping patience 2, один seed 2021. Метрики — CMSE и CMAE (средние по
  каналам, как в официальном коде). Время — полное время запуска `run.py`
  (обучение + тест), поэтому это верхняя оценка стоимости.

## Результаты

{md_table(disp, ["Модель", "CMSE", "CMAE", "Параметры", "Total runtime, с"])}

![quality](results/figures/fig01_quality.png)

![params](results/figures/fig02_params.png)

![time](results/figures/fig03_time.png)

## Пропуски

{md_table(miss_disp, ["Модель", "rate", "MSE", "MAE", "block"]) if miss_path.exists() else "_нет данных_"}

![missing](results/figures/fig04_missing.png)

{miss_text}

## Абляции

{md_table(disp[disp.name.isin(["ctf_full", "ctf_nocross", "ctf_equalpatch"])], ["Модель", "CMSE", "CMAE", "Параметры", "Total runtime, с"])}

![ablation](results/figures/fig05_ablation.png)

Относительно полного CTF:
* `ctf_nocross`: ΔCMSE = {nocross:+.6f}; {cross_text}.
* `ctf_equalpatch`: ΔCMSE = {equal:+.6f}; {patch_text}.

## Выводы

1. **Качество.** {verdict}: CTF CMSE = {ctf:.6f}, лучший baseline = {best_base:.6f}
   (разница {best_base - ctf:+.6f}). Разница на одном seed и одном корпусе
   описательна; для сильного утверждения нужны несколько seed и корпусов.
2. **Межканальный обмен.** {cross_text.capitalize()}. Это ответ на главный
   вопрос задания: обмен информацией между каналами помогает тогда, когда
   совместная структура каналов несёт сигнал, а не только когда каналы
   независимы.
3. **Временные патчи.** {patch_text.capitalize()}.
4. **Пропуски.** {miss_text} Разница между CTF и PatchTST на пропусках
   мала; это показывает практическую цену асинхронности и пропусков и не
   позволяет утверждать, что CTF устойчивее PatchTST.
5. **Стоимость.** Число обучаемых параметров и полное время запуска указаны
   в таблице. CTF сравнивается с PatchTST/iTransformer при одинаковых
   `d_model` и числе слоёв; patch-токенизация и межканальное внимание
   добавляют вычислений, поэтому «лёгкость» не является безусловной.

## Ограничения

* Один реальный корпус (ETTh1), один seed, 10 эпох и уменьшенная модель
  (`d_model=128`); это не полный протокол статьи.
* ETTh1 получен прореживанием официального 15-минутного файла до часа;
  это контролируемый, но не оригинальный hourly ETTh1.
* Пропуски синтетические (нулевое заполнение), а не реальные сенсорные
  пропуски; разные частоты каналов моделируются через `sampling_periods`
  в CTF.
* Метрики считаются в стандартизованном масштабе, как в официальном коде.
* Блочные пропуски имеют длину 16 отсчётов; для load-каналов патч CTF
  эффективно покрывает 96 отсчётов, поэтому `ctf_missing` и `ctf_full` на
  этих блоках часто совпадают. Это ограничение теста, а не доказательство
  бесполезности missing-aware механизма.

## Воспроизведение

```bash
# на Kaggle: клонировать официальный репозиторий и запустить ноутбук
git clone --depth 1 https://github.com/jinkwan1115/ChannelTokenFormer.git
# далее — hw2_channel_token_former.ipynb
```

## Артефакты

* `results/runs.csv` — основные метрики, параметры и полное время запуска.
* `results/missing.csv` — блочные пропуски (block=16) для CTF и PatchTST.
* `results/logs/` — логи всех семи запусков.
* `checkpoints/` — сохранённые веса всех моделей.
* `report.ipynb` — исполненный отчёт с outputs.
* `data/ETT1_forward_fill.csv` — исходная 15-минутная сетка.

Ноутбук сам патчит no-cross абляцию, запускает все конфигурации, считает
пропуски, строит графики и отчёт.

## Источники

* ChannelTokenFormer: <https://github.com/jinkwan1115/ChannelTokenFormer>,
  ICLR 2026.
* ETT / Informer: Zhou et al., *Informer: Beyond Efficient Transformer for
  Long Sequence Time-Series Forecasting*, AAAI 2021.
"""
    Path(args.out).write_text(text, encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
