#!/usr/bin/env python3
"""Generate results/conclusion.md from the Kaggle CSVs (no torch needed)."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def get(summary, corpus, model, col):
    row = summary[(summary.corpus == corpus) & (summary.model == model)]
    if len(row) == 0:
        return float("nan")
    return float(row[col].iloc[0])


def std_or_zero(summary, corpus, model):
    v = get(summary, corpus, model, "acc_std")
    return 0.0 if (v is None or np.isnan(v)) else float(v)


def std_text(summary, corpus, model):
    n = get(summary, corpus, model, "n_seeds")
    v = get(summary, corpus, model, "acc_std")
    if n <= 1 or np.isnan(v):
        return "— (1 seed)"
    return f"{v:.4f}"


def effect(gain, noise, threshold=0.005):
    t = max(threshold, noise)
    if gain > t:
        return "помогло"
    if gain < -t:
        return "навредило"
    return "эффект в пределах шума"


def main():
    summary = pd.read_csv(RES / "results_summary.csv")
    srp = pd.read_csv(RES / "srp_summary.csv")
    diag_path = RES / "syntheticcorr_baselines.csv"
    diag = pd.read_csv(diag_path) if diag_path.exists() else pd.DataFrame()

    def diag_acc(name):
        row = diag[diag.model == name] if len(diag) else pd.DataFrame()
        return float(row.acc.iloc[0]) if len(row) else float("nan")

    def sval(corpus, col):
        row = srp[srp.corpus == corpus]
        return float(row[col].iloc[0]) if len(row) else float("nan")

    paper_ref = 0.983
    awr_full = get(summary, "AWR", "EdgeMTSC-K13", "acc_mean")
    syn_full = get(summary, "Synthetic", "EdgeMTSC-K13", "acc_mean")
    corr_full = get(summary, "SyntheticCorr", "EdgeMTSC-K13", "acc_mean")
    awr_mlp = get(summary, "AWR", "MLP", "acc_mean")
    awr_cnn = get(summary, "AWR", "CNN1D", "acc_mean")
    syn_mlp = get(summary, "Synthetic", "MLP", "acc_mean")
    syn_cnn = get(summary, "Synthetic", "CNN1D", "acc_mean")
    corr_mlp = get(summary, "SyntheticCorr", "MLP", "acc_mean")
    corr_cnn = get(summary, "SyntheticCorr", "CNN1D", "acc_mean")
    corr_ci = get(summary, "SyntheticCorr", "CI-CNN", "acc_mean")
    awr_base = max(awr_mlp, awr_cnn)
    awr_gain = awr_full - awr_base
    syn_base = max(syn_mlp, syn_cnn)
    corr_base = max(corr_mlp, corr_cnn, corr_ci)

    imp_awr = awr_full - get(summary, "AWR", "EdgeMTSC-noIMP", "acc_mean")
    imp_syn = syn_full - get(summary, "Synthetic", "EdgeMTSC-noIMP", "acc_mean")
    imp_corr = corr_full - get(summary, "SyntheticCorr", "EdgeMTSC-noIMP", "acc_mean")
    ms_awr = awr_full - get(summary, "AWR", "EdgeMTSC-noMS", "acc_mean")
    ms_syn = syn_full - get(summary, "Synthetic", "EdgeMTSC-noMS", "acc_mean")
    ms_corr = corr_full - get(summary, "SyntheticCorr", "EdgeMTSC-noMS", "acc_mean")
    k5_awr = get(summary, "AWR", "EdgeMTSC-K5", "acc_mean")
    k47_awr = get(summary, "AWR", "EdgeMTSC-K47", "acc_mean")
    k5_syn = get(summary, "Synthetic", "EdgeMTSC-K5", "acc_mean")
    k47_syn = get(summary, "Synthetic", "EdgeMTSC-K47", "acc_mean")
    k5_corr = get(summary, "SyntheticCorr", "EdgeMTSC-K5", "acc_mean")
    k47_corr = get(summary, "SyntheticCorr", "EdgeMTSC-K47", "acc_mean")

    full_params = int(get(summary, "AWR", "EdgeMTSC-K13", "params"))
    mlp_params = int(get(summary, "AWR", "MLP", "params"))
    cnn_params = int(get(summary, "AWR", "CNN1D", "params"))
    ci_params = int(get(summary, "SyntheticCorr", "CI-CNN", "params"))
    full_time_awr = get(summary, "AWR", "EdgeMTSC-K13", "fit_time_s_mean")
    mlp_time_awr = get(summary, "AWR", "MLP", "fit_time_s_mean")
    cnn_time_awr = get(summary, "AWR", "CNN1D", "fit_time_s_mean")
    lat_name = str(srp["lat_device"].iloc[0]).upper() if len(srp) else "DEVICE"

    lines = []
    lines.append("## 11. Выводы\n")
    lines.append("### 11.1. Главные числа\n")
    lines.append(f"* **AWR:** EdgeMTSC-K13 = **{awr_full:.4f}**, лучший бейзлайн = {awr_base:.4f} "
                 f"(MLP {awr_mlp:.4f}, CNN1D {awr_cnn:.4f}). В статье для AWR указано {paper_ref:.3f}; "
                 "наш split/seed отличается, поэтому это ориентир, а не идентичный протокол.\n")
    lines.append(f"* **Synthetic (multi-scale):** EdgeMTSC-K13 = **{syn_full:.4f}**, лучший бейзлайн = {syn_base:.4f} "
                 f"(MLP {syn_mlp:.4f}, CNN1D {syn_cnn:.4f}).\n")
    lines.append(f"* **SyntheticCorr (inter-channel):** EdgeMTSC-K13 = **{corr_full:.4f}**, лучший бейзлайн = {corr_base:.4f} "
                 f"(MLP {corr_mlp:.4f}, CNN1D {corr_cnn:.4f}, CI-CNN {corr_ci:.4f}). "
                 f"Случайное угадывание для 3 классов = 0.3333.\n")
    lines.append(f"* **Параметры (AWR):** EdgeMTSC-K13 = {full_params:,}; MLP = {mlp_params:,}; CNN1D = {cnn_params:,}. "
                 f"EdgeMTSC в {mlp_params / full_params:.1f}× меньше MLP. CI-CNN = {ci_params:,} параметров.\n")
    lines.append(f"* **Время обучения (AWR):** EdgeMTSC-K13 = {full_time_awr:.1f} c; "
                 f"MLP = {mlp_time_awr:.1f} c; CNN1D = {cnn_time_awr:.1f} c.\n")
    lines.append(f"* **SRP (AWR):** параметры {int(sval('AWR', 'train_params')):,} → "
                 f"{int(sval('AWR', 'merged_params')):,} "
                 f"(-{sval('AWR', 'param_reduction_pct'):.1f}%), "
                 f"{lat_name} latency (batch=1) {sval('AWR', 'lat_bs1_before_ms'):.3f} → "
                 f"{sval('AWR', 'lat_bs1_after_ms'):.3f} мс, "
                 f"max|Δout| = {sval('AWR', 'max_abs_output_diff'):.1e}.\n")
    lines.append(f"* **SRP (Synthetic):** параметры {int(sval('Synthetic', 'train_params')):,} → "
                 f"{int(sval('Synthetic', 'merged_params')):,} "
                 f"(-{sval('Synthetic', 'param_reduction_pct'):.1f}%), "
                 f"{lat_name} latency (batch=1) {sval('Synthetic', 'lat_bs1_before_ms'):.3f} → "
                 f"{sval('Synthetic', 'lat_bs1_after_ms'):.3f} мс, "
                 f"max|Δout| = {sval('Synthetic', 'max_abs_output_diff'):.1e}.\n")

    lines.append("\n### 11.2. Помогли ли межканальные связи?\n")
    lines.append(f"* **AWR:** Δ(полный − без IMP) = **{imp_awr:+.4f}** "
                 "(1 seed; разброс не оценивается).\n")
    lines.append(f"* **Synthetic (multi-scale):** Δ(полный − без IMP) = **{imp_syn:+.4f}** "
                 "(1 seed; разброс не оценивается).\n")
    lines.append(f"* **SyntheticCorr (inter-channel):** CI-CNN (shared channel-wise encoder + mean pooling, "
                 "без явных обучаемых межканальных преобразований) = "
                 f"**{corr_ci:.4f}** (случайное угадывание 0.3333); EdgeMTSC-K13 = **{corr_full:.4f}** "
                 f"(Δ = **{corr_full - corr_ci:+.4f}**). Δ(полный − без IMP) = {imp_corr:+.4f}.\n")
    lines.append(f"* **Диагностика SyntheticCorr:** UnivariateStatsLR = {diag_acc('UnivariateStatsLR'):.4f} "
                 f"(выше случайного 0.3333, но намного ниже 1.0), ChannelCorrLR = {diag_acc('ChannelCorrLR'):.4f}, "
                 f"CI-CNN-wide = {diag_acc('CI-CNN-wide'):.4f}. Основной сигнал о классе сосредоточен в "
                 "межканальных корреляциях; одномерные статистики дают лишь ограниченную информацию. "
                 "Широкая CI-CNN с сопоставимым числом параметров не достигает уровня channel-mixing моделей.\n")
    if corr_full - corr_ci > 0.1:
        lines.append("На SyntheticCorr маргинальные распределения каналов одинаковы по построению, а CI-CNN "
                     "не имеет явных обучаемых межканальных преобразований. Его 0.44 выше случайного 0.333, "
                     "но намного ниже 0.997 у EdgeMTSC. Mean pooling по каналам не является строгим "
                     "доказательством невозможности использовать совместную структуру, но показывает, что "
                     "без channel mixing качество падает очень сильно.\n")
    else:
        lines.append("На SyntheticCorr разрыв между CI-CNN и EdgeMTSC оказался небольшим; это ограничение выбранной генерации.\n")
    lines.append("Важно: в EdgeMTSC каналы смешиваются не только в IMP, но и в 1×1 `up_sample`-проекции, поэтому "
                 "абляция `noIMP` проверяет вклад именно IMP-блока, а не всех межканальных операций; это не "
                 "это абляция IMP, а не модель без межканального смешивания. CI-CNN — приближённая нижняя граница без явных "
                 "обучаемых межканальных преобразований.\n")

    lines.append("\n### 11.3. Помогли ли разные временные масштабы?\n")
    lines.append(f"* **AWR:** полный K13 = {awr_full:.4f}; без мультимасштабных ветвей = {get(summary, 'AWR', 'EdgeMTSC-noMS', 'acc_mean'):.4f} "
                 f"(Δ = {ms_awr:+.4f}); K5 = {k5_awr:.4f}; K47 = {k47_awr:.4f}.\n")
    lines.append(f"* **Synthetic (multi-scale):** полный K13 = {syn_full:.4f}; без мультимасштабных ветвей = {get(summary, 'Synthetic', 'EdgeMTSC-noMS', 'acc_mean'):.4f} "
                 f"(Δ = {ms_syn:+.4f}); K5 = {k5_syn:.4f}; K47 = {k47_syn:.4f}.\n")
    lines.append(f"* **SyntheticCorr:** полный K13 = {corr_full:.4f}; без мультимасштабных ветвей = {get(summary, 'SyntheticCorr', 'EdgeMTSC-noMS', 'acc_mean'):.4f} "
                 f"(Δ = {ms_corr:+.4f}); K5 = {k5_corr:.4f}; K47 = {k47_corr:.4f}.\n")
    lines.append("K47 лучше K13 на Synthetic, но K47 отличается и размером основного ядра, и конфигурацией "
                 "дилатированных ветвей; отдельной абляции `K47-noMS` нет. Поэтому нельзя однозначно разделить "
                 "вклад большого receptive field и параллельных ветвей, и вывод о пользе именно мультимасштабной "
                 "обработки остаётся ограниченным. На AWR ряд короткий (144 отсчёта), поэтому слишком большой K "
                 "может быть избыточным; на Synthetic длинные и короткие компоненты сосуществуют; на SyntheticCorr "
                 "класс определяется корреляциями, поэтому мультимасштабность там вторична.\n")

    lines.append("\n### 11.4. Качество vs параметры и время\n")
    lines.append(f"На AWR EdgeMTSC-K13 ({full_params:,} параметров) даёт {awr_full:.4f} против {awr_base:.4f} у лучшего бейзлайна. "
                 f"MLP имеет {mlp_params:,} параметров, то есть EdgeMTSC примерно в {mlp_params / full_params:.1f} раза компактнее. "
                 f"По времени fit (train+val) EdgeMTSC ({full_time_awr:.1f} c) заметно дороже 1D-CNN ({cnn_time_awr:.1f} c) и MLP ({mlp_time_awr:.1f} c). "
                 "После SRP число параметров и latency дополнительно уменьшаются, а выходы не меняются (max|Δout| порядка 1e-5). "
                 f"CI-CNN на SyntheticCorr имеет всего {ci_params:,} параметров, но не достигает уровня channel-mixing моделей; "
                 "это не строгий тест на невозможность использовать совместную структуру, а свидетельство ограниченности mean pooling.\n")

    lines.append("\n### 11.5. Ограничения\n")
    lines.append("* Один реальный корпус (AWR) и два синтетических; выводы не претендуют на универсальность по всем 30 UEA-датасетам.\n")
    lines.append("* Основной прогон — 1 seed (42), как в основной таблице EdgeMTSC; это позволяет сравнивать с paper-числами, но не даёт error bars.\n")
    lines.append("* AWR близок к насыщению (paper ≈ 0.983), поэтому различия в 0.5–1 п.п. малы и описательны; для статистических выводов нужны несколько seeds; синтетические корпуса нужны именно для контролируемой проверки механизмов.\n")
    lines.append("* Синтетические корпуса специально построены так, чтобы межканальные связи и мультимасштабность были полезны; это проверка «работает ли механизм, когда он нужен», а не оценка реального распределения задач.\n")
    lines.append("* CI-CNN — это shared channel-wise encoder с mean pooling: у него нет явных обучаемых межканальных преобразований, но pooling не доказывает невозможность использовать совместную структуру. Формулировки «на случайном уровне» к нему не применяются.\n")
    lines.append("* `noIMP` отключает IMP-блок, но 1×1 `up_sample` продолжает смешивать каналы; это абляция IMP, а не модель без межканального смешивания.\n")
    lines.append("* Для K47 нет отдельной абляции `K47-noMS`, поэтому вклад большого ядра и параллельных дилатированных ветвей не изолирован.\n")
    lines.append("* `UnivariateStatsLR` — логистическая регрессия на конкатенированных 88 одномерных статистиках каналов, а не восемь независимых моделей. `CI-CNN-wide` в архивном прогоне использовал `lr=1e-3` без отдельного pilot; его 0.45 — вспомогательная диагностика, не решающий контроль capacity. В коде pilot для wide добавлен.\n")
    lines.append("* В финальном прогоне max|Δout| для SRP считался на 64 тестовых примерах; в коде теперь проверяется весь test и стоит assert `max_diff <= 1e-5`.\n")
    lines.append("* Loss в `histories.csv` финального прогона усреднялся по batch без учёта размера последнего batch; в коде это исправлено, accuracy/F1 не затронуты. `fit_time_s` — время train+validation.\n")

    lines.append("\n### 11.6. Итог по заданию\n")
    if imp_awr > 0.005:
        imp_awr_text = f"На AWR IMP-блок дал выигрыш (Δ = {imp_awr:+.4f})"
    elif imp_awr < -0.005:
        imp_awr_text = f"На AWR IMP-блок ухудшил результат (Δ = {imp_awr:+.4f})"
    else:
        imp_awr_text = "На AWR IMP-блок не дал выигрыша (Δ ≈ 0)"
    if corr_full - corr_ci > 0.1:
        lines.append("**Межканальные связи полезны.** На SyntheticCorr CI-CNN без явных обучаемых межканальных "
                     f"преобразований показывает {corr_ci:.3f} — выше случайного 0.333, но намного ниже "
                     f"{corr_full:.3f} у EdgeMTSC. {imp_awr_text}; на синтетике вклад IMP зависит от структуры данных.\n")
    elif imp_awr > 0 or imp_syn > 0:
        lines.append("Межканальные связи **дают положительный эффект на части корпусов**: абляции без IMP местами хуже, "
                     "но на SyntheticCorr решающую роль играет не только IMP, а все межканальные операции (включая 1×1 up_sample).\n")
    else:
        lines.append("Межканальные связи **не дали устойчивого выигрыша** на выбранных корпусах: абляции без IMP не хуже "
                     "полной модели в пределах разброса, а CI-CNN на SyntheticCorr не проваливается до случайного уровня. "
                     "Для данной задачи информации в отдельных каналах оказалось достаточно.\n")

    if (k47_awr > k5_awr) or (k47_syn > k5_syn) or (ms_awr > 0) or (ms_syn > 0) or (ms_corr > 0):
        lines.append("**Есть признаки пользы разных масштабов, но механизм не изолирован.** K47 — лучший вариант на "
                     "Synthetic, однако K47 отличается и размером ядра, и конфигурацией ветвей; `K47-noMS` не ставился. "
                     "На AWR короткий ряд делает большой K избыточным, на Synthetic длинные и короткие компоненты "
                     "сосуществуют. Утверждать доказанный вклад именно параллельных мультимасштабных ветвей нельзя.\n")
    else:
        lines.append("**Разные временные масштабы не дали устойчивого выигрыша:** абляция noMS и варианты K5/K47 не лучше K13 "
                     "в пределах разброса. Для данной задачи одного масштаба (K13) достаточно.\n")

    if awr_gain > 0:
        awr_text = (f"На AWR EdgeMTSC-K13 выиграла у лучшего бейзлайна ({awr_full:.4f} против "
                    f"{awr_base:.4f}) и в {mlp_params / full_params:.1f}× компактнее MLP; обучение при этом "
                    "дороже, а SRP ускоряет инференс примерно в 2× без потери качества.")
    else:
        awr_text = (f"На AWR EdgeMTSC-K13 не выиграла по accuracy у лучшего бейзлайна ({awr_full:.4f} "
                    f"против {awr_base:.4f}), но в {mlp_params / full_params:.1f}× компактнее MLP; обучение "
                    "дороже, а SRP ускоряет инференс примерно в 2× без потери качества.")
    lines.append("**Практический вывод.** " + awr_text +
                 f" По сравнению с CNN1D EdgeMTSC больше по параметрам (~{full_params / cnn_params:.1f}×) и медленнее, "
                 "поэтому «лёгкость» здесь относительна MLP и SRP, а не безусловна. "
                 "На Synthetic лучший результат у K47 "
                 f"({k47_syn:.4f} против {k5_syn:.4f} у K5 и {syn_full:.4f} у K13), но без `K47-noMS` нельзя "
                 "отделить вклад большого ядра от конфигурации ветвей; вывод о мультимасштабности ограничен. "
                 f"На SyntheticCorr CI-CNN без явных обучаемых межканальных преобразований даёт {corr_ci:.4f} "
                 f"(выше случайного 0.333), UnivariateStatsLR — {diag_acc('UnivariateStatsLR'):.4f}, "
                 f"а ChannelCorrLR — {diag_acc('ChannelCorrLR'):.4f}: основной сигнал в межканальных корреляциях, "
                 "но одномерные статистики не полностью бесполезны. "
                 "Таким образом, идеи EdgeMTSC подтверждаются на AWR и на контролируемых синтетических корпусах, "
                 "но выигрыш зависит от структуры данных; SRP стабильно сжимает модель и ускоряет инференс.\n")

    text = "\n".join(lines)
    (RES / "conclusion.md").write_text(text, encoding="utf-8")
    print("wrote results/conclusion.md")
    print(text)


if __name__ == "__main__":
    main()
