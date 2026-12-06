# %% [markdown]
# ## 5. Pilot: выбор learning rate
#
# Чтобы сравнение было честным, для каждой модели LR выбирается по validation на AWR.
# Тест в выборе не участвует. Сетка небольшая: `1e-3` и `1e-2`; для EdgeMTSC это проверка
# режима из статьи (AdamW, lr=1e-2), для бейзлайнов — более привычный `1e-3`.

# %%
pilot_records = []
for name in TRAINED_MODELS:
    for lr in PILOT_LRS:
        set_seed(42)
        model = build_model(name, awr["C"], awr["L"], awr["num_classes"]).to(device)
        loaders = make_loaders(awr, seed=42)
        res = train_model(
            name, model, loaders, device, lr=lr, epochs=PILOT_EPOCHS,
            seed=42, corpus="AWR", pred_dir=None, tag="pilot",
            save_preds=False, store_state=False, eval_test=False,
            verbose=False,
        )
        pilot_records.append({
            "model": name, "lr": lr,
            "val_acc": res["val_acc"],
            "train_time_s": res["train_time_s"],
            "n_params": res["n_params"],
        })
        print(f"[pilot] {name:16s} lr={lr:g} | "
              f"val_acc={res['val_acc']:.4f} | "
              f"{res['train_time_s']:.1f}s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

pilot_df = pd.DataFrame(pilot_records)
pilot_df.to_csv(OUT_DIR / "pilot_lr.csv", index=False)

BEST_LR = {}
for name in TRAINED_MODELS:
    sub = pilot_df[pilot_df.model == name].sort_values(
        ["val_acc", "lr"], ascending=[False, True])
    BEST_LR[name] = float(sub.iloc[0]["lr"])

display(pilot_df)
print("Выбранные LR:", BEST_LR)

# %% [markdown]
# ## 6. Финальные эксперименты
#
# Для каждого корпуса и каждой модели обучается 1 seed (42). Все модели видят один и тот же split;
# для каждого seed порядок батчей одинаков (отдельный генератор), чтобы сравнение было честным.
# Результаты сохраняются после каждого запуска — ноутбук устойчив к обрыву сессии.

# %%
results = []
history_frames = []
latency_records = []

total_runs = len(CORPORA) * len(TRAINED_MODELS) * len(SEEDS)
run_idx = 0
t_start = time.time()

for corpus_name, d in CORPORA.items():
    for name in TRAINED_MODELS:
        for seed in SEEDS:
            run_idx += 1
            set_seed(seed)
            model = build_model(name, d["C"], d["L"], d["num_classes"]).to(device)
            loaders = make_loaders(d, seed=seed)
            checkpoint_path = None
            if name == "EdgeMTSC-K13":
                checkpoint_path = OUT_DIR / "checkpoints" / f"{corpus_name}_EdgeMTSC-K13_seed{seed}.pt"
            res = train_model(
                name, model, loaders, device, lr=BEST_LR[name],
                epochs=EPOCHS, seed=seed, corpus=corpus_name,
                pred_dir=PRED_DIR, tag="final", save_preds=True,
                store_state=(name == "EdgeMTSC-K13"),
                checkpoint_path=checkpoint_path, verbose=True,
            )

            row = {k: v for k, v in res.items()
                   if k not in ("history", "best_state",
                                "test_probs", "test_targets")}
            results.append(row)
            hist = pd.DataFrame(res["history"])
            hist["corpus"] = corpus_name
            hist["model"] = name
            hist["seed"] = seed
            history_frames.append(hist)
            # latency замеряем для seed=42, чтобы не тратить время на все seed
            if seed == SEEDS[0]:
                lat = benchmark_latency(
                    model, d["C"], d["L"], device,
                    batch_sizes=(1, 16, 64), n_warmup=10, n_reps=50)
                latency_records.append(dict(
                    corpus=corpus_name, model=name, seed=seed,
                    **{f"{DEVICE_TAG}_bs{k}_ms": v for k, v in lat.items()},
                ))

            pd.DataFrame(results).to_csv(OUT_DIR / "results_raw.csv", index=False)
            elapsed = (time.time() - t_start) / 60.0
            print(f"[{run_idx:02d}/{total_runs}] {corpus_name:9s} {name:16s} "
                  f"seed={seed:4d} | test_acc={res['test_acc']:.4f} | "
                  f"params={res['n_params']/1e3:6.1f}K | "
                  f"time={res['train_time_s']:5.1f}s | elapsed={elapsed:5.1f}min",
                  flush=True)

            del model
            gc.collect()
            torch.cuda.empty_cache()

print("\nВсе финальные запуски завершены.")

# %% [markdown]
# ### 6.1. Диагностика SyntheticCorr: широкая channel-independent CNN
#
# Узкая CI-CNN имеет всего ~5K параметров, поэтому её провал можно списать на ёмкость.
# Обучаем `CI-CNN-wide` (~130K параметров, сопоставимо с EdgeMTSC-K13) на том же
# SyntheticCorr: если она всё равно не решает задачу, дело именно в отсутствии
# межканального смешивания, а не в числе параметров.

# %%
# Для CI-CNN-wide используется тот же pilot-протокол, что и для остальных моделей:
# LR выбирается по validation SyntheticCorr, test в выборе не участвует.
wide_pilot_records = []
for lr in PILOT_LRS:
    set_seed(42)
    wide_probe = ChannelIndependentCNN(corr["C"], corr["L"], corr["num_classes"],
                                       hidden=160).to(device)
    wide_probe_loaders = make_loaders(corr, seed=42)
    probe_res = train_model(
        "CI-CNN-wide", wide_probe, wide_probe_loaders, device, lr=lr,
        epochs=PILOT_EPOCHS, seed=42, corpus="SyntheticCorr", pred_dir=None,
        tag="wide-pilot", save_preds=False, store_state=False, eval_test=False,
        verbose=False,
    )
    wide_pilot_records.append({
        "model": "CI-CNN-wide", "lr": lr,
        "val_acc": probe_res["val_acc"],
        "n_params": probe_res["n_params"],
    })
    print(f"[wide-pilot] lr={lr:g} | val_acc={probe_res['val_acc']:.4f}",
          flush=True)
    del wide_probe
    gc.collect()
    torch.cuda.empty_cache()
wide_pilot_df = pd.DataFrame(wide_pilot_records)
wide_pilot_df.to_csv(OUT_DIR / "ci_cnn_wide_pilot.csv", index=False)
wide_lr = float(wide_pilot_df.sort_values(
    ["val_acc", "lr"], ascending=[False, True]).iloc[0]["lr"])
print("CI-CNN-wide LR:", wide_lr)

set_seed(42)
wide = ChannelIndependentCNN(corr["C"], corr["L"], corr["num_classes"],
                             hidden=160).to(device)
wide_loaders = make_loaders(corr, seed=42)
wide_res = train_model(
    "CI-CNN-wide", wide, wide_loaders, device, lr=wide_lr, epochs=EPOCHS,
    seed=42, corpus="SyntheticCorr", pred_dir=PRED_DIR,
    tag="final", save_preds=True, store_state=False, eval_test=True,
    verbose=False,
)
wide_row = pd.DataFrame([{
    "corpus": "SyntheticCorr", "model": "CI-CNN-wide",
    "acc": wide_res["test_acc"], "n_features": np.nan,
    "n_params": wide_res["n_params"],
}])
base = pd.read_csv(OUT_DIR / "syntheticcorr_baselines.csv")
base["n_params"] = np.nan
base = pd.concat([base, wide_row], ignore_index=True)
base.to_csv(OUT_DIR / "syntheticcorr_baselines.csv", index=False)
display(base)
print(f"[CI-CNN-wide] params={wide_res['n_params']:,} "
      f"test_acc={wide_res['test_acc']:.4f}")
del wide
gc.collect()
torch.cuda.empty_cache()

# %% [markdown]
# ## 7. Результаты: сводные таблицы
#
# Ниже — результаты для 1 seed (42); std/error bars не рассчитывались. Для каждого корпуса отдельно.
# `params` — обучаемые параметры в training-режиме; `param_size` — теоретический размер весов в FP32.

# %%
raw = pd.DataFrame(results)
raw["model"] = pd.Categorical(raw["model"], categories=MODEL_ORDER, ordered=True)
raw = raw.sort_values(["corpus", "model", "seed"]).reset_index(drop=True)
raw.to_csv(OUT_DIR / "results_raw.csv", index=False)

histories_df = pd.concat(history_frames, ignore_index=True)
histories_df.to_csv(OUT_DIR / "histories.csv", index=False)

latency_df = pd.DataFrame(latency_records)
latency_df.to_csv(OUT_DIR / "latency.csv", index=False)

summary = raw.groupby(["corpus", "model"], observed=True).agg(
    n_seeds=("seed", "count"),
    acc_mean=("test_acc", "mean"),
    acc_std=("test_acc", "std"),
    bacc_mean=("test_bacc", "mean"),
    f1_macro_mean=("test_f1_macro", "mean"),
    f1_macro_std=("test_f1_macro", "std"),
    val_acc_mean=("val_acc", "mean"),
    params=("n_params", "first"),
    param_size_mb=("param_size_mb", "first"),
    train_time_s_mean=("train_time_s", "mean"),
    train_time_s_std=("train_time_s", "std"),
    fit_time_s_mean=("fit_time_s", "mean"),
    fit_time_s_std=("fit_time_s", "std"),
    epoch_time_ms_mean=("epoch_time_ms", "mean"),
    best_epoch_mean=("best_epoch", "mean"),
    peak_gpu_mem_gb_mean=("peak_gpu_mem_gb", "mean"),
).reset_index()

# удобный порядок строк
summary["model"] = pd.Categorical(summary["model"], categories=MODEL_ORDER, ordered=True)
summary = summary.sort_values(["corpus", "model"]).reset_index(drop=True)
summary.to_csv(OUT_DIR / "results_summary.csv", index=False)

fmt_cols = ["acc_mean", "acc_std", "bacc_mean", "f1_macro_mean", "f1_macro_std",
            "val_acc_mean", "fit_time_s_mean", "epoch_time_ms_mean"]
view = summary.copy()
for c in fmt_cols:
    view[c] = view[c].round(4)
view["params"] = view["params"].map(lambda x: f"{int(x):,}")
view["param_size_mb"] = view["param_size_mb"].round(2)
print("Сводная таблица:")
display(view)

for corpus_name in CORPORA:
    print(f"\n=== {corpus_name} ===")
    sub = summary[summary.corpus == corpus_name].copy()
    show = sub[["model", "acc_mean", "acc_std", "f1_macro_mean",
                "params", "param_size_mb", "fit_time_s_mean",
                "peak_gpu_mem_gb_mean"]].copy()
    for c in ["acc_mean", "acc_std", "f1_macro_mean",
              "fit_time_s_mean", "peak_gpu_mem_gb_mean"]:
        show[c] = pd.to_numeric(show[c], errors="coerce").round(4)
    show["params"] = show["params"].map(lambda x: f"{int(x):,}")
    display(show)

# %% [markdown]
# ### 7.1. Абляции и сравнение с бейзлайнами
#
# `Δ acc` — разница с полным EdgeMTSC-K13 (положительная = абляция лучше).
# `full − best baseline` — выигрыш полного EdgeMTSC над лучшим из MLP/CNN1D.

# %%
def get_row(corpus_name, model_name):
    return summary[(summary.corpus == corpus_name) &
                   (summary.model == model_name)].iloc[0]


ablation_rows = []
for corpus_name in CORPORA:
    full = get_row(corpus_name, "EdgeMTSC-K13")
    best_baseline = max(get_row(corpus_name, "MLP")["acc_mean"],
                        get_row(corpus_name, "CNN1D")["acc_mean"])
    for model_name in ["EdgeMTSC-noIMP", "EdgeMTSC-noMS",
                       "EdgeMTSC-K5", "EdgeMTSC-K47"]:
        r = get_row(corpus_name, model_name)
        ablation_rows.append({
            "corpus": corpus_name,
            "model": model_name,
            "acc_mean": r["acc_mean"],
            "acc_std": r["acc_std"],
            "delta_vs_full": r["acc_mean"] - full["acc_mean"],
            "f1_delta_vs_full": r["f1_macro_mean"] - full["f1_macro_mean"],
            "params": int(r["params"]),
        })
    ablation_rows.append({
        "corpus": corpus_name,
        "model": "EdgeMTSC-K13",
        "acc_mean": full["acc_mean"],
        "acc_std": full["acc_std"],
        "delta_vs_full": 0.0,
        "f1_delta_vs_full": 0.0,
        "params": int(full["params"]),
    })
    ablation_rows.append({
        "corpus": corpus_name,
        "model": "best_baseline",
        "acc_mean": best_baseline,
        "acc_std": max(get_row(corpus_name, "MLP")["acc_std"],
                       get_row(corpus_name, "CNN1D")["acc_std"]),
        "delta_vs_full": best_baseline - full["acc_mean"],
        "f1_delta_vs_full": np.nan,
        "params": np.nan,
    })

ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv(OUT_DIR / "ablation_deltas.csv", index=False)

show = ablation_df.copy()
for c in ["acc_mean", "acc_std", "delta_vs_full", "f1_delta_vs_full"]:
    show[c] = show[c].round(4)
display(show)
