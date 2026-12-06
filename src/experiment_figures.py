# %% [markdown]
# ## 8. Графики
#
# Все графики сохраняются в `figures/` и попадают в output Kaggle-ноутбука.

# %%
# ---------- Fig 2: accuracy by model ----------
fig, axes = plt.subplots(1, len(CORPORA), figsize=(7.0 * len(CORPORA), 4.8))
if len(CORPORA) == 1:
    axes = [axes]
for ax, corpus_name in zip(axes, CORPORA):
    sub = summary[summary.corpus == corpus_name].copy()
    sub["model"] = pd.Categorical(sub["model"], categories=MODEL_ORDER, ordered=True)
    sub = sub.sort_values("model")
    ax.bar(range(len(sub)), sub.acc_mean, yerr=sub.acc_std.fillna(0), capsize=4,
           color=[MODEL_COLORS[m] for m in sub.model], edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub.model, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test accuracy")
    ax.set_title(corpus_name)
    ax.grid(axis="y", alpha=0.3)
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.text(i, min(r.acc_mean + r.acc_std + 0.02, 1.02),
                f"{r.acc_mean:.3f}", ha="center", fontsize=8)
    if corpus_name == "AWR":
        ax.axhline(0.983, ls="--", color="black", lw=1,
                   label="paper EdgeMTSC = 0.983")
        ax.legend(loc="lower right", fontsize=8)
fig.suptitle(f"Качество моделей ({len(SEEDS)} seed)", fontsize=12)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig02_accuracy.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------- Fig 3: params vs accuracy ----------
fig, axes = plt.subplots(1, len(CORPORA), figsize=(7.0 * len(CORPORA), 4.8))
if len(CORPORA) == 1:
    axes = [axes]
for ax, corpus_name in zip(axes, CORPORA):
    sub = summary[summary.corpus == corpus_name]
    for _, r in sub.iterrows():
        ax.errorbar(r.params, r.acc_mean, yerr=(0 if pd.isna(r.acc_std) else r.acc_std), fmt="o", ms=8,
                    color=MODEL_COLORS[r.model], ecolor="gray", capsize=3,
                    markeredgecolor="black", zorder=3)
        ax.annotate(r.model, (r.params, r.acc_mean), fontsize=7,
                    xytext=(5, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Обучаемые параметры (log scale)")
    ax.set_ylabel("Test accuracy")
    ax.set_title(corpus_name)
    ax.grid(alpha=0.3)
fig.suptitle("Качество против числа параметров", fontsize=12)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig03_params_vs_accuracy.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------- Fig 4: train time and GPU latency ----------
fig, axes = plt.subplots(2, len(CORPORA), figsize=(7.0 * len(CORPORA), 9))
for col, corpus_name in enumerate(CORPORA):
    sub = summary[summary.corpus == corpus_name].copy()
    sub["model"] = pd.Categorical(sub["model"], categories=MODEL_ORDER, ordered=True)
    sub = sub.sort_values("model")
    ax = axes[0, col]
    ax.bar(range(len(sub)), sub.fit_time_s_mean,
           yerr=sub.fit_time_s_std.fillna(0), capsize=4,
           color=[MODEL_COLORS[m] for m in sub.model],
           edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub.model, rotation=25, ha="right")
    ax.set_ylabel("Fit time, s (train+val, 200 epochs)")
    ax.set_title(f"{corpus_name}: время fit (train+val)")
    ax.grid(axis="y", alpha=0.3)
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.text(i, r.fit_time_s_mean + r.fit_time_s_std + 1,
                f"{r.fit_time_s_mean:.1f}", ha="center", fontsize=8)

    lat = latency_df[latency_df.corpus == corpus_name].copy()
    lat["model"] = pd.Categorical(lat["model"], categories=MODEL_ORDER, ordered=True)
    lat = lat.sort_values("model")
    lat_col = f"{DEVICE_TAG}_bs1_ms"
    ax = axes[1, col]
    ax.bar(range(len(lat)), lat[lat_col],
           color=[MODEL_COLORS[m] for m in lat.model],
           edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(lat)))
    ax.set_xticklabels(lat.model, rotation=25, ha="right")
    ax.set_ylabel(f"{DEVICE_TAG.upper()} latency, ms (batch=1)")
    ax.set_title(f"{corpus_name}: latency инференса ({DEVICE_TAG.upper()})")
    ax.grid(axis="y", alpha=0.3)
    for i, (_, r) in enumerate(lat.iterrows()):
        ax.text(i, r[lat_col] + 0.02,
                f"{r[lat_col]:.3f}", ha="center", fontsize=8)
fig.suptitle("Стоимость обучения и инференса", fontsize=12)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig04_time_latency.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------- Fig 5: learning curves ----------
selected = ["MLP", "CNN1D", "EdgeMTSC-K13", "EdgeMTSC-noIMP", "EdgeMTSC-noMS"]
fig, axes = plt.subplots(1, len(CORPORA), figsize=(7.0 * len(CORPORA), 4.8))
if len(CORPORA) == 1:
    axes = [axes]
for ax, corpus_name in zip(axes, CORPORA):
    for model_name in selected:
        curve = histories_df[(histories_df.corpus == corpus_name) &
                             (histories_df.model == model_name) &
                             (histories_df.seed == SEEDS[0])]
        if len(curve):
            ax.plot(curve.epoch, curve.val_acc, lw=1.6,
                    color=MODEL_COLORS[model_name], label=model_name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title(corpus_name + " (seed=42)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
fig.suptitle("Кривые валидации", fontsize=12)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig05_learning_curves.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------- Fig 6: confusion matrices for EdgeMTSC-K13 ----------
fig, axes = plt.subplots(1, len(CORPORA), figsize=(7.0 * len(CORPORA), 5.5))
if len(CORPORA) == 1:
    axes = [axes]
for ax, corpus_name in zip(axes, CORPORA):
    sub = raw[(raw.corpus == corpus_name) & (raw.model == "EdgeMTSC-K13")]
    best_seed = int(sub.sort_values("test_acc", ascending=False).iloc[0].seed)
    cm, cm_norm = confusion_data(corpus_name, best_seed, PRED_DIR)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    n = cm_norm.shape[0]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    if n <= 10:
        ax.set_xticklabels(range(n))
        ax.set_yticklabels(range(n))
    else:
        ax.set_xticklabels(range(n), fontsize=5, rotation=90)
        ax.set_yticklabels(range(n), fontsize=5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{corpus_name}: EdgeMTSC-K13 (seed={best_seed}, "
                 f"acc={sub.sort_values('test_acc', ascending=False).iloc[0].test_acc:.3f})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.suptitle("Нормализованные confusion matrices", fontsize=12)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig06_confusion.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------- Fig 7: ablation deltas ----------
plot_models = ["EdgeMTSC-noIMP", "EdgeMTSC-noMS", "EdgeMTSC-K5", "EdgeMTSC-K47"]
fig, ax = plt.subplots(figsize=(9.5, 4.5))
x = np.arange(len(plot_models))
width = 0.8 / len(CORPORA)
for j, corpus_name in enumerate(CORPORA):
    vals = []
    for m in plot_models:
        row = ablation_df[(ablation_df.corpus == corpus_name) &
                          (ablation_df.model == m)]
        vals.append(float(row.delta_vs_full.iloc[0]) if len(row) else np.nan)
    ax.bar(x + (j - (len(CORPORA) - 1) / 2.0) * width, vals, width,
           label=corpus_name, edgecolor="black", linewidth=0.5)
ax.axhline(0, color="black", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(plot_models, rotation=15)
ax.set_ylabel("Δ test accuracy vs full EdgeMTSC-K13")
ax.set_title("Абляции: вклад IMP и мультимасштабных ветвей")
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "fig07_ablation.png", dpi=160, bbox_inches="tight")
plt.close(fig)

print("Сохранённые графики:")
for p in sorted(FIG_DIR.glob("fig*.png")):
    print(" ", p.name)
