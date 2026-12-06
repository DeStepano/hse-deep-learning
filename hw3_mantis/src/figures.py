"""Static figures generated from the result tables (no torch needed)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

COLORS = {
    "mantis": "#1f5f8b",
    "baseline": "#c44e52",
    "accent": "#d8a33a",
    "muted": "#7a7a7a",
}


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)


def make_all_figures(results_dir, figures_dir):
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    layer = pd.read_csv(results_dir / "layer_sweep.csv")
    token = pd.read_csv(results_dir / "token_ablation.csv")
    scale = pd.read_csv(results_dir / "scale_ablation.csv")
    summary = pd.read_csv(results_dir / "results_summary.csv")
    pred = pd.read_csv(results_dir / "test_predictions.csv")

    best_layer = int(token["layer"].iloc[0])
    best_token = token.sort_values(
        ["cv_accuracy_mean", "cv_macro_f1_mean"], ascending=False).iloc[0]["token"]

    # fig01: layer sweep
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.errorbar(layer["layer"], layer["cv_accuracy_mean"],
                yerr=layer["cv_accuracy_std"], marker="o", capsize=3,
                color=COLORS["mantis"], linewidth=2, label="5-fold CV (mean ± std)")
    ax.plot(layer["layer"], layer["test_accuracy"], marker="s",
            linestyle="--", color=COLORS["accent"], label="test (descriptive)")
    ax.axvline(best_layer, color=COLORS["muted"], linestyle=":", linewidth=1)
    ax.set_xlabel("MantisV2 transformer layer")
    ax.set_ylabel("Accuracy")
    ax.set_title("Which frozen Mantis layer is most useful on AWR?")
    ax.set_xticks(layer["layer"])
    ax.set_ylim(0, 1.0)
    _style(ax)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig01_layer_sweep.png", dpi=180)
    plt.close(fig)

    # fig02: token aggregation ablation
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    order = ["cls_token", "mean_token", "combined"]
    token = token.set_index("token").loc[order].reset_index()
    x = np.arange(len(token))
    ax.bar(x - 0.18, token["cv_accuracy_mean"], 0.36,
           color=COLORS["mantis"], label="5-fold CV")
    ax.errorbar(x - 0.18, token["cv_accuracy_mean"],
                yerr=token["cv_accuracy_std"], fmt="none", ecolor="black",
                capsize=3, linewidth=0.8)
    ax.bar(x + 0.18, token["test_accuracy"], 0.36,
           color=COLORS["accent"], label="test")
    ax.set_xticks(x)
    ax.set_xticklabels(["CLS", "mean tokens", "CLS + mean"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Token aggregation at layer {best_layer}")
    _style(ax)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig02_token_ablation.png", dpi=180)
    plt.close(fig)

    # fig03: baseline vs Mantis
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    labels = ["Transformer\n(scratch)", "MantisV2\nfrozen + probe"]
    colors = [COLORS["baseline"], COLORS["mantis"]]
    for ax, col, title in [
        (axes[0], "test_accuracy", "Test accuracy"),
        (axes[1], "test_macro_f1", "Test macro-F1"),
    ]:
        vals = summary[col].values
        ax.bar(labels, vals, color=colors, width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.set_title(title)
        _style(ax)
    fig.suptitle("Frozen pretrained features vs. supervised Transformer", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig03_baseline_vs_mantis.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)

    # fig04: temporal-scale ablation
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(scale))
    ax.bar(x - 0.18, scale["cv_accuracy_mean"], 0.36,
           color=COLORS["mantis"], label="5-fold CV")
    ax.errorbar(x - 0.18, scale["cv_accuracy_mean"],
                yerr=scale["cv_accuracy_std"], fmt="none", ecolor="black",
                capsize=3, linewidth=0.8)
    ax.bar(x + 0.18, scale["test_accuracy"], 0.36,
           color=COLORS["accent"], label="test")
    ax.set_xticks(x)
    ax.set_xticklabels(scale["scale"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Input-length ablation (layer {best_layer}, {best_token})")
    _style(ax)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig04_scale_ablation.png", dpi=180)
    plt.close(fig)

    # fig05: cost
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    names = ["Transformer\n(scratch)", "MantisV2 +\nlinear probe"]
    colors = [COLORS["baseline"], COLORS["mantis"]]
    axes[0].bar(names, summary["fit_time_s"], color=colors)
    for i, v in enumerate(summary["fit_time_s"]):
        axes[0].text(i, v * 1.02, f"{v:.1f} s", ha="center", fontsize=9)
    axes[0].set_title("Selected model: train / feature extraction")
    axes[0].set_ylabel("seconds (CPU)")
    _style(axes[0])

    axes[1].bar(names, summary["end_to_end_inference_s"], color=colors)
    for i, v in enumerate(summary["end_to_end_inference_s"]):
        axes[1].text(i, max(v * 1.02, 0.01), f"{v:.2f} s", ha="center", fontsize=9)
    axes[1].set_yscale("log")
    axes[1].set_title("End-to-end test inference")
    axes[1].set_ylabel("seconds (log scale)")
    _style(axes[1])

    axes[2].bar(names, summary["total_params"], color=colors)
    for i, v in enumerate(summary["total_params"]):
        axes[2].text(i, v * 1.02, f"{int(v):,}", ha="center", fontsize=8)
    axes[2].set_title("Total parameters")
    axes[2].set_ylabel("parameters")
    _style(axes[2])
    fig.suptitle("Accuracy has a cost: selected model, not the full hyperparameter search", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig05_cost.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # fig06: per-class F1
    y_true = pred["y_true"].values
    base_f1 = f1_score(y_true, pred["baseline_pred"].values,
                       average=None, labels=np.arange(25))
    mant_f1 = f1_score(y_true, pred["mantis_pred"].values,
                       average=None, labels=np.arange(25))
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    x = np.arange(25)
    ax.bar(x - 0.2, base_f1, 0.4, color=COLORS["baseline"], label="Transformer")
    ax.bar(x + 0.2, mant_f1, 0.4, color=COLORS["mantis"], label="Mantis")
    ax.set_xticks(x)
    ax.set_xlabel("AWR class")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class F1 on the 300-object test split")
    _style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig06_per_class_f1.png", dpi=180)
    plt.close(fig)
    return [f"fig0{i}" for i in range(1, 7)]
