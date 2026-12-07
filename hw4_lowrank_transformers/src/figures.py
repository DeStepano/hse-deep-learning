"""Static figures for the low-rank Transformer study (no torch needed)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {
    "embedding": "#4c4c4c",
    "layer0": "#1f5f8b",
    "layer1": "#c44e52",
    "layer2": "#d8a33a",
    "final": "#2e8b57",
    "accent": "#d8a33a",
    "muted": "#7a7a7a",
}


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)


def _state_name(state):
    if state == "embedding":
        return "input embedding"
    if state == "final_norm":
        return "final norm"
    return state.replace("_", " ")


def make_all_figures(results_dir, figures_dir):
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    layer_spectra = pd.read_csv(results_dir / "layer_spectra_summary.csv")
    layer_ranks = pd.read_csv(results_dir / "layer_rank_summary.csv")
    weight_spectra = pd.read_csv(
        results_dir / "attention_weight_spectra_summary.csv")
    rank_sweep = pd.read_csv(results_dir / "rank_sweep_summary.csv")
    compression = pd.read_csv(results_dir / "compression_summary.csv")
    example = pd.read_csv(results_dir / "attention_map_example.csv")

    states = [
        ("embedding", -1, "input embedding", COLORS["embedding"]),
        ("layer0_output", 0, "layer 0 output", COLORS["layer0"]),
        ("layer1_output", 1, "layer 1 output", COLORS["layer1"]),
        ("layer2_output", 2, "layer 2 output", COLORS["layer2"]),
        ("final_norm", 3, "final norm", COLORS["final"]),
    ]

    # fig01: singular spectra of the hidden representations
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for state, _, label, color in states:
        sub = layer_spectra[layer_spectra["state"] == state]
        if sub.empty:
            continue
        ax.plot(sub["index"], sub["normalized_sv_mean"],
                marker="o", markersize=2.5, linewidth=1.6,
                color=color, label=label)
        ax.fill_between(
            sub["index"],
            sub["normalized_sv_mean"] - sub["normalized_sv_std"],
            sub["normalized_sv_mean"] + sub["normalized_sv_std"],
            color=color, alpha=0.10, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("singular-value index")
    ax.set_ylabel(r"$\sigma_i / \sigma_1$")
    ax.set_title("Normalized singular spectra of hidden representations")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig01_layer_spectra.png", dpi=180)
    plt.close(fig)

    # fig02: numerical rank along depth
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    epsilons = sorted(layer_ranks["epsilon"].unique(), reverse=True)
    cmap = plt.cm.viridis(np.linspace(0.15, 0.85, len(epsilons)))
    for eps, color in zip(epsilons, cmap):
        xs, ys, es = [], [], []
        for state, layer, _, _ in states:
            sub = layer_ranks[(layer_ranks["state"] == state)
                              & np.isclose(layer_ranks["epsilon"], eps)]
            if sub.empty:
                continue
            xs.append(layer)
            ys.append(float(sub["global_rank_mean"].iloc[0]))
            es.append(float(sub["global_rank_std"].iloc[0]))
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3,
                    linewidth=1.8, color=color,
                    label=f"epsilon={eps:g}")
    ax.set_xticks([-1, 0, 1, 2, 3])
    ax.set_xticklabels(["embed", "layer 0", "layer 1", "layer 2", "final"])
    ax.set_xlabel("depth")
    ax.set_ylabel("corpus-level numerical rank")
    ax.set_title("Flow of corpus-level numerical rank across the encoder")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig02_layer_rank.png", dpi=180)
    plt.close(fig)

    # fig03: singular spectra of Q/K/V and output projection weights
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for ax, matrix, title in [
        (axes[0], "qkv", "Q/K/V projection"),
        (axes[1], "out", "output projection"),
    ]:
        for layer in sorted(weight_spectra["layer"].unique()):
            sub = weight_spectra[(weight_spectra["layer"] == layer)
                                 & (weight_spectra["matrix"] == matrix)]
            if sub.empty:
                continue
            ax.plot(sub["index"], sub["normalized_sv_mean"],
                    linewidth=1.6, label=f"layer {int(layer)}",
                    color=plt.cm.Blues(0.35 + 0.22 * layer))
        ax.set_yscale("log")
        ax.set_xlabel("singular-value index")
        ax.set_ylabel(r"$\sigma_i / \sigma_1$")
        ax.set_title(title)
        _style(ax)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Singular spectra of attention projection weights", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig03_attention_weight_spectra.png",
                dpi=180, bbox_inches="tight")
    plt.close(fig)

    # fig04: uniform rank sweep
    rank_sweep = rank_sweep.sort_values("uniform_rank")
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    panels = [
        ("test_accuracy", "Test accuracy", 0.0, 1.02),
        ("param_ratio", "Total parameter ratio", 0.0, 1.02),
        ("inference_ms", "CPU inference (ms, 300 objects)", 0.0, None),
    ]
    for ax, (col, title, lo, hi) in zip(axes, panels):
        ax.errorbar(rank_sweep["uniform_rank"],
                    rank_sweep[f"{col}_mean"],
                    yerr=rank_sweep[f"{col}_std"],
                    marker="o", capsize=3, color=COLORS["layer0"],
                    linewidth=1.8)
        ax.set_xlabel("uniform attention rank")
        ax.set_title(title, fontsize=10)
        if hi is not None:
            ax.set_ylim(lo, hi)
        _style(ax)
    fig.suptitle("Post-hoc SVD compression: rank sweep", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig04_rank_sweep.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)

    # fig05: uniform vs depth-dependent rank schedules
    order = ["original", "uniform_16", "flow_8_16_24",
             "reverse_24_16_8", "uniform_8", "flow_4_8_12"]
    labels = ["original", "uniform 16", "flow 8/16/24",
              "reverse 24/16/8", "uniform 8", "flow 4/8/12"]
    comp = compression.set_index("schedule").loc[order].reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.9))
    x = np.arange(len(comp))
    for ax, col, title, ylim in [
        (axes[0], "test_accuracy", "Test accuracy", (0.0, 1.02)),
        (axes[1], "total_params", "Total parameters", None),
        (axes[2], "inference_ms", "CPU inference (ms)", None),
    ]:
        ax.bar(x, comp[f"{col}_mean"], color=COLORS["layer1"], width=0.68)
        ax.errorbar(x, comp[f"{col}_mean"], yerr=comp[f"{col}_std"],
                    fmt="none", ecolor="black", capsize=2, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        if ylim is not None:
            ax.set_ylim(*ylim)
        _style(ax)
    fig.suptitle("Equal-budget schedules: uniform vs growing rank", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig05_schedule_comparison.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)

    # fig06: one attention map and its truncated SVD
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    axes[0].plot(example["rank"], example["normalized_sv"],
                 marker="o", markersize=3, color=COLORS["layer2"])
    axes[0].set_yscale("log")
    axes[0].set_xlabel("singular-value index")
    axes[0].set_ylabel(r"$\sigma_i / \sigma_1$")
    axes[0].set_title("Singular spectrum of one attention map")
    _style(axes[0])
    axes[1].plot(example["rank"], example["relative_frobenius_error"],
                 marker="o", markersize=3, color=COLORS["layer1"])
    axes[1].set_xlabel("truncation rank")
    axes[1].set_ylabel("relative Frobenius error")
    axes[1].set_title("Truncated-SVD reconstruction error")
    _style(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig06_attention_map_example.png", dpi=180)
    plt.close(fig)

    return [f"fig0{i}" for i in range(1, 7)]
