"""Build HW2 figures from runs.csv and missing.csv."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

LABELS = {
    "ctf_full": "CTF full",
    "ctf_nocross": "CTF no cross-channel",
    "ctf_equalpatch": "CTF equal patches",
    "ctf_missing": "CTF missing-aware",
    "patchtst": "PatchTST",
    "itransformer": "iTransformer",
    "dlinear": "DLinear",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, default="results")
    args = parser.parse_args()
    res = Path(args.results)
    figs = res / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(res / "runs.csv")
    runs["label"] = runs.name.map(LABELS).fillna(runs.name)
    runs = runs.sort_values("cmse")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, col, title in [(axes[0], "cmse", "CMSE (lower is better)"),
                           (axes[1], "cmae", "CMAE (lower is better)")]:
        ax.bar(range(len(runs)), runs[col], color="#4c72b0", edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels(runs.label, rotation=30, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(runs[col]):
            ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "fig01_quality.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    ok = runs[runs.params > 0]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(ok.params, ok.cmse, s=55)
    for _, r in ok.iterrows():
        ax.annotate(r.label, (r.params, r.cmse), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Parameters")
    ax.set_ylabel("CMSE")
    ax.set_title("Parameters vs quality")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs / "fig02_params.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(runs)), runs.total_runtime_s, color="#55a868", edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(runs.label, rotation=30, ha="right")
    ax.set_ylabel("Total runtime, s")
    ax.set_title("Total runtime (training + evaluation)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs / "fig03_time.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    miss_path = res / "missing.csv"
    if miss_path.exists():
        miss = pd.read_csv(miss_path)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, sub in miss.groupby("model"):
            ax.plot(sub.rate, sub.mse, marker="o", label=LABELS.get(name, name))
        ax.set_xlabel("Missing rate")
        ax.set_ylabel("CMSE")
        ax.set_title("Robustness to missing inputs")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figs / "fig04_missing.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    ablation = runs[runs.name.isin(["ctf_full", "ctf_nocross", "ctf_equalpatch"])]
    if len(ablation):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(range(len(ablation)), ablation.cmse, color="#c44e52",
               edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(ablation)))
        ax.set_xticklabels(ablation.label, rotation=15, ha="right")
        ax.set_ylabel("CMSE")
        ax.set_title("Ablations")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figs / "fig05_ablation.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    print("wrote figures to", figs)


if __name__ == "__main__":
    main()
