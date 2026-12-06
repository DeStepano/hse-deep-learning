#!/usr/bin/env python3
"""Merge Kaggle run artifacts into results/ and rebuild the report.

Usage:
    python assemble_results.py --main /path/to/main_run --srp /path/to/srp_run
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = RES / "figures"

MAIN_FILES = [
    "results_raw.csv", "results_summary.csv", "ablation_deltas.csv",
    "latency.csv", "histories.csv", "environment.txt", "run_config.json",
    "pilot_lr.csv", "srp_raw.csv", "srp_summary.csv", "srp_checks.csv",
    "syntheticcorr_baselines.csv", "syntheticcorr_marginals.csv",
]
CHECKPOINT_GLOB = "checkpoints/*.pt"
MAIN_FIGS = [f"fig0{i}_" for i in range(1, 8)]
SRP_FIGS = ["fig08_srp.png", "fig09_per_class_f1.png"]


def find_file(root, name):
    hits = list(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--srp", default="-")
    args = ap.parse_args()

    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)

    for name in MAIN_FILES:
        try:
            src = find_file(args.main, name)
        except FileNotFoundError:
            print(f"skip missing {name}")
            continue
        shutil.copy2(src, RES / name)
        print(f"copied {name}")

    if args.srp and args.srp != "-":
        for name in ["srp_raw.csv", "srp_summary.csv"]:
            try:
                src = find_file(args.srp, name)
            except FileNotFoundError:
                continue
            shutil.copy2(src, RES / name)
            print(f"copied {name} from srp run")

    for prefix in MAIN_FIGS:
        hits = list(Path(args.main).rglob(prefix + "*.png"))
        for h in hits:
            shutil.copy2(h, FIG / h.name)
            print(f"copied {h.name}")

    for name in SRP_FIGS:
        hits = list(Path(args.main).rglob(name))
        if hits:
            shutil.copy2(hits[0], FIG / name)
            print(f"copied {name}")

    ckpt_dir = RES / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    for h in Path(args.main).rglob("*.pt"):
        shutil.copy2(h, ckpt_dir / h.name)
        print(f"copied checkpoint {h.name}")

    print("done; now run make_conclusion.py and make_report.py")


if __name__ == "__main__":
    main()
