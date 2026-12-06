"""Run the HW2 suite on the official ChannelTokenFormer repo and collect metrics."""

import argparse
import glob
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE = {
    "data": "ETT1_forward_fill",
    "data_path": "ETT1_forward_fill.csv",
    "features": "M",
    "target": "OT",
    "freq": "t",
    "seq_len": 96,
    "label_len": 48,
    "pred_len": 96,
    "e_layers": 2,
    "d_layers": 1,
    "d_model": 128,
    "d_ff": 256,
    "n_heads": 8,
    "dropout": 0.1,
    "factor": 3,
    "batch_size": 64,
    "train_epochs": 5,
    "patience": 2,
    "learning_rate": 1e-4,
    "enc_in": 7,
    "dec_in": 7,
    "c_out": 7,
    "patch_lens": [24, 24, 24, 24, 24, 24, 96],
    "sampling_periods": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.25],
    "num_global_tokens": 2,
    "patch_len": 16,
    "use_norm": 1,
}

RUNS = [
    {"name": "ctf_full", "model": "ChannelTokenFormer"},
    {"name": "ctf_nocross", "model": "ChannelTokenFormerNoCross"},
    {"name": "ctf_equalpatch", "model": "ChannelTokenFormer",
     "patch_lens": [24] * 7},
    {"name": "ctf_missing", "model": "ChannelTokenFormer_missing"},
    {"name": "patchtst", "model": "PatchTST"},
    {"name": "itransformer", "model": "iTransformer"},
    {"name": "dlinear", "model": "DLinear"},
]


def build_command(repo: Path, run: dict, cfg: dict, device: str) -> list:
    cmd = [
        "python", "-u", "run.py",
        "--task_name", "long_term_forecast",
        "--is_training", "1",
        "--model_id", run["name"],
        "--model", run["model"],
        "--data", cfg["data"],
        "--root_path", str(repo / "dataset"),
        "--data_path", cfg["data_path"],
        "--features", cfg["features"],
        "--target", cfg["target"],
        "--freq", cfg["freq"],
        "--seq_len", str(cfg["seq_len"]),
        "--label_len", str(cfg["label_len"]),
        "--pred_len", str(cfg["pred_len"]),
        "--e_layers", str(cfg["e_layers"]),
        "--d_layers", str(cfg["d_layers"]),
        "--d_model", str(cfg["d_model"]),
        "--d_ff", str(cfg["d_ff"]),
        "--n_heads", str(cfg["n_heads"]),
        "--dropout", str(cfg["dropout"]),
        "--factor", str(cfg["factor"]),
        "--batch_size", str(cfg["batch_size"]),
        "--train_epochs", str(cfg["train_epochs"]),
        "--patience", str(cfg["patience"]),
        "--learning_rate", str(cfg["learning_rate"]),
        "--enc_in", str(cfg["enc_in"]),
        "--dec_in", str(cfg["dec_in"]),
        "--c_out", str(cfg["c_out"]),
        "--patch_len", str(cfg["patch_len"]),
        "--patch_lens", *[str(x) for x in cfg["patch_lens"]],
        "--sampling_periods", *[str(x) for x in cfg["sampling_periods"]],
        "--num_global_tokens", str(cfg["num_global_tokens"]),
        "--keep_prob", "1.0",
        "--use_norm", str(cfg["use_norm"]),
        "--checkpoints", str(repo / "checkpoints" / run["name"]),
        "--des", "HW2",
        "--num_workers", "2",
        "--gpu_type", device,
        "--gpu", "0",
        "--itr", "1",
    ]
    return cmd


def checkpoint_params(path: str) -> int:
    try:
        try:
            sd = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            sd = torch.load(path, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        return int(sum(v.numel() for v in sd.values() if torch.is_tensor(v)))
    except Exception as exc:
        print(f"  params error: {exc}")
        return -1


def parse_metrics(text: str):
    mses = re.findall(r"CMSE:\s*([0-9.]+)", text)
    maes = re.findall(r"CMAE:\s*([0-9.]+)", text)
    if not mses or not maes:
        return float("nan"), float("nan")
    return float(mses[-1]), float(maes[-1])


def parse_params(text: str):
    m = re.findall(r"TRAINABLE_PARAMS\s+(\d+)", text)
    return int(m[-1]) if m else -1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=str, default=".")
    parser.add_argument("--out", type=str, default="results")
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    out = repo / args.out
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (repo / "checkpoints").mkdir(exist_ok=True)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"repo={repo} device={device}")

    selected = set(args.only.split(",")) if args.only else None
    rows = []
    for run in RUNS:
        if selected and run["name"] not in selected:
            continue
        cfg = dict(BASE)
        cfg.update({k: v for k, v in run.items() if k not in ("name", "model")})
        if args.epochs:
            cfg["train_epochs"] = args.epochs
        cfg["name"] = run["name"]
        cfg["model"] = run["model"]
        cmd = build_command(repo, run, cfg, device)
        log_path = out / "logs" / f"{run['name']}.log"
        print(f"\n=== {run['name']} ({run['model']}) ===")
        print(" ".join(cmd))
        if args.dry_run:
            continue
        t0 = time.perf_counter()
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=repo, stdout=log,
                                  stderr=subprocess.STDOUT, text=True)
        wall = time.perf_counter() - t0
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        cmse, cmae = parse_metrics(text)
        params = parse_params(text)
        if params < 0:
            ckpts = glob.glob(str(repo / "checkpoints" / run["name"] / "*" / "checkpoint.pth"))
            ckpt = max(ckpts, key=os.path.getmtime) if ckpts else ""
            params = checkpoint_params(ckpt) if ckpt else -1
        else:
            ckpts = glob.glob(str(repo / "checkpoints" / run["name"] / "*" / "checkpoint.pth"))
            ckpt = max(ckpts, key=os.path.getmtime) if ckpts else ""
        row = {
            "name": run["name"],
            "model": run["model"],
            "cmse": cmse,
            "cmae": cmae,
            "params": params,
            "total_runtime_s": wall,
            "returncode": proc.returncode,
            "checkpoint": str(Path(ckpt).relative_to(repo)) if ckpt else "",
            "log": str(log_path.relative_to(repo)),
            "config_json": json.dumps(cfg, ensure_ascii=False),
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
        print(f"  rc={proc.returncode} CMSE={cmse:.6f} CMAE={cmae:.6f} "
              f"params={params:,} runtime={wall:.1f}s")
    print(f"\nwrote {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
