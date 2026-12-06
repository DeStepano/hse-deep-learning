"""Evaluate trained CTF/PatchTST checkpoints under synthetic missingness."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


def load_model(repo: Path, name: str, cfg: dict, device: str):
    sys.path.insert(0, str(repo))
    if name.startswith("ChannelTokenFormer"):
        from models.ChannelTokenFormer import Model
    elif name == "PatchTST":
        from models.PatchTST import Model
    else:
        raise ValueError(f"missing eval supports CTF/PatchTST, got {name}")
    cfg = dict(cfg)
    cfg.setdefault("task_name", "long_term_forecast")
    cfg.setdefault("activation", "gelu")
    cfg.setdefault("output_attention", False)
    cfg.setdefault("embed", "timeF")
    model = Model(SimpleNamespace(**cfg)).float().to(device)
    return model, cfg


def load_checkpoint(model, path: str, device: str):
    try:
        sd = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        sd = torch.load(path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd)
    model.eval()
    return model


def make_windows(vals, seq_len, pred_len, start, stride=4):
    x, y = [], []
    for i in range(start, len(vals) - seq_len - pred_len + 1, stride):
        x.append(vals[i:i + seq_len])
        y.append(vals[i + seq_len:i + seq_len + pred_len])
    return np.stack(x).astype(np.float32), np.stack(y).astype(np.float32)


def evaluate(model, name, cfg, X, Y, rate, device, batch=64):
    periods = [float(p) for p in cfg["sampling_periods"]]
    min_p = min(periods)
    losses, abs_losses, total = 0.0, 0.0, 0
    torch.manual_seed(2021)
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        yb = torch.from_numpy(Y[i:i + batch]).to(device)
        if rate > 0:
            mask = torch.rand(xb.shape, device=device) > rate
            mask[:, -16:, :] = True
            xb = xb * mask.float()
        b, l, c = xb.shape
        x_mark = torch.zeros(b, l, 4, device=device)
        dec = torch.zeros(b, cfg["label_len"] + cfg["pred_len"], c, device=device)
        dec_mark = torch.zeros(b, cfg["label_len"] + cfg["pred_len"], 4, device=device)
        with torch.no_grad():
            out = model(xb, x_mark, dec, dec_mark)
        out = out[:, -cfg["pred_len"]:, :]
        for v in range(c):
            factor = max(1, int(periods[v] / min_p))
            if name.startswith("ChannelTokenFormer"):
                pv = out[:, :cfg["pred_len"] // factor, v]
            else:
                pv = out[:, ::factor, v]
            tv = yb[:, ::factor, v][:, :pv.shape[1]]
            losses += float(((pv - tv) ** 2).sum().item())
            abs_losses += float((pv - tv).abs().sum().item())
            total += pv.numel()
    return losses / max(total, 1), abs_losses / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=str, default=".")
    parser.add_argument("--runs", type=str, default="results/runs.csv")
    parser.add_argument("--out", type=str, default="results/missing.csv")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--rates", type=str, default="0,0.1,0.3,0.5")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = pd.read_csv(repo / args.runs)
    runs = runs[runs.name.isin(["ctf_full", "patchtst"])]
    runs = runs[runs.checkpoint.notna() & (runs.checkpoint.astype(str) != "")]
    if len(runs) == 0:
        raise SystemExit("no trained ctf_full/patchtst checkpoints in runs.csv")

    df = pd.read_csv(repo / "dataset" / "ETTh1.csv")
    vals = df.iloc[:, 1:].values.astype(np.float64)
    n_train = 12 * 30 * 24
    test_start = 12 * 30 * 24 + 4 * 30 * 24
    scaler = StandardScaler().fit(vals[:n_train])
    vals = scaler.transform(vals).astype(np.float32)
    cfg0 = json.loads(runs.iloc[0].config_json)
    X, Y = make_windows(vals, cfg0["seq_len"], cfg0["pred_len"],
                        test_start - cfg0["seq_len"], stride=4)
    print("test windows", X.shape, Y.shape)
    rates = [float(x) for x in args.rates.split(",")]
    rows = []
    for _, r in runs.iterrows():
        name_key = str(r["name"])
        model_key = str(r["model"])
        cfg = json.loads(r.config_json)
        model, cfg = load_model(repo, model_key, cfg, device)
        model = load_checkpoint(model, str(repo / r["checkpoint"]), device)
        for rate in rates:
            mse, mae = evaluate(model, model_key, cfg, X, Y, rate, device)
            rows.append({"model": name_key, "rate": rate, "mse": mse, "mae": mae})
            print(f"{name_key:12s} rate={rate:.1f} MSE={mse:.6f} MAE={mae:.6f}")
    pd.DataFrame(rows).to_csv(repo / args.out, index=False)
    print("wrote", repo / args.out)


if __name__ == "__main__":
    main()
