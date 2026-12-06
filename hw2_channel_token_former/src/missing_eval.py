"""Block-missing evaluation on the original 15-minute ETT1-practical grid."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def load_model(repo: Path, name: str, cfg: dict, device: str):
    sys.path.insert(0, str(repo))
    if name == "ChannelTokenFormer":
        from models.ChannelTokenFormer import Model
    elif name == "ChannelTokenFormer_missing":
        from models.ChannelTokenFormer_missing import Model
    elif name == "PatchTST":
        from models.PatchTST import Model
    else:
        raise ValueError(f"missing eval supports CTF/PatchTST, got {name}")
    cfg = dict(cfg)
    cfg.setdefault("task_name", "long_term_forecast")
    cfg.setdefault("activation", "gelu")
    cfg.setdefault("output_attention", False)
    cfg.setdefault("embed", "timeF")
    cfg.setdefault("keep_prob", 1.0)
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


def block_mask(b, l, c, rate, device, block=16):
    if rate <= 0:
        return torch.ones(b, l, c, dtype=torch.bool, device=device)
    mask = torch.ones(b, l, c, dtype=torch.bool, device=device)
    n_blocks = max(1, int(round(rate * l / block)))
    n_blocks = min(n_blocks, (l - 16) // block)
    for i in range(b):
        for v in range(c):
            starts = torch.randperm((l - 16) // block, device=device)[:n_blocks] * block
            for s in starts.tolist():
                mask[i, s:s + block, v] = False
    mask[:, -16:, :] = True
    return mask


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
    sys.path.insert(0, str(repo))
    from data_provider.data_loader import Dataset_ETT_minute
    from utils.metrics_practical import metric

    runs = pd.read_csv(repo / args.runs)
    runs = runs[runs.name.isin(["ctf_full", "ctf_missing", "patchtst"])]
    runs = runs[runs.checkpoint.notna() & (runs.checkpoint.astype(str) != "")]
    if len(runs) == 0:
        raise SystemExit("no trained checkpoints in runs.csv")
    cfg0 = json.loads(runs.iloc[0].config_json)
    seq_len, label_len, pred_len = cfg0["seq_len"], cfg0["label_len"], cfg0["pred_len"]
    dargs = SimpleNamespace(root_path=str(repo / "dataset"),
                            data_path="ETT1_forward_fill.csv",
                            seq_len=seq_len, label_len=label_len, pred_len=pred_len,
                            features="M", target="OT", timeenc=1, freq="t")
    ds = Dataset_ETT_minute(dargs, root_path=str(repo / "dataset"),
                            flag="test", size=[seq_len, label_len, pred_len],
                            features="M", target="OT", data_path="ETT1_forward_fill.csv",
                            timeenc=1, freq="t")
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    print("test", len(ds), "windows")
    rates = [float(x) for x in args.rates.split(",")]
    rows = []
    max_factor = int(max(cfg0["sampling_periods"]) / min(cfg0["sampling_periods"]))
    for _, r in runs.iterrows():
        name_key, model_key = str(r["name"]), str(r["model"])
        cfg = json.loads(r.config_json)
        model, cfg = load_model(repo, model_key, cfg, device)
        model = load_checkpoint(model, str(repo / r["checkpoint"]), device)
        for rate in rates:
            preds, trues = [], []
            torch.manual_seed(2021)
            with torch.no_grad():
                for bx, by, bxm, bym in loader:
                    idx = list(range(0, bx.shape[0], max_factor))
                    bx, by, bxm, bym = bx[idx], by[idx], bxm[idx], bym[idx]
                    bx = bx.float().to(device)
                    by = by.float().to(device)
                    bxm = bxm.float().to(device)
                    bym = bym.float().to(device)
                    observed = block_mask(bx.shape[0], bx.shape[1], bx.shape[2],
                                          rate, device).to(device)
                    bx_in = bx * observed.float()
                    dec = torch.zeros_like(by[:, -pred_len:, :]).float()
                    dec = torch.cat([by[:, :label_len, :], dec], dim=1).to(device)
                    if model_key == "ChannelTokenFormer_missing":
                        out = model(bx_in, bxm, dec, bym, observed)
                    else:
                        out = model(bx_in, bxm, dec, bym)
                    out = out[:, -pred_len:, :]
                    preds.append(out.detach().cpu().numpy())
                    trues.append(by[:, -pred_len:, :].detach().cpu().numpy())
            preds = np.concatenate(preds, axis=0)
            trues = np.concatenate(trues, axis=0)
            cmae, cmse = metric(preds, trues, cfg["sampling_periods"],
                                model_name=model_key, features="M")
            rows.append({"model": name_key, "rate": rate, "mse": cmse,
                         "mae": cmae, "block": 16})
            print(f"{name_key:12s} rate={rate:.1f} CMSE={cmse:.6f} CMAE={cmae:.6f}")
    pd.DataFrame(rows).to_csv(repo / args.out, index=False)
    print("wrote", repo / args.out)


if __name__ == "__main__":
    main()
