"""Train the AWR Transformer, measure ranks, and evaluate SVD compression."""

import json
import platform
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from analysis import (EPSILONS, attention_map_example, attention_map_tables,
                      attention_weight_tables, collect_states, global_spectra,
                      rank_table)
from data import (SEED, apply_normalization, dataset_summary, load_awr,
                  normalize_stats, split_train_val)
from models import (PatchTransformer, attention_parameter_count,
                    compress_attention, count_trainable, model_size_bytes)

SEEDS = (42, 43, 44)
RANK_SWEEP = (4, 8, 12, 16, 24, 32, 40, 48)
SCHEDULES = {
    "uniform_16": [16, 16, 16],
    "flow_8_16_24": [8, 16, 24],
    "reverse_24_16_8": [24, 16, 8],
    "uniform_8": [8, 8, 8],
    "flow_4_8_12": [4, 8, 12],
}
MODEL_CONFIG = dict(
    n_channels=9, seq_len=144, patch_len=8, d_model=96,
    nhead=4, num_layers=3, dim_feedforward=192, dropout=0.1,
)
TRAIN_CONFIG = dict(
    max_epochs=40, patience=8, batch_size=32,
    lr=1e-3, weight_decay=1e-4,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                       torch.as_tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def _run_epoch(model, loader, criterion, optimizer, device, train):
    model.train(train)
    total_loss, total_n = 0.0, 0
    preds, labels = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            logits = model(xb)
            loss = criterion(logits, yb)
        if train:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * len(yb)
        total_n += len(yb)
        preds.append(logits.detach().argmax(1).cpu().numpy())
        labels.append(yb.detach().cpu().numpy())
    return (total_loss / max(total_n, 1),
            np.concatenate(preds), np.concatenate(labels))


def evaluate_model(model, X, y, device, batch_size=64):
    model.eval()
    loader = _loader(X, y, batch_size, False)
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            preds.append(logits.argmax(1).cpu().numpy())
            labels.append(yb.numpy())
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "preds": preds,
        "labels": labels,
    }


def predict_logits(model, X, device, batch_size=64):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[start:start + batch_size],
                                 dtype=torch.float32, device=device)
            out.append(model(xb).cpu())
    return torch.cat(out, dim=0).numpy()


def measure_inference_ms(model, X, device, batch_size=64, repeats=5):
    model.eval()
    loader = _loader(X, np.zeros(len(X), dtype=np.int64),
                     batch_size, False)
    with torch.no_grad():
        for xb, _ in loader:
            model(xb.to(device))
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            for xb, _ in loader:
                model(xb.to(device))
            times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times))


def train_model(X_train, y_train, X_val, y_val, device, seed,
                num_classes=25):
    set_seed(seed)
    model = PatchTransformer(num_classes=num_classes, **MODEL_CONFIG).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=TRAIN_CONFIG["lr"],
        weight_decay=TRAIN_CONFIG["weight_decay"])
    train_loader = _loader(X_train, y_train, TRAIN_CONFIG["batch_size"], True)
    val_loader = _loader(X_val, y_val, TRAIN_CONFIG["batch_size"], False)
    history = []
    best_state, best_acc, best_epoch = None, -1.0, 0
    start = time.perf_counter()
    for epoch in range(1, TRAIN_CONFIG["max_epochs"] + 1):
        train_loss, train_pred, train_true = _run_epoch(
            model, train_loader, criterion, optimizer, device, True)
        val_loss, val_pred, val_true = _run_epoch(
            model, val_loader, criterion, optimizer, device, False)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": float((train_pred == train_true).mean()),
            "val_loss": val_loss,
            "val_accuracy": float((val_pred == val_true).mean()),
        }
        history.append(row)
        if row["val_accuracy"] > best_acc + 1e-12:
            best_acc = row["val_accuracy"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= TRAIN_CONFIG["patience"]:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    fit_time = time.perf_counter() - start
    return model, history, {
        "best_epoch": int(best_epoch),
        "best_val_accuracy": float(best_acc),
        "fit_time_s": float(fit_time),
    }


def _params_row(model, base_total, base_attn, base_size):
    total = count_trainable(model)
    attn = attention_parameter_count(model)
    size = model_size_bytes(model)
    return {
        "total_params": total,
        "attention_params": attn,
        "model_size_bytes": size,
        "param_ratio": float(total / base_total),
        "attention_param_ratio": float(attn / base_attn),
        "size_ratio": float(size / base_size),
    }


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False),
                    encoding="utf-8")


def _summary(df, keys, values):
    out = df.groupby(keys, dropna=False)[values].agg(["mean", "std"]).reset_index()
    out.columns = [
        "_".join([str(part) for part in col if str(part) != ""]).strip("_")
        for col in out.columns
    ]
    return out


def run_all(root=".", device="cpu", seeds=SEEDS):
    root = Path(root)
    results_dir = root / "results"
    figures_dir = results_dir / "figures"
    checkpoint_dir = root / "checkpoints"
    for path in (results_dir, figures_dir, checkpoint_dir):
        path.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(message):
        print(message)
        log_lines.append(str(message))

    data = load_awr()
    tr_idx, va_idx = split_train_val(data["y_train"])
    X_all, y_all = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    summary = dataset_summary(data, tr_idx, va_idx)
    _write_json(results_dir / "dataset.json", summary)
    log(f"dataset: {summary}")

    baseline_rows, history_rows, layer_rank_rows, spectra_rows = [], [], [], []
    weight_rank_rows, weight_spectra_rows = [], []
    map_rank_rows, map_spectra_rows, example_rows = [], [], []
    compression_rows, rank_sweep_rows, test_prediction_rows = [], [], []

    for seed in seeds:
        log(f"\n===== seed {seed} =====")
        mean, std = normalize_stats(X_all[tr_idx])
        X_train = apply_normalization(X_all[tr_idx], mean, std)
        X_val = apply_normalization(X_all[va_idx], mean, std)
        X_test_n = apply_normalization(X_test, mean, std)

        model, history, info = train_model(
            X_train, y_all[tr_idx], X_val, y_all[va_idx], device, seed,
            num_classes=data["n_classes"])
        val_metrics = evaluate_model(model, X_val, y_all[va_idx], device)
        test_metrics = evaluate_model(model, X_test_n, y_test, device)
        inference_ms = measure_inference_ms(model, X_test_n, device)
        base_total = count_trainable(model)
        base_attn = attention_parameter_count(model)
        base_size = model_size_bytes(model)
        baseline_rows.append({
            "seed": int(seed),
            "best_epoch": info["best_epoch"],
            "fit_time_s": info["fit_time_s"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "test_accuracy": test_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "total_params": base_total,
            "attention_params": base_attn,
            "model_size_bytes": base_size,
            "inference_ms": inference_ms,
        })
        for row in history:
            history_rows.append({"seed": int(seed), **row})
        torch.save({
            "state_dict": model.state_dict(),
            "config": MODEL_CONFIG,
            "seed": int(seed),
            "best_epoch": info["best_epoch"],
            "val_accuracy": val_metrics["accuracy"],
            "test_accuracy": test_metrics["accuracy"],
        }, checkpoint_dir / f"seed{seed}.pt")
        log(f"baseline val={val_metrics['accuracy']:.4f} "
            f"test={test_metrics['accuracy']:.4f} "
            f"params={base_total:,} fit={info['fit_time_s']:.1f}s "
            f"inference={inference_ms:.2f}ms")

        states, attn_maps = collect_states(
            model, X_test_n, device, return_attn=True)
        n_layers = len(model.encoder.layers)
        layer_rank_rows.extend(rank_table(states, seed, n_layers))
        spectra_rows.extend(global_spectra(states, seed, n_layers))
        wr, ws = attention_weight_tables(model, seed)
        weight_rank_rows.extend(wr)
        weight_spectra_rows.extend(ws)
        mr, ms = attention_map_tables(attn_maps, seed)
        map_rank_rows.extend(mr)
        map_spectra_rows.extend(ms)
        if seed == seeds[0]:
            ex, _ = attention_map_example(attn_maps, layer=0, matrix_index=0)
            for row in ex:
                example_rows.append({"seed": int(seed), **row})

        if seed == seeds[0]:
            full_ranks = [MODEL_CONFIG["d_model"]] * n_layers
            full_model = compress_attention(model, full_ranks)
            logits_original = predict_logits(model, X_test_n, device)
            logits_full = predict_logits(full_model, X_test_n, device)
            max_abs_diff = float(np.abs(logits_original - logits_full).max())
            sanity = {
                "seed": int(seed),
                "full_rank": int(MODEL_CONFIG["d_model"]),
                "max_abs_logit_diff": max_abs_diff,
                "tolerance": 1e-4,
                "passed": bool(max_abs_diff <= 1e-4),
            }
            _write_json(results_dir / "compression_sanity.json", sanity)
            if max_abs_diff > 1e-4:
                raise AssertionError(
                    f"low-rank attention does not reproduce the model: "
                    f"max_abs_diff={max_abs_diff:.3e}")

        original_row = {
            "seed": int(seed), "schedule": "original", "ranks": "none",
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "test_accuracy": test_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "inference_ms": inference_ms,
            **_params_row(model, base_total, base_attn, base_size),
        }
        compression_rows.append(original_row)

        rank_predictions = {}
        for rank in RANK_SWEEP:
            compressed = compress_attention(model, [int(rank)] * n_layers)
            val_c = evaluate_model(compressed, X_val, y_all[va_idx], device)
            test_c = evaluate_model(compressed, X_test_n, y_test, device)
            inf_c = measure_inference_ms(compressed, X_test_n, device)
            row = {
                "seed": int(seed),
                "uniform_rank": int(rank),
                "val_accuracy": val_c["accuracy"],
                "val_macro_f1": val_c["macro_f1"],
                "test_accuracy": test_c["accuracy"],
                "test_macro_f1": test_c["macro_f1"],
                "inference_ms": inf_c,
                **_params_row(compressed, base_total, base_attn, base_size),
            }
            rank_sweep_rows.append(row)
            rank_predictions[int(rank)] = test_c["preds"]
            log(f"  uniform rank {rank:2d}: val={val_c['accuracy']:.4f} "
                f"test={test_c['accuracy']:.4f} "
                f"params={row['total_params']:,} "
                f"attn={row['attention_params']:,}")

        schedule_predictions = {"original": test_metrics["preds"]}
        for name, ranks in SCHEDULES.items():
            compressed = compress_attention(model, ranks)
            val_c = evaluate_model(compressed, X_val, y_all[va_idx], device)
            test_c = evaluate_model(compressed, X_test_n, y_test, device)
            inf_c = measure_inference_ms(compressed, X_test_n, device)
            row = {
                "seed": int(seed),
                "schedule": name,
                "ranks": str(list(ranks)),
                "val_accuracy": val_c["accuracy"],
                "val_macro_f1": val_c["macro_f1"],
                "test_accuracy": test_c["accuracy"],
                "test_macro_f1": test_c["macro_f1"],
                "inference_ms": inf_c,
                **_params_row(compressed, base_total, base_attn, base_size),
            }
            compression_rows.append(row)
            schedule_predictions[name] = test_c["preds"]
            log(f"  {name}: val={val_c['accuracy']:.4f} "
                f"test={test_c['accuracy']:.4f} "
                f"params={row['total_params']:,} "
                f"attn={row['attention_params']:,}")

        for i in range(len(y_test)):
            test_prediction_rows.append({
                "seed": int(seed),
                "index": int(i),
                "y_true": int(y_test[i]),
                "original_pred": int(test_metrics["preds"][i]),
                "uniform_16_pred": int(schedule_predictions["uniform_16"][i]),
                "flow_8_16_24_pred": int(
                    schedule_predictions["flow_8_16_24"][i]),
                "uniform_8_pred": int(schedule_predictions["uniform_8"][i]),
            })

    baseline = pd.DataFrame(baseline_rows)
    history = pd.DataFrame(history_rows)
    layer_ranks = pd.DataFrame(layer_rank_rows)
    spectra = pd.DataFrame(spectra_rows)
    weight_ranks = pd.DataFrame(weight_rank_rows)
    weight_spectra = pd.DataFrame(weight_spectra_rows)
    map_ranks = pd.DataFrame(map_rank_rows)
    map_spectra = pd.DataFrame(map_spectra_rows)
    example = pd.DataFrame(example_rows)
    compression = pd.DataFrame(compression_rows)
    rank_sweep = pd.DataFrame(rank_sweep_rows)

    baseline.to_csv(results_dir / "baseline_runs.csv", index=False)
    history.to_csv(results_dir / "history.csv", index=False)
    layer_ranks.to_csv(results_dir / "layer_ranks.csv", index=False)
    spectra.to_csv(results_dir / "layer_spectra.csv", index=False)
    weight_ranks.to_csv(results_dir / "attention_weight_ranks.csv", index=False)
    weight_spectra.to_csv(results_dir / "attention_weight_spectra.csv", index=False)
    map_ranks.to_csv(results_dir / "attention_map_ranks.csv", index=False)
    map_spectra.to_csv(results_dir / "attention_map_spectra.csv", index=False)
    example.to_csv(results_dir / "attention_map_example.csv", index=False)
    compression.to_csv(results_dir / "compression_runs.csv", index=False)
    rank_sweep.to_csv(results_dir / "rank_sweep.csv", index=False)

    baseline_summary = baseline[
        ["val_accuracy", "test_accuracy", "test_macro_f1", "total_params",
         "fit_time_s", "inference_ms"]
    ].agg(["mean", "std"]).T.reset_index()
    baseline_summary.columns = ["metric", "mean", "std"]
    compression_summary = _summary(
        compression, ["schedule", "ranks"],
        ["val_accuracy", "test_accuracy", "test_macro_f1", "total_params",
         "attention_params", "model_size_bytes", "param_ratio",
         "attention_param_ratio", "size_ratio", "inference_ms"])
    rank_sweep_summary = _summary(
        rank_sweep, ["uniform_rank"],
        ["val_accuracy", "test_accuracy", "test_macro_f1", "total_params",
         "attention_params", "param_ratio", "attention_param_ratio",
         "size_ratio", "inference_ms"])
    layer_rank_summary = _summary(
        layer_ranks, ["state", "layer", "kind", "epsilon"],
        ["global_rank", "per_sample_rank_mean", "per_sample_rank_std"])
    layer_spectra_summary = _summary(
        spectra, ["state", "layer", "kind", "index"], ["normalized_sv"])
    weight_rank_summary = _summary(
        weight_ranks, ["layer", "matrix", "epsilon"], ["rank"])
    weight_spectra_summary = _summary(
        weight_spectra, ["layer", "matrix", "index"], ["normalized_sv"])
    map_rank_summary = _summary(
        map_ranks, ["layer", "epsilon"], ["rank_mean", "rank_std"])
    map_spectra_summary = _summary(
        map_spectra, ["layer", "index"],
        ["normalized_sv_mean", "normalized_sv_std"])

    baseline_summary.to_csv(results_dir / "baseline_summary.csv", index=False)
    compression_summary.to_csv(results_dir / "compression_summary.csv", index=False)
    rank_sweep_summary.to_csv(results_dir / "rank_sweep_summary.csv", index=False)
    layer_rank_summary.to_csv(results_dir / "layer_rank_summary.csv", index=False)
    layer_spectra_summary.to_csv(results_dir / "layer_spectra_summary.csv", index=False)
    weight_rank_summary.to_csv(results_dir / "attention_weight_rank_summary.csv", index=False)
    weight_spectra_summary.to_csv(results_dir / "attention_weight_spectra_summary.csv", index=False)
    map_rank_summary.to_csv(results_dir / "attention_map_rank_summary.csv", index=False)
    map_spectra_summary.to_csv(results_dir / "attention_map_spectra_summary.csv", index=False)

    pred_df = pd.DataFrame(test_prediction_rows)
    pred_df.to_csv(results_dir / "test_predictions.csv", index=False)

    run_config = {
        "project": "HW4 — rank structure and low-rank compression of a time-series Transformer",
        "data": summary,
        "model": MODEL_CONFIG,
        "training": {**TRAIN_CONFIG, "seeds": list(seeds),
                     "split": "stratified 80/20 from official train",
                     "split_seed": 2026, "selection": "validation only"},
        "rank": {"epsilons": list(EPSILONS),
                 "definition": "count(s_j/s_1 > epsilon)"},
        "compression": {
            "target": "Q/K/V and output projections in every attention block",
            "rank_sweep": list(RANK_SWEEP),
            "schedules": SCHEDULES,
            "note": "post-hoc truncated SVD; no fine-tuning",
        },
        "environment": {
            "device": str(device),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    _write_json(results_dir / "run_config.json", run_config)
    with open(results_dir / "environment.txt", "w", encoding="utf-8") as f:
        f.write(platform.platform() + "\n")
        f.write(f"python={platform.python_version()}\n")
        f.write(f"torch={torch.__version__}\n")
        f.write(f"cuda_available={torch.cuda.is_available()}\n")
        f.write(f"device={device}\n")
        f.write(f"sklearn={sklearn.__version__}\n")
        f.write(f"numpy={np.__version__}\n")
        f.write(f"pandas={pd.__version__}\n")
    (results_dir / "run.log").write_text("\n".join(log_lines) + "\n",
                                         encoding="utf-8")
    log("\nwrote results to " + str(results_dir))
    return {
        "baseline": baseline,
        "baseline_summary": baseline_summary,
        "compression": compression,
        "compression_summary": compression_summary,
        "rank_sweep": rank_sweep,
        "rank_sweep_summary": rank_sweep_summary,
        "layer_ranks": layer_ranks,
        "layer_rank_summary": layer_rank_summary,
        "spectra": spectra,
        "spectra_summary": layer_spectra_summary,
        "weight_ranks": weight_ranks,
        "weight_rank_summary": weight_rank_summary,
        "weight_spectra": weight_spectra,
        "weight_spectra_summary": weight_spectra_summary,
        "map_ranks": map_ranks,
        "map_rank_summary": map_rank_summary,
        "map_spectra": map_spectra,
        "map_spectra_summary": map_spectra_summary,
        "example": example,
        "history": history,
        "data": data,
        "dataset_summary": summary,
    }
