"""Training, evaluation, latency benchmarking and structural reparameterization."""

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, confusion_matrix)

from edgemtsc_models import build_model, count_parameters

BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4


class ArrayDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loaders(d, batch_size=BATCH_SIZE, seed=42):
    g = torch.Generator()
    g.manual_seed(seed + 1)
    return {
        "train": DataLoader(ArrayDataset(d["X_tr"], d["y_tr"]),
                            batch_size=batch_size, shuffle=True, generator=g,
                            num_workers=0, pin_memory=True),
        "val": DataLoader(ArrayDataset(d["X_va"], d["y_va"]),
                          batch_size=batch_size, shuffle=False,
                          num_workers=0, pin_memory=True),
        "test": DataLoader(ArrayDataset(d["X_te"], d["y_te"]),
                           batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=True),
    }


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    losses, probs, targets = [], [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        losses.append(criterion(logits, yb).item())
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        targets.append(yb.cpu().numpy())
    probs = np.concatenate(probs, axis=0)
    targets = np.concatenate(targets, axis=0)
    preds = probs.argmax(axis=1)
    return {
        "loss": float(np.mean(losses)),
        "acc": float(accuracy_score(targets, preds)),
        "bacc": float(balanced_accuracy_score(targets, preds)),
        "f1_macro": float(f1_score(targets, preds, average="macro",
                                   zero_division=0)),
        "f1_micro": float(f1_score(targets, preds, average="micro",
                                   zero_division=0)),
        "probs": probs,
        "targets": targets,
        "preds": preds,
    }


def train_model(name, model, loaders, device, lr, epochs, seed, corpus,
                pred_dir=None, tag="final", save_preds=True,
                store_state=False, verbose=False):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=WEIGHT_DECAY)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    n_params = count_parameters(model)
    best_val_acc = -1.0
    best_epoch = -1
    best_state = None
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in loaders["train"]:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        val = evaluate(model, loaders["val"], device, criterion)
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val["loss"],
            "val_acc": val["acc"],
        })
        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == epochs):
            print(f"    epoch {epoch:3d}/{epochs} | "
                  f"val_acc={val['acc']:.4f} | val_loss={val['loss']:.4f}",
                  flush=True)

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.to(device)
    val = evaluate(model, loaders["val"], device, criterion)
    test = evaluate(model, loaders["test"], device, criterion)

    if save_preds and pred_dir is not None:
        pred_dir = str(pred_dir)
        np.savez_compressed(
            f"{pred_dir}/{corpus}_{name}_{seed}.npz",
            probs=test["probs"], targets=test["targets"])

    peak_mem = (torch.cuda.max_memory_allocated(device) / 1024 ** 3
                if torch.cuda.is_available() else None)

    result = {
        "corpus": corpus,
        "model": name,
        "seed": seed,
        "lr": lr,
        "epochs": epochs,
        "n_params": n_params,
        "param_size_mb": n_params * 4 / 1024 ** 2,
        "best_epoch": best_epoch,
        "val_acc": val["acc"],
        "val_loss": val["loss"],
        "test_acc": test["acc"],
        "test_bacc": test["bacc"],
        "test_f1_macro": test["f1_macro"],
        "test_f1_micro": test["f1_micro"],
        "train_time_s": train_time,
        "epoch_time_ms": 1000.0 * train_time / epochs,
        "peak_gpu_mem_gb": peak_mem,
        "history": history,
        "best_state": best_state if store_state else None,
        "test_probs": test["probs"],
        "test_targets": test["targets"],
    }
    return result


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_latency(model, in_channels, seq_len, device,
                      batch_sizes=(1, 16, 64), n_warmup=10, n_reps=50):
    model.eval()
    results = {}
    for bs in batch_sizes:
        x = torch.randn(bs, in_channels, seq_len, device=device)
        with torch.no_grad():
            for _ in range(n_warmup):
                model(x)
            _sync(device)
            if device.type == "cuda":
                times = []
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                for _ in range(n_reps):
                    start.record()
                    model(x)
                    end.record()
                    torch.cuda.synchronize()
                    times.append(start.elapsed_time(end))
            else:
                times = []
                for _ in range(n_reps):
                    t0 = time.perf_counter()
                    model(x)
                    times.append((time.perf_counter() - t0) * 1000.0)
        results[bs] = float(np.median(times))
    return results


def benchmark_latency_cpu(model, in_channels, seq_len,
                          batch_sizes=(1, 16), n_warmup=3, n_reps=20):
    cpu_model = copy.deepcopy(model).to("cpu").eval()
    return benchmark_latency(cpu_model, in_channels, seq_len,
                             torch.device("cpu"), batch_sizes=batch_sizes,
                             n_warmup=n_warmup, n_reps=n_reps)


def analyse_srp(name, state_dict, corpus, d, device, loaders, lr,
                pred_dir=None, n_batches=64):
    """Compare the training-time model with its reparameterized version."""
    model = build_model(name, d["C"], d["L"], d["num_classes"])
    model.load_state_dict(state_dict)
    model.to(device).eval()
    criterion = nn.CrossEntropyLoss()

    x_sample = torch.from_numpy(d["X_te"][:n_batches]).float().to(device)
    with torch.no_grad():
        out_before = model(x_sample).cpu()

    params_before = count_parameters(model)
    dev_tag = "gpu" if device.type == "cuda" else "cpu"
    dev_before = benchmark_latency(model, d["C"], d["L"], device,
                                   batch_sizes=(1, 64))
    if device.type == "cuda":
        cpu_before = benchmark_latency_cpu(model, d["C"], d["L"],
                                           batch_sizes=(1, 64))
    else:
        cpu_before = dev_before

    merged = copy.deepcopy(model)
    merged.merge(device)
    merged.eval()
    with torch.no_grad():
        out_after = merged(x_sample).cpu()
    max_diff = float((out_before - out_after).abs().max().item())

    params_after = count_parameters(merged)
    dev_after = benchmark_latency(merged, d["C"], d["L"], device,
                                  batch_sizes=(1, 64))
    if device.type == "cuda":
        cpu_after = benchmark_latency_cpu(merged, d["C"], d["L"],
                                          batch_sizes=(1, 64))
    else:
        cpu_after = dev_after
    test_after = evaluate(merged, loaders["test"], device, criterion)
    test_before = evaluate(model, loaders["test"], device, criterion)

    return {
        "corpus": corpus,
        "model": name,
        "train_params": params_before,
        "merged_params": params_after,
        "param_reduction_pct": 100.0 * (1.0 - params_after / params_before),
        "lat_device": dev_tag,
        "lat_bs1_before_ms": dev_before[1],
        "lat_bs1_after_ms": dev_after[1],
        "lat_bs64_before_ms": dev_before[64],
        "lat_bs64_after_ms": dev_after[64],
        "cpu_bs1_before_ms": cpu_before[1],
        "cpu_bs1_after_ms": cpu_after[1],
        "cpu_bs64_before_ms": cpu_before[64],
        "cpu_bs64_after_ms": cpu_after[64],
        "max_abs_output_diff": max_diff,
        "test_acc_before": test_before["acc"],
        "test_acc_after": test_after["acc"],
    }


def confusion_data(corpus, seed, pred_dir):
    path = f"{pred_dir}/{corpus}_EdgeMTSC-K13_{seed}.npz"
    data = np.load(path)
    probs, targets = data["probs"], data["targets"]
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(targets, preds)
    cm_norm = cm.astype(np.float64) / np.clip(cm.sum(axis=1, keepdims=True),
                                              1, None)
    return cm, cm_norm
