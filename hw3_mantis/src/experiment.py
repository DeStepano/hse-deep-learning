"""Frozen-Mantis feature extraction, linear probes, and Transformer baseline."""

import json
import platform
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import (SEED, apply_normalization, load_awr, make_folds,
                  normalize_stats, resize_series)
from models import PatchTransformer, count_trainable


def set_seed(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def classification_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def _loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                       torch.as_tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def _run_epoch(model, loader, criterion, optimizer, device, train):
    model.train(train)
    total_loss, total_n, preds, labels = 0.0, 0, [], []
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
    return total_loss / max(total_n, 1), np.concatenate(preds), np.concatenate(labels)


def predict_logits(model, X, batch_size=64, device="cpu"):
    model.eval()
    loader = _loader(X, np.zeros(len(X), dtype=np.int64), batch_size, False)
    out = []
    with torch.no_grad():
        for xb, _ in loader:
            out.append(model(xb.to(device)).cpu())
    logits = torch.cat(out, dim=0)
    return logits, torch.softmax(logits, dim=1).numpy()


def train_baseline(X_train, y_train, X_val=None, y_val=None,
                   epochs=None, patience=40, batch_size=32,
                   lr=1e-3, weight_decay=1e-4, device="cpu",
                   num_classes=25, seed=SEED):
    set_seed(seed)
    model = PatchTransformer(
        n_channels=X_train.shape[1], seq_len=X_train.shape[2],
        num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay)
    train_loader = _loader(X_train, y_train, batch_size, True)
    val_loader = _loader(X_val, y_val, batch_size, False) if X_val is not None else None

    max_epochs = int(epochs) if epochs is not None else 300
    best_state, best_acc, best_epoch = None, -1.0, 0
    history = []
    start = time.time()
    for epoch in range(1, max_epochs + 1):
        train_loss, train_pred, train_true = _run_epoch(
            model, train_loader, criterion, optimizer, device, True)
        row = {"epoch": epoch, "train_loss": train_loss,
               "train_acc": float((train_pred == train_true).mean())}
        if val_loader is not None:
            val_loss, val_pred, val_true = _run_epoch(
                model, val_loader, criterion, optimizer, device, False)
            row.update({"val_loss": val_loss,
                        "val_acc": float((val_pred == val_true).mean())})
            if row["val_acc"] > best_acc + 1e-12:
                best_acc, best_epoch = row["val_acc"], epoch
                best_state = deepcopy(model.state_dict())
            if epoch - best_epoch >= patience:
                history.append(row)
                break
        history.append(row)

    if best_state is not None:
        model.load_state_dict(best_state)
    train_time = time.time() - start
    return model, history, {
        "best_epoch": int(best_epoch if best_state is not None else max_epochs),
        "best_val_acc": float(best_acc if best_state is not None else -1.0),
        "train_time_s": float(train_time),
    }


def run_baseline(data, folds, device, results_dir, checkpoint_dir, seed=SEED):
    X_train_all, y_train_all = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    fold_rows, best_epochs, fold_times = [], [], []
    for k, (tr, va) in enumerate(folds):
        mean, std = normalize_stats(X_train_all[tr])
        X_tr = apply_normalization(X_train_all[tr], mean, std)
        X_va = apply_normalization(X_train_all[va], mean, std)
        model, hist, info = train_baseline(
            X_tr, y_train_all[tr], X_va, y_train_all[va],
            device=device, num_classes=data["n_classes"], seed=seed + k)
        _, proba = predict_logits(model, X_va, device=device)
        metrics = classification_metrics(y_train_all[va], proba.argmax(1))
        fold_rows.append({"fold": k, **metrics,
                          "train_time_s": info["train_time_s"],
                          "best_epoch": info["best_epoch"]})
        best_epochs.append(info["best_epoch"])
        fold_times.append(info["train_time_s"])

    mean, std = normalize_stats(X_train_all)
    X_tr = apply_normalization(X_train_all, mean, std)
    X_te = apply_normalization(X_test, mean, std)
    final_epochs = max(5, int(round(np.median(best_epochs))))
    final_model, final_hist, final_info = train_baseline(
        X_tr, y_train_all, epochs=final_epochs, device=device,
        num_classes=data["n_classes"], seed=seed)
    t0 = time.time()
    logits, proba = predict_logits(final_model, X_te, device=device)
    inference_time = time.time() - t0
    test_metrics = classification_metrics(y_test, proba.argmax(1))

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": final_model.state_dict(),
        "config": {"n_channels": data["n_channels"], "seq_len": data["seq_len"],
                   "num_classes": data["n_classes"]},
        "epochs": final_epochs,
    }, Path(checkpoint_dir) / "transformer_baseline.pt")

    return {
        "fold_rows": fold_rows,
        "final_epochs": final_epochs,
        "final_train_time_s": final_info["train_time_s"],
        "cv_train_time_s": float(sum(fold_times)),
        "inference_time_s": inference_time,
        "test_metrics": test_metrics,
        "test_proba": proba,
        "test_true": y_test,
        "params": count_trainable(final_model),
        "history": final_hist,
    }


MANTIS_CHECKPOINT = "paris-noah/MantisV2"
MANTIS_REVISION = "8f6ca35cb54ab14b120618943c6fca5ddf5a76a6"


def load_mantis_encoder(device):
    from mantis.architecture import MantisV2
    net = MantisV2(device=device, return_transf_layer=-1,
                   output_token="combined")
    net = net.from_pretrained(MANTIS_CHECKPOINT, revision=MANTIS_REVISION)
    net.eval()
    return net


def extract_mantis_features(net, X, layers, modes, seq_len, device,
                            batch_size=64):
    """Extract frozen features once for each (layer, token mode)."""
    from mantis.trainer import MantisTrainer
    trainer = MantisTrainer(device=device, network=net)
    Xr = resize_series(X, seq_len)
    features, times = {}, {}
    for layer in layers:
        for mode in modes:
            net.return_transf_layer = int(layer)
            net.output_token = mode
            t0 = time.time()
            Z = trainer.transform(Xr, batch_size=batch_size, three_dim=False)
            features[(int(layer), mode)] = np.asarray(Z, dtype=np.float32)
            times[(int(layer), mode)] = float(time.time() - t0)
    return features, times


def _new_probe():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=5000, solver="lbfgs"))


def run_probe(Z_train, y_train, Z_test, y_test, folds, seed=SEED):
    fold_rows, fit_times = [], []
    for k, (tr, va) in enumerate(folds):
        probe = _new_probe()
        t0 = time.time()
        probe.fit(Z_train[tr], y_train[tr])
        fit_time = time.time() - t0
        pred = probe.predict(Z_train[va])
        fold_rows.append({"fold": k, **classification_metrics(y_train[va], pred),
                          "fit_time_s": fit_time})
        fit_times.append(fit_time)

    probe = _new_probe()
    t0 = time.time()
    probe.fit(Z_train, y_train)
    fit_time = time.time() - t0
    t1 = time.time()
    proba = probe.predict_proba(Z_test)
    inference_time = time.time() - t1
    metrics = classification_metrics(y_test, proba.argmax(1))
    coef = probe[-1].coef_
    params = int(coef.size + probe[-1].intercept_.size)
    return {
        "fold_rows": fold_rows,
        "metrics": metrics,
        "proba": proba,
        "fit_time_s": float(fit_time + sum(fit_times)),
        "final_fit_time_s": float(fit_time),
        "inference_time_s": float(inference_time),
        "params": params,
        "model": probe,
    }


def _summarize_folds(rows):
    out = {}
    for key in ["accuracy", "balanced_accuracy", "macro_f1"]:
        vals = np.array([r[key] for r in rows], dtype=float)
        out[f"cv_{key}_mean"] = float(vals.mean())
        out[f"cv_{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


def select_best(rows):
    # CV only: never use test metrics for selection.
    return max(rows, key=lambda r: (r["cv_accuracy_mean"],
                                    r["cv_macro_f1_mean"],
                                    -r["feature_dim"],
                                    -r.get("layer", 0)))


def run_all(root=".", device=None, seed=SEED):
    root = Path(root)
    results_dir = root / "results"
    figures_dir = results_dir / "figures"
    checkpoint_dir = root / "checkpoints"
    for p in (results_dir, figures_dir, checkpoint_dir):
        p.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)
    data = load_awr()
    folds = make_folds(data["y_train"])
    print("AWR:", data["X_train"].shape, data["X_test"].shape,
          "classes:", data["n_classes"], "device:", device)

    baseline = run_baseline(data, folds, device, results_dir, checkpoint_dir, seed)
    pd.DataFrame(baseline["fold_rows"]).to_csv(
        results_dir / "baseline_cv.csv", index=False)
    baseline_row = {
        "model": "PatchTransformer (scratch)",
        "test_accuracy": baseline["test_metrics"]["accuracy"],
        "test_balanced_accuracy": baseline["test_metrics"]["balanced_accuracy"],
        "test_macro_f1": baseline["test_metrics"]["macro_f1"],
        "params": baseline["params"],
        "fit_time_s": baseline["final_train_time_s"],
        "search_time_s": baseline["cv_train_time_s"] + baseline["final_train_time_s"],
        "inference_time_s": baseline["inference_time_s"],
        "end_to_end_inference_s": baseline["inference_time_s"],
        "total_params": baseline["params"],
        "cv_accuracy_mean": float(np.mean([r["accuracy"] for r in baseline["fold_rows"]])),
        "cv_accuracy_std": float(np.std([r["accuracy"] for r in baseline["fold_rows"]], ddof=1)),
        "final_epochs": baseline["final_epochs"],
    }

    net = load_mantis_encoder(device)
    encoder_params = count_trainable(net)
    layers = list(range(6))
    X_all = np.concatenate([data["X_train"], data["X_test"]], axis=0)
    n_train = len(data["y_train"])

    features, extract_times = extract_mantis_features(
        net, X_all, layers=layers, modes=["combined"], seq_len=512,
        device=device)
    layer_rows, layer_details = [], {}
    for layer in layers:
        Z = features[(layer, "combined")]
        Ztr, Zte = Z[:n_train], Z[n_train:]
        res = run_probe(Ztr, data["y_train"], Zte, data["y_test"],
                        folds, seed=seed)
        row = {
            "layer": layer, "token": "combined",
            "feature_dim": int(Z.shape[1]),
            "params": res["params"],
            **{k: v for k, v in _summarize_folds(res["fold_rows"]).items()},
            "test_accuracy": res["metrics"]["accuracy"],
            "test_balanced_accuracy": res["metrics"]["balanced_accuracy"],
            "test_macro_f1": res["metrics"]["macro_f1"],
            "extract_time_s": extract_times[(layer, "combined")],
            "probe_time_s": res["fit_time_s"],
        }
        layer_rows.append(row)
        layer_details[layer] = res
        print("layer", layer, "CV", round(row["cv_accuracy_mean"], 4),
              "test", round(row["test_accuracy"], 4))

    layer_df = pd.DataFrame(layer_rows)
    layer_df.to_csv(results_dir / "layer_sweep.csv", index=False)
    best_layer_row = select_best(layer_rows)
    best_layer = int(best_layer_row["layer"])
    print("selected layer by CV:", best_layer)

    # Token aggregation ablation at the selected layer.
    token_features, token_times = extract_mantis_features(
        net, X_all, layers=[best_layer], modes=["cls_token", "mean_token"],
        seq_len=512, device=device)
    token_rows = []
    for mode in ["cls_token", "mean_token", "combined"]:
        if mode == "combined":
            Z = features[(best_layer, "combined")]
            ext_t = extract_times[(best_layer, "combined")]
        else:
            Z = token_features[(best_layer, mode)]
            ext_t = token_times[(best_layer, mode)]
        res = run_probe(Z[:n_train], data["y_train"], Z[n_train:],
                        data["y_test"], folds, seed=seed)
        token_rows.append({
            "layer": best_layer, "token": mode,
            "feature_dim": int(Z.shape[1]),
            "params": res["params"],
            **_summarize_folds(res["fold_rows"]),
            "test_accuracy": res["metrics"]["accuracy"],
            "test_balanced_accuracy": res["metrics"]["balanced_accuracy"],
            "test_macro_f1": res["metrics"]["macro_f1"],
            "extract_time_s": ext_t,
            "probe_time_s": res["fit_time_s"],
        })
        print("token", mode, "CV", round(token_rows[-1]["cv_accuracy_mean"], 4),
              "test", round(token_rows[-1]["test_accuracy"], 4))
    token_df = pd.DataFrame(token_rows)
    token_df.to_csv(results_dir / "token_ablation.csv", index=False)
    best_token_row = select_best(token_rows)
    best_token = str(best_token_row["token"])
    print("selected token by CV:", best_token)

    # Temporal-scale ablation at the selected (layer, token) configuration.
    Z512 = features[(best_layer, "combined")] if best_token == "combined" else token_features[(best_layer, best_token)]
    ext_512 = extract_times[(best_layer, "combined")] if best_token == "combined" else token_times[(best_layer, best_token)]
    features_256, times_256 = extract_mantis_features(
        net, X_all, layers=[best_layer], modes=[best_token], seq_len=256,
        device=device)
    Z256 = features_256[(best_layer, best_token)]
    scale_rows = []
    for name, Z, ext_t in [
        ("512", Z512, ext_512),
        ("256", Z256, times_256[(best_layer, best_token)]),
        ("concat(512,256)", np.concatenate([Z512, Z256], axis=1),
         ext_512 + times_256[(best_layer, best_token)]),
    ]:
        res = run_probe(Z[:n_train], data["y_train"], Z[n_train:],
                        data["y_test"], folds, seed=seed)
        scale_rows.append({
            "scale": name, "feature_dim": int(Z.shape[1]),
            "params": res["params"],
            **_summarize_folds(res["fold_rows"]),
            "test_accuracy": res["metrics"]["accuracy"],
            "test_balanced_accuracy": res["metrics"]["balanced_accuracy"],
            "test_macro_f1": res["metrics"]["macro_f1"],
            "extract_time_s": ext_t,
            "probe_time_s": res["fit_time_s"],
        })
        print("scale", name, "CV", round(scale_rows[-1]["cv_accuracy_mean"], 4),
              "test", round(scale_rows[-1]["test_accuracy"], 4))
    scale_df = pd.DataFrame(scale_rows)
    scale_df.to_csv(results_dir / "scale_ablation.csv", index=False)
    best_scale_row = select_best(scale_rows)
    print("selected scale by CV:", best_scale_row["scale"])

    # Final selected model: refit on all training objects.
    if best_token == "combined":
        Z_best = features[(best_layer, best_token)]
    else:
        Z_best = token_features[(best_layer, best_token)]
    if best_scale_row["scale"] == "concat(512,256)":
        Z_best = np.concatenate([Z_best, Z256], axis=1)
    elif best_scale_row["scale"] == "256":
        Z_best = Z256
    final_res = run_probe(Z_best[:n_train], data["y_train"],
                          Z_best[n_train:], data["y_test"], folds, seed=seed)
    import joblib
    joblib.dump(final_res["model"], checkpoint_dir / "mantis_linear_probe.joblib")
    np.savez_compressed(
        results_dir / "features_best.npz",
        Z_train=Z_best[:n_train], Z_test=Z_best[n_train:],
        y_train=data["y_train"], y_test=data["y_test"],
        best_layer=np.array([best_layer]), best_token=np.array([best_token]),
        best_scale=np.array([str(best_scale_row["scale"])]))

    if str(best_scale_row["scale"]) == "512":
        selected_extract = ext_512
    elif str(best_scale_row["scale"]) == "256":
        selected_extract = times_256[(best_layer, best_token)]
    else:
        selected_extract = ext_512 + times_256[(best_layer, best_token)]
    search_time = float(sum(extract_times.values()) + sum(token_times.values()) +
                        sum(times_256.values()) +
                        layer_df["probe_time_s"].sum() +
                        token_df["probe_time_s"].sum() +
                        scale_df["probe_time_s"].sum())
    mantis_row = {
        "model": f"MantisV2 frozen + linear probe (layer {best_layer}, {best_token}, scale {best_scale_row['scale']})",
        "test_accuracy": final_res["metrics"]["accuracy"],
        "test_balanced_accuracy": final_res["metrics"]["balanced_accuracy"],
        "test_macro_f1": final_res["metrics"]["macro_f1"],
        "params": final_res["params"],
        "encoder_params": encoder_params,
        "fit_time_s": float(selected_extract + final_res["final_fit_time_s"]),
        "search_time_s": search_time,
        "inference_time_s": final_res["inference_time_s"],
        "end_to_end_inference_s": float(selected_extract * 300.0 / (len(data["y_train"]) + len(data["y_test"]))
                                         + final_res["inference_time_s"]),
        "total_params": int(final_res["params"] + encoder_params),
        "cv_accuracy_mean": float(np.mean([r["accuracy"] for r in final_res["fold_rows"]])),
        "cv_accuracy_std": float(np.std([r["accuracy"] for r in final_res["fold_rows"]], ddof=1)),
        "best_layer": best_layer, "best_token": best_token,
        "best_scale": str(best_scale_row["scale"]),
    }
    summary_df = pd.DataFrame([baseline_row, mantis_row])
    summary_df.to_csv(results_dir / "results_summary.csv", index=False)

    pred = final_res["proba"].argmax(1)
    pd.DataFrame({
        "y_true": data["y_test"],
        "baseline_pred": baseline["test_proba"].argmax(1),
        "mantis_pred": pred,
    }).to_csv(results_dir / "test_predictions.csv", index=False)

    config = {
        "seed": seed, "folds": len(folds), "fold_seed": 2026,
        "device": device, "torch": torch.__version__,
        "python": platform.python_version(),
        "n_train": int(len(data["y_train"])), "n_test": int(len(data["y_test"])),
        "n_channels": data["n_channels"], "seq_len": data["seq_len"],
        "n_classes": data["n_classes"],
        "baseline": {"patch_len": 16, "d_model": 128, "layers": 2,
                     "epochs_cv_max": 300, "patience": 40,
                     "final_epochs": baseline["final_epochs"]},
        "mantis": {"checkpoint": MANTIS_CHECKPOINT,
                   "checkpoint_revision": MANTIS_REVISION,
                   "seq_len": 512, "layers": layers,
                   "token_modes": ["cls_token", "mean_token", "combined"],
                   "classifier": "StandardScaler + LogisticRegression(C=1.0)",
                   "encoder_params": encoder_params},
        "selection": {"best_layer": best_layer, "best_token": best_token,
                      "best_scale": str(best_scale_row["scale"]),
                      "rule": "max CV mean accuracy; test not used"},
    }
    (results_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (results_dir / "environment.txt").write_text(
        "\n".join([
            f"python={platform.python_version()}",
            f"torch={torch.__version__}",
            f"cuda_available={torch.cuda.is_available()}",
            f"device={device}",
            f"platform={platform.platform()}",
        ]), encoding="utf-8")
    print(summary_df.to_string(index=False))
    return {
        "data": data, "folds": folds, "baseline": baseline,
        "layer_sweep": layer_df, "token_ablation": token_df,
        "scale_ablation": scale_df, "final": final_res,
        "summary": summary_df, "config": config,
        "best_layer": best_layer, "best_token": best_token,
        "best_scale": str(best_scale_row["scale"]),
    }
