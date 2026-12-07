"""Data loading and preprocessing for the low-rank Transformer study.

The UEA ArticularyWordRecognition (AWR) corpus is parsed from the raw
``.ts`` files.  A stratified train/validation split is made from the official
training objects; the official test split is used only for descriptive
evaluation.
"""

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
SPLIT_SEED = 2026
VAL_FRACTION = 0.2


def find_input_file(name: str) -> Path:
    """Look for a file in Kaggle input, the working dir and ``data/``."""
    roots = [Path("/kaggle/input"), Path("/kaggle/working"),
             Path.cwd() / "data", Path.cwd(), Path.cwd().parent / "data"]
    seen = set()
    for root in roots:
        if not root.exists() or str(root) in seen:
            continue
        seen.add(str(root))
        hits = sorted(root.rglob(name))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} was not found")


def _label_key(label):
    try:
        return float(label)
    except (TypeError, ValueError):
        return label


def load_ts_file(path):
    """Minimal parser for equal-length UEA ``.ts`` files."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    data_start = None
    for i, line in enumerate(lines):
        if line.lower().startswith("@data"):
            data_start = i + 1
            break
    if data_start is None:
        raise ValueError(f"@data not found in {path}")

    X, labels = [], []
    for line in lines[data_start:]:
        if line.startswith("#"):
            continue
        line = line.strip().strip('"').strip("'")
        parts = line.split(":")
        if len(parts) < 2:
            continue
        dims, label = parts[:-1], parts[-1].strip()
        channels = [np.fromstring(d, sep=",") for d in dims]
        channels = [c for c in channels if len(c) > 0]
        if not channels:
            continue
        length = max(len(c) for c in channels)
        arr = np.full((len(channels), length), np.nan, dtype=np.float32)
        for j, c in enumerate(channels):
            arr[j, :len(c)] = c
        arr = np.nan_to_num(arr, nan=0.0)
        X.append(arr)
        labels.append(label)
    return np.stack(X).astype(np.float32), labels


def load_awr():
    """Load AWR from raw .ts and return the official train/test split."""
    train_ts = find_input_file("ArticularyWordRecognition_TRAIN.ts")
    test_ts = find_input_file("ArticularyWordRecognition_TEST.ts")
    X_train, lab_train = load_ts_file(train_ts)
    X_test, lab_test = load_ts_file(test_ts)

    all_labels = sorted(set(lab_train) | set(lab_test), key=_label_key)
    mapping = {lab: i for i, lab in enumerate(all_labels)}
    y_train = np.array([mapping[v] for v in lab_train], dtype=np.int64)
    y_test = np.array([mapping[v] for v in lab_test], dtype=np.int64)
    return dict(
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        class_names=[str(v) for v in all_labels],
        n_channels=int(X_train.shape[1]),
        seq_len=int(X_train.shape[2]),
        n_classes=int(len(all_labels)),
        source=str(train_ts),
    )


def split_train_val(y, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    """A single stratified train/validation split shared by all seeds."""
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=val_fraction, stratify=y, random_state=seed)
    return np.sort(tr), np.sort(va)


def normalize_stats(X):
    """Per-channel mean/std over objects and time (training objects only)."""
    mean = X.mean(axis=(0, 2), keepdims=True)
    std = X.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_normalization(X, mean, std):
    return ((X - mean) / std).astype(np.float32)


def dataset_summary(data, tr_idx, va_idx):
    return {
        "name": "ArticularyWordRecognition (UEA)",
        "n_train": int(len(tr_idx)),
        "n_validation": int(len(va_idx)),
        "n_test": int(len(data["y_test"])),
        "n_channels": data["n_channels"],
        "seq_len": data["seq_len"],
        "n_classes": data["n_classes"],
        "class_counts_train": np.bincount(data["y_train"][tr_idx]).tolist(),
        "class_counts_validation": np.bincount(data["y_train"][va_idx]).tolist(),
        "class_counts_test": np.bincount(data["y_test"]).tolist(),
        "source": Path(data["source"]).name,
    }
