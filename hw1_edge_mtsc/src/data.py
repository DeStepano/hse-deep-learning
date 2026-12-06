"""Data loading and controlled synthetic corpora for HW1.

Key methodological points:
  * AWR is loaded from the raw ``.ts`` files and split into train/validation
    **before** normalization; normalization statistics are computed on the
    training split only.
  * ``Synthetic`` is a multi-scale corpus (short/long/transient processes).
  * ``SyntheticCorr`` is an inter-channel dependency corpus with an exactly
    symmetric latent process: each channel has the same marginal distribution
    in all classes, only the joint distribution differs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SEED_SPLIT = 1234


def find_input_file(name: str) -> Path:
    """Find a file in /kaggle/input, /kaggle/working, ./data or cwd."""
    roots = [Path("/kaggle/input"), Path("/kaggle/working"),
             Path.cwd() / "data", Path.cwd()]
    seen = set()
    for root in roots:
        if not root.exists() or str(root) in seen:
            continue
        seen.add(str(root))
        hits = list(root.rglob(name))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} was not found (checked /kaggle/input, data/, cwd)")


def mean_std(train_data):
    """Normalization used by the EdgeMTSC repository.

    mean is averaged over time and samples; std is the maximum per-sample
    std over samples. Both are per-channel and are broadcast over time.
    Computed on the training split only.
    """
    m_len = np.mean(train_data, axis=2)
    mean = np.mean(m_len, axis=0)
    s_len = np.std(train_data, axis=2)
    std = np.max(s_len, axis=0)
    return mean, std


def normalize_corpus(X_tr, X_va, X_te):
    mean, std = mean_std(X_tr)
    mean = np.repeat(mean, X_tr.shape[2]).reshape(X_tr.shape[1], X_tr.shape[2])
    std = np.repeat(std, X_tr.shape[2]).reshape(X_tr.shape[1], X_tr.shape[2])
    std = np.where(std < 1e-8, 1.0, std)
    return ((X_tr - mean) / std,
            (X_va - mean) / std,
            (X_te - mean) / std,
            mean, std)


def _stratified_split(X, y, test_size=0.2, seed=SEED_SPLIT):
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size,
                                      random_state=seed)
    tr_idx, va_idx = next(splitter.split(np.zeros(len(y)), y))
    return X[tr_idx], y[tr_idx], X[va_idx], y[va_idx]


def _label_key(label):
    try:
        return float(label)
    except (TypeError, ValueError):
        return label


def load_ts_file(path):
    """Minimal parser for the UEA ``.ts`` format (equal-length channels).

    Returns X of shape (N, C, L) and raw labels as strings.
    """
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
        # AWR has no missing values; if a value is missing, replace with 0
        arr = np.nan_to_num(arr, nan=0.0)
        X.append(arr)
        labels.append(label)
    return np.stack(X).astype(np.float32), labels


def load_awr():
    """Load AWR from raw .ts if available (split before normalization).

    Falls back to the preprocessed .npy from the EdgeMTSC repository with a
    warning; in the fallback the upstream normalization used all training
    samples before our split, which is a minor methodological caveat.
    """
    try:
        train_ts = find_input_file("ArticularyWordRecognition_TRAIN.ts")
        test_ts = find_input_file("ArticularyWordRecognition_TEST.ts")
        X_all, lab_all = load_ts_file(train_ts)
        X_test, lab_test = load_ts_file(test_ts)
        all_labels = sorted(set(lab_all) | set(lab_test), key=_label_key)
        mapping = {lab: i for i, lab in enumerate(all_labels)}
        y_all = np.array([mapping[v] for v in lab_all], dtype=np.int64)
        y_test = np.array([mapping[v] for v in lab_test], dtype=np.int64)
        source = "raw .ts, split before normalization"
    except FileNotFoundError:
        path = find_input_file("ArticularyWordRecognition.npy")
        raw = np.load(path, allow_pickle=True).item()
        X_all = raw["All_train_data"].astype(np.float32)
        y_all = raw["All_train_label"].astype(np.int64)
        X_test = raw["test_data"].astype(np.float32)
        y_test = raw["test_label"].astype(np.int64)
        classes = np.unique(y_all)
        if not np.array_equal(classes, np.arange(len(classes))):
            mapping = {c: i for i, c in enumerate(classes)}
            y_all = np.array([mapping[v] for v in y_all], dtype=np.int64)
            y_test = np.array([mapping[v] for v in y_test], dtype=np.int64)
        source = "preprocessed .npy (upstream normalization; fallback)"
        train_ts = path

    X_tr, y_tr, X_va, y_va = _stratified_split(X_all, y_all)
    X_tr, X_va, X_test, mean, std = normalize_corpus(X_tr, X_va, X_test)
    return dict(
        X_tr=X_tr, y_tr=y_tr,
        X_va=X_va, y_va=y_va,
        X_te=X_test, y_te=y_test,
        C=X_tr.shape[1], L=X_tr.shape[2],
        num_classes=int(len(np.unique(y_all))),
        class_names=[str(i) for i in range(int(len(np.unique(y_all))))],
        title="ArticularyWordRecognition (UEA)",
        mean=mean, std=std,
        file=str(train_ts),
        source=source,
    )


def make_synthetic_corpus(n_total=600, n_test=320, T=256, C=8,
                          seed=2026, noise=1.0):
    """Controlled multi-scale corpus (short/long/transient processes)."""
    rng = np.random.RandomState(seed)

    mixing = rng.normal(size=(C, 3))
    mixing = mixing / np.linalg.norm(mixing, axis=0, keepdims=True)
    structure = np.array([
        [0.9, 0.2, 0.1],
        [0.7, 0.3, 0.2],
        [0.2, 0.8, 0.2],
        [0.2, 0.6, 0.3],
        [0.2, 0.1, 0.9],
        [0.1, 0.3, 0.7],
        [0.4, -0.4, 0.4],
        [-0.3, 0.4, 0.4],
    ])
    mixing = 0.65 * mixing + 0.35 * structure
    mixing = mixing / np.linalg.norm(mixing, axis=0, keepdims=True)

    def generate(n):
        y = np.repeat(np.arange(3), n // 3)
        if len(y) < n:
            y = np.concatenate([y, rng.randint(0, 3, size=n - len(y))])
        rng.shuffle(y)

        t = np.linspace(0, 1, T)
        sources = np.zeros((n, 3, T), dtype=np.float64)
        for i in range(n):
            c = int(y[i])

            f_short = [20, 24, 28][c] * (1.0 + 0.06 * rng.uniform(-1, 1))
            phase = [0.0, 0.6, 1.2][c] + rng.uniform(-0.4, 0.4)
            amp_short = [0.8, 0.5, 0.65][c] * rng.uniform(0.85, 1.15)
            s1 = amp_short * np.sin(2 * np.pi * f_short * t + phase)

            f_long = [1.0, 1.6, 1.3][c] * (1.0 + 0.12 * rng.uniform(-1, 1))
            amp_long = [0.5, 0.8, 0.65][c] * rng.uniform(0.85, 1.15)
            s2 = (amp_long * np.sin(2 * np.pi * f_long * t + phase / 2.0)
                  * (1.0 + 0.25 * t))

            center = [0.30, 0.50, 0.70][c] + 0.05 * rng.uniform(-1, 1)
            width = [0.05, 0.10, 0.03][c] * (1.0 + 0.2 * rng.uniform(-1, 1))
            amp_bump = [0.6, 0.8, 0.5][c] * rng.uniform(0.8, 1.2)
            s3 = amp_bump * np.exp(-0.5 * ((t - center) / width) ** 2)

            shift = rng.randint(-8, 9)
            s1, s2, s3 = np.roll(s1, shift), np.roll(s2, shift), np.roll(s3, shift)
            sources[i] = np.vstack([s1, s2, s3])

        X = np.einsum("cs,nst->nct", mixing, sources)
        X += rng.normal(scale=noise, size=X.shape)
        X *= rng.uniform(0.9, 1.1, size=(1, C, 1))
        return X.astype(np.float32), y.astype(np.int64)

    X_all, y_all = generate(n_total)
    X_test, y_test = generate(n_test)
    X_tr, y_tr, X_va, y_va = _stratified_split(X_all, y_all)
    X_tr, X_va, X_test, mean, std = normalize_corpus(X_tr, X_va, X_test)

    return dict(
        X_tr=X_tr, y_tr=y_tr,
        X_va=X_va, y_va=y_va,
        X_te=X_test, y_te=y_test,
        C=C, L=T, num_classes=3,
        class_names=["short + mid bump", "long + wide bump",
                     "mixed + narrow bump"],
        title="Synthetic coupled multi-scale",
        mean=mean, std=std,
        file="generated in notebook",
        source="synthetic multi-scale",
    )


def _ar1_latent(n, T, rng, phi=0.9, scale=1.0):
    """Stationary Gaussian AR(1) with zero mean and symmetric marginal."""
    s = np.zeros((n, T))
    s[:, 0] = rng.normal(scale=scale, size=n)
    eps_scale = scale * np.sqrt(1.0 - phi ** 2)
    eps = rng.normal(scale=eps_scale, size=(n, T))
    for t in range(1, T):
        s[:, t] = phi * s[:, t - 1] + eps[:, t]
    return s


def make_correlation_corpus(n_total=600, n_test=300, T=128, C=8,
                            seed=777, noise=0.7, phi=0.9):
    """Inter-channel dependency corpus with symmetric latent marginals.

    For every sample we draw a latent Gaussian AR(1) process s(t):
      * class 0: all channels = s + noise  (positive correlation);
      * class 1: even channels = s + noise, odd = -s + noise
        (negative even/odd correlation);
      * class 2: each channel = independent s_i + noise (no correlation).

    Because s and -s have the same symmetric distribution, every channel has
    the same marginal distribution in all classes; only the joint distribution
    differs. The class therefore cannot be recovered from univariate channel
    statistics, only from cross-channel dependence.
    """
    rng = np.random.RandomState(seed)

    def generate(n):
        y = np.repeat(np.arange(3), n // 3)
        if len(y) < n:
            y = np.concatenate([y, rng.randint(0, 3, size=n - len(y))])
        rng.shuffle(y)

        X = np.zeros((n, C, T), dtype=np.float64)
        signs = np.array([1.0 if ch % 2 == 0 else -1.0 for ch in range(C)])
        for i in range(n):
            c = int(y[i])
            if c == 0:
                s = _ar1_latent(1, T, rng, phi=phi, scale=1.0)[0]
                X[i, :, :] = s[None, :]
            elif c == 1:
                s = _ar1_latent(1, T, rng, phi=phi, scale=1.0)[0]
                X[i, :, :] = signs[:, None] * s[None, :]
            else:
                X[i, :, :] = _ar1_latent(C, T, rng, phi=phi, scale=1.0)
            X[i] += rng.normal(scale=noise, size=(C, T))
        return X.astype(np.float32), y.astype(np.int64)

    X_all, y_all = generate(n_total)
    X_test, y_test = generate(n_test)
    X_tr, y_tr, X_va, y_va = _stratified_split(X_all, y_all)
    X_tr, X_va, X_test, mean, std = normalize_corpus(X_tr, X_va, X_test)

    return dict(
        X_tr=X_tr, y_tr=y_tr,
        X_va=X_va, y_va=y_va,
        X_te=X_test, y_te=y_test,
        C=C, L=T, num_classes=3,
        class_names=["common signal", "sign-flipped channels",
                     "independent channels"],
        title="Synthetic inter-channel dependency",
        mean=mean, std=std,
        file="generated in notebook",
        source="synthetic inter-channel; symmetric AR(1) marginals",
    )


def univariate_features(X):
    """Per-channel statistics that do not use cross-channel information."""
    feats = []
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    for i in range(X.shape[0]):
        row = []
        for ch in range(X.shape[1]):
            x = X[i, ch]
            row.extend([x.mean(), x.std(), skew(x), kurtosis(x),
                        x.min(), x.max(), *np.quantile(x, quantiles)])
        feats.append(row)
    return np.asarray(feats, dtype=np.float64)


def correlation_features(X):
    """Pairwise channel correlations (cross-channel dependence)."""
    feats = []
    tri = np.triu_indices(X.shape[1], k=1)
    for i in range(X.shape[0]):
        corr = np.corrcoef(X[i])
        feats.append(corr[tri])
    return np.nan_to_num(np.asarray(feats, dtype=np.float64), nan=0.0)


def run_syntheticcorr_diagnostics(d, seed=42):
    """LR on univariate stats vs LR on pairwise correlation features."""
    records = []
    for name, featurizer in [
        ("UnivariateStatsLR", univariate_features),
        ("ChannelCorrLR", correlation_features),
    ]:
        F_tr = featurizer(d["X_tr"])
        F_te = featurizer(d["X_te"])
        scaler = StandardScaler().fit(F_tr)
        clf = LogisticRegression(max_iter=3000, random_state=seed)
        clf.fit(scaler.transform(F_tr), d["y_tr"])
        pred = clf.predict(scaler.transform(F_te))
        acc = float((pred == d["y_te"]).mean())
        records.append({"corpus": "SyntheticCorr", "model": name,
                        "acc": acc, "n_features": F_tr.shape[1]})
    return pd.DataFrame(records)


def marginal_stats_by_class(X, y):
    """Per-class per-channel mean/std/skew/kurtosis (distribution check)."""
    rows = []
    for c in sorted(np.unique(y)):
        Xc = X[y == c]
        for ch in range(X.shape[1]):
            x = Xc[:, ch].reshape(-1)
            rows.append({"class": int(c), "channel": ch,
                         "mean": float(x.mean()), "std": float(x.std()),
                         "skew": float(skew(x)), "kurtosis": float(kurtosis(x))})
    return pd.DataFrame(rows)


def plot_corpus_examples(X, y, title, path, n_classes=3):
    classes = np.unique(y)
    selected = classes[:min(n_classes, len(classes))]
    fig, axes = plt.subplots(1, len(selected), figsize=(5.2 * len(selected), 3.8))
    if len(selected) == 1:
        axes = [axes]
    for ax, c in zip(axes, selected):
        idx = int(np.where(y == c)[0][0])
        data = X[idx]
        scale = np.max(np.abs(data)) + 1e-6
        offset = np.arange(data.shape[0]) * scale * 1.6
        for ch in range(data.shape[0]):
            ax.plot(data[ch] + offset[ch], lw=0.8, alpha=0.9)
        ax.set_title(f"class {c}")
        ax.set_xlabel("time")
        ax.set_yticks([])
    fig.suptitle(title + ": examples (channels are offset)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(corpora, path):
    fig, axes = plt.subplots(1, len(corpora), figsize=(6.5 * len(corpora), 3.8))
    if len(corpora) == 1:
        axes = [axes]
    for ax, (name, d) in zip(axes, corpora.items()):
        counts = np.bincount(np.concatenate([d["y_tr"], d["y_va"], d["y_te"]]))
        ax.bar(np.arange(len(counts)), counts, color="#4c72b0")
        ax.set_title(f"{name}: class distribution")
        ax.set_xlabel("class")
        ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
