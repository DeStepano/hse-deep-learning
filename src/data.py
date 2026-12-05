"""Data loading and the controlled synthetic corpus for HW1."""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit

SEED_SPLIT = 1234


def find_input_file(name: str) -> Path:
    """Find a file in /kaggle/input (the dataset may be mounted under any slug)."""
    for root in (Path("/kaggle/input"), Path("/kaggle/working")):
        if root.exists():
            hits = list(root.rglob(name))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"{name} was not found in /kaggle/input")


def mean_std(train_data):
    """Normalization used by the EdgeMTSC repository.

    mean is averaged over time and samples; std is the maximum per-sample
    std over samples. Both are per-channel and then broadcast over time.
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


def load_awr():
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
        file=str(path),
    )


def make_synthetic_corpus(n_total=600, n_test=320, T=256, C=8,
                          seed=2026, noise=1.0):
    """Controlled corpus: channels are mixtures of short/long/local processes.

    The class label controls the frequency/amplitude of a fast component,
    the frequency/amplitude of a slow component and the position/width of a
    local bump. The mixing matrix is close to random (and normalized per
    source), so no single channel is dominated by one source: the classifier
    has to combine channels. Frequency jitter, time shifts and a relatively
    small training set make the task non-trivial.
    """
    rng = np.random.RandomState(seed)

    mixing = rng.normal(size=(C, 3))
    mixing = mixing / np.linalg.norm(mixing, axis=0, keepdims=True)
    # mild structural bias: first channels lean to source 1, next to source 2,
    # etc., but every channel still contains a mixture of all three sources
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
    )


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


def make_correlation_corpus(n_total=600, n_test=300, T=128, C=8,
                            seed=777, noise=0.8):
    """Controlled inter-channel dependency task.

    All channels have the same marginal distribution in every class, but the
    joint distribution differs:
      * class 0: all channels share the same latent signal (positive correlation);
      * class 1: even channels use +s, odd channels use -s (negative correlation);
      * class 2: each channel has its own independent latent signal.
    A fully channel-independent model cannot distinguish these classes; a
    model that mixes channels can.
    """
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 1, T)

    def latent(n):
        f = rng.uniform(3.0, 8.0, size=n)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=n)
        out = np.zeros((n, T))
        for i in range(n):
            out[i] = (np.sin(2 * np.pi * f[i] * t + phase[i])
                      + 0.5 * np.sin(2 * np.pi * 2.0 * f[i] * t
                                     + 0.5 * phase[i])
                      + 0.3 * np.sin(2 * np.pi * 0.5 * f[i] * t
                                     + 1.5 * phase[i]))
        return out

    def generate(n):
        y = np.repeat(np.arange(3), n // 3)
        if len(y) < n:
            y = np.concatenate([y, rng.randint(0, 3, size=n - len(y))])
        rng.shuffle(y)
        X = np.zeros((n, C, T), dtype=np.float64)
        for i in range(n):
            c = int(y[i])
            if c == 0:
                s = latent(1)[0]
                X[i, :, :] = s[None, :]
            elif c == 1:
                s = latent(1)[0]
                signs = np.array([1.0 if ch % 2 == 0 else -1.0
                                  for ch in range(C)])
                X[i, :, :] = signs[:, None] * s[None, :]
            else:
                S = latent(C)
                X[i, :, :] = S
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
    )
