"""Numerical-rank and singular-spectrum analysis."""

from collections import defaultdict

import numpy as np
import torch

EPSILONS = (1e-1, 1e-2, 1e-3, 1e-4)


def _as_tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def collect_states(model, X, device, batch_size=64, return_attn=False):
    """Run the model on ``X`` and collect all layer states and attention maps."""
    model.eval()
    states = defaultdict(list)
    attn_maps = defaultdict(list)
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = _as_tensor(X[start:start + batch_size], device)
            _, st, am = model.forward_states(xb, return_attn=return_attn)
            for name, value in st.items():
                states[name].append(value.detach().cpu())
            for layer, value in am.items():
                value = value.detach().cpu()
                if value.ndim == 4:
                    value = value.reshape(-1, value.shape[-2], value.shape[-1])
                attn_maps[layer].append(value)
    states = {k: torch.cat(v, dim=0).numpy() for k, v in states.items()}
    attn_maps = {k: torch.cat(v, dim=0).numpy() for k, v in attn_maps.items()}
    return states, attn_maps


def parse_state_name(name, n_layers):
    if name == "embedding":
        return -1, "embedding"
    if name == "final_norm":
        return n_layers, "final_norm"
    if name.startswith("layer") and "_" in name[5:]:
        layer_text, kind = name[5:].split("_", 1)
        if layer_text.isdigit():
            return int(layer_text), kind
    return -2, name


def normalized_singular_values(matrix):
    s = np.linalg.svd(np.asarray(matrix, dtype=np.float64),
                      compute_uv=False)
    if s.size == 0 or s[0] <= 0:
        return s
    return s / s[0]


def epsilon_rank(singular_values, epsilon):
    s = np.asarray(singular_values, dtype=np.float64)
    if s.size == 0:
        return 0
    return int(np.sum(s / max(s[0], 1e-30) > epsilon))


def rank_table(states, seed, n_layers):
    """Global and per-sample numerical ranks for every collected state."""
    rows = []
    for name, arr in states.items():
        if arr.ndim != 3:
            continue
        n, n_tokens, dim = arr.shape
        layer, kind = parse_state_name(name, n_layers)
        flat = arr.reshape(n * n_tokens, dim)
        s_global = normalized_singular_values(flat)
        per_sample = []
        for i in range(n):
            s_i = normalized_singular_values(arr[i])
            per_sample.append([epsilon_rank(s_i, eps) for eps in EPSILONS])
        per_sample = np.asarray(per_sample, dtype=np.float64)
        for j, eps in enumerate(EPSILONS):
            rows.append({
                "seed": int(seed),
                "state": name,
                "layer": int(layer),
                "kind": kind,
                "epsilon": float(eps),
                "global_rank": epsilon_rank(s_global, eps),
                "per_sample_rank_mean": float(per_sample[:, j].mean()),
                "per_sample_rank_std": float(per_sample[:, j].std()),
                "n_tokens": int(n_tokens),
                "dim": int(dim),
            })
    return rows


def global_spectra(states, seed, n_layers):
    """Normalized global singular spectra for every collected state."""
    rows = []
    for name, arr in states.items():
        if arr.ndim != 3:
            continue
        n, n_tokens, dim = arr.shape
        s = normalized_singular_values(arr.reshape(n * n_tokens, dim))
        layer, kind = parse_state_name(name, n_layers)
        for i, value in enumerate(s):
            rows.append({"seed": int(seed), "state": name,
                         "layer": int(layer), "kind": kind,
                         "index": int(i + 1), "normalized_sv": float(value)})
    return rows


def attention_weight_tables(model, seed):
    """Spectra and epsilon-ranks of Q/K/V and output projection weights."""
    rank_rows, spectra_rows = [], []
    for layer_idx, layer in enumerate(model.encoder.layers):
        mha = layer.self_attn
        matrices = {
            "qkv": mha.in_proj_weight.detach().float().cpu().numpy(),
            "out": mha.out_proj.weight.detach().float().cpu().numpy(),
        }
        for name, matrix in matrices.items():
            s = normalized_singular_values(matrix)
            for eps in EPSILONS:
                rank_rows.append({
                    "seed": int(seed),
                    "layer": int(layer_idx),
                    "matrix": name,
                    "epsilon": float(eps),
                    "rank": epsilon_rank(s, eps),
                    "dim": int(matrix.shape[0]),
                })
            for i, value in enumerate(s):
                spectra_rows.append({
                    "seed": int(seed),
                    "layer": int(layer_idx),
                    "matrix": name,
                    "index": int(i + 1),
                    "normalized_sv": float(value),
                })
    return rank_rows, spectra_rows


def attention_map_tables(attn_maps, seed):
    """Spectra and ranks of the softmax attention maps themselves."""
    rank_rows, spectra_rows = [], []
    for layer_idx, arr in attn_maps.items():
        n_matrices, length, _ = arr.shape
        spectra = []
        ranks = []
        for i in range(n_matrices):
            s = normalized_singular_values(arr[i])
            spectra.append(s)
            ranks.append([epsilon_rank(s, eps) for eps in EPSILONS])
        spectra = np.asarray(spectra, dtype=np.float64)
        ranks = np.asarray(ranks, dtype=np.float64)
        for j, eps in enumerate(EPSILONS):
            rank_rows.append({
                "seed": int(seed),
                "layer": int(layer_idx),
                "epsilon": float(eps),
                "rank_mean": float(ranks[:, j].mean()),
                "rank_std": float(ranks[:, j].std()),
                "n_matrices": int(n_matrices),
                "length": int(length),
            })
        for i in range(length):
            spectra_rows.append({
                "seed": int(seed),
                "layer": int(layer_idx),
                "index": int(i + 1),
                "normalized_sv_mean": float(spectra[:, i].mean()),
                "normalized_sv_std": float(spectra[:, i].std()),
            })
    return rank_rows, spectra_rows


def attention_map_example(attn_maps, layer=0, matrix_index=0):
    """SVD reconstruction error of one selected attention map."""
    arr = attn_maps[layer]
    matrix = np.asarray(arr[matrix_index], dtype=np.float64)
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    norm = np.linalg.norm(matrix)
    rows = []
    for rank in range(1, s.size + 1):
        approx = (u[:, :rank] * s[:rank]) @ vh[:rank, :]
        rows.append({
            "layer": int(layer),
            "matrix_index": int(matrix_index),
            "rank": int(rank),
            "relative_frobenius_error": float(
                np.linalg.norm(matrix - approx) / max(norm, 1e-30)),
            "normalized_sv": float(s[rank - 1] / max(s[0], 1e-30)),
        })
    return rows, matrix
