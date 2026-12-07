"""Small Transformer and low-rank attention modules.

The baseline is a compact patch Transformer trained from scratch.  The
compressed variants replace each multi-head attention block by a factored
``LowRankSelfAttention`` module whose Q/K/V and output projections are
truncated-SVD approximations of the original weights.
"""

import copy
import math

import torch
from torch import nn


class PatchTransformer(nn.Module):
    """A compact supervised Transformer for multivariate series."""

    def __init__(self, n_channels=9, seq_len=144, patch_len=8,
                 d_model=96, nhead=4, num_layers=3, dim_feedforward=192,
                 dropout=0.1, num_classes=25):
        super().__init__()
        if seq_len % patch_len != 0:
            raise ValueError("seq_len must be divisible by patch_len")
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.patch_len = int(patch_len)
        self.num_patches = seq_len // patch_len
        self.d_model = int(d_model)
        self.patch_embed = nn.Conv1d(
            n_channels, d_model, kernel_size=patch_len, stride=patch_len)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def _embed(self, x):
        z = self.patch_embed(x).transpose(1, 2)
        cls = self.cls_token.expand(z.shape[0], -1, -1)
        return torch.cat([cls, z], dim=1) + self.pos_embed

    def forward_states(self, x, return_attn=False):
        """Return logits, intermediate states and optional attention maps."""
        z = self._embed(x)
        states = {"embedding": z}
        attn_maps = {}
        for i, layer in enumerate(self.encoder.layers):
            states[f"layer{i}_input"] = z
            if return_attn:
                z_norm = layer.norm1(z)
                _, attn = layer.self_attn(
                    z_norm, z_norm, z_norm,
                    need_weights=True, average_attn_weights=False)
                attn_maps[i] = attn
            z = layer(z)
            states[f"layer{i}_output"] = z
        states["final_norm"] = self.norm(z)
        logits = self.head(states["final_norm"][:, 0])
        return logits, states, attn_maps

    def forward(self, x):
        logits, _, _ = self.forward_states(x, return_attn=False)
        return logits


class LowRankLinear(nn.Module):
    """A linear layer factored as ``up(down(x))`` with rank ``r``."""

    def __init__(self, in_features, out_features, rank, bias=True):
        super().__init__()
        rank = int(rank)
        if rank < 1:
            raise ValueError("rank must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = rank
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=bias)

    @classmethod
    def from_weight(cls, weight, bias, rank):
        out_features, in_features = weight.shape
        rank = min(int(rank), int(in_features), int(out_features))
        obj = cls(in_features, out_features, rank, bias=bias is not None)
        w = weight.detach().float().cpu()
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        root = torch.diag(s[:rank].sqrt())
        a = root @ vh[:rank, :]
        b = u[:, :rank] @ root
        obj.down.weight.data.copy_(a)
        obj.up.weight.data.copy_(b)
        if bias is not None:
            obj.up.bias.data.copy_(bias.detach().float().cpu())
        return obj

    @classmethod
    def from_linear(cls, linear, rank):
        return cls.from_weight(linear.weight, linear.bias, rank)

    def forward(self, x):
        return self.up(self.down(x))


class LowRankSelfAttention(nn.Module):
    """Multi-head self-attention with factored Q/K/V and output projections."""

    def __init__(self, d_model, nhead, rank_qkv, rank_out,
                 dropout=0.0, batch_first=True):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.embed_dim = int(d_model)
        self.num_heads = int(nhead)
        self.head_dim = self.embed_dim // self.num_heads
        self.batch_first = bool(batch_first)
        self.dropout = nn.Dropout(float(dropout))
        # ``nn.TransformerEncoderLayer`` inspects these attributes when
        # deciding whether it can use its fused fast path.  Setting
        # ``in_proj_bias`` to None forces the ordinary module path.
        self.in_proj_bias = None
        self._qkv_same_embed_dim = False
        self.q_proj = LowRankLinear(d_model, d_model, rank_qkv, bias=True)
        self.k_proj = LowRankLinear(d_model, d_model, rank_qkv, bias=True)
        self.v_proj = LowRankLinear(d_model, d_model, rank_qkv, bias=True)
        self.out_proj = LowRankLinear(d_model, d_model, rank_out, bias=True)

    @classmethod
    def from_mha(cls, mha, rank_qkv, rank_out):
        d_model = int(mha.embed_dim)
        nhead = int(mha.num_heads)
        obj = cls(d_model, nhead, rank_qkv, rank_out,
                  dropout=float(mha.dropout), batch_first=bool(mha.batch_first))
        w = mha.in_proj_weight.detach().float().cpu()
        b = mha.in_proj_bias.detach().float().cpu()
        obj.q_proj = LowRankLinear.from_weight(w[:d_model], b[:d_model], rank_qkv)
        obj.k_proj = LowRankLinear.from_weight(
            w[d_model:2 * d_model], b[d_model:2 * d_model], rank_qkv)
        obj.v_proj = LowRankLinear.from_weight(
            w[2 * d_model:], b[2 * d_model:], rank_qkv)
        obj.out_proj = LowRankLinear.from_linear(mha.out_proj, rank_out)
        return obj

    def forward(self, query, key, value, key_padding_mask=None,
                need_weights=True, attn_mask=None,
                average_attn_weights=True, is_causal=False):
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
        batch, target_len, _ = query.shape
        source_len = key.shape[1]
        q = self.q_proj(query).view(
            batch, target_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(
            batch, source_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(
            batch, source_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask
        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf"))
        if is_causal:
            causal = torch.triu(
                torch.ones(target_len, source_len, dtype=torch.bool,
                           device=scores.device), diagonal=1)
            scores = scores.masked_fill(causal, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(
            batch, target_len, self.embed_dim)
        out = self.out_proj(out)
        if not self.batch_first:
            out = out.transpose(0, 1)
        if need_weights:
            if average_attn_weights:
                attn = attn.mean(dim=1)
            return out, attn
        return out, None


def compress_attention(model, ranks):
    """Return a deep copy with every attention block low-rank factorized."""
    model = copy.deepcopy(model)
    device = next(model.parameters()).device
    n_layers = len(model.encoder.layers)
    if isinstance(ranks, int):
        ranks = [ranks] * n_layers
    if len(ranks) != n_layers:
        raise ValueError("ranks must have one entry per encoder layer")
    for layer, rank in zip(model.encoder.layers, ranks):
        layer.self_attn = LowRankSelfAttention.from_mha(
            layer.self_attn, int(rank), int(rank)).to(device)
    return model


def count_trainable(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def model_size_bytes(model):
    return int(sum(p.numel() * p.element_size() for p in model.parameters()))


def attention_parameter_count(model):
    total = 0
    for layer in model.encoder.layers:
        for p in layer.self_attn.parameters():
            if p.requires_grad:
                total += p.numel()
    return int(total)
