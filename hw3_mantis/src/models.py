"""Models used in the Mantis study."""

import torch
from torch import nn


class PatchTransformer(nn.Module):
    """A compact supervised Transformer baseline for multivariate series.

    The series is split into non-overlapping temporal patches; a 1-D
    convolution projects all channels of a patch into ``d_model``.  A CLS
    token aggregates the patch sequence.  This is deliberately a simple,
    from-scratch Transformer, not a pretrained foundation model.
    """

    def __init__(self, n_channels=9, seq_len=144, patch_len=16,
                 d_model=128, nhead=4, num_layers=2, dim_feedforward=256,
                 dropout=0.1, num_classes=25):
        super().__init__()
        if seq_len % patch_len != 0:
            raise ValueError("seq_len must be divisible by patch_len")
        self.patch_len = patch_len
        self.num_patches = seq_len // patch_len
        self.patch_embed = nn.Conv1d(
            n_channels, d_model, kernel_size=patch_len, stride=patch_len)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        z = self.patch_embed(x).transpose(1, 2)
        cls = self.cls_token.expand(z.shape[0], -1, -1)
        z = torch.cat([cls, z], dim=1) + self.pos_embed
        z = self.encoder(z)
        return self.head(self.norm(z[:, 0]))


def count_trainable(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
