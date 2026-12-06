"""EdgeMTSC and baseline models for HW1.

The EdgeMTSC implementation is adapted from the official repository
https://github.com/HokyeeJau/EdgeMTSC (file ``model.py``). The math of the
blocks is unchanged; two flags ``use_imp`` and ``use_multiscale`` are added
for the ablations. Please cite the original paper (AAAI'26) if you use it.
"""

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


# ------------------ RepMTSC tools ------------------- #

def get_conv1d(in_channels, out_channels, kernel_size, stride, padding,
               dilation, groups, bias):
    return nn.Conv1d(in_channels=in_channels, out_channels=out_channels,
                     kernel_size=kernel_size, stride=stride, padding=padding,
                     dilation=dilation, groups=groups, bias=bias)


def get_bn(channels):
    return nn.BatchNorm1d(channels)


def fuse_bn(conv, bn):
    running_mean = bn.running_mean
    kernel = conv.weight.to(bn.running_mean.device)
    running_var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    eps = bn.eps
    std = (running_var + eps).sqrt()
    t = (gamma / std).reshape(-1, 1, 1)
    return kernel * t, beta - running_mean * gamma / std


def convert_dilated_to_nondilated(kernel, dilate_rate):
    identity_kernel = torch.ones((1, 1, 1)).to(kernel.device)
    if kernel.size(1) == 1:
        return F.conv_transpose1d(kernel, identity_kernel,
                                  stride=dilate_rate).to(kernel.device)
    slices = []
    for i in range(kernel.size(1)):
        dilated = F.conv_transpose1d(kernel[:, i:i + 1, :], identity_kernel,
                                     stride=dilate_rate).to(kernel.device)
        slices.append(dilated)
    return torch.cat(slices, dim=1).to(kernel.device)


def dilated_into_large_kernel(large_kernel, dilated_kernel, dilated_r, device):
    large_k = large_kernel.size(2)
    dilated_k = dilated_kernel.size(2)
    equivalent_kernel_size = dilated_r * (dilated_k - 1) + 1
    equivalent_kernel = convert_dilated_to_nondilated(dilated_kernel, dilated_r)
    rows_to_pad = large_k // 2 - equivalent_kernel_size // 2
    pad = torch.zeros(equivalent_kernel.size(0), equivalent_kernel.size(1),
                      rows_to_pad).to(device)
    return torch.cat((pad, equivalent_kernel, pad), dim=-1)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, padding=0,
                 dilation=1):
        super().__init__()
        self.conv = weight_norm(nn.Conv1d(in_channels, out_channels,
                                          kernel_size, padding=padding,
                                          dilation=dilation, stride=1,
                                          bias=True))
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class SKB(nn.Module):
    """Small Kernel Block: 3x1 depthwise + 1x1 depthwise + identity."""

    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        self.conv1 = weight_norm(nn.Conv1d(in_channels, in_channels,
                                           kernel_size=3, padding=1,
                                           bias=False, groups=in_channels))
        self.bn1 = nn.BatchNorm1d(in_channels)
        self.conv2 = weight_norm(nn.Conv1d(in_channels, in_channels,
                                           kernel_size=1, padding=0,
                                           bias=False, groups=in_channels))
        self.bn2 = nn.BatchNorm1d(in_channels)
        self.bn3 = nn.BatchNorm1d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.model = None

    def forward(self, x):
        if self.model is None:
            return self.relu(self.bn1(self.conv1(x)) +
                             self.bn2(self.conv2(x)) + self.bn3(x))
        return self.relu(self.model(x))

    def fuse_conv(self, conv, bn):
        if conv:
            kernel = conv.weight
        else:
            kernel = np.zeros((self.in_channels, 1, 3), dtype=np.float32)
            for i in range(self.in_channels):
                kernel[i, 0, 1] = 1
            kernel = torch.from_numpy(kernel).to(bn.weight.device)
        running_mean = bn.running_mean
        running_var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def pad_(self, weight):
        pad_zeros = torch.zeros_like(weight).to(weight.device)
        return torch.cat((pad_zeros, weight, pad_zeros), dim=-1)

    def merge(self, device):
        k3, b3 = self.fuse_conv(self.conv1, self.bn1)
        k1, b1 = self.fuse_conv(self.conv2, self.bn2)
        ki, bi = self.fuse_conv(None, self.bn3)
        k1 = self.pad_(k1)
        conv = nn.Conv1d(self.in_channels, self.in_channels, kernel_size=3,
                         padding=1, bias=True, groups=self.in_channels).to(device)
        conv.eval()
        conv.weight.data = k3 + k1 + ki
        conv.bias.data = b3 + b1 + bi
        self.model = conv
        del self.conv1, self.conv2, self.bn1, self.bn2, self.bn3


class IMP_SKB(nn.Module):
    def __init__(self, in_channels, hidden_channels, seq_len, use_imp=True):
        super().__init__()
        self.seq_len = seq_len
        self.use_imp = use_imp
        self.up_sample = ConvBlock(in_channels, hidden_channels)
        self.depth = SKB(hidden_channels)
        self.input_adj = (weight_norm(nn.Linear(hidden_channels,
                                                hidden_channels, bias=False))
                          if use_imp else None)
        self.bn1 = nn.BatchNorm1d(seq_len)
        self.actv1 = nn.ReLU()
        self.actv2 = nn.ReLU()

    def forward(self, x):
        x = self.up_sample(x)
        _x = x.transpose(-1, -2)
        h = (self.input_adj(_x) + _x) if self.use_imp else _x
        x = self.actv1(self.bn1(h).transpose(-1, -2))
        return self.actv2(self.depth(x))

    def merge(self, device):
        self.depth.merge(device)


class LKB(nn.Module):
    """Large Kernel Block built from several dilated depthwise branches."""

    CONFIGS = {
        47: ([5, 23, 3, 3, 3], [1, 2, 21, 19, 17]),
        17: ([5, 9, 3, 3, 3], [1, 2, 4, 5, 7]),
        15: ([5, 7, 3, 3, 3], [1, 2, 3, 5, 7]),
        13: ([5, 7, 3, 3, 3], [1, 2, 3, 4, 5]),
        11: ([5, 5, 3, 3, 3], [1, 2, 3, 4, 5]),
        9: ([5, 5, 3, 3], [1, 2, 3, 4]),
        7: ([5, 3, 3], [1, 2, 3]),
        5: ([3, 3], [1, 2]),
    }

    def __init__(self, in_channels, kernel_size, use_multiscale=True):
        super().__init__()
        if kernel_size not in self.CONFIGS:
            raise ValueError(f"Unsupported kernel size: {kernel_size}")
        self.kn = kernel_size
        self.use_multiscale = use_multiscale
        self.kernel_sizes, self.dilates = self.CONFIGS[kernel_size]
        self.model = None
        self.origin_bn = nn.BatchNorm1d(in_channels)
        self.lk_origin = nn.Conv1d(in_channels, in_channels,
                                   kernel_size=kernel_size, stride=1,
                                   padding=kernel_size // 2, dilation=1,
                                   groups=in_channels, bias=False)
        if use_multiscale:
            for k, r in zip(self.kernel_sizes, self.dilates):
                name = f"dil_conv_k{k}_{r}"
                if not hasattr(self, name):
                    setattr(self, name, nn.Conv1d(
                        in_channels, in_channels, kernel_size=k, stride=1,
                        padding=(r * (k - 1) + 1) // 2, dilation=r,
                        groups=in_channels, bias=False))
                    setattr(self, f"dil_bn_k{k}_{r}",
                            nn.BatchNorm1d(in_channels))

    def forward(self, x):
        if self.model is not None:
            return self.model(x)
        out = self.origin_bn(self.lk_origin(x))
        if self.use_multiscale:
            for k, r in zip(self.kernel_sizes, self.dilates):
                out = out + getattr(self, f"dil_bn_k{k}_{r}")(
                    getattr(self, f"dil_conv_k{k}_{r}")(x))
        return out + x

    def merge_dilated_branches(self, device):
        if self.model is not None:
            return
        origin_k, origin_b = fuse_bn(self.lk_origin, self.origin_bn)
        if self.use_multiscale:
            for k, r in zip(self.kernel_sizes, self.dilates):
                conv = getattr(self, f"dil_conv_k{k}_{r}")
                bn = getattr(self, f"dil_bn_k{k}_{r}")
                branch_k, branch_b = fuse_bn(conv, bn)
                origin_k = origin_k + dilated_into_large_kernel(
                    origin_k, branch_k, r, device)
                origin_b = origin_b + branch_b
        merged = get_conv1d(origin_k.size(0), origin_k.size(0),
                            origin_k.size(2), stride=1,
                            padding=origin_k.size(2) // 2, dilation=1,
                            groups=origin_k.size(0), bias=True)
        merged.eval()
        rprid = torch.zeros_like(origin_k)
        rprid[:, :, origin_k.size(2) // 2] = 1
        merged.weight.data = origin_k + rprid
        merged.bias.data = origin_b
        self.model = merged.to(device)
        del self.origin_bn, self.lk_origin
        if self.use_multiscale:
            seen = set()
            for k, r in zip(self.kernel_sizes, self.dilates):
                if (k, r) in seen:
                    continue
                seen.add((k, r))
                delattr(self, f"dil_conv_k{k}_{r}")
                delattr(self, f"dil_bn_k{k}_{r}")


class IMP_LKB(nn.Module):
    def __init__(self, in_channels, hidden_channels, widthwise_kernel_size,
                 seq_len, use_imp=True, use_multiscale=True):
        super().__init__()
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.use_imp = use_imp
        self.up_sample = ConvBlock(in_channels, hidden_channels)
        self.width = LKB(hidden_channels, widthwise_kernel_size,
                         use_multiscale=use_multiscale)
        self.input_adj = (weight_norm(nn.Linear(hidden_channels,
                                                hidden_channels, bias=False))
                          if use_imp else None)
        self.bn1 = nn.BatchNorm1d(seq_len)
        self.actv1 = nn.ReLU()
        self.actv2 = nn.ReLU()

    def forward(self, x):
        x = self.up_sample(x)
        _x = x.transpose(-1, -2)
        h = (self.input_adj(_x) + _x) if self.use_imp else _x
        x = self.actv1(self.bn1(h).transpose(-1, -2))
        return self.actv2(self.width(x) + x)

    def merge(self, device):
        self.width.merge_dilated_branches(device)


class EdgeMTSC(nn.Module):
    def __init__(self, seq_len, in_channels, num_classes, dropout,
                 widthwise_kernel_size, hidden_channels=(256, 64),
                 cls_type="all", use_imp=True, use_multiscale=True, **kwargs):
        super().__init__()
        self.widthwise_kernel_size = widthwise_kernel_size
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.dropout = dropout
        self.hidden_channels = [in_channels] + list(hidden_channels)
        self.b0 = IMP_SKB(in_channels, 256, seq_len, use_imp=use_imp)
        self.b1 = IMP_LKB(256, 64, widthwise_kernel_size, seq_len,
                          use_imp=use_imp, use_multiscale=use_multiscale)
        self.lin_cls = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            weight_norm(nn.Linear(self.hidden_channels[-1],
                                  sum(num_classes))),
        )
        self.conv_cls = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            ConvBlock(self.hidden_channels[-1], sum(num_classes),
                      kernel_size=1),
            nn.Dropout(dropout),
            nn.Flatten(),
        )
        self.classifier_type = cls_type

    def forward(self, x):
        out = self.b0(x)
        out = self.b1(out)
        return (self.conv_cls(out) + self.lin_cls(out)) / 2.0

    def merge(self, device):
        self.b0.merge(device)
        self.b1.merge(device)


# ------------------ Baselines ------------------

class MLPBaseline(nn.Module):
    def __init__(self, in_channels, seq_len, num_classes, hidden=256,
                 dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * seq_len, hidden),
            nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CNN1DBaseline(nn.Module):
    def __init__(self, in_channels, num_classes, hidden=64, kernel_size=5,
                 dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden * 2, kernel_size,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(hidden * 2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def build_model(name, in_channels, seq_len, num_classes):
    if name == "MLP":
        return MLPBaseline(in_channels, seq_len, num_classes)
    if name == "CNN1D":
        return CNN1DBaseline(in_channels, num_classes)
    if name == "CI-CNN":
        return ChannelIndependentCNN(in_channels, seq_len, num_classes)
    if name.startswith("EdgeMTSC"):
        kwargs = dict(
            seq_len=seq_len,
            in_channels=in_channels,
            num_classes=[num_classes],
            dropout=0.2,
            widthwise_kernel_size=13,
            hidden_channels=(256, 64),
        )
        if name == "EdgeMTSC-K5":
            kwargs["widthwise_kernel_size"] = 5
        elif name == "EdgeMTSC-K13":
            pass
        elif name == "EdgeMTSC-K47":
            kwargs["widthwise_kernel_size"] = 47
        elif name == "EdgeMTSC-noIMP":
            kwargs["use_imp"] = False
        elif name == "EdgeMTSC-noMS":
            kwargs["use_multiscale"] = False
        else:
            raise ValueError(f"Unknown EdgeMTSC variant: {name}")
        return EdgeMTSC(**kwargs)
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ChannelIndependentCNN(nn.Module):
    """Fully channel-independent baseline.

    Each channel is processed by the same 1D CNN, then the per-channel
    features are averaged and classified. There is no cross-channel mixing at
    any point, so this model cannot use inter-channel correlations.
    """

    def __init__(self, in_channels, seq_len, num_classes, hidden=32,
                 kernel_size=5, dropout=0.2):
        super().__init__()
        self.in_channels = in_channels
        self.features = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size, padding=kernel_size // 2,
                      bias=False),
            nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size, padding=kernel_size // 2,
                      bias=False),
            nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        b, c, length = x.shape
        h = self.features(x.reshape(b * c, 1, length)).reshape(b, c, -1)
        h = h.mean(dim=1)
        return self.classifier(h)
