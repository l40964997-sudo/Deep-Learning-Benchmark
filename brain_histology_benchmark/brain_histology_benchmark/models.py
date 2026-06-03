"""
models.py
=========
Architectures compared by the benchmark. Every model maps an RGB patch to a
length-K vector (K = number of targets), so they are interchangeable under one
training/evaluation protocol.

Default benchmark set (all trained from scratch on the real pixels, fast on CPU):
    small_cnn : 3 conv blocks, width 16->32->64        (~tens of thousands of params)
    wide_cnn  : 3 conv blocks, width 32->64->128
    deep_cnn  : 4 conv blocks, width 16->32->64->128

Also available (opt-in via --models ... resnet18):
    resnet18  : torchvision ResNet-18 with a K-way head. NOTE: it is built with
                weights=None here because pretrained weights require network
                access that is unavailable offline, and it is markedly slower on
                CPU. On real, larger datasets a *pretrained* backbone (or a
                pathology foundation model) is where the big gains appear -- see
                README.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class _CNN(nn.Module):
    """Configurable conv-stack -> global average pool -> regression head."""

    def __init__(self, widths: tuple[int, ...], n_targets: int,
                 in_channels: int = 3, dropout: float = 0.2):
        super().__init__()
        blocks, c = [], in_channels
        for w in widths:
            blocks.append(_conv_block(c, w))
            c = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c, max(32, c // 2)),
            nn.ReLU(inplace=True),
            nn.Linear(max(32, c // 2), n_targets),
        )

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def small_cnn(n_targets: int, dropout: float = 0.2) -> nn.Module:
    return _CNN((16, 32, 64), n_targets, dropout=dropout)


def wide_cnn(n_targets: int, dropout: float = 0.2) -> nn.Module:
    return _CNN((32, 64, 128), n_targets, dropout=dropout)


def deep_cnn(n_targets: int, dropout: float = 0.2) -> nn.Module:
    return _CNN((16, 32, 64, 128), n_targets, dropout=dropout)


def resnet18(n_targets: int, dropout: float = 0.2) -> nn.Module:
    from torchvision.models import resnet18 as _r18
    m = _r18(weights=None)                       # pretrained weights need network
    m.fc = nn.Linear(m.fc.in_features, n_targets)
    return m


MODEL_REGISTRY = {
    "small_cnn": small_cnn,
    "wide_cnn": wide_cnn,
    "deep_cnn": deep_cnn,
    "resnet18": resnet18,
}


def build_model(name: str, n_targets: int, dropout: float = 0.2) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Options: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](n_targets, dropout)


def num_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    x = torch.randn(4, 3, 64, 64)
    for name in MODEL_REGISTRY:
        m = build_model(name, 6)
        print(f"{name:10s} out={tuple(m(x).shape)}  params={num_parameters(m):,}")
