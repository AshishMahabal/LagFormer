"""Decoder over the period axis: dilated 1-D convolutions with harmonic-ratio taps."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HarmonicConv(nn.Module):

    RATIOS = (0.2, 0.25, 1 / 3, 0.4, 0.5, 2 / 3, 0.75, 1.0,
              4 / 3, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)

    def __init__(self, channels: int, bin_width: float):
        super().__init__()
        offs = sorted({int(round(math.log10(r) / bin_width)) for r in self.RATIOS})
        half = max(abs(o) for o in offs) + 1
        self.pad = half
        width = 2 * half + 1
        mask = torch.zeros(width)
        for o in offs:
            for d in (-1, 0, 1):
                mask[half + o + d] = 1.0
        self.register_buffer("mask", mask.view(1, 1, width))
        self.weight = nn.Parameter(torch.randn(channels, 1, width) * 0.02)
        self.point = nn.Conv1d(channels, channels, 1)
        self.norm = nn.GroupNorm(8, channels)
        self.n_taps = int(mask.sum())

    def forward(self, x):
        w = self.weight * self.mask
        h = F.conv1d(x, w, padding=self.pad, groups=x.shape[1])
        return x + self.norm(self.point(F.gelu(h)))


class PeriodAxisCNN(nn.Module):

    def __init__(self, in_ch: int, width: int, bin_width: float, n_layers: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.inorm = nn.GroupNorm(1, in_ch)
        self.stem = nn.Conv1d(in_ch, width, 5, padding=2)
        self.h1 = HarmonicConv(width, bin_width)
        body = []
        for i in range(n_layers):
            d = 2 ** i
            body += [nn.Conv1d(width, width, 5, padding=2 * d, dilation=d),
                     nn.GroupNorm(8, width), nn.GELU(), nn.Dropout(dropout)]
        self.body = nn.Sequential(*body)
        self.h2 = HarmonicConv(width, bin_width)
        self.out = nn.Conv1d(width, 1, 1)

    def forward(self, x):
        x = self.stem(self.inorm(x))
        x = self.h1(x)
        x = x + self.body(x)
        x = self.h2(x)
        return self.out(x).squeeze(1)
