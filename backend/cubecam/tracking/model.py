"""A small network that marks cube stickers in a picture.

Input: an RGB picture (any size divisible by 32; trained at 256 x 256).
Output, at a quarter of the input size:
  channel 0   how likely a sticker's middle is here (logit)
  channels 1-3 the direction its face points, camera coordinates (x right, y down, z away)

Written from scratch (an encoder-decoder with skip connections) to keep it small and free of
licence strings; about 1.2 million weights, fast enough for the processor at run time.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _stem(cin: int, cout: int) -> nn.Sequential:
    """Cheap first stage: straight down to half size with a single convolution."""
    return nn.Sequential(nn.Conv2d(cin, cout, 3, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def _block(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class StickerNet(nn.Module):
    def __init__(self, width: int = 16):
        super().__init__()
        w = width
        self.enc = nn.ModuleList([
            _stem(3, w),              # 1/2
            _block(w, 2 * w, 2),      # 1/4
            _block(2 * w, 4 * w, 2),  # 1/8
            _block(4 * w, 8 * w, 2),  # 1/16
            _block(8 * w, 8 * w, 2),  # 1/32
        ])
        self.dec = nn.ModuleList([
            _block(16 * w, 8 * w, 1),  # 1/16
            _block(12 * w, 4 * w, 1),  # 1/8
            _block(6 * w, 2 * w, 1),   # 1/4
        ])
        self.head = nn.Sequential(nn.Conv2d(2 * w, 2 * w, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(2 * w, 4, 1))
        nn.init.constant_(self.head[-1].bias, 0.0)
        with torch.no_grad():
            self.head[-1].bias[0] = -4.0  # stickers are rare: start by predicting "none"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
        x = skips[-1]
        for d, s in zip(self.dec, (skips[3], skips[2], skips[1])):
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = d(torch.cat([x, s], 1))
        return self.head(x)


MEAN = torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1)
STD = torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1)


def to_input(bgr_images) -> torch.Tensor:
    """uint8 BGR images (N x H x W x 3 numpy) -> normalised float tensor N x 3 x H x W (RGB)."""
    import numpy as np

    a = np.ascontiguousarray(np.asarray(bgr_images)[..., ::-1])
    t = torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0
    return (t - MEAN) / STD
