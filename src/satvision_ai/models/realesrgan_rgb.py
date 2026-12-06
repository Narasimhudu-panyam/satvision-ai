"""Compact Real-ESRGAN RGB x4 generator architecture.

The module layout and forward operations mirror the official
``SRVGGNetCompact`` architecture used by ``realesr-general-x4v3``. Keeping the
implementation here avoids importing the upstream BasicSR registry at runtime.
See ``licenses/REAL-ESRGAN-BSD-3-CLAUSE.txt`` for attribution and terms.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SRVGGNetCompact(nn.Module):
    """SRVGGNetCompact with the parameter names expected by the official x4v3 weights."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_conv: int = 32,
        upscale: int = 4,
        act_type: str = "prelu",
    ) -> None:
        super().__init__()
        if min(num_in_ch, num_out_ch, num_feat, num_conv, upscale) <= 0:
            raise ValueError("channel counts, convolution count, and upscale must be positive")
        if act_type not in {"relu", "prelu", "leakyrelu"}:
            raise ValueError("act_type must be 'relu', 'prelu', or 'leakyrelu'")
        self.num_in_ch = num_in_ch
        self.num_out_ch = num_out_ch
        self.num_feat = num_feat
        self.num_conv = num_conv
        self.upscale = upscale
        self.act_type = act_type

        layers: list[nn.Module] = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)]
        layers.append(self._activation(act_type, num_feat))
        for _ in range(num_conv):
            layers.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            layers.append(self._activation(act_type, num_feat))
        layers.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(layers)
        self.upsampler = nn.PixelShuffle(upscale)

    @staticmethod
    def _activation(act_type: str, num_feat: int) -> nn.Module:
        if act_type == "relu":
            return nn.ReLU(inplace=True)
        if act_type == "prelu":
            return nn.PReLU(num_parameters=num_feat)
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != self.num_in_ch:
            raise ValueError(f"expected [B,{self.num_in_ch},H,W], got {tuple(inputs.shape)}")
        output = inputs
        for layer in self.body:
            output = layer(output)
        output = self.upsampler(output)
        base = F.interpolate(inputs, scale_factor=self.upscale, mode="nearest")
        return output + base
