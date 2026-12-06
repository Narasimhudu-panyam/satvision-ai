"""Compact patch discriminator with receptive-field-aware mask propagation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class DiscriminatorConfig:
    """Settings for the single-channel NIR patch discriminator."""

    in_channels: int = 1
    base_features: int = 32
    num_layers: int = 4
    negative_slope: float = 0.2

    def __post_init__(self) -> None:
        if self.in_channels != 1:
            raise ValueError("the PROBA-V NIR discriminator requires one input channel")
        if self.base_features <= 0 or self.num_layers <= 0:
            raise ValueError("base_features and num_layers must be positive")
        if not 0.0 < self.negative_slope < 1.0:
            raise ValueError("negative_slope must be in (0, 1)")

    def as_dict(self) -> dict[str, int | float]:
        """Return a plain serializable mapping."""
        return asdict(self)


class NIRPatchDiscriminator(nn.Module):
    """Single-channel, logits-only PatchGAN discriminator.

    Convolutions are unpadded so every logit has a precisely defined receptive
    field. :meth:`valid_logit_mask` erodes the clear-pixel mask through the
    same receptive fields, excluding logits that could see masked pixels.
    """

    def __init__(self, config: DiscriminatorConfig | None = None) -> None:
        super().__init__()
        self.config = config or DiscriminatorConfig()
        layers: list[nn.Module] = []
        in_channels = self.config.in_channels
        for index in range(self.config.num_layers):
            out_channels = min(self.config.base_features * (2**index), 128)
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=0),
                    nn.LeakyReLU(self.config.negative_slope, inplace=False),
                ]
            )
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Conv2d(in_channels, 1, kernel_size=3, stride=1, padding=0)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != self.config.in_channels:
            raise ValueError(f"discriminator expects [B,1,H,W], got {tuple(image.shape)}")
        minimum = 2 ** (self.config.num_layers + 2) - 1
        if min(image.shape[-2:]) < minimum:
            raise ValueError(f"discriminator requires at least {minimum}x{minimum} image patches")
        return self.classifier(self.features(image))

    def valid_logit_mask(self, valid_mask: torch.Tensor) -> torch.Tensor:
        """Return logits whose full receptive field contains only valid pixels."""
        if valid_mask.ndim != 4 or valid_mask.shape[1] != 1:
            raise ValueError("valid_mask must have shape [B,1,H,W]")
        value = valid_mask.to(dtype=torch.float32)
        for _ in range(self.config.num_layers):
            value = F.avg_pool2d(value, kernel_size=3, stride=2, padding=0)
        value = F.avg_pool2d(value, kernel_size=3, stride=1, padding=0)
        return value >= (1.0 - 1e-6)
