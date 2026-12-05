"""Lightweight single-channel RRDBNet generator for 3x super-resolution."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class RRDBNetConfig:
    """Shape and capacity settings for :class:`RRDBNet`."""

    in_channels: int = 1
    out_channels: int = 1
    num_features: int = 32
    growth_channels: int = 16
    num_rrdb_blocks: int = 3
    scale_factor: int = 3
    residual_scale: float = 0.2
    negative_slope: float = 0.2

    def __post_init__(self) -> None:
        for name in (
            "in_channels",
            "out_channels",
            "num_features",
            "growth_channels",
            "num_rrdb_blocks",
            "scale_factor",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 < self.residual_scale <= 1.0:
            raise ValueError("residual_scale must be in (0, 1]")
        if not 0.0 < self.negative_slope < 1.0:
            raise ValueError("negative_slope must be in (0, 1)")

    def as_dict(self) -> dict[str, int | float]:
        """Return a plain serializable config mapping."""
        return asdict(self)


class ResidualDenseBlock(nn.Module):
    """Five-layer densely connected residual block with local feature fusion."""

    def __init__(
        self,
        num_features: int,
        growth_channels: int,
        residual_scale: float = 0.2,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if num_features <= 0 or growth_channels <= 0:
            raise ValueError("feature and growth channel counts must be positive")
        if not 0.0 < residual_scale <= 1.0:
            raise ValueError("residual_scale must be in (0, 1]")
        self.residual_scale = residual_scale
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(num_features + index * growth_channels, growth_channels, 3, padding=1)
                for index in range(4)
            ]
            + [nn.Conv2d(num_features + 4 * growth_channels, num_features, 3, padding=1)]
        )
        self.activation = nn.LeakyReLU(negative_slope=negative_slope, inplace=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = [inputs]
        for conv in self.convs[:-1]:
            features.append(self.activation(conv(torch.cat(features, dim=1))))
        fused = self.convs[-1](torch.cat(features, dim=1))
        return inputs + self.residual_scale * fused


class RRDB(nn.Module):
    """Residual-in-Residual Dense Block containing three RDBs."""

    def __init__(
        self,
        num_features: int,
        growth_channels: int,
        residual_scale: float = 0.2,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                ResidualDenseBlock(
                    num_features,
                    growth_channels,
                    residual_scale=residual_scale,
                    negative_slope=negative_slope,
                )
                for _ in range(3)
            ]
        )
        self.residual_scale = residual_scale

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.residual_scale * self.blocks(inputs)


class RRDBNet(nn.Module):
    """RRDB feature trunk with a configurable PixelShuffle upsampler.

    Inputs and outputs are floating point in the documented normalized DN
    domain. The network does not clamp its predictions.
    """

    def __init__(self, config: RRDBNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or RRDBNetConfig()
        cfg = self.config
        self.conv_first = nn.Conv2d(cfg.in_channels, cfg.num_features, 3, padding=1)
        self.trunk = nn.Sequential(
            *[
                RRDB(
                    cfg.num_features,
                    cfg.growth_channels,
                    residual_scale=cfg.residual_scale,
                    negative_slope=cfg.negative_slope,
                )
                for _ in range(cfg.num_rrdb_blocks)
            ]
        )
        self.trunk_conv = nn.Conv2d(cfg.num_features, cfg.num_features, 3, padding=1)
        self.upsampler = nn.Sequential(
            nn.Conv2d(
                cfg.num_features,
                cfg.num_features * cfg.scale_factor**2,
                3,
                padding=1,
            ),
            nn.PixelShuffle(cfg.scale_factor),
            nn.LeakyReLU(negative_slope=cfg.negative_slope, inplace=False),
        )
        self.conv_hr = nn.Conv2d(cfg.num_features, cfg.num_features, 3, padding=1)
        self.conv_last = nn.Conv2d(cfg.num_features, cfg.out_channels, 3, padding=1)
        self.activation = nn.LeakyReLU(negative_slope=cfg.negative_slope, inplace=False)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, a=self.config.negative_slope)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"RRDBNet expects [B,C,H,W], got shape {tuple(inputs.shape)}")
        if inputs.shape[1] != self.config.in_channels:
            raise ValueError(
                f"RRDBNet expects {self.config.in_channels} input channel(s), got {inputs.shape[1]}"
            )
        features = self.conv_first(inputs)
        features = features + self.trunk_conv(self.trunk(features))
        output = self.conv_last(self.activation(self.conv_hr(self.upsampler(features))))
        expected_height = inputs.shape[-2] * self.config.scale_factor
        expected_width = inputs.shape[-1] * self.config.scale_factor
        if output.shape[-2:] != (expected_height, expected_width):
            raise RuntimeError("PixelShuffle produced an unexpected output shape")
        return output


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count model parameters, optionally limiting the count to trainable ones."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )
