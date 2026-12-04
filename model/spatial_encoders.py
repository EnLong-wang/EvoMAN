from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn


@dataclass
class SpatialEncoderConfig:
    in_channels: int = 1
    base_channels: int = 32
    num_levels: int = 3
    use_gn: bool = True


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        use_gn: bool = True,
    ):
        super().__init__()

        padding = kernel_size // 2

        layers = [
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=not use_gn,
            )
        ]

        if use_gn:
            layers.append(
                nn.GroupNorm(
                    num_groups=min(8, out_ch),
                    num_channels=out_ch,
                )
            )

        layers.append(nn.SiLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, use_gn: bool = True):
        super().__init__()

        self.body = nn.Sequential(
            ConvNormAct(channels, channels, 3, 1, use_gn),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=not use_gn),
        )

        self.norm = (
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
            if use_gn
            else nn.Identity()
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.norm(self.body(x)))


class DownsampleBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        use_gn: bool = True,
    ):
        super().__init__()

        self.block = nn.Sequential(
            ConvNormAct(in_ch, out_ch, 3, 2, use_gn),
            ResidualBlock(out_ch, use_gn),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ModalityEncoder(nn.Module):
    def __init__(self, cfg: SpatialEncoderConfig):
        super().__init__()

        if cfg.num_levels != 3:
            raise ValueError("Current implementation expects num_levels=3")

        c = cfg.base_channels

        self.stem = nn.Sequential(
            ConvNormAct(cfg.in_channels, c, 3, 1, cfg.use_gn),
            ResidualBlock(c, cfg.use_gn),
        )

        self.down1 = DownsampleBlock(c, c * 2, cfg.use_gn)
        self.down2 = DownsampleBlock(c * 2, c * 4, cfg.use_gn)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)

        feat1 = self.stem(x)
        feat2 = self.down1(feat1)
        feat3 = self.down2(feat2)

        feat1 = feat1.reshape(b, t, feat1.shape[1], feat1.shape[2], feat1.shape[3])
        feat2 = feat2.reshape(b, t, feat2.shape[1], feat2.shape[2], feat2.shape[3])
        feat3 = feat3.reshape(b, t, feat3.shape[1], feat3.shape[2], feat3.shape[3])

        return [feat1, feat2, feat3]


class DualSpatialEncoder(nn.Module):
    def __init__(self, cfg: Optional[SpatialEncoderConfig] = None):
        super().__init__()

        self.cfg = cfg or SpatialEncoderConfig()

        self.ir_encoder = ModalityEncoder(self.cfg)
        self.vi_encoder = ModalityEncoder(self.cfg)

    def forward(
        self,
        ir: torch.Tensor,
        vi: torch.Tensor,
    ) -> Dict[str, List[torch.Tensor]]:
        ir = ir.float().clamp(0.0, 1.0)
        vi = vi.float().clamp(0.0, 1.0)

        ir_feats = self.ir_encoder(ir)
        vi_feats = self.vi_encoder(vi)

        return {
            "ir_feats": ir_feats,
            "vi_feats": vi_feats,
        }
