from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FusionDecoderConfig:
    base_channels: int = 32
    out_channels: int = 1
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
                kernel_size,
                stride,
                padding,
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


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        use_gn: bool = True,
    ):
        super().__init__()

        self.proj = ConvNormAct(in_ch, out_ch, 1, 1, use_gn)

        self.refine = nn.Sequential(
            ConvNormAct(out_ch + skip_ch, out_ch, 3, 1, use_gn),
            ResidualBlock(out_ch, use_gn),
            ResidualBlock(out_ch, use_gn),
        )

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = self.proj(x)
        x = torch.cat([x, skip], dim=1)

        return self.refine(x)


class FusionDecoder(nn.Module):
    def __init__(self, cfg: Optional[FusionDecoderConfig] = None):
        super().__init__()

        self.cfg = cfg or FusionDecoderConfig()

        c = self.cfg.base_channels

        self.decode_l3_l2 = DecoderBlock(
            in_ch=c * 4,
            skip_ch=c * 2,
            out_ch=c * 2,
            use_gn=self.cfg.use_gn,
        )

        self.decode_l2_l1 = DecoderBlock(
            in_ch=c * 2,
            skip_ch=c,
            out_ch=c,
            use_gn=self.cfg.use_gn,
        )

        self.head = nn.Sequential(
            ConvNormAct(c, c, 3, 1, self.cfg.use_gn),
            ResidualBlock(c, self.cfg.use_gn),
            nn.Conv2d(c, self.cfg.out_channels, 3, 1, 1),
        )

    def forward(self, fused_feats: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        f1, f2, f3 = fused_feats

        b, t = f1.shape[:2]

        f1_2d = flatten_bt(f1)
        f2_2d = flatten_bt(f2)
        f3_2d = flatten_bt(f3)

        d2 = self.decode_l3_l2(f3_2d, f2_2d)
        d1 = self.decode_l2_l1(d2, f1_2d)

        fused = F.relu(self.head(d1))

        fused = unflatten_bt(fused, b, t)
        decoder_feat = unflatten_bt(d1, b, t)

        return {
            "fused": fused,
            "decoder_feat": decoder_feat,
        }

def flatten_bt(x: torch.Tensor) -> torch.Tensor:
    b, t, c, h, w = x.shape
    return x.reshape(b * t, c, h, w)


def unflatten_bt(x: torch.Tensor, b: int, t: int) -> torch.Tensor:
    return x.reshape(b, t, x.shape[1], x.shape[2], x.shape[3])
