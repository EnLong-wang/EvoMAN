from dataclasses import dataclass
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class ResidualBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()

        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(8, ch), num_channels=ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(8, ch), num_channels=ch),
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.body(x))

class SobelLayer(nn.Module):
    def __init__(self):
        super().__init__()

        kernel_x = torch.tensor(
            [
                [-1.0, 0.0, 1.0],
                [-2.0, 0.0, 2.0],
                [-1.0, 0.0, 1.0],
            ]
        ).view(1, 1, 3, 3)

        kernel_y = torch.tensor(
            [
                [-1.0, -2.0, -1.0],
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 1.0],
            ]
        ).view(1, 1, 3, 3)

        self.register_buffer("kernel_x", kernel_x)
        self.register_buffer("kernel_y", kernel_y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            x_2d = x.reshape(b * t, c, h, w)
            edge = self._forward_2d(x_2d)
            return edge.reshape(b, t, 1, h, w)

        if x.ndim == 4:
            return self._forward_2d(x)

        return self._forward_2d(x)

    def _forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)

        kx = self.kernel_x.to(device=x.device, dtype=x.dtype)
        ky = self.kernel_y.to(device=x.device, dtype=x.dtype)

        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)

        edge = torch.sqrt(gx * gx + gy * gy + 1e-6)

        return edge.clamp(0.0, 1.0)


@dataclass
class VisibleEventPriorConfig:
    in_channels: int = 2
    base_channels: int = 32
    out_channels: int = 1
    use_causal: bool = True


class VisibleEventPriorNet(nn.Module):
    def __init__(self, cfg: Optional[VisibleEventPriorConfig] = None):
        super().__init__()

        self.cfg = cfg or VisibleEventPriorConfig()

        c = self.cfg.base_channels

        self.sobel = SobelLayer()
        self.stem = ConvBlock(self.cfg.in_channels, c)

        self.enc1 = nn.Sequential(
            ResidualBlock(c),
            ResidualBlock(c),
        )

        self.down1 = nn.Conv2d(c, c * 2, 3, 2, 1)
        self.enc2 = nn.Sequential(
            ResidualBlock(c * 2),
            ResidualBlock(c * 2),
        )

        self.down2 = nn.Conv2d(c * 2, c * 4, 3, 2, 1)
        self.bottleneck = nn.Sequential(
            ResidualBlock(c * 4),
            ResidualBlock(c * 4),
            ResidualBlock(c * 4),
        )

        self.up2 = nn.Conv2d(c * 4, c * 2, 1)
        self.dec2 = ConvBlock(c * 4, c * 2)

        self.up1 = nn.Conv2d(c * 2, c, 1)
        self.dec1 = ConvBlock(c * 2, c)

        self.refine = nn.Sequential(
            ResidualBlock(c),
            ResidualBlock(c),
        )

        self.head = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, self.cfg.out_channels, 1, 1, 0),
        )

    def forward(self, vi: torch.Tensor) -> Dict[str, torch.Tensor]:
        vi = vi.float().clamp(0.0, 1.0)

        x = self._make_input(vi)

        b, t, c_in, h, w = x.shape
        x = x.reshape(b * t, c_in, h, w)

        prior = self._forward_2d(x)
        prior = prior.reshape(b, t, self.cfg.out_channels, h, w)

        event_structure = torch.sigmoid(prior[:, :, 0:1])

        return {
            "prior": event_structure,
            "event_structure": event_structure,
        }

    def _forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem(x)

        e1 = self.enc1(s)

        e2_in = self.down1(e1)
        e2 = self.enc2(e2_in)

        b_in = self.down2(e2)
        b = self.bottleneck(b_in)

        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.up2(u2)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.up1(u1)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        r = self.refine(d1)

        return self.head(r)

    def _make_input(self, vi: torch.Tensor) -> torch.Tensor:
        if self.cfg.use_causal:
            prev = torch.cat([vi[:, :1], vi[:, :-1]], dim=1)
            diff = vi - prev
        else:
            prev = torch.cat([vi[:, :1], vi[:, :-1]], dim=1)
            nxt = torch.cat([vi[:, 1:], vi[:, -1:]], dim=1)
            diff = 0.5 * (nxt - prev)

        abs_diff = diff.abs()
        edge = self.sobel(vi)

        return torch.cat([abs_diff, edge], dim=2)
