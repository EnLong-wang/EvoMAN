from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FusionLossConfig:
    intensity_weight: float = 1.0
    gradient_weight: float = 10.0
    temporal_weight: float = 0.5
    clamp_fused: bool = True

    event_structure_weight: float = 1.0

    event_eps: float = 1e-6
    dynamic_prior_threshold: float = 0.05


class FusionLoss(nn.Module):
    def __init__(self, cfg: Optional[FusionLossConfig] = None):
        super().__init__()

        self.cfg = cfg or FusionLossConfig()
        self.sobel = SobelXY()

    def forward(
        self,
        output: Dict[str, torch.Tensor],
        ir: torch.Tensor,
        vi: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if "fused" not in output:
            raise KeyError("output must contain key 'fused'")

        fused = output["fused"]

        fused = fused.float()
        if self.cfg.clamp_fused:
            fused = fused.clamp(0.0, 1.0)
        ir = ir.float().clamp(0.0, 1.0)
        vi = vi.float().clamp(0.0, 1.0)

        valid_mask_5d = make_valid_mask_5d(valid_mask, fused)

        loss_intensity = self.intensity_loss(
            fused=fused,
            ir=ir,
            vi=vi,
            mask=valid_mask_5d,
        )

        loss_gradient = self.gradient_loss(
            fused=fused,
            ir=ir,
            vi=vi,
            mask=valid_mask_5d,
        )

        loss_temporal = self.temporal_loss(
            fused=fused,
            ir=ir,
            vi=vi,
            evolution_prior=output.get("enhanced_prior"),
            valid_mask=valid_mask,
        )


        loss_total = (
            self.cfg.intensity_weight * loss_intensity
            + self.cfg.gradient_weight * loss_gradient
            + self.cfg.temporal_weight * loss_temporal

        )

        return {
            "loss_total": loss_total,
            "loss_intensity": loss_intensity,
            "loss_gradient": loss_gradient,
            "loss_temporal": loss_temporal,

        }

    def intensity_loss(
        self,
        fused: torch.Tensor,
        ir: torch.Tensor,
        vi: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        boost_vi = torch.clamp(vi + 0.08, 0.0, 1.0)
        boost_ir = torch.clamp(ir + 0.08, 0.0, 1.0)
        target = torch.maximum(boost_ir, boost_vi)

        loss = (fused - target).abs()
        return masked_mean(loss, mask)

    def gradient_loss(
        self,
        fused: torch.Tensor,
        ir: torch.Tensor,
        vi: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fused_gx, fused_gy = self.sobel(fused)
        ir_gx, ir_gy = self.sobel(ir)
        vi_gx, vi_gy = self.sobel(vi)

        target_gx = torch.maximum(ir_gx, vi_gx)
        target_gy = torch.maximum(ir_gy, vi_gy)
        loss = (fused_gx - target_gx).abs() + (fused_gy - target_gy).abs()

        return masked_mean(loss, mask)

    def temporal_loss(
        self,
        fused: torch.Tensor,
        ir: torch.Tensor,
        vi: torch.Tensor,
        evolution_prior: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if fused.shape[1] <= 1:
            return fused.new_tensor(0.0)

        fused_change = fused[:, 1:] - fused[:, :-1]
        ir_change = ir[:, 1:] - ir[:, :-1]
        vi_change = vi[:, 1:] - vi[:, :-1]

        if valid_mask is None:
            pair_mask = None
        else:
            pair_mask = valid_mask[:, 1:].bool() & valid_mask[:, :-1].bool()
            pair_mask = pair_mask[:, :, None, None, None].to(
                device=fused.device,
                dtype=fused.dtype,
            )

        if evolution_prior is None:
            loss = (fused_change - ir_change).abs() + (fused_change - vi_change).abs()
            return masked_mean(loss, pair_mask)

        if evolution_prior.shape[-2:] != fused.shape[-2:]:
            evolution_prior = resize_5d(evolution_prior, fused.shape[-2:])

        prior = evolution_prior.detach().float().clamp(0.0, 1.0)
        background = prior.flatten(start_dim=-2).median(dim=-1, keepdim=True).values.unsqueeze(-1)
        dynamic_frame_mask = (
            background - prior > float(self.cfg.dynamic_prior_threshold)
        ).to(device=fused.device, dtype=fused.dtype)
        static_frame_mask = 1.0 - dynamic_frame_mask

        if valid_mask is not None:
            frame_mask = make_valid_mask_5d(valid_mask, fused)
            static_frame_mask = static_frame_mask * frame_mask

        static_ref = (
            fused * static_frame_mask
        ).sum(dim=1, keepdim=True) / static_frame_mask.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1.0)
        static_loss = (fused - static_ref).abs()

        dynamic_mask = torch.maximum(
            dynamic_frame_mask[:, 1:],
            dynamic_frame_mask[:, :-1],
        )

        source_dynamic = torch.maximum(ir_change.abs(), vi_change.abs())
        dynamic_loss = (fused_change.abs() - source_dynamic).abs()

        if pair_mask is not None:
            dynamic_mask = dynamic_mask * pair_mask

        static_value = masked_mean(static_loss, static_frame_mask)
        dynamic_value = masked_mean(dynamic_loss, dynamic_mask)

        return static_value + dynamic_value

    def event_prior_loss(
        self,
        output: Dict[str, torch.Tensor],
        vi: torch.Tensor,
        event: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if event is None:
            return vi.new_tensor(0.0)

        if "vi_prior" not in output:
            return vi.new_tensor(0.0)

        vi_prior = output["vi_prior"]

        if vi_prior.shape[-2:] != vi.shape[-2:]:
            vi_prior = resize_5d(vi_prior, vi.shape[-2:])

        pred_structure = vi_prior[:, :, 0:1].clamp(0.0, 1.0)

        target = self.event_to_target(event=event, vi=vi)

        mask = make_valid_mask_5d(valid_mask, vi)

        loss_structure = masked_mean(
            (pred_structure - target["event_structure"]).abs(),
            mask,
        )

        return self.cfg.event_structure_weight * loss_structure

    def event_to_target(
        self,
        event: torch.Tensor,
        vi: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        event = event.float()

        if event.shape[-2:] != vi.shape[-2:]:
            event = resize_5d(event, vi.shape[-2:])

        event_abs = event.abs()

        event_activity = event_abs.mean(dim=2, keepdim=True)
        event_activity = denoise_event_activity(event_activity)
        event_activity = compress_positive_map(
            event_activity,
            eps=self.cfg.event_eps,
        )

        vi_gx, vi_gy = self.sobel(vi)
        vi_edge = vi_gx + vi_gy
        prev_edge = torch.cat([vi_edge[:, :1], vi_edge[:, :-1]], dim=1)
        edge_change = (vi_edge - prev_edge).abs()
        edge_change = normalize_per_frame(edge_change)

        event_structure = 0.6 * event_activity + 0.4 * edge_change
        event_structure = event_structure.clamp(0.0, 1.0)

        return {
            "event_structure": event_structure.detach(),
        }

class SobelXY(nn.Module):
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
            gx, gy = self._forward_2d(x_2d)
            return gx.reshape(b, t, 1, h, w), gy.reshape(b, t, 1, h, w)

        if x.ndim == 4:
            return self._forward_2d(x)

        gx, gy = self._forward_2d(x.reshape(-1, 1, x.shape[-2], x.shape[-1]))
        return gx.reshape_as(x), gy.reshape_as(x)

    def _forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)

        kx = self.kernel_x.to(device=x.device, dtype=x.dtype)
        ky = self.kernel_y.to(device=x.device, dtype=x.dtype)

        x = F.pad(x, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(x, kx)
        gy = F.conv2d(x, ky)

        return gx.abs(), gy.abs()


def masked_mean(
    x: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if mask is None:
        return x.mean()

    mask = mask.to(device=x.device, dtype=x.dtype)

    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)

    mask = mask.expand_as(x)
    return (x * mask).sum() / mask.sum().clamp_min(1.0)


def make_valid_mask_5d(
    valid_mask: Optional[torch.Tensor],
    reference: torch.Tensor,
) -> Optional[torch.Tensor]:
    if valid_mask is None:
        return None

    return valid_mask[:, :, None, None, None].to(
        device=reference.device,
        dtype=reference.dtype,
    )


def resize_5d(
    x: torch.Tensor,
    spatial_size,
) -> torch.Tensor:
    b, t, c, h, w = x.shape

    x_2d = x.reshape(b * t, c, h, w)
    x_2d = F.interpolate(
        x_2d,
        size=spatial_size,
        mode="bilinear",
        align_corners=False,
    )

    return x_2d.reshape(b, t, c, spatial_size[0], spatial_size[1])


def compress_positive_map(
    x: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    x = x.clamp_min(0.0)

    flat = x.flatten(start_dim=2)
    scale = flat.mean(dim=-1, keepdim=True) + 2.0 * flat.std(dim=-1, keepdim=True)
    scale = scale.clamp_min(eps)

    scale = scale.view(*x.shape[:2], 1, 1, 1)

    return (x / (x + scale)).clamp(0.0, 1.0)


def denoise_event_activity(
    event_activity: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    b, t, c, h, w = event_activity.shape
    x = event_activity.reshape(b * t, c, h, w).clamp_min(0.0)

    local_mean = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    local_support = F.avg_pool2d((x > eps).float(), kernel_size=3, stride=1, padding=1)

    flat = x.flatten(start_dim=1)
    threshold = flat.mean(dim=1, keepdim=True) + flat.std(dim=1, keepdim=True)
    threshold = threshold.view(b * t, 1, 1, 1)

    keep = (x >= threshold) & (local_support >= (2.0 / 9.0))
    x = torch.where(keep, 0.7 * x + 0.3 * local_mean, x.new_zeros(()))

    return x.reshape(b, t, c, h, w)


def normalize_per_frame(
    x: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    b, t, c, h, w = x.shape

    flat = x.flatten(start_dim=2)

    min_v = flat.min(dim=-1, keepdim=True).values
    max_v = flat.max(dim=-1, keepdim=True).values

    y = (flat - min_v) / (max_v - min_v + eps)

    return y.view(b, t, c, h, w).clamp(0.0, 1.0)
