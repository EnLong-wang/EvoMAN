from dataclasses import dataclass
from typing import Dict, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


def prior_to_rgb_evolution(
    joint_prior: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    scene = joint_prior[:, :, 0:1].float().clamp(0.0, 1.0)
    flat = scene.flatten(start_dim=2)
    max_v = flat.amax(dim=-1, keepdim=True).view(*scene.shape[:2], 1, 1, 1)
    scene = scene / max_v.clamp_min(eps)
    return heatmap_jet_5d(scene)

def heatmap_jet_5d(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)

    r = (1.5 - (4.0 * x - 3.0).abs()).clamp(0.0, 1.0)
    g = (1.5 - (4.0 * x - 2.0).abs()).clamp(0.0, 1.0)
    b = (1.5 - (4.0 * x - 1.0).abs()).clamp(0.0, 1.0)

    return torch.cat([r, g, b], dim=2).clamp(0.0, 1.0)


@dataclass
class JointEvolutionConfig:
    ir_channels: int = 1
    vi_channels: int = 1
    out_channels: int = 1
    hidden_channels: int = 8
    context_ksize: int = 5
    context_weight: float = 0.20


class JointEvolutionPriorNet(nn.Module):
    def __init__(self, cfg: Optional[JointEvolutionConfig] = None):
        super().__init__()
        self.cfg = cfg or JointEvolutionConfig()

        h = self.cfg.hidden_channels
        self.interaction = nn.Sequential(
            nn.Conv2d(4, h, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(4, h), num_channels=h),
            nn.SiLU(inplace=True),
            nn.Conv2d(h, self.cfg.out_channels, 1, 1, 0),
        )

    def forward(
        self,
        ir_prior: Union[torch.Tensor, Dict[str, torch.Tensor]],
        vi_prior: Union[torch.Tensor, Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        ir = self._get_prior(ir_prior)[:, :, 0:1].float().clamp(0.0, 1.0)
        vi = self._get_prior(vi_prior)[:, :, 0:1].float().clamp(0.0, 1.0)

        interaction = self._feature_interaction(ir, vi)
        context = local_average_5d(interaction, self.cfg.context_ksize)
        prior = (interaction + float(self.cfg.context_weight) * context).clamp(0.0, 1.0)

        rgb = prior_to_rgb_evolution(prior)

        return {
            "joint_prior": prior,
            "prior": prior,
            "guidance_prior": prior,
            "visual_prior": prior,
            "scene_change": prior,
            "scene_change_vis": prior,
            "rgb_flow": rgb,
            "ir_component": ir,
            "vi_component": vi,
            "interaction_prior": interaction,
            "context_prior": context.clamp(0.0, 1.0),
        }

    def _feature_interaction(self, ir: torch.Tensor, vi: torch.Tensor) -> torch.Tensor:
        x = torch.cat([ir, vi, ir * vi, (ir - vi).abs()], dim=2)
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        out = torch.sigmoid(self.interaction(x))
        return out.reshape(b, t, self.cfg.out_channels, h, w)

    @staticmethod
    def _get_prior(prior: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> torch.Tensor:
        if isinstance(prior, dict):
            return prior.get("prior", prior.get("joint_prior"))
        return prior


def local_average_5d(x: torch.Tensor, ksize: int) -> torch.Tensor:
    if ksize <= 1:
        return x

    b, t, c, h, w = x.shape
    flat = x.reshape(b * t, c, h, w)
    pad = ksize // 2
    flat = F.avg_pool2d(flat, kernel_size=ksize, stride=1, padding=pad)
    return flat.reshape(b, t, c, h, w)
