from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from .evolution_memory import UsageGuidedEvolutionFeatureMemory


@dataclass
class PriorGuidedFusionConfig:
    base_channels: int = 32
    num_levels: int = 3
    prior_channels: int = 1
    use_gn: bool = True
    prior_mod_strength: float = 0.20
    refine_strength: float = 0.10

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

class PriorProjector(nn.Module):
    def __init__(
        self,
        prior_channels: int,
        out_channels: int,
        use_gn: bool = True,
    ):
        super().__init__()

        self.project = nn.Sequential(
            ConvNormAct(prior_channels, out_channels, 3, 1, use_gn),
            ResidualBlock(out_channels, use_gn),
        )

    def forward(
        self,
        prior: torch.Tensor,
        spatial_size: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = prior.shape

        prior_2d = prior.reshape(b * t, c, h, w)

        if (h, w) != spatial_size:
            prior_2d = F.interpolate(
                prior_2d,
                size=spatial_size,
                mode="bilinear",
                align_corners=False,
            )

        prior_raw = prior_2d.reshape(b, t, c, spatial_size[0], spatial_size[1])
        prior_feat = self.project(prior_2d)
        prior_feat = prior_feat.reshape(
            b,
            t,
            prior_feat.shape[1],
            prior_feat.shape[2],
            prior_feat.shape[3],
        )

        return prior_feat, prior_raw

def flatten_bt(x: torch.Tensor) -> torch.Tensor:
    b, t, c, h, w = x.shape
    return x.reshape(b * t, c, h, w)

def unflatten_bt(x: torch.Tensor, b: int, t: int) -> torch.Tensor:
    return x.reshape(b, t, x.shape[1], x.shape[2], x.shape[3])


class SimplePriorInteractionBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        prior_channels: int = 1,
        use_gn: bool = True,
    ):
        super().__init__()

        self.base_fuse = ConvNormAct(channels * 2, channels, 3, 1, use_gn)
        self.interact = nn.Sequential(
            ConvNormAct(channels * 2 + prior_channels, channels, 3, 1, use_gn),
            nn.Conv2d(channels, channels, 1, 1, 0),
        )

        self.memory_q = nn.Conv2d(channels, channels, 1, 1, 0, bias=False)
        self.memory_k = nn.Conv2d(channels, channels, 1, 1, 0, bias=False)
        self.memory_v = nn.Conv2d(channels, channels, 1, 1, 0, bias=False)
        self.memory_out = nn.Conv2d(channels, channels, 1, 1, 0)

    def forward(
        self,
        ir_feat: torch.Tensor,
        vi_feat: torch.Tensor,
        prior_feat: torch.Tensor,
        prior_raw: torch.Tensor,
        memory_feat: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        b, t, c, h, w = ir_feat.shape

        ir = flatten_bt(ir_feat)
        vi = flatten_bt(vi_feat)
        pf = flatten_bt(prior_feat)
        pr = flatten_bt(prior_raw).clamp(0.0, 1.0)

        base = self.base_fuse(torch.cat([ir, vi], dim=1))
        interaction = self.interact(torch.cat([base, pf, pr], dim=1))
        prior_guided = base + interaction

        if memory_feat is None:
            fused = prior_guided
        else:
            mf = flatten_bt(memory_feat)
            q = self.memory_q(prior_guided)
            k = self.memory_k(mf)
            v = self.memory_v(mf)
            attn = torch.sigmoid((q * k).sum(dim=1, keepdim=True) / (max(c, 1) ** 0.5))
            fused = prior_guided + self.memory_out(attn * v)

        return {
            "fused": unflatten_bt(fused, b, t),
            "prior_guided": unflatten_bt(prior_guided, b, t),
            "interaction": unflatten_bt(interaction, b, t),
        }


class MultiScaleMemoryEncoder(nn.Module):
    def __init__(
        self,
        channels: List[int],
        memory_channels: int = 4,
        memory_size: int = 64,
        use_gn: bool = True,
    ):
        super().__init__()

        self.memory_size = memory_size
        self.proj = nn.ModuleList(
            [ConvNormAct(ch, memory_channels, 1, 1, use_gn) for ch in channels]
        )
        self.fuse = nn.Sequential(
            ConvNormAct(memory_channels * len(channels), memory_channels, 3, 1, use_gn),
            ResidualBlock(memory_channels, use_gn),
            nn.Conv2d(memory_channels, memory_channels, 1, 1, 0),
        )

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        b, t = feats[0].shape[:2]
        encoded = []

        for feat, proj in zip(feats, self.proj):
            x = flatten_bt(feat)
            x = proj(x)

            if x.shape[-2:] != (self.memory_size, self.memory_size):
                x = F.interpolate(
                    x,
                    size=(self.memory_size, self.memory_size),
                    mode="bilinear",
                    align_corners=False,
                )

            encoded.append(x)

        memory = self.fuse(torch.cat(encoded, dim=1))
        return unflatten_bt(memory, b, t)


class MultiScaleMemoryDecoder(nn.Module):
    def __init__(
        self,
        channels: List[int],
        memory_channels: int = 4,
        use_gn: bool = True,
    ):
        super().__init__()

        self.decode = nn.ModuleList(
            [
                nn.Sequential(
                    ConvNormAct(memory_channels, ch, 3, 1, use_gn),
                    ResidualBlock(ch, use_gn),
                )
                for ch in channels
            ]
        )

    def forward(
        self,
        memory_feat: torch.Tensor,
        spatial_sizes: List[torch.Size],
    ) -> List[torch.Tensor]:
        b, t = memory_feat.shape[:2]
        memory_2d = flatten_bt(memory_feat)
        decoded = []

        for block, spatial_size in zip(self.decode, spatial_sizes):
            x = block(memory_2d)

            if x.shape[-2:] != tuple(spatial_size):
                x = F.interpolate(
                    x,
                    size=tuple(spatial_size),
                    mode="bilinear",
                    align_corners=False,
                )

            decoded.append(unflatten_bt(x, b, t))

        return decoded


class PriorGuidedFusion(nn.Module):
    def __init__(self, cfg: Optional[PriorGuidedFusionConfig] = None):
        super().__init__()

        self.cfg = cfg or PriorGuidedFusionConfig()

        if self.cfg.num_levels != 3:
            raise ValueError("Current implementation expects num_levels=3")

        c = self.cfg.base_channels
        channels = [c, c * 2, c * 4]
        self.memory_channels = 4
        self.memory_size = 64

        self.prior_projectors = nn.ModuleList(
            [
                PriorProjector(
                    prior_channels=self.cfg.prior_channels,
                    out_channels=ch,
                    use_gn=self.cfg.use_gn,
                )
                for ch in channels
            ]
        )

        self.fusion_blocks = nn.ModuleList(
            [
                SimplePriorInteractionBlock(
                    channels=ch,
                    prior_channels=self.cfg.prior_channels,
                    use_gn=self.cfg.use_gn,
                )
                for ch in channels
            ]
        )

        self.memory_value_encoder = MultiScaleMemoryEncoder(
            channels=channels,
            memory_channels=self.memory_channels,
            memory_size=self.memory_size,
            use_gn=self.cfg.use_gn,
        )
        self.memory_feature_decoder = MultiScaleMemoryDecoder(
            channels=channels,
            memory_channels=self.memory_channels,
            use_gn=self.cfg.use_gn,
        )

    def forward(
        self,
        ir_feats: List[torch.Tensor],
        vi_feats: List[torch.Tensor],
        enhanced_prior: torch.Tensor,
        feature_memory: Optional[UsageGuidedEvolutionFeatureMemory] = None,
        seq_names: Optional[Sequence[str]] = None,
        reset_memory: Optional[Union[bool, Sequence[bool], torch.Tensor]] = None,
        update_memory: bool = True,
    ) -> Dict[str, List[torch.Tensor]]:
        prior_feats = []
        prior_raws = []
        spatial_sizes = []

        for level, ir_feat in enumerate(ir_feats):
            spatial_size = ir_feat.shape[-2:]
            prior_feat, prior_raw = self.prior_projectors[level](
                enhanced_prior,
                spatial_size=spatial_size,
            )
            prior_feats.append(prior_feat)
            prior_raws.append(prior_raw)
            spatial_sizes.append(spatial_size)

        memory_feat = None
        memory_read_info = None
        memory_features = None

        if feature_memory is not None:
            memory_out = feature_memory.read(
                key_feat=prior_feats[0],
                seq_names=seq_names,
                reset_memory=reset_memory,
            )
            memory_feat = memory_out["memory_feature"]
            memory_read_info = memory_out["read_info"]
            memory_features = self.memory_feature_decoder(memory_feat, spatial_sizes)

        fused_feats = []
        prior_guided_feats = []
        interactions = []

        for level, (ir_feat, vi_feat) in enumerate(zip(ir_feats, vi_feats)):
            out = self.fusion_blocks[level](
                ir_feat=ir_feat,
                vi_feat=vi_feat,
                prior_feat=prior_feats[level],
                prior_raw=prior_raws[level],
                memory_feat=None if memory_features is None else memory_features[level],
            )

            fused_feats.append(out["fused"])
            prior_guided_feats.append(out["prior_guided"])
            interactions.append(out["interaction"])

        memory_value = None

        if feature_memory is not None and update_memory:
            memory_value = self.memory_value_encoder(prior_guided_feats)
            feature_memory.write(
                key_feat=prior_feats[0],
                value_feat=memory_value,
                seq_names=seq_names,
            )

        output = {
            "fused_feats": fused_feats,
            "ir_weights": [],
            "vi_weights": [],
            "prior_guided_feats": prior_guided_feats,
            "prior_interactions": interactions,
        }

        if memory_read_info is not None:
            output["memory_read_info"] = memory_read_info
            output["memory_features"] = [] if memory_features is None else memory_features
            output["memory_embedding"] = memory_feat

        if memory_value is not None:
            output["memory_value"] = memory_value

        return output
