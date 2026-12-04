from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Union

import torch
from torch import nn

from .decoder import FusionDecoder, FusionDecoderConfig
from .evolution_memory import EvolutionFeatureMemoryConfig, UsageGuidedEvolutionFeatureMemory
from .ir_motion_prior import InfraredMotionPriorExtractor
from .joint_evolution_prior import JointEvolutionPriorNet, prior_to_rgb_evolution
from .prior_guided_fusion import PriorGuidedFusion, PriorGuidedFusionConfig
from .spatial_encoders import DualSpatialEncoder, SpatialEncoderConfig
from .vi_event_prior import VisibleEventPriorConfig, VisibleEventPriorNet


@dataclass
class FusionModelConfig:
    base_channels: int = 24
    use_memory: bool = True
    freeze_ir_prior: bool = True
    memory_capacity: int = 100


class EvolutionGuidedFusionModel(nn.Module):
    def __init__(
        self,
        cfg: Optional[FusionModelConfig] = None,
        memory_cfg: Optional[EvolutionFeatureMemoryConfig] = None,
        fusion_cfg: Optional[PriorGuidedFusionConfig] = None,
    ):
        super().__init__()
        self.cfg = cfg or FusionModelConfig()
        base_channels = self.cfg.base_channels
        self.spatial_encoder = DualSpatialEncoder(SpatialEncoderConfig(base_channels=base_channels))

        self.ir_prior_net = InfraredMotionPriorExtractor()
        self.vi_prior_net = VisibleEventPriorNet(
            VisibleEventPriorConfig(base_channels=base_channels)
        )
        self.joint_prior_net = JointEvolutionPriorNet()
        self.memory = UsageGuidedEvolutionFeatureMemory(
            memory_cfg or EvolutionFeatureMemoryConfig(capacity=self.cfg.memory_capacity)
        )
        self.prior_guided_fusion = PriorGuidedFusion(
            fusion_cfg or PriorGuidedFusionConfig(base_channels=base_channels)
        )
        self.decoder = FusionDecoder(
            FusionDecoderConfig(base_channels=base_channels)
        )

        if self.cfg.freeze_ir_prior:
            self._freeze_module(self.ir_prior_net)

    def forward(
        self,
        vi: torch.Tensor,
        ir: Optional[torch.Tensor] = None,
        ir_prior: Optional[torch.Tensor] = None,
        seq_names: Optional[Sequence[str]] = None,
        reset_memory: Optional[Union[bool, Sequence[bool], torch.Tensor]] = None,
        use_memory: Optional[bool] = None,
        update_memory: bool = True,
        return_intermediate: Optional[bool] = None,
        mode: str = "fusion",
    ) -> Dict[str, torch.Tensor]:
        if mode == "vi_prior":
            vi = vi.float().clamp(0.0, 1.0)
            return {"vi_prior": self.vi_prior_net(vi)["prior"]}

        if ir is None:
            raise ValueError("ir is required when mode='fusion'")

        use_memory = self.cfg.use_memory if use_memory is None else use_memory
        return_intermediate = False if return_intermediate is None else return_intermediate

        ir = ir.float().clamp(0.0, 1.0)
        vi = vi.float().clamp(0.0, 1.0)

        ir_prior_out = self._extract_ir_prior(
            ir,
            reset_memory,
            ir_prior=ir_prior,
            seq_names=seq_names,
            debug=return_intermediate,
        )
        vi_prior_out = self._extract_vi_prior(vi)
        joint_out = self._build_joint_prior(ir_prior_out, vi_prior_out)
        joint_prior = joint_out["joint_prior"]
        enhanced_prior = joint_prior
        memory_prior = torch.zeros_like(joint_prior)

        spatial_out = self.spatial_encoder(ir, vi)
        fusion_out = self.prior_guided_fusion(
            ir_feats=spatial_out["ir_feats"],
            vi_feats=spatial_out["vi_feats"],
            enhanced_prior=enhanced_prior,
            feature_memory=self.memory if use_memory else None,
            seq_names=seq_names,
            reset_memory=reset_memory,
            update_memory=update_memory,
        )

        decoder_out = self.decoder(fusion_out["fused_feats"])

        output = {
            "fused": decoder_out["fused"],
            "vi_prior": vi_prior_out["prior"],
            "enhanced_prior": enhanced_prior,
        }

        if not return_intermediate:
            return output

        output.update(
            {
                "ir_prior": ir_prior_out["prior"],
                "vi_prior": vi_prior_out["prior"],
                "joint_prior": joint_prior,
                "joint_vis_prior": joint_out.get("visual_prior", joint_prior),
                "enhanced_prior": enhanced_prior,
                "memory_prior": memory_prior,
                "joint_rgb": joint_out["rgb_flow"],
                "enhanced_rgb": prior_to_rgb_evolution(enhanced_prior),
                "ir_feats": spatial_out["ir_feats"],
                "vi_feats": spatial_out["vi_feats"],
                "fused_feats": fusion_out["fused_feats"],
                "decoder_feat": decoder_out["decoder_feat"],
                "fusion_info": {
                    "ir_weights": fusion_out.get("ir_weights", []),
                    "vi_weights": fusion_out.get("vi_weights", []),
                    "memory_features": fusion_out.get("memory_features", []),
                    "prior_interactions": fusion_out.get("prior_interactions", []),
                },
            }
        )

        if "memory_read_info" in fusion_out:
            output["memory_info"] = {
                "read_info": fusion_out["memory_read_info"],
            }

        output["ir_prior_info"] = {
            key: value
            for key, value in ir_prior_out.items()
            if key != "prior"
        }

        output["vi_prior_info"] = {
            key: value
            for key, value in vi_prior_out.items()
            if key != "prior"
        }

        output["joint_prior_info"] = {
            key: value
            for key, value in joint_out.items()
            if key not in {
                "prior",
                "joint_prior",
                "guidance_prior",
                "visual_prior",
                "scene_change",
                "scene_change_vis",
                "rgb_flow",
            }
        }

        return output

    def reset_memory(self, seq_name: Optional[str] = None) -> None:
        self.memory.reset(seq_name)

    def reset_ir_prior(self) -> None:
        self.ir_prior_net.reset()

    def reset_states(self, seq_name: Optional[str] = None) -> None:
        self.reset_memory(seq_name)
        self.reset_ir_prior()

    def _extract_ir_prior(
        self,
        ir: torch.Tensor,
        reset_memory: Optional[Union[bool, Sequence[bool], torch.Tensor]],
        ir_prior: Optional[torch.Tensor] = None,
        seq_names: Optional[Sequence[str]] = None,
        debug: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if ir_prior is not None:
            ir_prior = ir_prior.to(device=ir.device)
            return {"prior": self._normalize_ir_core_prior(ir_prior)}

        if self.cfg.freeze_ir_prior:
            with torch.no_grad():
                output = self.ir_prior_net(
                    ir,
                    reset_memory=reset_memory,
                    seq_names=seq_names,
                    debug=debug,
                )
                return self._normalize_ir_prior_output(output)

        output = self.ir_prior_net(
            ir,
            reset_memory=reset_memory,
            seq_names=seq_names,
            debug=debug,
        )
        return self._normalize_ir_prior_output(output)

    def _extract_vi_prior(self, vi: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.vi_prior_net(vi)

    def _build_joint_prior(
        self,
        ir_prior_out: Dict[str, torch.Tensor],
        vi_prior_out: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return self.joint_prior_net(
            ir_prior=ir_prior_out["prior"],
            vi_prior=vi_prior_out["prior"],
        )

    @staticmethod
    def _normalize_ir_core_prior(ir_prior: torch.Tensor) -> torch.Tensor:
        if ir_prior.shape[2] == 1:
            return ir_prior.float().clamp(0.0, 1.0)


        return ir_prior[:, :, 0:1].float().clamp(0.0, 1.0)

    def _normalize_ir_prior_output(self, output: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        output = dict(output)
        output["prior"] = self._normalize_ir_core_prior(output["prior"])
        return output

    @staticmethod
    def _freeze_module(module: nn.Module) -> None:
        module.eval()

        for param in module.parameters():
            param.requires_grad_(False)


def build_fusion_model(
    base_channels: int = 24,
    use_memory: bool = True,
    memory_capacity: int = 100,
) -> EvolutionGuidedFusionModel:
    cfg = FusionModelConfig(
        base_channels=base_channels,
        use_memory=use_memory,
        memory_capacity=memory_capacity,
    )

    return EvolutionGuidedFusionModel(cfg)
