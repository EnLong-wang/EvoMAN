from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EvolutionFeatureMemoryConfig:
    capacity: int = 100
    topk_working: int = 4
    memory_channels: int = 4
    memory_size: int = 64
    store_dtype: torch.dtype = torch.float16
    read_temperature: float = 0.07
    descriptor_size: int = 8
    detach_memory: bool = True
    usage_momentum: float = 0.90


@dataclass
class EvolutionFeatureMemoryItem:
    key_descriptor: torch.Tensor
    value: torch.Tensor
    usage: float = 0.0


class EvolutionFeatureMemoryBank:
    def __init__(self, cfg: EvolutionFeatureMemoryConfig):
        self.cfg = cfg
        self.working: List[EvolutionFeatureMemoryItem] = []

    def reset(self) -> None:
        self.working.clear()

    def read(
        self,
        query_key: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if len(self.working) == 0:
            empty = torch.zeros(
                self.cfg.memory_channels,
                self.cfg.memory_size,
                self.cfg.memory_size,
                device=device,
                dtype=dtype,
            )
            info = {
                "num_reads": torch.tensor(0, device=device),
                "max_similarity": torch.tensor(0.0, device=device, dtype=dtype),
            }
            return empty, info

        query = self._descriptor(query_key.detach().float())
        keys = torch.stack(
            [item.key_descriptor.to(device=device) for item in self.working],
            dim=0,
        )
        similarity = torch.mv(keys, query.to(device=device))

        k = min(self.cfg.topk_working, len(self.working))
        scores, indices = torch.topk(similarity, k=k, largest=True)
        weights = F.softmax(scores / max(self.cfg.read_temperature, 1e-6), dim=0)

        values_bank = torch.stack(
            [item.value.to(device=device, dtype=dtype) for item in self.working],
            dim=0,
        )
        selected_values = values_bank.index_select(0, indices.to(device=device))
        memory_feature = (selected_values * weights.to(dtype=dtype)[:, None, None, None]).sum(dim=0)

        self._update_usage(indices.detach().cpu().tolist(), weights.detach().cpu().tolist())

        info = {
            "num_reads": torch.tensor(k, device=device),
            "max_similarity": scores.max().to(device=device, dtype=dtype),
        }
        return memory_feature, info

    def write(self, key_feat: torch.Tensor, value_feat: torch.Tensor) -> None:
        key = key_feat.detach().float()
        value = value_feat.detach().float()

        if self.cfg.detach_memory:
            key = key.detach()
            value = value.detach()

        item = EvolutionFeatureMemoryItem(
            key_descriptor=self._descriptor(key).contiguous(),
            value=value.to(dtype=self.cfg.store_dtype).contiguous(),
            usage=1.0,
        )
        self.working.append(item)

        if len(self.working) > self.cfg.capacity:
            self._prune_working()

    def _descriptor(self, feature: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(
            feature.unsqueeze(0),
            output_size=(self.cfg.descriptor_size, self.cfg.descriptor_size),
        ).squeeze(0)
        flat = pooled.flatten()
        return F.normalize(flat, dim=0, eps=1e-6)

    def _update_usage(self, indices: List[int], weights: List[float]) -> None:
        momentum = float(self.cfg.usage_momentum)
        for item in self.working:
            item.usage *= momentum
        for idx, weight in zip(indices, weights):
            self.working[int(idx)].usage += float(weight)

    def _prune_working(self) -> None:
        while len(self.working) > self.cfg.capacity:
            drop_idx = min(range(len(self.working)), key=lambda i: self.working[i].usage)
            self.working.pop(drop_idx)


class UsageGuidedEvolutionFeatureMemory(nn.Module):
    def __init__(self, cfg: Optional[EvolutionFeatureMemoryConfig] = None):
        super().__init__()
        self.cfg = cfg or EvolutionFeatureMemoryConfig()
        self.banks: Dict[str, EvolutionFeatureMemoryBank] = {}

    def reset(self, seq_name: Optional[str] = None) -> None:
        if seq_name is None:
            self.banks.clear()
            return

        if seq_name in self.banks:
            self.banks[seq_name].reset()

    def read(
        self,
        key_feat: torch.Tensor,
        seq_names: Optional[Sequence[str]] = None,
        reset_memory: Optional[Union[bool, Sequence[bool], torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        b, t, c, h, w = key_feat.shape
        device = key_feat.device
        dtype = key_feat.dtype

        seq_names = self._resolve_seq_names(seq_names, b)
        reset_flags = self._resolve_reset_flags(reset_memory, b)

        memory_seq = []
        num_reads_seq = []
        max_similarity_seq = []

        for ti in range(t):
            frame_memory = []
            frame_info = []

            for bi in range(b):
                seq_name = seq_names[bi]

                if reset_flags[bi] and ti == 0:
                    self.reset(seq_name)

                bank = self._get_bank(seq_name)
                memory_feature, info = bank.read(
                    query_key=key_feat[bi, ti],
                    device=device,
                    dtype=dtype,
                )

                frame_memory.append(memory_feature)
                frame_info.append(info)

            memory_seq.append(torch.stack(frame_memory, dim=0))
            num_reads_seq.append(torch.stack([info["num_reads"] for info in frame_info], dim=0))
            max_similarity_seq.append(torch.stack([info["max_similarity"] for info in frame_info], dim=0))

        return {
            "memory_feature": torch.stack(memory_seq, dim=1),
            "read_info": {
                "num_reads": torch.stack(num_reads_seq, dim=1),
                "max_similarity": torch.stack(max_similarity_seq, dim=1),
            },
        }

    def write(
        self,
        key_feat: torch.Tensor,
        value_feat: torch.Tensor,
        seq_names: Optional[Sequence[str]] = None,
    ) -> None:
        b, t = key_feat.shape[:2]
        seq_names = self._resolve_seq_names(seq_names, b)

        for ti in range(t):
            for bi in range(b):
                bank = self._get_bank(seq_names[bi])
                bank.write(
                    key_feat=key_feat[bi, ti],
                    value_feat=value_feat[bi, ti],
                )

    def _get_bank(self, seq_name: str) -> EvolutionFeatureMemoryBank:
        if seq_name not in self.banks:
            self.banks[seq_name] = EvolutionFeatureMemoryBank(self.cfg)

        return self.banks[seq_name]

    @staticmethod
    def _resolve_seq_names(
        seq_names: Optional[Sequence[str]],
        batch_size: int,
    ) -> List[str]:
        if seq_names is None:
            return [f"default_{i}" for i in range(batch_size)]

        if isinstance(seq_names, str):
            if batch_size != 1:
                raise ValueError("A single seq_name string is only valid for batch size 1")
            return [seq_names]

        if len(seq_names) != batch_size:
            raise ValueError(f"seq_names length must equal batch size: {len(seq_names)} vs {batch_size}")

        return [str(name) for name in seq_names]

    @staticmethod
    def _resolve_reset_flags(
        reset_memory: Optional[Union[bool, Sequence[bool], torch.Tensor]],
        batch_size: int,
    ) -> List[bool]:
        if reset_memory is None:
            return [False for _ in range(batch_size)]

        if isinstance(reset_memory, bool):
            return [reset_memory for _ in range(batch_size)]

        if torch.is_tensor(reset_memory):
            flags = reset_memory.detach().bool().flatten().tolist()
        else:
            flags = [bool(x) for x in reset_memory]

        if len(flags) != batch_size:
            raise ValueError(f"reset_memory length must equal batch size: {len(flags)} vs {batch_size}")

        return flags
