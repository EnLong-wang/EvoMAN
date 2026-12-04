import math
import random
import re
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import functional as TF

from utils.common import rgb_2_ycbcr


IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def natural_key(path_or_name):
    name = Path(path_or_name).name if not isinstance(path_or_name, str) else Path(path_or_name).name

    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", name)
    ]


class M3SVDDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        mode: str = "train",
        seq_len: int = 5,
        crop_size: Optional[int] = 256,
        require_event: bool = True,
        use_ir_motion_cache: Optional[bool] = None,
    ):
        super().__init__()

        assert mode in {"train", "test"}, "mode must be 'train' or 'test'"
        assert seq_len > 0, "seq_len must be positive"

        self.root_dir = Path(root_dir)
        self.mode = mode
        self.seq_len = seq_len
        self.crop_size = crop_size
        self.require_event = require_event

        self.is_train = mode == "train"
        self.use_ir_motion_cache = self.is_train if use_ir_motion_cache is None else use_ir_motion_cache

        self.chunks: List[Dict] = []
        self.seq_to_indices: Dict[str, List[int]] = OrderedDict()

        self._build_index()

        if len(self.chunks) == 0:
            raise RuntimeError(f"No valid sequence chunks found in: {self.root_dir}")

    def _build_index(self) -> None:
        seq_dirs = sorted(
            [p for p in self.root_dir.iterdir() if p.is_dir()],
            key=natural_key,
        )

        for seq_dir in seq_dirs:
            seq_name = seq_dir.name

            ir_dir = seq_dir / "ir"
            vi_dir = seq_dir / "vi"
            event_dir = seq_dir / "vi_e"
            ir_motion_dir = seq_dir / "ir_m"

            if not ir_dir.is_dir() or not vi_dir.is_dir():
                continue

            if self.is_train and self.require_event and not event_dir.is_dir():
                raise FileNotFoundError(f"Missing event directory: {event_dir}")

            if self.use_ir_motion_cache and not ir_motion_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing IR motion prior directory: {ir_motion_dir}. "
                    "Provide the cached priors or omit --use_cached_ir_prior."
                )

            ir_files = self._list_images(ir_dir)
            vi_files = self._list_images(vi_dir)

            common_stems = sorted(
                [stem for stem in ir_files.keys() if stem in vi_files],
                key=natural_key,
            )
            if len(common_stems) == 0:
                continue

            if self.is_train and self.require_event:
                missing_events = [
                    stem for stem in common_stems
                    if not (event_dir / f"{stem}.npy").is_file()
                ]
                if len(missing_events) > 0:
                    raise FileNotFoundError(
                        f"Missing event file in {event_dir}, "
                        f"first missing stem: {missing_events[0]}"
                    )

            if self.use_ir_motion_cache:
                missing_ir_motion = [
                    stem for stem in common_stems
                    if not (ir_motion_dir / f"{stem}.npy").is_file()
                ]
                if len(missing_ir_motion) > 0:
                    raise FileNotFoundError(
                        f"Missing IR motion prior file in {ir_motion_dir}, "
                        f"first missing stem: {missing_ir_motion[0]}"
                    )

            records = []
            for stem in common_stems:
                records.append(
                    {
                        "stem": stem,
                        "ir_path": ir_files[stem],
                        "vi_path": vi_files[stem],
                        "event_path": event_dir / f"{stem}.npy",
                        "ir_motion_path": ir_motion_dir / f"{stem}.npy",
                        "frame_name": ir_files[stem].name,
                    }
                )

            self.seq_to_indices[seq_name] = []

            num_frames = len(records)
            num_chunks = math.ceil(num_frames / self.seq_len)

            for chunk_id in range(num_chunks):
                start = chunk_id * self.seq_len
                end = min(start + self.seq_len, num_frames)

                chunk_records = records[start:end]
                valid_len = len(chunk_records)

                while len(chunk_records) < self.seq_len:
                    chunk_records.append(chunk_records[-1])

                chunk_index = len(self.chunks)

                self.chunks.append(
                    {
                        "seq_name": seq_name,
                        "records": chunk_records,
                        "start_idx": start,
                        "chunk_id": chunk_id,
                        "valid_len": valid_len,
                        "is_first_chunk": chunk_id == 0,
                        "is_last_chunk": chunk_id == num_chunks - 1,
                    }
                )

                self.seq_to_indices[seq_name].append(chunk_index)

    @staticmethod
    def _list_images(folder: Path) -> "OrderedDict[str, Path]":
        files = sorted(
            [
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in IMG_SUFFIXES
            ],
            key=natural_key,
        )

        return OrderedDict((p.stem, p) for p in files)

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, index: int) -> Dict:
        info = self.chunks[index]
        records = info["records"]

        ir_list = []
        vi_list = []
        cb_list = []
        cr_list = []
        event_list = []
        ir_motion_list = []
        frame_names = []

        for record in records:
            ir = self._load_ir(record["ir_path"])
            vi_y, vi_cb, vi_cr = self._load_vi_ycbcr(record["vi_path"])

            ir_list.append(ir)
            vi_list.append(vi_y)
            frame_names.append(record["frame_name"])

            if self.is_train and self.require_event:
                event = self._load_event(record["event_path"], image_hw=ir.shape[-2:])
                event_list.append(event)

            if self.use_ir_motion_cache:
                ir_motion = self._load_ir_motion(record["ir_motion_path"], image_hw=ir.shape[-2:])
                ir_motion_list.append(ir_motion)

            if not self.is_train:
                cb_list.append(vi_cb)
                cr_list.append(vi_cr)

        ir_seq = torch.stack(ir_list, dim=0)
        vi_seq = torch.stack(vi_list, dim=0)

        valid_mask = torch.zeros(self.seq_len, dtype=torch.bool)
        valid_mask[: info["valid_len"]] = True

        if self.is_train:
            event_seq = torch.stack(event_list, dim=0) if event_list else None
            ir_motion_seq = (
                torch.stack(ir_motion_list, dim=0)
                if self.use_ir_motion_cache
                else None
            )
            ir_seq, vi_seq, event_seq, ir_motion_seq = self._crop(
                ir_seq,
                vi_seq,
                event_seq,
                ir_motion_seq,
            )

            sample = {
                "ir": ir_seq,
                "vi": vi_seq,
                "valid_mask": valid_mask,
                "seq_name": info["seq_name"],
                "frame_names": frame_names,
                "start_idx": info["start_idx"],
                "chunk_id": info["chunk_id"],
                "reset_memory": info["is_first_chunk"],
                "is_first_chunk": info["is_first_chunk"],
                "is_last_chunk": info["is_last_chunk"],
            }

            if event_seq is not None:
                sample["event"] = event_seq

            if ir_motion_seq is not None:
                sample["ir_prior"] = ir_motion_seq

            return sample

        cb_seq = torch.stack(cb_list, dim=0)
        cr_seq = torch.stack(cr_list, dim=0)

        sample = {
            "ir": ir_seq,
            "vi": vi_seq,
            "cb": cb_seq,
            "cr": cr_seq,
            "valid_mask": valid_mask,
            "seq_name": info["seq_name"],
            "frame_names": frame_names,
            "start_idx": info["start_idx"],
            "chunk_id": info["chunk_id"],
            "reset_memory": info["is_first_chunk"],
            "is_first_chunk": info["is_first_chunk"],
            "is_last_chunk": info["is_last_chunk"],
        }

        if self.use_ir_motion_cache:
            sample["ir_prior"] = torch.stack(ir_motion_list, dim=0)

        return sample

    @staticmethod
    def _load_ir(path: Path) -> torch.Tensor:
        image = Image.open(path).convert("L")
        return TF.to_tensor(image)

    @staticmethod
    def _load_vi_ycbcr(path: Path):
        image = Image.open(path).convert("RGB")
        rgb = TF.to_tensor(image).unsqueeze(0)

        y, cb, cr = rgb_2_ycbcr(rgb)

        return y.squeeze(0), cb.squeeze(0), cr.squeeze(0)

    @staticmethod
    def _load_event(path: Path, image_hw) -> torch.Tensor:
        event = torch.from_numpy(np.load(path)).float()

        if event.ndim == 2:
            event = event.unsqueeze(0)

        elif event.ndim == 3:
            h, w = image_hw

            if event.shape[-2:] == (h, w):
                pass

            elif event.shape[:2] == (h, w):
                event = event.permute(2, 0, 1).contiguous()

            else:
                raise ValueError(
                    f"Event spatial size mismatch: {path}, "
                    f"event shape={tuple(event.shape)}, image_hw={image_hw}"
                )

        else:
            raise ValueError(
                f"Event file must be [H,W], [C,H,W], or [H,W,C], "
                f"but got shape={tuple(event.shape)} from {path}"
            )

        return event

    @staticmethod
    def _load_ir_motion(path: Path, image_hw) -> torch.Tensor:
        prior = torch.from_numpy(np.load(path)).float()

        if prior.ndim == 4 and prior.shape[0] == 1:
            prior = prior.squeeze(0)

        if prior.ndim == 2:
            prior = prior.unsqueeze(0)

        if prior.ndim != 3:
            raise ValueError(f"Expected IR motion prior [1,H,W], got {tuple(prior.shape)} from {path}")

        if prior.shape[0] != 1:
            raise ValueError(f"Expected IR motion prior channel=1, got {prior.shape[0]} from {path}")

        if prior.shape[-2:] != image_hw:
            raise ValueError(
                f"IR motion prior spatial size mismatch: {path}, "
                f"prior shape={tuple(prior.shape)}, image_hw={image_hw}"
            )

        return prior.clamp(0.0, 1.0)

    def _crop(
        self,
        ir: torch.Tensor,
        vi: torch.Tensor,
        event: Optional[torch.Tensor],
        ir_motion: Optional[torch.Tensor] = None,
    ):
        if self.crop_size is None:
            return ir, vi, event, ir_motion

        _, _, h, w = ir.shape
        crop = self.crop_size

        if h < crop or w < crop:
            raise ValueError(
                f"Image is smaller than crop_size={crop}: got H={h}, W={w}"
            )

        if h == crop and w == crop:
            return ir, vi, event, ir_motion

        top = random.randint(0, h - crop)
        left = random.randint(0, w - crop)

        ir = ir[..., top: top + crop, left: left + crop]
        vi = vi[..., top: top + crop, left: left + crop]
        if event is not None:
            event = event[..., top: top + crop, left: left + crop]
        if ir_motion is not None:
            ir_motion = ir_motion[..., top: top + crop, left: left + crop]

        return ir, vi, event, ir_motion


class StreamSequenceSampler(Sampler):
    def __init__(
        self,
        dataset: M3SVDDataset,
        shuffle_sequences: bool = True,
        seed: int = 0,
        distributed: bool = False,
        pad_distributed: bool = True,
    ):
        self.dataset = dataset
        self.shuffle_sequences = shuffle_sequences
        self.seed = seed
        self.epoch = 0
        self.distributed = distributed
        self.pad_distributed = pad_distributed

        if distributed and dist.is_available() and dist.is_initialized():
            self.num_replicas = dist.get_world_size()
            self.rank = dist.get_rank()
        else:
            self.num_replicas = 1
            self.rank = 0

        self.indices = []
        self._build_indices()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self._build_indices()

    def _build_indices(self) -> None:
        seq_names = list(self.dataset.seq_to_indices.keys())

        if self.shuffle_sequences:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(seq_names)

        if self.num_replicas == 1:
            self.indices = self._flatten(seq_names)
            return

        buckets = [[] for _ in range(self.num_replicas)]
        bucket_lengths = [0 for _ in range(self.num_replicas)]

        for seq_name in seq_names:
            target = bucket_lengths.index(min(bucket_lengths))
            buckets[target].append(seq_name)
            bucket_lengths[target] += len(self.dataset.seq_to_indices[seq_name])

        rank_indices = [self._flatten(bucket) for bucket in buckets]

        if self.pad_distributed:
            max_len = max(len(x) for x in rank_indices)

            for r in range(self.num_replicas):
                if len(rank_indices[r]) == 0:
                    continue

                while len(rank_indices[r]) < max_len:
                    rank_indices[r].append(rank_indices[r][-1])

        self.indices = rank_indices[self.rank]

    def _flatten(self, seq_names: List[str]) -> List[int]:
        indices = []

        for seq_name in seq_names:
            indices.extend(self.dataset.seq_to_indices[seq_name])

        return indices

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


class StreamSequenceBatchSampler(Sampler):
    def __init__(
        self,
        dataset: M3SVDDataset,
        batch_size: int,
        shuffle_sequences: bool = True,
        seed: int = 0,
        distributed: bool = False,
        pad_distributed: bool = True,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle_sequences = shuffle_sequences
        self.seed = seed
        self.epoch = 0
        self.distributed = distributed
        self.pad_distributed = pad_distributed

        if distributed and dist.is_available() and dist.is_initialized():
            self.num_replicas = dist.get_world_size()
            self.rank = dist.get_rank()
        else:
            self.num_replicas = 1
            self.rank = 0

        self.batches: List[List[int]] = []
        self._build_batches()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self._build_batches()

    def _build_batches(self) -> None:
        seq_names = list(self.dataset.seq_to_indices.keys())

        if self.shuffle_sequences:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(seq_names)

        if self.num_replicas == 1:
            self.batches = self._make_batches(seq_names)
            return

        buckets = [[] for _ in range(self.num_replicas)]
        bucket_lengths = [0 for _ in range(self.num_replicas)]

        for seq_name in seq_names:
            target = bucket_lengths.index(min(bucket_lengths))
            buckets[target].append(seq_name)
            bucket_lengths[target] += len(self.dataset.seq_to_indices[seq_name])

        rank_batches = [self._make_batches(bucket) for bucket in buckets]

        if self.pad_distributed:
            non_empty = [batches for batches in rank_batches if len(batches) > 0]
            if len(non_empty) > 0:
                max_len = max(len(batches) for batches in non_empty)
                for rank in range(self.num_replicas):
                    if len(rank_batches[rank]) == 0:
                        continue
                    while len(rank_batches[rank]) < max_len:
                        rank_batches[rank].append(list(rank_batches[rank][-1]))

        self.batches = rank_batches[self.rank]

    def _make_batches(self, seq_names: List[str]) -> List[List[int]]:
        batches = []

        for start in range(0, len(seq_names), self.batch_size):
            group = seq_names[start: start + self.batch_size]
            if len(group) == 0:
                continue

            max_chunks = max(len(self.dataset.seq_to_indices[name]) for name in group)

            for chunk_pos in range(max_chunks):
                batch = []

                for seq_name in group:
                    seq_indices = self.dataset.seq_to_indices[seq_name]
                    if chunk_pos < len(seq_indices):
                        batch.append(seq_indices[chunk_pos])

                if len(batch) > 0:
                    batches.append(batch)

        return batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)
