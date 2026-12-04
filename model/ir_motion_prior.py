from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class InfraredMotionConfig:
    history: int = 60
    dist2_threshold: float = 225.0
    n_samples: int = 20
    k_samples: int = 2
    learning_rate: float = 0.005
    warmup_frames: int = 22
    warmup_learning_rate: float = 0.45

    open_ksize: int = 3
    close_ksize: int = 7
    dilate_ksize: int = 3
    body_expand_ksize: int = 31
    min_area: int = 36
    residual_threshold: float = 0.03
    saliency_threshold: float = 0.05

    fg_weight: float = 0.35
    residual_weight: float = 0.45
    body_weight: float = 0.45
    gamma: float = 0.80

    smooth_ksize: int = 5
    median_ksize: int = 3
    saliency_mean_ksize: int = 31

    temporal_bridge: bool = True
    bridge_weight: float = 0.95
    bridge_ksize: int = 17
    bridge_hot_threshold: float = 0.18


class PersistentKNNState:
    def __init__(self, cfg: InfraredMotionConfig):
        if cv2 is None:
            raise RuntimeError("OpenCV is required for online infrared motion prior.")

        self.cfg = cfg
        self.subtractor = self._make_subtractor()
        self.frame_index = 0
        self.bridge_state: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.subtractor = self._make_subtractor()
        self.frame_index = 0
        self.bridge_state = None

    def _make_subtractor(self):
        history = max(2, int(self.cfg.history))
        subtractor = cv2.createBackgroundSubtractorKNN(
            history=history,
            dist2Threshold=float(self.cfg.dist2_threshold),
            detectShadows=False,
        )
        if hasattr(subtractor, "setNSamples"):
            subtractor.setNSamples(max(1, min(history, int(self.cfg.n_samples))))
        if hasattr(subtractor, "setkNNSamples"):
            subtractor.setkNNSamples(max(1, min(history, int(self.cfg.k_samples))))
        return subtractor


class InfraredMotionPriorExtractor(nn.Module):
    def __init__(self, cfg: Optional[InfraredMotionConfig] = None):
        super().__init__()
        self.cfg = cfg or InfraredMotionConfig()
        self.states: List[PersistentKNNState] = []
        self.named_states: Dict[str, PersistentKNNState] = {}

    @torch.no_grad()
    def reset(self, key: Optional[Union[int, str]] = None) -> None:
        if key is None:
            self.states = []
            self.named_states = {}
            return
        if isinstance(key, str):
            if key in self.named_states:
                self.named_states[key].reset()
            return
        if 0 <= int(key) < len(self.states):
            self.states[int(key)].reset()

    @torch.no_grad()
    def forward(
        self,
        ir: torch.Tensor,
        reset_memory: Optional[Union[bool, Sequence[bool], torch.Tensor]] = False,
        seq_names: Optional[Sequence[str]] = None,
        debug: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if cv2 is None:
            raise RuntimeError("OpenCV is required for online infrared motion prior.")

        if ir.ndim != 5:
            raise ValueError(f"Expected ir [B,T,1,H,W], got {tuple(ir.shape)}")

        device = ir.device
        dtype = ir.dtype
        ir_cpu = ir.detach().float().clamp(0.0, 1.0).cpu()

        b, t, _, h, w = ir_cpu.shape
        states = self._get_states(batch_size=b, seq_names=seq_names)
        reset_flags = self._normalize_reset_flags(reset_memory, b)

        prior = np.zeros((b, t, 1, h, w), dtype=np.float32)
        foreground = np.zeros((b, t, 1, h, w), dtype=np.float32)
        body_mask = np.zeros((b, t, 1, h, w), dtype=np.float32)
        residual = np.zeros((b, t, 1, h, w), dtype=np.float32)
        saliency = np.zeros((b, t, 1, h, w), dtype=np.float32)

        for bi in range(b):
            if reset_flags[bi]:
                states[bi].reset()

            sequence = ir_cpu[bi, :, 0].numpy()
            sequence = self._smooth_sequence(sequence)
            saliency_seq = self._local_hot_saliency(sequence)

            state = states[bi]

            for ti in range(t):
                frame = sequence[ti].astype(np.float32)
                frame_u8 = np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8)

                lr = (
                    float(self.cfg.warmup_learning_rate)
                    if state.frame_index < int(self.cfg.warmup_frames)
                    else float(self.cfg.learning_rate)
                )
                raw_mask = state.subtractor.apply(frame_u8, learningRate=lr)
                background_u8 = state.subtractor.getBackgroundImage()
                state.frame_index += 1

                if background_u8 is None:
                    continue

                background = background_u8.astype(np.float32) / 255.0
                residual_map = self._robust_normalize(np.clip(frame - background, 0.0, None))
                saliency_map = saliency_seq[ti]

                fg = self._clean_foreground(raw_mask, residual_map, saliency_map)
                body = self._build_body_mask(fg, residual_map, saliency_map)
                prior_map = self._fuse_prior(fg, body, residual_map, saliency_map)
                if self.cfg.temporal_bridge:
                    prior_map, fg, body = self._apply_temporal_bridge(
                        state=state,
                        prior=prior_map,
                        foreground=fg,
                        body=body,
                        residual=residual_map,
                        saliency=saliency_map,
                    )

                prior[bi, ti, 0] = prior_map
                foreground[bi, ti, 0] = fg
                body_mask[bi, ti, 0] = body
                residual[bi, ti, 0] = residual_map
                saliency[bi, ti, 0] = saliency_map

        output = {
            "prior": torch.from_numpy(prior).to(device=device, dtype=dtype),
        }

        if debug:
            output.update(
                {
                    "foreground": torch.from_numpy(foreground).to(device=device, dtype=dtype),
                    "body_mask": torch.from_numpy(body_mask).to(device=device, dtype=dtype),
                    "residual": torch.from_numpy(residual).to(device=device, dtype=dtype),
                    "saliency": torch.from_numpy(saliency).to(device=device, dtype=dtype),
                }
            )

        return output

    def _apply_temporal_bridge(
        self,
        state: PersistentKNNState,
        prior: np.ndarray,
        foreground: np.ndarray,
        body: np.ndarray,
        residual: np.ndarray,
        saliency: np.ndarray,
    ):
        current_prior = prior
        current_body = body
        current_fg = foreground
        current_hot = np.maximum(residual, saliency)

        if state.bridge_state is not None:
            support = self._max_filter(state.bridge_state, self.cfg.bridge_ksize)
            hot_gate = (current_hot > float(self.cfg.bridge_hot_threshold)).astype(np.float32) * current_hot
            bridge = support * hot_gate * float(self.cfg.bridge_weight)

            weak_seed = float(current_fg.max()) < 1e-6
            if weak_seed:
                current_prior = np.maximum(current_prior, bridge)
                current_body = np.maximum(current_body, bridge)
                current_fg = np.maximum(current_fg, 0.75 * bridge)

                current_prior = np.clip(current_prior, 0.0, 1.0).astype(np.float32)
                current_body = np.clip(current_body, 0.0, 1.0).astype(np.float32)
                current_fg = np.clip(current_fg, 0.0, 1.0).astype(np.float32)

        state.bridge_state = np.maximum(current_body, current_prior).astype(np.float32)
        return current_prior, current_fg, current_body

    def _ensure_states(self, batch_size: int) -> None:
        while len(self.states) < batch_size:
            self.states.append(PersistentKNNState(self.cfg))
        if len(self.states) > batch_size:
            self.states = self.states[:batch_size]

    def _get_states(
        self,
        batch_size: int,
        seq_names: Optional[Sequence[str]],
    ) -> List[PersistentKNNState]:
        if seq_names is None:
            self._ensure_states(batch_size)
            return self.states

        names = [str(name) for name in seq_names]
        if len(names) < batch_size:
            names.extend(f"__lane_{idx}" for idx in range(len(names), batch_size))

        states = []
        for name in names[:batch_size]:
            if name not in self.named_states:
                self.named_states[name] = PersistentKNNState(self.cfg)
            states.append(self.named_states[name])
        return states

    @staticmethod
    def _normalize_reset_flags(reset_memory, batch_size: int) -> List[bool]:
        if reset_memory is None:
            return [False] * batch_size
        if isinstance(reset_memory, bool):
            return [reset_memory] * batch_size
        if torch.is_tensor(reset_memory):
            values = reset_memory.detach().bool().flatten().cpu().tolist()
            if len(values) == 1:
                return [bool(values[0])] * batch_size
            return [bool(x) for x in values[:batch_size]]
        values = [bool(x) for x in reset_memory]
        if len(values) == 1:
            return values * batch_size
        return values[:batch_size]

    def _smooth_sequence(self, frames: np.ndarray) -> np.ndarray:
        output = []
        for frame in frames:
            x = frame.astype(np.float32)
            if self.cfg.smooth_ksize > 1:
                k = int(self.cfg.smooth_ksize)
                if k % 2 == 0:
                    k += 1
                x = cv2.GaussianBlur(x, (k, k), 0)
            if self.cfg.median_ksize > 1:
                k = int(self.cfg.median_ksize)
                if k % 2 == 0:
                    k += 1
                x = cv2.medianBlur(np.clip(x * 255.0, 0, 255).astype(np.uint8), k).astype(np.float32) / 255.0
            output.append(x)
        sequence = np.stack(output, axis=0).astype(np.float32)
        return self._enhance_local_hot_signal(sequence)

    def _local_hot_saliency(self, frames: np.ndarray) -> np.ndarray:
        saliency = []
        k = max(3, int(self.cfg.saliency_mean_ksize))
        for frame in frames:
            local_mean = cv2.blur(frame, (k, k))
            high_pass = np.clip(frame - local_mean, 0.0, None)
            hot = np.clip(frame - np.percentile(frame, 65.0), 0.0, None)
            saliency.append(
                0.65 * self._robust_normalize(high_pass)
                + 0.35 * self._robust_normalize(hot)
            )
        return np.stack(saliency, axis=0).astype(np.float32).clip(0.0, 1.0)

    def _clean_foreground(
        self,
        raw_mask: np.ndarray,
        residual: np.ndarray,
        saliency: np.ndarray,
    ) -> np.ndarray:
        binary = (raw_mask >= 200).astype(np.uint8)
        current_hot = (
            (residual > max(0.012, 0.50 * float(self.cfg.residual_threshold)))
            | (saliency > max(0.035, 0.70 * float(self.cfg.saliency_threshold)))
        ).astype(np.uint8)
        binary = binary * current_hot

        binary = self._morphology(binary)
        binary = self._filter_components(
            binary,
            score_map=residual + 0.35 * saliency,
            min_area=self.cfg.min_area,
            min_score=0.025,
        )
        return self._soft_mask(binary, sigma=0.9)

    def _build_body_mask(
        self,
        foreground: np.ndarray,
        residual: np.ndarray,
        saliency: np.ndarray,
    ) -> np.ndarray:
        seed = (foreground > 0.08).astype(np.uint8)
        if seed.max() == 0:
            return np.zeros_like(foreground, dtype=np.float32)

        k = max(1, int(self.cfg.body_expand_ksize))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        search_region = cv2.dilate(seed, kernel, iterations=1) > 0

        body = (
            search_region
            & (
                (saliency > float(self.cfg.saliency_threshold))
                | (
                    (residual > max(0.12, 2.0 * float(self.cfg.residual_threshold)))
                    & (foreground > 0.10)
                )
            )
        ).astype(np.uint8)
        body = self._filter_components(
            body,
            score_map=residual + 0.5 * saliency + foreground,
            min_area=self.cfg.min_area,
            min_score=0.04,
        )
        return self._soft_mask(body, sigma=1.0)

    def _morphology(self, binary: np.ndarray) -> np.ndarray:
        x = (binary > 0).astype(np.uint8)
        if self.cfg.open_ksize > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(self.cfg.open_ksize), int(self.cfg.open_ksize)))
            x = cv2.morphologyEx(x, cv2.MORPH_OPEN, k)
        if self.cfg.close_ksize > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(self.cfg.close_ksize), int(self.cfg.close_ksize)))
            x = cv2.morphologyEx(x, cv2.MORPH_CLOSE, k)
        if self.cfg.dilate_ksize > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(self.cfg.dilate_ksize), int(self.cfg.dilate_ksize)))
            x = cv2.dilate(x, k, iterations=1)
        return x

    @staticmethod
    def _max_filter(x: np.ndarray, ksize: int) -> np.ndarray:
        ksize = max(1, int(ksize))
        if ksize <= 1:
            return x
        if ksize % 2 == 0:
            ksize += 1
        kernel = np.ones((ksize, ksize), dtype=np.uint8)
        return cv2.dilate(x.astype(np.float32), kernel, iterations=1)

    @staticmethod
    def _filter_components(
        binary: np.ndarray,
        score_map: np.ndarray,
        min_area: int,
        min_score: float,
    ) -> np.ndarray:
        binary = (binary > 0).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        keep = np.zeros_like(binary, dtype=np.uint8)
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < int(min_area):
                continue
            region = labels == label
            if float(score_map[region].mean()) < float(min_score):
                continue
            keep[region] = 1
        return keep

    @staticmethod
    def _soft_mask(mask: np.ndarray, sigma: float) -> np.ndarray:
        x = (mask > 0).astype(np.float32)
        if x.max() == 0:
            return x
        x = cv2.GaussianBlur(x, (0, 0), float(sigma))
        x = x / max(float(x.max()), 1e-6)
        return np.clip(x, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _robust_normalize(
        x: np.ndarray,
        low_percentile: float = 50.0,
        high_percentile: float = 99.5,
        eps: float = 1e-6,
    ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).clip(0.0)
        positive = x[x > eps]
        if positive.size < 16:
            return np.zeros_like(x, dtype=np.float32)
        lo = float(np.percentile(positive, low_percentile))
        hi = float(np.percentile(positive, high_percentile))
        if hi <= lo + eps:
            lo = 0.0
            hi = float(positive.max())
        return np.clip((x - lo) / max(hi - lo, eps), 0.0, 1.0).astype(np.float32)

    def _enhance_local_hot_signal(self, frames: np.ndarray) -> np.ndarray:
        enhanced = []
        k = max(3, int(self.cfg.saliency_mean_ksize))

        for frame in frames:
            local_mean = cv2.blur(frame.astype(np.float32), (k, k))
            hot = self._robust_normalize(np.clip(frame - local_mean, 0.0, None))
            x = frame + 0.25 * hot * (1.0 - frame)
            enhanced.append(np.clip(x, 0.0, 1.0).astype(np.float32))

        return np.stack(enhanced, axis=0).astype(np.float32)

    def _fuse_prior(
        self,
        foreground: np.ndarray,
        body_mask: np.ndarray,
        residual: np.ndarray,
        saliency: np.ndarray,
    ) -> np.ndarray:
        support = np.maximum(foreground, body_mask)
        prior = (
            float(self.cfg.fg_weight) * foreground
            + float(self.cfg.residual_weight) * residual * support
            + float(self.cfg.body_weight) * body_mask
        )
        prior = self._robust_normalize(prior, high_percentile=99.3)
        if self.cfg.gamma > 0:
            prior = np.power(np.clip(prior, 0.0, 1.0), float(self.cfg.gamma)).astype(np.float32)
        return np.clip(prior, 0.0, 1.0).astype(np.float32)
