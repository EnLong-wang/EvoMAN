import argparse
import os
from pathlib import Path

os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

import numpy as np
import torch
from accelerate import Accelerator
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset import M3SVDDataset, StreamSequenceSampler
from model import EvolutionGuidedFusionModel, FusionModelConfig

from utils.common import ycbcr_to_rgb


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--test_root", required=True, help="Replace this with the path to your dataset.")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent / "weights" / "evoman.pt")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--seq_len", type=int, default=11)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--use_online_ir_prior", action="store_true")
    parser.add_argument("--use_cached_ir_prior", action="store_true")

    parser.add_argument("--base_channels", type=int, default=24)
    parser.add_argument("--no_memory", action="store_true")
    parser.add_argument("--memory_capacity", type=int, default=100)

    parser.add_argument("--save_y", action="store_true")
    parser.add_argument("--save_rgb", action="store_true")
    parser.add_argument("--save_prior_vis", action="store_true")
    parser.add_argument("--return_intermediate", action="store_true")

    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])

    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    use_online_ir_prior = args.use_online_ir_prior or not args.use_cached_ir_prior

    if args.batch_size != 1:
        raise ValueError(
            "Streaming inference requires batch size 1 per GPU."
        )

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
    )

    output_dir = Path(args.output_dir)

    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)

    accelerator.wait_for_everyone()

    dataset = M3SVDDataset(
        root_dir=args.test_root,
        mode="test",
        seq_len=args.seq_len,
        crop_size=None,
        require_event=False,
        use_ir_motion_cache=not use_online_ir_prior,
    )

    sampler = StreamSequenceSampler(
        dataset=dataset,
        shuffle_sequences=False,
        seed=0,
        distributed=accelerator.num_processes > 1,
        pad_distributed=False,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )

    model = build_model(args)
    load_checkpoint(model, args.checkpoint, accelerator)

    model = model.to(accelerator.device)
    model.eval()

    accelerator.print(
        f"Start testing | samples={len(dataset)} | "
        f"rank_samples={len(sampler)} | memory={not args.no_memory} | "
        f"online_ir_prior={use_online_ir_prior}"
    )

    progress = tqdm(
        dataloader,
        total=len(dataloader),
        disable=not accelerator.is_main_process,
        desc="testing",
        dynamic_ncols=True,
    )

    for batch in progress:
        batch = move_batch_to_device(batch, accelerator.device)

        ir = batch["ir"]
        vi = batch["vi"]
        cb = batch["cb"]
        cr = batch["cr"]

        seq_names = batch["seq_name"]
        frame_names = batch["frame_names"]
        reset_memory = batch["reset_memory"]
        valid_mask = batch["valid_mask"]
        ir_prior = batch.get("ir_prior", None)

        output = model(
            ir=ir,
            vi=vi,
            ir_prior=ir_prior,
            seq_names=seq_names,
            reset_memory=reset_memory,
            use_memory=not args.no_memory,
            update_memory=True,
            return_intermediate=args.save_prior_vis,
        )

        save_batch_outputs(
            output=output,
            cb=cb,
            cr=cr,
            seq_names=seq_names,
            frame_names=frame_names,
            valid_mask=valid_mask,
            output_dir=output_dir,
            save_y=args.save_y,
            save_rgb=args.save_rgb or not args.save_y,
            save_prior_vis=args.save_prior_vis,
        )

    accelerator.wait_for_everyone()
    accelerator.print(f"Testing finished. Results saved to: {output_dir}")


def build_model(args):
    model_cfg = FusionModelConfig(
        base_channels=args.base_channels,
        use_memory=not args.no_memory,
        freeze_ir_prior=True,
        memory_capacity=args.memory_capacity,
    )

    return EvolutionGuidedFusionModel(model_cfg)


def load_checkpoint(model: torch.nn.Module, checkpoint: Path, accelerator: Accelerator) -> None:
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state_dict = state["model"] if "model" in state else state
    model.load_state_dict(state_dict, strict=True)
    accelerator.print(f"Loaded checkpoint: {checkpoint}")


def save_batch_outputs(
    output,
    cb,
    cr,
    seq_names,
    frame_names,
    valid_mask,
    output_dir: Path,
    save_y: bool,
    save_rgb: bool,
    save_prior_vis: bool,
) -> None:
    fused = output["fused"].detach().float().clamp(0.0, 1.0)

    b, t, _, h, w = fused.shape

    for bi in range(b):
        seq_name = str(seq_names[bi])

        for ti in range(t):
            if not bool(valid_mask[bi, ti].detach().cpu().item()):
                continue

            frame_name = get_frame_name(frame_names, bi, ti)

            fused_y = fused[bi, ti]
            cb_frame = cb[bi, ti].detach().float().clamp(0.0, 1.0)
            cr_frame = cr[bi, ti].detach().float().clamp(0.0, 1.0)

            if save_y:
                save_tensor_image(
                    fused_y,
                    output_dir / "fused_y" / seq_name / frame_name,
                )

            if save_rgb:
                rgb = ycbcr_to_rgb_tensor(fused_y, cb_frame, cr_frame)
                save_tensor_image(
                    rgb,
                    output_dir / "fused_rgb" / seq_name / frame_name,
                )

            if save_prior_vis and "joint_prior" in output:

                if "ir_prior" in output:
                    ir_rgb = prior_to_ir_heatmap(output["ir_prior"][bi, ti])
                    save_tensor_image(
                        ir_rgb,
                        output_dir / "ir_prior_vis" / seq_name / frame_name,
                    )

                if "vi_prior" in output:
                    vi_rgb = prior_to_heatmap(output["vi_prior"][bi, ti])
                    save_tensor_image(
                        vi_rgb,
                        output_dir / "vi_prior_vis" / seq_name / frame_name,
                    )

                joint_prior = output.get("joint_vis_prior", output["joint_prior"])
                joint_rgb = prior_to_heatmap(joint_prior[bi, ti])
                save_tensor_image(
                    joint_rgb,
                    output_dir / "joint_prior_vis" / seq_name / frame_name,
                )


def get_frame_name(frame_names, batch_idx: int, time_idx: int) -> str:
    item = frame_names

    if isinstance(item, (list, tuple)):
        if len(item) == 0:
            return f"{time_idx:06d}.png"


        if isinstance(item[0], (list, tuple)):
            candidate = item[time_idx][batch_idx]
        else:
            candidate = item[time_idx]

        return str(candidate)

    return f"{time_idx:06d}.png"


def save_tensor_image(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    tensor = tensor.detach().cpu().float().clamp(0.0, 1.0)

    if tensor.ndim != 3:
        raise ValueError(f"Expected image tensor [C,H,W], got {tuple(tensor.shape)}")

    if tensor.shape[0] == 1:
        array = tensor[0].numpy()
        array = (array * 255.0 + 0.5).astype(np.uint8)
        image = Image.fromarray(array, mode="L")

    elif tensor.shape[0] == 3:
        array = tensor.permute(1, 2, 0).numpy()
        array = (array * 255.0 + 0.5).astype(np.uint8)
        image = Image.fromarray(array, mode="RGB")

    else:
        raise ValueError(f"Only 1-channel or 3-channel images can be saved, got C={tensor.shape[0]}")

    if path.suffix == "":
        path = path.with_suffix(".png")

    image.save(path)


def ycbcr_to_rgb_tensor(
    y: torch.Tensor,
    cb: torch.Tensor,
    cr: torch.Tensor,
) -> torch.Tensor:
    return ycbcr_to_rgb(
        y.unsqueeze(0),
        cb.unsqueeze(0),
        cr.unsqueeze(0),
    ).squeeze(0).clamp(0.0, 1.0)


def prior_to_heatmap(prior: torch.Tensor) -> torch.Tensor:
    scene = prior.detach().float()[0:1].clamp(0.0, 1.0)
    max_v = scene.max()

    if float(max_v.detach().cpu().item()) <= 1e-6:
        return scene.repeat(3, 1, 1)

    scene = scene / max_v.clamp_min(1e-6)
    r = (1.5 - (4.0 * scene - 3.0).abs()).clamp(0.0, 1.0)
    g = (1.5 - (4.0 * scene - 2.0).abs()).clamp(0.0, 1.0)
    b = (1.5 - (4.0 * scene - 1.0).abs()).clamp(0.0, 1.0)
    return torch.cat([r, g, b], dim=0).clamp(0.0, 1.0)


def prior_to_ir_heatmap(prior: torch.Tensor) -> torch.Tensor:
    scene = prior.detach().float()[0:1].clamp(0.0, 1.0)
    max_v = scene.max()

    if float(max_v.detach().cpu().item()) > 1e-6:
        scene = scene / max_v.clamp_min(1e-6)

    scene = scene.pow(0.82)

    stops = torch.tensor(
        [
            [0.00, 0.035, 0.020, 0.120],
            [0.22, 0.170, 0.045, 0.330],
            [0.45, 0.480, 0.055, 0.430],
            [0.68, 0.900, 0.210, 0.230],
            [0.84, 1.000, 0.520, 0.170],
            [1.00, 1.000, 0.940, 0.480],
        ],
        device=scene.device,
        dtype=scene.dtype,
    )

    x = scene.squeeze(0)
    rgb = torch.zeros(3, *x.shape, device=scene.device, dtype=scene.dtype)

    for idx in range(stops.shape[0] - 1):
        left = stops[idx, 0]
        right = stops[idx + 1, 0]
        left_color = stops[idx, 1:].view(3, 1, 1)
        right_color = stops[idx + 1, 1:].view(3, 1, 1)
        weight = ((x - left) / (right - left).clamp_min(1e-6)).clamp(0.0, 1.0)
        mask = ((x >= left) & (x <= right)).float().unsqueeze(0)
        color = left_color * (1.0 - weight).unsqueeze(0) + right_color * weight.unsqueeze(0)
        rgb = rgb * (1.0 - mask) + color * mask

    return rgb.clamp(0.0, 1.0)


def move_batch_to_device(batch, device):
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)

    if isinstance(batch, dict):
        return {
            key: move_batch_to_device(value, device)
            for key, value in batch.items()
        }

    if isinstance(batch, list):
        return [
            move_batch_to_device(value, device)
            for value in batch
        ]

    if isinstance(batch, tuple):
        return tuple(
            move_batch_to_device(value, device)
            for value in batch
        )

    return batch


if __name__ == "__main__":
    main()
