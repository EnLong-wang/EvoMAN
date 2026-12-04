import argparse
import json
import math
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict

os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset import M3SVDDataset, StreamSequenceBatchSampler, StreamSequenceSampler
from model import EvolutionGuidedFusionModel, FusionModelConfig
from utils.loss import FusionLoss, FusionLossConfig


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_root", required=True, help="Replace this with the path to your dataset.")
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--seq_len", type=int, default=11)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--use_online_ir_prior", action="store_true")
    parser.add_argument("--use_cached_ir_prior", action="store_true")

    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--warmup_epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])

    parser.add_argument("--base_channels", type=int, default=24)
    parser.add_argument("--no_memory", action="store_true")
    parser.add_argument("--memory_capacity", type=int, default=100)

    parser.add_argument("--intensity_weight", type=float, default=50.0)
    parser.add_argument("--gradient_weight", type=float, default=50.0)
    parser.add_argument("--temporal_weight", type=float, default=20.0)

    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=3407)

    return parser.parse_args()


def main():
    args = parse_args()

    use_online_ir_prior = args.use_online_ir_prior or not args.use_cached_ir_prior

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.grad_accum_steps,
        kwargs_handlers=[ddp_kwargs],
    )

    set_seed(args.seed + accelerator.process_index)

    output_dir = Path(args.output_dir)
    run_tag = make_run_tag(args.epochs)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_json(vars(args), output_dir / f"args_{run_tag}.json")

    torch.backends.cudnn.benchmark = True

    dataset = M3SVDDataset(
        root_dir=args.train_root,
        mode="train",
        seq_len=args.seq_len,
        crop_size=args.crop_size,
        require_event=args.warmup_epochs > 0,
        use_ir_motion_cache=not use_online_ir_prior,
    )

    if args.batch_size > 1 and not args.no_memory:
        sampler = StreamSequenceBatchSampler(
            dataset=dataset,
            batch_size=args.batch_size,
            shuffle_sequences=True,
            seed=args.seed,
            distributed=accelerator.num_processes > 1,
            pad_distributed=True,
        )

        dataloader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
    else:
        sampler = StreamSequenceSampler(
            dataset=dataset,
            shuffle_sequences=True,
            seed=args.seed,
            distributed=accelerator.num_processes > 1,
            pad_distributed=True,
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

    loss_cfg = FusionLossConfig(
        intensity_weight=args.intensity_weight,
        gradient_weight=args.gradient_weight,
        temporal_weight=args.temporal_weight,

        clamp_fused=True,
    )

    loss_fn = FusionLoss(loss_cfg)

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )

    updates_per_epoch = math.ceil(len(dataloader) / args.grad_accum_steps)
    total_updates = max(updates_per_epoch * args.epochs, 1)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_updates,
        eta_min=args.lr * 0.05,
    )

    model, optimizer, scheduler = accelerator.prepare(
        model,
        optimizer,
        scheduler,
    )

    start_epoch = 0
    global_step = 0

    if args.resume:
        load_model_checkpoint(
            model=accelerator.unwrap_model(model),
            checkpoint=args.resume,
            accelerator=accelerator,
            strict=True,
        )

    accelerator.print(
        f"Start training | samples={len(dataset)} | "
        f"rank_steps={len(sampler)} | batch_size={args.batch_size} | "
        f"updates_per_epoch={updates_per_epoch} | "
        f"warmup_epochs={args.warmup_epochs} | "
        f"online_ir_prior={use_online_ir_prior}"
    )

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)

        is_warmup = epoch < args.warmup_epochs

        model.train()

        if is_warmup:
            set_warmup_trainable(accelerator.unwrap_model(model))
            stage_name = "vi_event_warmup"
        else:
            set_full_trainable(accelerator.unwrap_model(model))
            stage_name = "full_fusion"

        running = AverageMeterDict()

        progress = tqdm(
            dataloader,
            disable=not accelerator.is_main_process,
            desc=f"{stage_name} {epoch + 1}/{args.epochs}",
            dynamic_ncols=True,
        )

        for step, batch in enumerate(progress):
            batch = move_batch_to_device(batch, accelerator.device)

            ir = batch["ir"]
            vi = batch["vi"]
            event = batch.get("event", None)
            ir_prior = batch.get("ir_prior", None)
            valid_mask = batch.get("valid_mask", None)
            seq_names = batch.get("seq_name", None)
            reset_memory = batch.get("reset_memory", None)

            if is_warmup and event is None:
                raise RuntimeError("Warm-up requires pseudo-event arrays in each sequence.")

            with accelerator.accumulate(model):
                if is_warmup:
                    output = model(
                        vi=vi,
                        mode="vi_prior",
                    )

                    loss = loss_fn.event_prior_loss(
                        output=output,
                        vi=vi,
                        event=event,
                        valid_mask=valid_mask,
                    )

                    loss_dict = {
                        "loss_total": loss,
                        "loss_vi_prior": loss.detach(),
                    }

                else:
                    output = model(
                        ir=ir,
                        vi=vi,
                        ir_prior=ir_prior,
                        seq_names=seq_names,
                        reset_memory=reset_memory,
                        use_memory=not args.no_memory,
                        update_memory=True,
                    )

                    loss_dict = loss_fn(
                        output=output,
                        ir=ir,
                        vi=vi,
                        valid_mask=valid_mask,
                    )

                    loss = loss_dict["loss_total"]

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        args.max_grad_norm,
                    )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            reduced_losses = reduce_loss_dict(accelerator, loss_dict)
            running.update(reduced_losses)

            if accelerator.sync_gradients:
                global_step += 1

                if global_step % args.log_every == 0:
                    log_items = running.mean()
                    lr = scheduler.get_last_lr()[0]

                    progress.set_postfix(
                        {
                            "step": global_step,
                            "lr": f"{lr:.2e}",
                            **{
                                key.replace("loss_", ""): f"{value:.4f}"
                                for key, value in sorted(log_items.items())
                            },
                        }
                    )

                    running.reset()

        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            save_checkpoint(
                accelerator=accelerator,
                model=model,
                output_dir=output_dir,
                epoch=epoch,
                run_date=run_tag.split("_", 1)[0],
            )

    accelerator.print("Training finished.")


def build_model(args):
    model_cfg = FusionModelConfig(
        base_channels=args.base_channels,
        use_memory=not args.no_memory,
        freeze_ir_prior=True,
        memory_capacity=args.memory_capacity,
    )

    return EvolutionGuidedFusionModel(model_cfg)


def set_warmup_trainable(model: torch.nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad_(False)

    for param in model.vi_prior_net.parameters():
        param.requires_grad_(True)

    model.eval()
    model.vi_prior_net.train()
    model.ir_prior_net.eval()


def set_full_trainable(model: torch.nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad_(True)

    for param in model.ir_prior_net.parameters():
        param.requires_grad_(False)

    for param in model.vi_prior_net.parameters():
        param.requires_grad_(False)

    model.train()
    model.ir_prior_net.eval()
    model.vi_prior_net.eval()


def move_batch_to_device(batch, device):
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)

    if isinstance(batch, dict):
        return {key: move_batch_to_device(value, device) for key, value in batch.items()}

    if isinstance(batch, list):
        return [move_batch_to_device(value, device) for value in batch]

    if isinstance(batch, tuple):
        return tuple(move_batch_to_device(value, device) for value in batch)

    return batch


def reduce_loss_dict(
    accelerator: Accelerator,
    loss_dict: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    reduced = {}

    for key, value in loss_dict.items():
        if not torch.is_tensor(value):
            continue

        value = value.detach().float()

        if value.ndim > 0:
            value = value.mean()

        gathered = accelerator.gather(value[None])
        reduced[key] = float(gathered.mean().item())

    return reduced


def save_checkpoint(
    accelerator: Accelerator,
    model,
    output_dir: Path,
    epoch: int,
    run_date: str,
) -> None:
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        save_path = output_dir / f"model_{run_date}_epoch{epoch + 1:04d}.pt"
        torch.save(accelerator.get_state_dict(model), save_path)


def load_model_checkpoint(
    model: torch.nn.Module,
    checkpoint: str,
    accelerator: Accelerator,
    strict: bool = True,
) -> None:
    checkpoint_path = Path(checkpoint)
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "model.pt"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
    incompatible = model.load_state_dict(state_dict, strict=strict)
    accelerator.print(f"Loaded model weights: {checkpoint_path}")
    if not strict:
        accelerator.print(
            f"Compatible load | missing={len(incompatible.missing_keys)} | "
            f"unexpected={len(incompatible.unexpected_keys)}"
        )


class AverageMeterDict:
    def __init__(self):
        self.data = {}
        self.count = 0

    def update(self, values: Dict[str, float]) -> None:
        for key, value in values.items():
            self.data[key] = self.data.get(key, 0.0) + float(value)

        self.count += 1

    def mean(self) -> Dict[str, float]:
        if self.count == 0:
            return {}

        return {
            key: value / self.count
            for key, value in self.data.items()
        }

    def reset(self) -> None:
        self.data.clear()
        self.count = 0


def save_json(data, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def make_run_tag(epochs: int) -> str:
    return f"{datetime.now().strftime('%m%d')}_epoch{epochs:04d}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
