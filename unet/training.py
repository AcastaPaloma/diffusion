"""Train the denoising U-Net with flow matching on cached VAE latents.

Run from the project root:
    python -m unet.precompute_latents      # once
    uv run --with numpy --with tokenizers --with onnxruntime python -m unet.precompute_text   # once
    python -m unet.training
"""
import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from unet.data import LatentCaptionData, TextCache
from unet.ema import EMA
from unet.flow_matching import T_MAX, flow_matching_loss
from unet.minilm import MAX_TOKENS, TEXT_DIM
from unet.unet import DenoisingUnet
from vae.frozen import LATENT_SCALE
from vae.training import get_device

ROOT = Path(__file__).resolve().parent.parent


def lr_at(step, total_steps, base_lr, warmup_steps, min_ratio=0.1):
    """Linear warmup, then cosine decay down to min_ratio * base_lr."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.inference_mode()
def evaluate(models, text, data, batch_size, device):
    """Validation loss for each model, with the same times and noise every call."""
    for model in models:
        model.eval()
    totals = [0.0] * len(models)
    batches = 0
    for index, (latents, text_ids) in enumerate(data.iter_batches(batch_size, shuffle=False)):
        generator = torch.Generator().manual_seed(1234 + index)
        s = torch.rand(len(text_ids), generator=generator).to(device)
        noise = torch.randn(latents.shape, generator=generator).to(device)
        context, context_mask = text.get(text_ids)
        for i, model in enumerate(models):
            totals[i] += flow_matching_loss(model, latents, context, context_mask,
                                            s=s, noise=noise).item()
        batches += 1
    return [total / max(batches, 1) for total in totals]


def save_checkpoint(path, model, ema, optimizer, epoch, global_step, best_val_loss, args):
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "config": {
            **vars(args),
            "latent_channels": 4,
            "latent_size": 8,
            "context_dim": TEXT_DIM,
            "max_tokens": MAX_TOKENS,
            "text_encoder": "all-MiniLM-L6-v2 int8 ONNX, per-token vectors, prefix stripped",
            "latent_scale": LATENT_SCALE,
            "t_max": T_MAX,
            "flow": "x_s = (1 - s) * noise + s * data, target = data - noise, t = t_max * s",
        },
    }, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--cond-drop", type=float, default=0.1,
                        help="Chance of replacing a caption with an empty one (enables guidance later)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--resume")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=0,
                        help="Limit batches per epoch; 0 uses the full training split")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--out-dir",
                        help="Write logs/, checkpoints/ and models/ here instead of the project root")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device(args.device)

    train_data = LatentCaptionData("train", device)
    val_data = LatentCaptionData("val", device)
    text = TextCache(device)

    model = DenoisingUnet().to(device)
    ema = EMA(model, args.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()):,} on {device}")

    out_dir = Path(args.out_dir) if args.out_dir else ROOT
    log_dir = out_dir / "logs" / datetime.now().strftime("unet-%Y%m%d-%H%M%S")
    checkpoint_dir = out_dir / "checkpoints"
    model_dir = out_dir / "models"
    for directory in (log_dir, checkpoint_dir, model_dir):
        directory.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        global_step = checkpoint["global_step"]
        best_val_loss = checkpoint["best_val_loss"]
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    steps_per_epoch = len(train_data) // args.batch_size
    if args.max_batches > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_batches)
    total_steps = args.epochs * steps_per_epoch

    with (log_dir / "metrics.csv").open("w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "step", "train_loss", "val_loss", "val_loss_ema", "learning_rate"])
        log_file.flush()

        for epoch in range(start_epoch, args.epochs):
            model.train()
            drop_rng = np.random.default_rng(args.seed * 100_003 + epoch)
            train_loss, batches = 0.0, 0
            started = time.time()

            for batch_index, (latents, text_ids) in enumerate(train_data.iter_batches(
                args.batch_size, shuffle=True, drop_last=True, seed=args.seed * 100_003 + epoch
            ), start=1):
                if batch_index > steps_per_epoch:
                    break

                # An empty caption now and then teaches the model an "unconditional" mode
                dropped = drop_rng.random(len(text_ids)) < args.cond_drop
                text_ids = np.where(dropped, text.empty_id, text_ids)
                context, context_mask = text.get(text_ids)

                lr = lr_at(global_step, total_steps, args.lr, args.warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                loss = flow_matching_loss(model, latents, context, context_mask)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch}, batch {batch_index}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                ema.update(model)

                train_loss += loss.item()
                batches += 1
                global_step += 1
                if args.log_every > 0 and batch_index % args.log_every == 0:
                    print(f"epoch={epoch} batch={batch_index}/{steps_per_epoch} "
                          f"loss={loss.item():.4f} grad_norm={grad_norm.item():.2f} lr={lr:.2e} "
                          f"{batch_index / (time.time() - started):.1f} it/s", flush=True)

            train_loss /= max(batches, 1)
            val_loss, val_loss_ema = evaluate([model, ema.model], text, val_data,
                                              args.batch_size, device)
            print(f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"val_loss_ema={val_loss_ema:.4f} ({time.time() - started:.0f}s)")

            writer.writerow([epoch, global_step, train_loss, val_loss, val_loss_ema, lr])
            log_file.flush()
            with (log_dir / "status.json").open("w") as status_file:
                json.dump({"epoch": epoch, "global_step": global_step, "train_loss": train_loss,
                           "val_loss": val_loss, "val_loss_ema": val_loss_ema,
                           "device": str(device)}, status_file, indent=2)

            # The averaged weights are the ones to sample from
            if val_loss_ema < best_val_loss:
                best_val_loss = val_loss_ema
                save_checkpoint(model_dir / "unet_best.pt", model, ema, None, epoch,
                                global_step, best_val_loss, args)
                print(f"Saved best model to {model_dir / 'unet_best.pt'}")

            if args.checkpoint_every > 0 and (epoch + 1) % args.checkpoint_every == 0:
                save_checkpoint(checkpoint_dir / "unet_latest.pt", model, ema, optimizer, epoch,
                                global_step, best_val_loss, args)

        print(f"Training complete. Logs: {log_dir}")


if __name__ == "__main__":
    main()
