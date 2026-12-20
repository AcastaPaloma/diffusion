"""Experiment 2.3: Logit-Normal + Free Data Diversity (flips + posterior sampling + alt captions).

Builds directly on Exp 2.1 (LogitNormal(0, 1), 30-epoch screening run with 100-epoch
cosine LR schedule, bf16 mixed precision, seed=0) in the EXACT SAME original latent
space so val_loss_ema and Exp 0.2 per-s MSE/gap are 100% directly comparable to both
Baseline and Exp 2.1.

The ONLY change vs Exp 2.1 is training data diversity:
  - 50% image-space horizontal flips (skipping the 24 left/right captions)
  - VAE posterior sampling (mean + std * eps) instead of deterministic point means
  - 50% alt caption sampling on the 39,990 rows that have caption_alt_id

Run from the project root:
    python -m improvement.exp23.precompute_augmented   # once (~30s)
    python -m improvement.exp23.train
"""
from contextlib import nullcontext
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from improvement.exp21.timestep_sampling import sample_logit_normal
from improvement.exp23.data_augmented import AugmentedLatentCaptionData
from unet.data import LatentCaptionData, TextCache
from unet.ema import EMA
from unet.flow_matching import T_MAX, flow_matching_loss
from unet.minilm import MAX_TOKENS, TEXT_DIM
from unet.training import evaluate, lr_at
from unet.unet import DenoisingUnet
from vae.frozen import LATENT_SCALE
from vae.training import get_device

HERE = Path(__file__).resolve().parent


def save_checkpoint(path, model, ema, optimizer, epoch, global_step, best_val_loss, args):
    path = Path(path)
    tmp_path = path.with_suffix(".pt.tmp")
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
            "time_sampling": f"logit_normal(mean={args.ln_mean}, std={args.ln_std})",
            "augmentation": (
                f"flip_prob={args.flip_prob}, alt_caption_prob={args.alt_caption_prob}, "
                f"posterior_sampling={not args.no_posterior}"
            ),
            "flow": "x_s = (1 - s) * noise + s * data, target = data - noise, t = t_max * s",
        },
    }, tmp_path)
    tmp_path.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--schedule-epochs", type=int, default=100)
    parser.add_argument("--amp", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--cond-drop", type=float, default=0.1)
    parser.add_argument("--ln-mean", type=float, default=0.0)
    parser.add_argument("--ln-std", type=float, default=1.0)
    parser.add_argument("--flip-prob", type=float, default=0.5)
    parser.add_argument("--alt-caption-prob", type=float, default=0.5)
    parser.add_argument("--no-posterior", action="store_true",
                        help="Disable VAE posterior sampling (use deterministic mean only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--resume")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--out-dir", default=str(HERE))
    parser.add_argument("--log-dir", help="Optional existing log directory to append metrics.csv into on resume")
    parser.add_argument("--init-metrics", help="Optional prior metrics.csv to seed history when resuming into a new out-dir")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device(args.device)
    use_bf16 = (args.amp == "bf16") and (device.type in ("mps", "cuda"))
    autocast_ctx = (lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16)) if use_bf16 else nullcontext

    train_data = AugmentedLatentCaptionData(device=device)
    val_data = LatentCaptionData("val", device)
    text = TextCache(device)

    model = DenoisingUnet().to(device)
    ema = EMA(model, args.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"Exp 2.3 | U-Net params: {sum(p.numel() for p in model.parameters()):,} on {device} | "
          f"amp={'bf16' if use_bf16 else 'fp32'} | epochs={args.epochs} (LR schedule={args.schedule_epochs}) | "
          f"flip={args.flip_prob}, alt={args.alt_caption_prob}, posterior={not args.no_posterior}",
          flush=True)

    out_dir = Path(args.out_dir)
    log_dir = Path(args.log_dir) if args.log_dir else (out_dir / "logs" / datetime.now().strftime("unet-%Y%m%d-%H%M%S"))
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
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_val_loss={best_val_loss:.4f})", flush=True)
        if not (model_dir / "unet_best.pt").exists():
            save_checkpoint(model_dir / "unet_best.pt", model, ema, None,
                            checkpoint["epoch"], global_step, best_val_loss, args)

    steps_per_epoch = len(train_data) // args.batch_size
    if args.max_batches > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_batches)
    schedule_epochs = max(args.schedule_epochs, args.epochs)
    total_steps = schedule_epochs * steps_per_epoch

    metrics_path = log_dir / "metrics.csv"
    seed_metrics_path = Path(args.init_metrics) if args.init_metrics else metrics_path
    prior_rows = []
    if args.resume and seed_metrics_path.exists():
        with seed_metrics_path.open("r", newline="") as prev_file:
            reader = csv.reader(prev_file)
            header = next(reader, None)
            if header:
                prior_rows = [row for row in reader if row and int(row[0]) < start_epoch]

    with metrics_path.open("w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "step", "train_loss", "val_loss", "val_loss_ema", "learning_rate"])
        writer.writerows(prior_rows)
        log_file.flush()

        for epoch in range(start_epoch, args.epochs):
            model.train()
            drop_rng = np.random.default_rng(args.seed * 100_003 + epoch)
            train_loss, batches = 0.0, 0
            started = time.time()

            for batch_index, (latents, text_ids) in enumerate(train_data.iter_batches(
                args.batch_size, shuffle=True, drop_last=True, seed=args.seed * 100_003 + epoch,
                flip_prob=args.flip_prob, alt_caption_prob=args.alt_caption_prob,
                sample_posterior=not args.no_posterior,
            ), start=1):
                if batch_index > steps_per_epoch:
                    break

                dropped = drop_rng.random(len(text_ids)) < args.cond_drop
                text_ids = np.where(dropped, text.empty_id, text_ids)
                context, context_mask = text.get(text_ids)

                lr = lr_at(global_step, total_steps, args.lr, args.warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                s = sample_logit_normal(len(latents), device, mean=args.ln_mean, std=args.ln_std)

                optimizer.zero_grad(set_to_none=True)
                with autocast_ctx():
                    loss = flow_matching_loss(model, latents, context, context_mask, s=s)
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
            # Validation stays strictly on unflipped, deterministic val latents & uniform s
            val_loss, val_loss_ema = evaluate([model, ema.model], text, val_data,
                                              args.batch_size, device)
            print(f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"val_loss_ema={val_loss_ema:.4f} ({time.time() - started:.0f}s)", flush=True)

            writer.writerow([epoch, global_step, train_loss, val_loss, val_loss_ema, lr])
            log_file.flush()
            with (log_dir / "status.json").open("w") as status_file:
                json.dump({"epoch": epoch, "global_step": global_step, "train_loss": train_loss,
                           "val_loss": val_loss, "val_loss_ema": val_loss_ema,
                           "flip_prob": args.flip_prob, "alt_caption_prob": args.alt_caption_prob,
                           "posterior": not args.no_posterior, "device": str(device)}, status_file, indent=2)

            if val_loss_ema < best_val_loss:
                best_val_loss = val_loss_ema
                save_checkpoint(model_dir / "unet_best.pt", model, ema, None, epoch,
                                global_step, best_val_loss, args)
                print(f"Saved best model to {model_dir / 'unet_best.pt'}", flush=True)

            if args.checkpoint_every > 0 and (epoch + 1) % args.checkpoint_every == 0:
                save_checkpoint(checkpoint_dir / "unet_latest.pt", model, ema, optimizer, epoch,
                                global_step, best_val_loss, args)

        print(f"Training complete. Logs: {log_dir}")


if __name__ == "__main__":
    main()
