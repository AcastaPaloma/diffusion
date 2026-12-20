"""Experiment 3.2: train ConditionedUnet (2D pos embed + AdaGN + pooled CLIP in cond_emb).

Identical in EVERY training detail to Experiment 3.1 (CLIP 512d, LogitNormal(0, 1),
Per-Channel Shift/Scale Normalization, 30-epoch screening run with 100-epoch cosine LR
schedule, bf16 mixed precision, seed=0, atomic checkpointing every epoch).

The ONLY change vs. Exp 3.1 is replacing the baseline U-Net blocks with:
  1. 2D sinusoidal positional embeddings inside every SpatialTransformer
  2. Scale-and-shift AdaGN conditioning inside every ResidualBlock
  3. Pooled CLIP text vector added to t_emb (zero-initialized projection)

Validation stays on the EXACT same uniform s and noise seeds (1234 + index) as Exp 3.1
so val_loss_ema is strictly apples-to-apples comparable.

Run from the project root:
    python -m improvement.exp32.train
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
import pandas as pd
import torch
import torch.nn.functional as F

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from improvement.exp21.timestep_sampling import sample_logit_normal
from improvement.exp22.channel_norm import ChannelNormalizer
from improvement.exp23.precompute_augmented import CACHE_DIR as EXP23_CACHE_DIR
from improvement.exp31.precompute_clip import CLIP_DIM, CLIP_MAX_TOKENS, MODEL_NAME
from improvement.exp32.model import CLIPPooledTextCache, ConditionedUnet
from unet.data import LatentCaptionData
from unet.ema import EMA
from unet.flow_matching import T_MAX
from unet.minilm import DATA_DIR
from unet.training import lr_at
from vae.frozen import LATENT_SCALE
from vae.training import get_device

HERE = Path(__file__).resolve().parent


def flow_matching_loss_pooled(model, latents, context, context_mask, pooled, s=None, noise=None):
    """Exact same flow matching MSE as unet/flow_matching.py, passing pooled_text too."""
    if s is None:
        s = torch.rand(latents.shape[0], device=latents.device)
    if noise is None:
        noise = torch.randn_like(latents)

    s_map = s[:, None, None, None]
    noisy = (1.0 - s_map) * noise + s_map * latents
    target = latents - noise

    prediction = model(noisy, s * T_MAX, context, context_mask, pooled)
    return F.mse_loss(prediction, target)


@torch.inference_mode()
def evaluate_pooled(models, text, data, batch_size, device):
    """Identical uniform-s validation as unet/training.py (same seeds 1234 + index)."""
    for model in models:
        model.eval()
    totals = [0.0] * len(models)
    batches = 0
    for index, (latents, text_ids) in enumerate(data.iter_batches(batch_size, shuffle=False)):
        generator = torch.Generator().manual_seed(1234 + index)
        s = torch.rand(len(text_ids), generator=generator).to(device)
        noise = torch.randn(latents.shape, generator=generator).to(device)
        context, context_mask, pooled = text.get_with_pooled(text_ids)
        for i, model in enumerate(models):
            totals[i] += flow_matching_loss_pooled(
                model, latents, context, context_mask, pooled, s=s, noise=noise
            ).item()
        batches += 1
    return [total / max(batches, 1) for total in totals]


def save_checkpoint(path, model, ema, optimizer, normalizer, epoch, global_step, best_val_loss, args):
    path = Path(path)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "channel_norm": normalizer.state_dict(),
        "config": {
            **vars(args),
            "latent_channels": 4,
            "latent_size": 8,
            "context_dim": CLIP_DIM,
            "pooled_dim": CLIP_DIM,
            "max_tokens": CLIP_MAX_TOKENS,
            "text_encoder": f"{MODEL_NAME}, per-token + pooled, prefix stripped",
            "arch_upgrades": "2D_sincos_pos_embed + AdaGN_scale_shift + pooled_CLIP_in_cond_emb",
            "latent_scale": LATENT_SCALE,
            "t_max": T_MAX,
            "time_sampling": f"logit_normal(mean={args.ln_mean}, std={args.ln_std})",
            "regularization": (
                f"posterior_sampling={args.posterior_sampling}, "
                f"alt_caption_prob={args.alt_caption_prob}"
            ),
            "channel_norm": normalizer.state_dict(),
            "flow": "x_s = (1 - s) * noise + s * data_norm, target = data_norm - noise, t = t_max * s",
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
    parser.add_argument("--posterior-sampling", action="store_true",
                        help="Sample z ~ N(mean, std) using cached VAE posterior stds (no flips)")
    parser.add_argument("--alt-caption-prob", type=float, default=0.0,
                        help="Probability of substituting caption_alt_id when available")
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

    train_data = LatentCaptionData("train", device)
    val_data = LatentCaptionData("val", device)
    text = CLIPPooledTextCache(device=device)

    normalizer = ChannelNormalizer.fit(train_data.latents, device=device)
    train_data.latents = normalizer.normalize(train_data.latents)
    val_data.latents = normalizer.normalize(val_data.latents)

    train_std_norm = None
    if args.posterior_sampling:
        std_path = EXP23_CACHE_DIR / "train_latents_std.npy"
        if not std_path.exists():
            raise FileNotFoundError(f"{std_path} missing; run python -m improvement.exp23.precompute_augmented")
        raw_std = torch.from_numpy(np.load(std_path)).to(device)
        train_std_norm = (raw_std.float() / normalizer.std).to(torch.float16)

    train_alt_ids = None
    if args.alt_caption_prob > 0.0:
        meta = pd.read_parquet(DATA_DIR / "train_meta.parquet")
        train_alt_ids = meta["caption_alt_id"].to_numpy()
        if len(train_alt_ids) != len(train_data):
            raise ValueError(f"train_alt_ids len {len(train_alt_ids)} != train_data len {len(train_data)}")

    model = ConditionedUnet(context_dim=CLIP_DIM, pooled_dim=CLIP_DIM).to(device)
    ema = EMA(model, args.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    st = normalizer.state_dict()
    print(f"Exp 3.2 (2D Pos + AdaGN + Pooled CLIP) | params: {sum(p.numel() for p in model.parameters()):,} on {device} | "
          f"amp={'bf16' if use_bf16 else 'fp32'} | epochs={args.epochs} (LR schedule={args.schedule_epochs}) | "
          f"posterior={args.posterior_sampling}, alt_cap={args.alt_caption_prob}",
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
            save_checkpoint(model_dir / "unet_best.pt", model, ema, None, normalizer,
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
            epoch_seed = args.seed * 100_003 + epoch
            drop_rng = np.random.default_rng(epoch_seed)
            aug_rng = np.random.default_rng(epoch_seed + 17)
            train_loss, batches = 0.0, 0
            started = time.time()

            indices = np.arange(len(train_data))
            np.random.default_rng(epoch_seed).shuffle(indices)
            n_batches_avail = len(indices) // args.batch_size

            for batch_index in range(1, min(n_batches_avail, steps_per_epoch) + 1):
                start = (batch_index - 1) * args.batch_size
                batch_idx = indices[start : start + args.batch_size]
                batch_idx_t = torch.as_tensor(batch_idx, device=device)

                latents = train_data.latents[batch_idx_t]
                if train_std_norm is not None:
                    latents = latents + train_std_norm[batch_idx_t].float() * torch.randn_like(latents)

                text_ids = train_data.text_ids[batch_idx].copy()
                if train_alt_ids is not None:
                    alt = train_alt_ids[batch_idx]
                    use_alt = (alt >= 0) & (aug_rng.random(len(batch_idx)) < args.alt_caption_prob)
                    text_ids = np.where(use_alt, alt, text_ids)

                dropped = drop_rng.random(len(text_ids)) < args.cond_drop
                text_ids = np.where(dropped, text.empty_id, text_ids)
                context, context_mask, pooled = text.get_with_pooled(text_ids)

                lr = lr_at(global_step, total_steps, args.lr, args.warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                s = sample_logit_normal(len(latents), device, mean=args.ln_mean, std=args.ln_std)

                optimizer.zero_grad(set_to_none=True)
                with autocast_ctx():
                    loss = flow_matching_loss_pooled(model, latents, context, context_mask, pooled, s=s)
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
            val_loss, val_loss_ema = evaluate_pooled([model, ema.model], text, val_data,
                                                     args.batch_size, device)
            print(f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"val_loss_ema={val_loss_ema:.4f} ({time.time() - started:.0f}s)", flush=True)

            writer.writerow([epoch, global_step, train_loss, val_loss, val_loss_ema, lr])
            log_file.flush()
            with (log_dir / "status.json").open("w") as status_file:
                json.dump({"epoch": epoch, "global_step": global_step, "train_loss": train_loss,
                           "val_loss": val_loss, "val_loss_ema": val_loss_ema,
                           "posterior_sampling": args.posterior_sampling,
                           "alt_caption_prob": args.alt_caption_prob,
                           "channel_norm": st, "device": str(device)}, status_file, indent=2)

            if val_loss_ema < best_val_loss:
                best_val_loss = val_loss_ema
                save_checkpoint(model_dir / "unet_best.pt", model, ema, None, normalizer, epoch,
                                global_step, best_val_loss, args)
                print(f"Saved best model to {model_dir / 'unet_best.pt'}", flush=True)

            if args.checkpoint_every > 0 and (epoch + 1) % args.checkpoint_every == 0:
                save_checkpoint(checkpoint_dir / "unet_latest.pt", model, ema, optimizer, normalizer,
                                epoch, global_step, best_val_loss, args)

        print(f"Training complete. Logs: {log_dir}")


if __name__ == "__main__":
    main()
