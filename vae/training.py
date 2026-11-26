import argparse
import csv
import json
from pathlib import Path
from datetime import datetime

import torch

from vae.loader import PixelDataLoader
from vae.encoder import Encoder
from vae.decoder import Decoder


ROOT = Path(__file__).resolve().parent


def get_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def loss_fn(batch, recon, mean, std, kl_beta):
    recon_loss = torch.abs(batch - recon).mean()
    kl_per_element = -0.5 * (
        1.0 + 2.0 * torch.log(std.clamp(min=1e-6)) - mean.pow(2) - std.pow(2)
    )
    kl_loss = kl_per_element.flatten(1).sum(dim=1).mean()
    return recon_loss + kl_beta * kl_loss, recon_loss, kl_loss


@torch.inference_mode()
def evaluate(enc, dec, loader, batch_size, kl_beta, device):
    """Deterministic eval: decode the posterior mean, not a sampled z."""
    enc.eval()
    dec.eval()
    totals = dict(loss=0.0, recon=0.0, kl=0.0, std=0.0, mean_spread=0.0)
    batches = 0
    for batch in loader.iter_batches(batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        _, mean, std = enc(batch)
        recon = dec(mean)
        loss, recon_loss, kl_loss = loss_fn(batch, recon, mean, std, kl_beta)
        totals["loss"] += loss.item()
        totals["recon"] += recon_loss.item()
        totals["kl"] += kl_loss.item()
        totals["std"] += std.mean().item()
        # How much the latent mean varies across images (0 => collapsed).
        totals["mean_spread"] += mean.std(dim=0).mean().item()
        batches += 1
    enc.train()
    dec.train()
    return {k: v / max(batches, 1) for k, v in totals.items()}


def beta_at(step, steps_per_epoch, target, warmup_start, warmup_epochs):
    """0 for `warmup_start` epochs, then a linear ramp to `target`."""
    epochs_done = step / max(steps_per_epoch, 1)
    if warmup_epochs <= 0:
        return target if epochs_done >= warmup_start else 0.0
    ramp = (epochs_done - warmup_start) / warmup_epochs
    return target * min(max(ramp, 0.0), 1.0)


def mean_image_baseline(train_loader, val_loader, device, n=5000):
    """Val L1 of always predicting the average training image."""
    step = max(len(train_loader) // n, 1)
    avg = train_loader.load_batch(range(0, len(train_loader), step)).mean(0, keepdim=True)
    total, count = 0.0, 0
    for batch in val_loader.iter_batches(batch_size=512, shuffle=False):
        total += torch.abs(batch - avg).mean().item()
        count += 1
    return total / max(count, 1)


def save_checkpoint(path, enc, dec, optimizer, epoch, global_step, best_val_loss,
                    batch_size, kl_beta, lr):
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "encoder": enc.state_dict(),
        "decoder": dec.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": {
            "latent_channels": 4,
            "image_channels": 3,
            "image_size": 32,
            "batch_size": batch_size,
            "kl_loss_beta": kl_beta,
            "learning_rate": lr,
        },
    }, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--kl-beta", type=float, default=1e-6)
    parser.add_argument("--device")
    parser.add_argument("--resume")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=0,
                        help="Limit batches per epoch; 0 uses the full training split")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--kl-warmup-start", type=float, default=0,
                        help="Epochs with KL weight 0 (plain autoencoder) before ramping")
    parser.add_argument("--kl-warmup-epochs", type=float, default=0,
                        help="Epochs to ramp the KL weight linearly up to --kl-beta")
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--out-dir",
                        help="Write logs/, checkpoints/ and models/ here instead "
                             "of the project root (for experiments)")
    args = parser.parse_args()

    device = get_device(args.device)
    enc = Encoder().to(device)
    dec = Decoder().to(device)
    optimizer = torch.optim.AdamW(
        list(enc.parameters()) + list(dec.parameters()), lr=args.lr
    )

    out_dir = Path(args.out_dir) if args.out_dir else ROOT
    log_dir = out_dir / "logs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    checkpoint_dir = out_dir / "checkpoints"
    model_dir = out_dir / "models"
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        enc.load_state_dict(checkpoint["encoder"])
        dec.load_state_dict(checkpoint["decoder"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        global_step = checkpoint["global_step"]
        best_val_loss = checkpoint["best_val_loss"]
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    train_loader = PixelDataLoader(split="train", device=device)
    val_loader = PixelDataLoader(split="val", device=device)
    steps_per_epoch = -(-len(train_loader) // args.batch_size)
    if args.max_batches > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_batches)
    baseline_l1 = mean_image_baseline(train_loader, val_loader, device)
    print(f"Average-image baseline val L1: {baseline_l1:.6f} "
          f"(recon must beat this by a wide margin)")
    warmup_end_epoch = args.kl_warmup_start + args.kl_warmup_epochs
    metrics_path = log_dir / "metrics.csv"
    with metrics_path.open("w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow([
            "epoch", "step", "train_loss", "train_recon_loss", "train_kl_loss",
            "val_loss", "val_recon_loss", "val_kl_loss", "learning_rate",
            "kl_beta", "val_latent_std", "val_latent_mean_spread",
        ])
        log_file.flush()

        for epoch in range(start_epoch, args.epochs):
            enc.train()
            dec.train()
            train_loss = train_recon = train_kl = 0.0
            batches = 0

            for batch_index, batch in enumerate(train_loader.iter_batches(
                batch_size=args.batch_size, shuffle=True, seed=epoch
            ), start=1):
                if args.max_batches > 0 and batch_index > args.max_batches:
                    break
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                beta = beta_at(
                    global_step, steps_per_epoch, args.kl_beta,
                    args.kl_warmup_start, args.kl_warmup_epochs,
                )
                z, mean, std = enc(batch)
                recon = dec(z)
                loss, recon_loss, kl_loss = loss_fn(
                    batch, recon, mean, std, beta
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss at epoch {epoch}, batch {batch_index}: "
                        f"loss={loss.item():.6g}"
                    )
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                train_recon += recon_loss.item()
                train_kl += kl_loss.item()
                batches += 1
                global_step += 1
                if args.log_every > 0 and batch_index % args.log_every == 0:
                    print(
                        f"epoch={epoch} batch={batch_index} "
                        f"loss={loss.item():.6f} "
                        f"recon_loss={recon_loss.item():.6f} "
                        f"kl_loss={kl_loss.item():.6f}",
                        flush=True,
                    )

            train_loss /= max(batches, 1)
            train_recon /= max(batches, 1)
            train_kl /= max(batches, 1)
            # Validate at the full target beta so val_loss is comparable across epochs.
            val = evaluate(
                enc, dec, val_loader, args.batch_size, args.kl_beta, device
            )
            val_loss, val_recon, val_kl = val["loss"], val["recon"], val["kl"]

            print(
                f"epoch={epoch} train_loss={train_loss:.6f} "
                f"val_loss={val_loss:.6f} val_recon={val_recon:.6f} "
                f"(baseline {baseline_l1:.6f}) val_kl={val_kl:.3f} "
                f"latent_std={val['std']:.4f} mean_spread={val['mean_spread']:.4f} "
                f"beta={beta:.2e}"
            )
            if epoch >= args.kl_warmup_start and (
                val_kl < 1.0 or val_recon > 0.9 * baseline_l1
            ):
                print("WARNING: possible posterior collapse (tiny KL or recon "
                      "near the average-image baseline)")
            writer.writerow([
                epoch, global_step, train_loss, train_recon, train_kl,
                val_loss, val_recon, val_kl, args.lr,
                beta, val["std"], val["mean_spread"],
            ])
            log_file.flush()

            with (log_dir / "status.json").open("w") as status_file:
                json.dump({
                    "epoch": epoch,
                    "global_step": global_step,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "device": str(device),
                }, status_file, indent=2)

            # Snapshot the plain autoencoder right before the KL weight turns on,
            # so a bad ramp can't destroy it (latest.pt is overwritten each epoch).
            if beta_at(global_step, steps_per_epoch, args.kl_beta,
                       args.kl_warmup_start, args.kl_warmup_epochs) == 0 and beta_at(
                    global_step + 1, steps_per_epoch, args.kl_beta,
                    args.kl_warmup_start, args.kl_warmup_epochs) > 0:
                pre_kl_path = model_dir / "vae_pre_kl.pt"
                save_checkpoint(
                    pre_kl_path, enc, dec, optimizer, epoch, global_step,
                    best_val_loss, args.batch_size, args.kl_beta, args.lr
                )
                print(f"Saved pre-KL autoencoder to {pre_kl_path}")

            # Only select the best model / count early-stop patience once the KL
            # weight has reached its target; before that, val_loss is not
            # comparable to what the final objective will reward.
            if epoch + 1 >= warmup_end_epoch:
                improvement = best_val_loss - val_loss
                if improvement > args.early_stop_min_delta:
                    best_val_loss = val_loss
                    epochs_without_improvement = 0
                    best_path = model_dir / "vae_best.pt"
                    save_checkpoint(
                        best_path, enc, dec, optimizer, epoch, global_step,
                        best_val_loss, args.batch_size, args.kl_beta, args.lr
                    )
                    print(f"Saved best model to {best_path} (val_loss={val_loss:.6f})")
                else:
                    epochs_without_improvement += 1
                    print(
                        f"No meaningful validation improvement "
                        f"({epochs_without_improvement}/{args.early_stop_patience})"
                    )

                if epochs_without_improvement >= args.early_stop_patience:
                    print(
                        f"Early stopping: validation loss improved by less than "
                        f"{args.early_stop_min_delta:.6g} for "
                        f"{args.early_stop_patience} consecutive epochs"
                    )
                    break
            else:
                print(f"KL warmup in progress (ends after epoch {warmup_end_epoch - 1:g}); "
                      f"best-model selection paused")

            if args.checkpoint_every > 0 and (
                epoch + 1
            ) % args.checkpoint_every == 0:
                save_checkpoint(
                    checkpoint_dir / "latest.pt", enc, dec, optimizer, epoch,
                    global_step, best_val_loss, args.batch_size, args.kl_beta,
                    args.lr
                )

        print(f"Training complete. Logs: {log_dir}")


if __name__ == "__main__":
    main()



