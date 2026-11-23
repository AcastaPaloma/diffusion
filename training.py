import argparse
import csv
import json
from pathlib import Path
from datetime import datetime

import torch

from loader import PixelDataLoader
from encoder import Encoder
from decoder import Decoder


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
    enc.eval()
    dec.eval()
    total = recon_total = kl_total = 0.0
    batches = 0
    for batch in loader.iter_batches(batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        z, mean, std = enc(batch)
        recon = dec(z)
        loss, recon_loss, kl_loss = loss_fn(batch, recon, mean, std, kl_beta)
        total += loss.item()
        recon_total += recon_loss.item()
        kl_total += kl_loss.item()
        batches += 1
    enc.train()
    dec.train()
    return (
        total / max(batches, 1),
        recon_total / max(batches, 1),
        kl_total / max(batches, 1),
    )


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
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--kl-beta", type=float, default=1e-6)
    parser.add_argument("--device")
    parser.add_argument("--resume")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=0,
                        help="Limit batches per epoch; 0 uses the full training split")
    parser.add_argument("--log-every", type=int, default=1)
    args = parser.parse_args()

    device = get_device(args.device)
    enc = Encoder().to(device)
    dec = Decoder().to(device)
    optimizer = torch.optim.AdamW(
        list(enc.parameters()) + list(dec.parameters()), lr=args.lr
    )

    log_dir = ROOT / "logs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    checkpoint_dir = ROOT / "checkpoints"
    model_dir = ROOT / "models"
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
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
    metrics_path = log_dir / "metrics.csv"
    with metrics_path.open("w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow([
            "epoch", "step", "train_loss", "train_recon_loss", "train_kl_loss",
            "val_loss", "val_recon_loss", "val_kl_loss", "learning_rate",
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
                z, mean, std = enc(batch)
                recon = dec(z)
                loss, recon_loss, kl_loss = loss_fn(
                    batch, recon, mean, std, args.kl_beta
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
            val_loss, val_recon, val_kl = evaluate(
                enc, dec, val_loader, args.batch_size, args.kl_beta, device
            )

            print(
                f"epoch={epoch} train_loss={train_loss:.6f} "
                f"val_loss={val_loss:.6f}"
            )
            writer.writerow([
                epoch, global_step, train_loss, train_recon, train_kl,
                val_loss, val_recon, val_kl, args.lr,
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

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = model_dir / "vae_best.pt"
                save_checkpoint(
                    best_path, enc, dec, optimizer, epoch, global_step,
                    best_val_loss, args.batch_size, args.kl_beta, args.lr
                )
                print(f"Saved best model to {best_path} (val_loss={val_loss:.6f})")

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



