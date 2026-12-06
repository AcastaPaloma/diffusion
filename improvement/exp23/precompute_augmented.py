"""Experiment 2.3, Step 1: cache VAE posterior stds and image-space flipped latents.

Exp 0.3 showed Channels 2 & 3 are left-right asymmetric in latent space, so horizontal
flip augmentation MUST flip the 32x32 RGB image before the frozen VAE encoder (never
flipping the 8x8 latent directly).

Writes to improvement/exp23/cache/ (leaving data/packed/ untouched):
    train_latents_std.npy           (172330, 4, 8, 8) float16, std * LATENT_SCALE
    train_latents_flip_mean.npy     (172330, 4, 8, 8) float16, flipped mean * LATENT_SCALE
    train_latents_flip_std.npy      (172330, 4, 8, 8) float16, flipped std * LATENT_SCALE

Run from the project root (takes ~30s on MPS):
    python -m improvement.exp23.precompute_augmented
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from vae.frozen import LATENT_SCALE, load_frozen_encoder
from vae.loader import PixelDataLoader
from vae.training import get_device

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache"


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device")
    args = parser.parse_args()

    device = get_device(args.device)
    encoder = load_frozen_encoder(device)
    loader = PixelDataLoader(split="train", device=device)
    n = len(loader)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    orig_std = np.empty((n, 4, 8, 8), dtype=np.float16)
    flip_mean = np.empty((n, 4, 8, 8), dtype=np.float16)
    flip_std = np.empty((n, 4, 8, 8), dtype=np.float16)

    started = time.time()
    print(f"Precomputing posterior std + image-space flipped latents for {n:,} train sprites on {device}...",
          flush=True)

    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        images = loader.load_batch(range(start, end))
        _, _, std_o = encoder(images)
        _, mean_f, std_f = encoder(torch.flip(images, dims=[-1]))

        orig_std[start:end] = (std_o * LATENT_SCALE).cpu().numpy().astype(np.float16)
        flip_mean[start:end] = (mean_f * LATENT_SCALE).cpu().numpy().astype(np.float16)
        flip_std[start:end] = (std_f * LATENT_SCALE).cpu().numpy().astype(np.float16)

        if (start // args.batch_size) % 40 == 0 or end == n:
            print(f"  {end:6d}/{n} ({time.time() - started:.1f}s)", flush=True)

    np.save(CACHE_DIR / "train_latents_std.npy", orig_std)
    np.save(CACHE_DIR / "train_latents_flip_mean.npy", flip_mean)
    np.save(CACHE_DIR / "train_latents_flip_std.npy", flip_std)

    print(f"Done in {time.time() - started:.1f}s -> {CACHE_DIR}")
    print(f"  orig_std  mean={orig_std.astype(np.float32).mean():.4f} max={orig_std.astype(np.float32).max():.4f}")
    print(f"  flip_mean mean={flip_mean.astype(np.float32).mean():+.4f} std={flip_mean.astype(np.float32).std():.4f}")


if __name__ == "__main__":
    main()
