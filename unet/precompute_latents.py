"""Encode every image with the frozen VAE once and cache the latents.

Run from the project root, again whenever the VAE changes:
    python -m unet.precompute_latents
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from unet.data import latents_path
from vae.frozen import load_frozen_encoder, encode
from vae.loader import PixelDataLoader
from vae.training import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device")
    args = parser.parse_args()

    device = get_device(args.device)
    encoder = load_frozen_encoder(device)

    for split in args.splits:
        loader = PixelDataLoader(split=split, device=device)
        chunks = []
        for start in range(0, len(loader), args.batch_size):
            indices = list(range(start, min(start + args.batch_size, len(loader))))
            chunks.append(encode(encoder, loader.load_batch(indices)).cpu())
        latents = torch.cat(chunks).numpy()  # (N, 4, 8, 8), already scaled by LATENT_SCALE

        np.save(latents_path(split), latents)
        print(
            f"{split}: {latents.shape} -> {latents_path(split)}\n"
            f"  overall mean {latents.mean():+.4f}, std {latents.std():.4f} (noise has std 1)\n"
            f"  per-channel std {np.round(latents.std(axis=(0, 2, 3)), 3)}"
        )


if __name__ == "__main__":
    main()
