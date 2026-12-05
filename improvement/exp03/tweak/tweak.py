"""Experiment 0.3 tweak: visualize what each of the 4 VAE latent channels controls.

Takes real validation sprites' cached (4, 8, 8) latents, perturbs one channel at a time,
and decodes them with the frozen VAE decoder:
    channel_sweep.png     add delta in [-2, -1, -0.5, 0, +0.5, +1, +2] to one channel
    channel_ablation.png  zero out one channel, or keep only one channel

Run from the project root:
    python -m improvement.exp03.tweak.tweak
    python -m improvement.exp03.tweak.tweak --split val --n-sweep 4 --n-ablate 6
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[3])

from unet.data import latents_path
from unet.minilm import DATA_DIR
from vae.frozen import decode, load_frozen_decoder
from vae.training import get_device

HERE = Path(__file__).resolve().parent
INK, INK_2 = "#191919", "#666666"
DELTAS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)


def pick_samples(split, n):
    """n evenly spaced real images, captions, and cached scaled latents from split."""
    meta = pd.read_parquet(DATA_DIR / f"{split}_meta.parquet")
    rows = np.linspace(0, len(meta) - 1, n).round().astype(int)
    captions = meta["text"].to_numpy()[rows].tolist()
    real = np.load(DATA_DIR / f"{split}_images.npy", mmap_mode="r")[rows, ..., :3]
    real = np.asarray(real, dtype=np.float32) / 255.0  # (n, 32, 32, 3)
    latents = np.load(latents_path(split), mmap_mode="r")[rows].astype(np.float32)  # (n, 4, 8, 8)
    return captions, real, torch.from_numpy(latents)


def decode_np(decoder, latents, device):
    """(B, 4, 8, 8) scaled latents -> (B, 32, 32, 3) float32 in [0, 1]."""
    imgs = decode(decoder, latents.to(device))
    return imgs.permute(0, 2, 3, 1).cpu().numpy()


def plot_sweep(decoder, captions, latents, deltas, device, out_path):
    """For each sprite and each channel, sweep adding delta to that single channel."""
    n = len(captions)
    n_cols = len(deltas)
    fig = plt.figure(figsize=(1.45 * n_cols + 2.0, 1.35 * 4 * n + 1.0), dpi=160, facecolor="white")
    outer = fig.add_gridspec(n, 1, hspace=0.22, top=0.94, bottom=0.02, left=0.14, right=0.98)

    for s_idx in range(n):
        inner = outer[s_idx].subgridspec(4, n_cols, wspace=0.06, hspace=0.08)
        base = latents[s_idx : s_idx + 1]  # (1, 4, 8, 8)

        for ch in range(4):
            batch = base.repeat(n_cols, 1, 1, 1)
            for d_idx, delta in enumerate(deltas):
                batch[d_idx, ch] = batch[d_idx, ch] + delta
            decoded = decode_np(decoder, batch, device)

            for d_idx, delta in enumerate(deltas):
                ax = fig.add_subplot(inner[ch, d_idx])
                ax.imshow(decoded[d_idx], interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                is_zero = abs(delta) < 1e-9
                for spine in ax.spines.values():
                    spine.set_edgecolor("#e67e22" if is_zero else "#dddddd")
                    spine.set_linewidth(2.0 if is_zero else 0.7)

                if s_idx == 0 and ch == 0:
                    label = "0 (orig)" if is_zero else f"{delta:+g}"
                    ax.set_title(label, fontsize=9, color=INK, fontweight="bold" if is_zero else "normal", pad=5)
                if d_idx == 0:
                    ax.set_ylabel(f"ch {ch}", fontsize=8.5, color=INK_2, rotation=0, labelpad=20, va="center")
                if ch == 0 and d_idx == 0:
                    ax.text(-0.55, 1.15, captions[s_idx][:36], transform=ax.transAxes,
                            fontsize=9.5, fontweight="bold", color=INK, ha="left", va="bottom")

    fig.suptitle("Experiment 0.3 tweak: nudging one latent channel at a time (delta in scaled latent units)",
                 fontsize=11, color=INK, x=0.02, ha="left", y=0.985)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_ablation(decoder, captions, real, latents, device, out_path):
    """Compare real, full VAE, zeroing each channel, and keeping only each channel."""
    n = len(captions)
    col_names = ["real", "VAE", "zero ch0", "zero ch1", "zero ch2", "zero ch3",
                 "only ch0", "only ch1", "only ch2", "only ch3"]
    n_cols = len(col_names)

    # Decode all 9 latent variants in one pass per variant
    cols = [real, decode_np(decoder, latents, device)]
    for ch in range(4):
        z = latents.clone()
        z[:, ch] = 0.0
        cols.append(decode_np(decoder, z, device))
    for ch in range(4):
        z = torch.zeros_like(latents)
        z[:, ch] = latents[:, ch]
        cols.append(decode_np(decoder, z, device))

    fig, axes = plt.subplots(n, n_cols, figsize=(1.35 * n_cols + 1.8, 1.4 * n + 0.9), dpi=160, facecolor="white")
    if n == 1:
        axes = axes[None, :]

    for r in range(n):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(cols[c][r], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#dddddd")
                spine.set_linewidth(0.7)
            if r == 0:
                ax.set_title(col_names[c], fontsize=8.5, color=INK, pad=5)
            if c == 0:
                ax.set_ylabel(captions[r][:26], fontsize=8, color=INK, rotation=0, labelpad=8, ha="right", va="center")

    fig.suptitle("Experiment 0.3 tweak: zeroing one channel vs keeping only one channel",
                 fontsize=11, color=INK, x=0.02, ha="left", y=0.98)
    fig.subplots_adjust(left=0.16, right=0.985, top=0.90, bottom=0.03, wspace=0.08, hspace=0.12)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val")
    parser.add_argument("--n-sweep", type=int, default=4)
    parser.add_argument("--n-ablate", type=int, default=6)
    parser.add_argument("--device")
    args = parser.parse_args()

    device = get_device(args.device)
    decoder = load_frozen_decoder(device)

    captions_s, _, latents_s = pick_samples(args.split, args.n_sweep)
    sweep_path = HERE / "channel_sweep.png"
    plot_sweep(decoder, captions_s, latents_s, DELTAS, device, sweep_path)

    captions_a, real_a, latents_a = pick_samples(args.split, args.n_ablate)
    ablate_path = HERE / "channel_ablation.png"
    plot_ablation(decoder, captions_a, real_a, latents_a, device, ablate_path)

    print(f"sweep    -> {sweep_path}\nablation -> {ablate_path}")


if __name__ == "__main__":
    main()
