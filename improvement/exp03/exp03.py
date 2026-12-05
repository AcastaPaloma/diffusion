"""Experiment 0.3, part 1: how the real VAE latents are distributed.

For each split: overall and per-channel mean, std, p1, p99, min, max -> latent_stats.csv,
and the 8x8 map of per-location std across images -> latent_std_maps.png.

Run from the project root:
    python -m improvement.exp03.exp03
    python -m improvement.exp03.exp03 --split val train
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from unet.data import latents_path

HERE = Path(__file__).resolve().parent
INK, INK_2 = "#191919", "#666666"


# ---------- data ----------

def load_latents(split):
    """(N, 4, 8, 8) float32, the scaled latents the U-Net is trained on."""
    return np.load(latents_path(split)).astype(np.float32)


# ---------- statistics ----------

def describe(values):
    """mean, std, p1, p99, min, max of a flat array."""
    p1, p99 = np.percentile(values, [1, 99])
    return {"mean": values.mean(), "std": values.std(), "p1": p1, "p99": p99,
            "min": values.min(), "max": values.max()}


def channel_stats(latents, split):
    """One row for all channels together, then one row per channel."""
    rows = [{"split": split, "channel": "all", **describe(latents.ravel())}]
    for c in range(latents.shape[1]):
        rows.append({"split": split, "channel": str(c), **describe(latents[:, c].ravel())})
    return rows


def std_maps(latents):
    """Std across images at each (h, w): (5, 8, 8) = channels 0-3, then their average."""
    per_channel = latents.std(axis=0)                     # (4, 8, 8)
    return np.concatenate([per_channel, per_channel.mean(axis=0, keepdims=True)])


# ---------- output ----------

def save_stats(rows, path):
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False, float_format="%.4f")
    return table


def plot_std_maps(maps_by_split, path, title="Experiment 0.3: per-location std of the real latents"):
    """One row per split, one column per channel plus the average; one shared color scale."""
    splits = list(maps_by_split)
    titles = ["channel 0", "channel 1", "channel 2", "channel 3", "average of 4"]
    vmin = min(m.min() for m in maps_by_split.values())
    vmax = max(m.max() for m in maps_by_split.values())

    fig, axes = plt.subplots(len(splits), 5, figsize=(16, 3.4 * len(splits) + 0.8),
                             squeeze=False, constrained_layout=True)
    for r, split in enumerate(splits):
        for c, column in enumerate(titles):
            ax = axes[r, c]
            grid = maps_by_split[split][c]
            image = ax.imshow(grid, cmap="Blues", vmin=vmin, vmax=vmax)
            for (h, w), value in np.ndenumerate(grid):
                dark = (value - vmin) / (vmax - vmin) > 0.6
                ax.text(w, h, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if dark else INK)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(column if r == 0 else "", color=INK, fontsize=11)
            if c == 0:
                ax.set_ylabel(split, color=INK, fontsize=12)

    bar = fig.colorbar(image, ax=axes, shrink=0.8, pad=0.01)
    bar.set_label("std across images at each latent cell", color=INK_2)
    bar.ax.tick_params(colors=INK_2)
    fig.suptitle(f"{title} (8×8 grid; each cell ≈ a 4×4 pixel patch)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------- entry point ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", nargs="+", default=["train", "val"])
    parser.add_argument("--stats-out", default=str(HERE / "latent_stats.csv"))
    parser.add_argument("--maps-out", default=str(HERE / "latent_std_maps.png"))
    args = parser.parse_args()

    rows, maps = [], {}
    for split in args.split:
        latents = load_latents(split)
        print(f"{split}: {latents.shape}")
        rows += channel_stats(latents, split)
        maps[split] = std_maps(latents)

    table = save_stats(rows, args.stats_out)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_std_maps(maps, args.maps_out)
    print(f"\nstats -> {args.stats_out}\nmaps  -> {args.maps_out}")


if __name__ == "__main__":
    main()
