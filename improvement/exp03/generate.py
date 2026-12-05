"""Experiment 0.3, part 2: statistics of generated latents, next to the real val latents.

Samples the frozen EMA U-Net (50 Euler steps, fixed seed) on val captions at each guidance
value, plus one batch with the empty caption, and keeps the (N, 4, 8, 8) latents from
before the VAE decoder. Every run starts from the same noise, so the runs differ only in
guidance and caption.

Writes, next to this file:
    generated_latents.npz       the raw latents, one array per run
    generated_stats.csv         overall and per-channel mean, std, p1, p99, min, max
    generated_std_maps.png      8x8 per-location std maps, real val first

Run from the project root:
    python -m improvement.exp03.generate
    python -m improvement.exp03.generate --n 64 --guidance 1 3 6 --no-empty
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from improvement.exp03.exp03 import channel_stats, load_latents, plot_std_maps, save_stats, std_maps
from unet.data import TextCache
from unet.minilm import DATA_DIR
from unet.sample import load_unet, sample
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


# ---------- captions ----------

def pick_caption_ids(split, n):
    """n caption ids spread evenly across the split (the same rows every run)."""
    meta = pd.read_parquet(DATA_DIR / f"{split}_meta.parquet")
    rows = np.linspace(0, len(meta) - 1, n).round().astype(int)
    return meta["caption_id"].to_numpy()[rows]


# ---------- sampling ----------

def generate(model, text, caption_ids, guidance, steps, seed, empty=False):
    """(N, 4, 8, 8) latents before decoding. empty=True replaces every caption with ''."""
    if empty:
        caption_ids = np.full_like(caption_ids, text.empty_id)
    context, mask = text.get(caption_ids)
    empty_context, empty_mask = text.get([text.empty_id])
    generator = torch.Generator().manual_seed(seed)  # same starting noise for every run
    latents = sample(model, context, mask, empty_context, empty_mask,
                     steps=steps, guidance=guidance, generator=generator)
    return latents.cpu().numpy()


def run_name(guidance, empty=False):
    return "gen empty" if empty else f"gen g={guidance:g}"


def generate_all(model, text, caption_ids, guidances, steps, seed, with_empty=True):
    """{name: latents} for each guidance value, then the empty-caption batch (g = 1)."""
    runs = {}
    for guidance in guidances:
        runs[run_name(guidance)] = generate(model, text, caption_ids, guidance, steps, seed)
        print(f"sampled {run_name(guidance)}")
    if with_empty:
        runs[run_name(1.0, empty=True)] = generate(model, text, caption_ids, 1.0, steps, seed, empty=True)
        print(f"sampled {run_name(1.0, empty=True)}")
    return runs


# ---------- entry point ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "unet_best.pt"))
    parser.add_argument("--split", default="val", help="Where the captions come from")
    parser.add_argument("--n", type=int, default=128, help="Number of captions (= latents per run)")
    parser.add_argument("--guidance", type=float, nargs="+", default=[1.0, 3.0, 6.0])
    parser.add_argument("--no-empty", action="store_true", help="Skip the empty-caption batch")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--latents-out", default=str(HERE / "generated_latents.npz"))
    parser.add_argument("--stats-out", default=str(HERE / "generated_stats.csv"))
    parser.add_argument("--maps-out", default=str(HERE / "generated_std_maps.png"))
    args = parser.parse_args()

    device = get_device(args.device)
    model, checkpoint = load_unet(args.checkpoint, device)
    text = TextCache(device)
    caption_ids = pick_caption_ids(args.split, args.n)
    print(f"EMA epoch {checkpoint['epoch']}, {args.n} {args.split} captions, "
          f"{args.steps} steps, seed {args.seed}, device {device}")

    runs = generate_all(model, text, caption_ids, args.guidance, args.steps, args.seed,
                        with_empty=not args.no_empty)
    np.savez(args.latents_out, **runs)

    # Real val latents first, as the reference
    everything = {f"real {args.split}": load_latents(args.split), **runs}
    rows = [row for name, latents in everything.items() for row in channel_stats(latents, name)]
    table = save_stats(rows, args.stats_out).rename(columns={"split": "source"})
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_std_maps({name: std_maps(latents) for name, latents in everything.items()},
                  args.maps_out, title="Experiment 0.3: per-location std, real vs generated latents")
    print(f"\nlatents -> {args.latents_out}\nstats   -> {args.stats_out}\nmaps    -> {args.maps_out}")


if __name__ == "__main__":
    main()
