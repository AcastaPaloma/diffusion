"""Experiment 0.2, part 2: velocity MSE at fixed probe times s, averaged over a split.

Each image gets the same noise at every s, so the curve across s is not shaken by
fresh noise draws. Results land in one CSV, one row per (split, condition, s); running
again for another split adds rows and replaces the old ones with the same key.

Run from the project root:
    python -m improvement.exp02.exp02                          # val, all 720 images
    python -m improvement.exp02.exp02 --split train --n-images 720
    python -m improvement.exp02.exp02 --split val train --draws 3
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from unet.data import LatentCaptionData, TextCache
from unet.flow_matching import flow_matching_loss
from unet.unet import DenoisingUnet
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

range_search = range(5, 100, 10)


# ---------- probe times ----------

def probe_times(raw_range=range_search, scale=100):
    """range(5, 100, 10) -> [0.05, 0.15, ..., 0.95]."""
    return [s_raw / scale for s_raw in raw_range]


# ---------- model ----------

def load_model(path, device, use_ema=True):
    """Frozen U-Net from a training checkpoint; the EMA weights by default."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = DenoisingUnet().to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["ema"]["model"] if use_ema else checkpoint["model"])
    return model, checkpoint


# ---------- data ----------

def select_indices(total, n_images=None, seed=0):
    """All indices, or a fixed random subset of n_images (sorted, for readable order)."""
    if n_images is None or n_images >= total:
        return np.arange(total)
    return np.sort(np.random.default_rng(seed).choice(total, n_images, replace=False))


def load_split(split, device, n_images=None, seed=0):
    """Latents (N, 4, 8, 8) on the device and their caption ids (N,)."""
    data = LatentCaptionData(split, "cpu")  # subset on the CPU, move only what is used
    indices = select_indices(len(data), n_images, seed)
    latents = data.latents[torch.as_tensor(indices)].to(device)
    return latents, data.text_ids[indices]


def fixed_noise(shape, draw, seed=0):
    """Noise for every image of one draw; identical across s and across runs."""
    generator = torch.Generator().manual_seed(seed + draw)
    return torch.randn(shape, generator=generator)


def text_features(text, text_ids, condition):
    """condition 'caption' uses each image's caption, 'empty' the empty caption."""
    if condition == "empty":
        text_ids = np.full_like(text_ids, text.empty_id)
    elif condition != "caption":
        raise ValueError(f"unknown condition {condition!r}")
    return text.get(text_ids)


# ---------- measurement ----------

@torch.inference_mode()
def mse_at_s(model, latents, noise, text, text_ids, s, condition="caption", batch_size=512):
    """Mean velocity MSE over all images at one time s (exact mean, any batch size)."""
    total, count = 0.0, 0
    for start in range(0, len(latents), batch_size):
        stop = start + batch_size
        batch = latents[start:stop]
        context, mask = text_features(text, text_ids[start:stop], condition)
        s_batch = torch.full((len(batch),), s, device=batch.device)
        loss = flow_matching_loss(model, batch, context, mask,
                                  s=s_batch, noise=noise[start:stop].to(batch.device))
        total += loss.item() * len(batch)
        count += len(batch)
    return total / count


def mse_curve(model, latents, text, text_ids, s_values, condition="caption",
              draws=1, seed=0, batch_size=512):
    """{s: MSE averaged over images and noise draws} for every probe time."""
    noises = [fixed_noise(latents.shape, d, seed) for d in range(draws)]
    return {
        s: float(np.mean([mse_at_s(model, latents, noise, text, text_ids, s,
                                   condition, batch_size) for noise in noises]))
        for s in s_values
    }


# ---------- results ----------

KEY = ["checkpoint", "split", "condition", "s"]


def curve_rows(curve, **info):
    """One record per s, tagged with the run's info (split, condition, ...)."""
    return [{**info, "s": s, "mse": mse} for s, mse in curve.items()]


def save_rows(rows, path):
    """Merge into the CSV: new rows replace old ones with the same key."""
    path = Path(path)
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old.merge(new[KEY], on=KEY, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(KEY).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def print_table(table):
    """s down the side, one column per (split, condition)."""
    wide = table.pivot_table(index="s", columns=["split", "condition"], values="mse")
    print(wide.to_string(float_format=lambda x: f"{x:.4f}"))


# ---------- entry point ----------

def run_split(model, text, split, s_values, args, device, checkpoint_name):
    latents, text_ids = load_split(split, device, args.n_images, args.seed)
    rows = []
    for condition in args.condition:
        curve = mse_curve(model, latents, text, text_ids, s_values, condition,
                          args.draws, args.seed, args.batch_size)
        rows += curve_rows(curve, checkpoint=checkpoint_name, split=split, condition=condition,
                           n_images=len(latents), draws=args.draws, seed=args.seed)
        print(f"{split:>6} {condition:>7}: " + "  ".join(f"{s:.2f}={m:.4f}" for s, m in curve.items()))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "unet_best.pt"))
    parser.add_argument("--split", nargs="+", default=["val"], help="e.g. val train")
    parser.add_argument("--n-images", type=int, default=None,
                        help="Random subset size per split; default is the whole split")
    parser.add_argument("--condition", nargs="+", default=["caption"], choices=["caption", "empty"])
    parser.add_argument("--draws", type=int, default=1, help="Noise draws per image")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--raw", action="store_true", help="Use the raw weights instead of the EMA")
    parser.add_argument("--device")
    parser.add_argument("--out", default=str(HERE / "mse_per_s.csv"))
    args = parser.parse_args()

    device = get_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device, use_ema=not args.raw)
    text = TextCache(device)
    s_values = probe_times()
    name = Path(args.checkpoint).stem + ("-raw" if args.raw else "-ema")
    print(f"{name}: epoch {checkpoint['epoch']}, device {device}, s = {s_values}")

    rows = []
    for split in args.split:
        rows += run_split(model, text, split, s_values, args, device, name)

    table = save_rows(rows, args.out)
    print(f"\nsaved -> {args.out}")
    print_table(table[table["checkpoint"] == name])


if __name__ == "__main__":
    main()
