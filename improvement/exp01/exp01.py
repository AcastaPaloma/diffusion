# How much of the quality loss is the VAE vs. the U-NEt

# val -> generic baseline
# val_binding -> (object, color) -> see if failure to bind attributes to shapes
# val_patterns -> fine-detail

"""Sample a grid for every validation split listed in pack_info.json, saved next to this file.

Run from the project root:
    python improvement/exp01.py
    python improvement/exp01.py --splits val val_binding --guidance 1 3 6
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from unet.data import TextCache
from unet.minilm import DATA_DIR
from unet.sample import load_unet, sample, to_pil
from vae.frozen import decode, encode, load_frozen_decoder, load_frozen_encoder


def val_splits():
    """Every split in pack_info.json except train."""
    info = json.loads((DATA_DIR / "pack_info.json").read_text())
    return [name for name in info["splits"] if name != "train"]


def make_grid(split, model, encoder, decoder, text, args, device):
    empty_context, empty_mask = text.get([text.empty_id])

    # Captions and real images from the split, spread across it
    meta = pd.read_parquet(DATA_DIR / f"{split}_meta.parquet")
    n_rows = min(args.rows, len(meta))
    rows = np.linspace(0, len(meta) - 1, n_rows).round().astype(int)
    captions = meta["text"].to_numpy()[rows].tolist()
    text_ids = meta["caption_id"].to_numpy()[rows]
    real = np.load(DATA_DIR / f"{split}_images.npy", mmap_mode="r")[rows, ..., :3]
    real = torch.from_numpy(np.asarray(real, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)

    context, mask = text.get(text_ids)
    context = context.repeat_interleave(args.per_guidance, dim=0)
    mask = mask.repeat_interleave(args.per_guidance, dim=0)

    # The VAE round trip is the ceiling for the U-Net, since it generates VAE latents
    reconstructed = decode(decoder, encode(encoder, real.to(device)))
    columns = [("real", to_pil(real, 4)), ("VAE", to_pil(reconstructed, 4))]
    for guidance in args.guidance:
        generator = torch.Generator().manual_seed(args.seed)  # same noise for every guidance value
        latents = sample(model, context, mask, empty_context, empty_mask,
                         steps=args.steps, guidance=guidance, generator=generator)
        images = to_pil(decode(decoder, latents), 4)
        for k in range(args.per_guidance):
            columns.append((f"g={guidance:g}", images[k :: args.per_guidance]))

    cell, label_width, header = 128, 220, 24
    grid = Image.new("RGB", (label_width + cell * len(columns), header + cell * n_rows), "white")
    draw = ImageDraw.Draw(grid)
    draw.text((6, 6), split, fill="black")
    for c, (name, _) in enumerate(columns):
        draw.text((label_width + c * cell + 4, 6), name, fill="black")
    for r, caption in enumerate(captions):
        draw.text((6, header + r * cell + cell // 2 - 6), caption[:34], fill="black")
        for c, (_, images) in enumerate(columns):
            grid.paste(images[r], (label_width + c * cell, header + r * cell))

    out = HERE / f"exp01_{split}.png"
    grid.save(out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "unet_best.pt"))
    parser.add_argument("--splits", nargs="+", default=None,
                        help="Default: every validation split in pack_info.json")
    parser.add_argument("--rows", type=int, default=8, help="Captions per split")
    parser.add_argument("--per-guidance", type=int, default=2, help="Samples per guidance value")
    parser.add_argument("--guidance", type=float, nargs="+", default=[1.0, 3.0, 6.0])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", action="store_true", help="Use the raw weights instead of the average")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    splits = args.splits or val_splits()
    device = torch.device(args.device)

    # Load everything once and reuse it for every split
    model, checkpoint = load_unet(args.checkpoint, device, use_ema=not args.raw)
    encoder = load_frozen_encoder(device)
    decoder = load_frozen_decoder(device)
    text = TextCache(device)

    print(f"checkpoint epoch {checkpoint['epoch']} (step {checkpoint['global_step']}), "
          f"{'raw' if args.raw else 'EMA'} weights, {args.steps} steps")
    for split in splits:
        print(f"  {split} -> {make_grid(split, model, encoder, decoder, text, args, device)}")


if __name__ == "__main__":
    main()
