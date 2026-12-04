# How much of the quality loss is the VAE vs. the U-NEt

# val -> generic baseline
# val_binding -> (object, color) -> see if failure to bind attributes to shapes
# val_patterns -> fine-detail
# val_r6 -> hard multi-attribute compositions
# val_unseen -> 

"""Generate sprites from a U-Net checkpoint and save them as a labelled grid.

Run from the project root (it uses the CPU by default, so it can run alongside training):
    python -m unet.sample
    python -m unet.sample --guidance 1 3 6 --steps 50 --rows 8

Captions come from the cached validation set, so images the model never trained on are shown
next to its samples. Free-text prompts need onnxruntime (see unet/minilm.py).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from unet.data import TextCache
from unet.flow_matching import T_MAX
from unet.minilm import DATA_DIR
from unet.unet import DenoisingUnet
from vae.frozen import decode, encode, load_frozen_decoder, load_frozen_encoder

ROOT = Path(__file__).resolve().parent.parent


def load_unet(path, device="cpu", use_ema=True):
    """The averaged (EMA) weights are the ones to sample from."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = DenoisingUnet().to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["ema"]["model"] if use_ema else checkpoint["model"])
    return model, checkpoint


@torch.no_grad()
def sample(model, context, mask, empty_context, empty_mask, steps=50, guidance=4.0, generator=None):
    """Euler integration of the velocity from noise (s = 0) to data (s = 1).

    context: (B, 20, 384), mask: (B, 20). empty_*: the same for the empty caption, shape (1, ...).
    Guidance mixes the two predictions: v = v_empty + guidance * (v_caption - v_empty).
    guidance = 1 uses the caption alone, larger values follow it more strongly.
    """
    batch = context.shape[0]
    device = context.device
    x = torch.randn(batch, 4, 8, 8, generator=generator).to(device)

    # Run the captioned and empty predictions as one batch
    both_context = torch.cat([context, empty_context.expand(batch, -1, -1)])
    both_mask = torch.cat([mask, empty_mask.expand(batch, -1)])

    times = torch.linspace(0.0, 1.0, steps + 1, device=device)
    for s, s_next in zip(times[:-1], times[1:]):
        t = torch.full((2 * batch,), float(s) * T_MAX, device=device)
        v_caption, v_empty = model(torch.cat([x, x]), t, both_context, both_mask).chunk(2)
        velocity = v_empty + guidance * (v_caption - v_empty)
        x = x + (s_next - s) * velocity
    return x


def to_pil(images, scale):
    """(B, 3, 32, 32) in [0, 1] -> list of PIL images enlarged without blurring."""
    array = (images.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
    return [Image.fromarray(a).resize((32 * scale, 32 * scale), Image.NEAREST) for a in array]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "unet_best.pt"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--rows", type=int, default=8, help="Number of captions")
    parser.add_argument("--per-guidance", type=int, default=2, help="Samples per guidance value")
    parser.add_argument("--guidance", type=float, nargs="+", default=[1.0, 3.0, 6.0])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", action="store_true", help="Use the raw weights instead of the average")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=str(ROOT / "samples" / "grid.png"))
    args = parser.parse_args()

    device = torch.device(args.device)
    model, checkpoint = load_unet(args.checkpoint, device, use_ema=not args.raw)
    decoder = load_frozen_decoder(device)
    text = TextCache(device)
    empty_context, empty_mask = text.get([text.empty_id])

    # Captions and real images from the chosen split, spread across it
    meta = pd.read_parquet(DATA_DIR / f"{args.split}_meta.parquet")
    rows = np.linspace(0, len(meta) - 1, args.rows).round().astype(int)
    captions = meta["text"].to_numpy()[rows].tolist()
    text_ids = meta["caption_id"].to_numpy()[rows]
    real = np.load(DATA_DIR / f"{args.split}_images.npy", mmap_mode="r")[rows, ..., :3]
    real = torch.from_numpy(np.asarray(real, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)

    context, mask = text.get(text_ids)
    context = context.repeat_interleave(args.per_guidance, dim=0)
    mask = mask.repeat_interleave(args.per_guidance, dim=0)

    # The VAE round trip is the best the U-Net could ever do, since it generates VAE latents
    reconstructed = decode(decoder, encode(load_frozen_encoder(device), real.to(device)))
    columns = [("real", to_pil(real, 4)), ("VAE", to_pil(reconstructed, 4))]
    for guidance in args.guidance:
        generator = torch.Generator().manual_seed(args.seed)  # same noise for every guidance value
        latents = sample(model, context, mask, empty_context, empty_mask,
                         steps=args.steps, guidance=guidance, generator=generator)
        images = to_pil(decode(decoder, latents), 4)
        for k in range(args.per_guidance):
            columns.append((f"g={guidance:g}", images[k :: args.per_guidance]))

    # Grid: a caption label on the left, then one column per image kind
    cell, label_width, header = 128, 220, 24
    grid = Image.new("RGB", (label_width + cell * len(columns), header + cell * args.rows), "white")
    draw = ImageDraw.Draw(grid)
    for c, (name, _) in enumerate(columns):
        draw.text((label_width + c * cell + 4, 6), name, fill="black")
    for r, caption in enumerate(captions):
        draw.text((6, header + r * cell + cell // 2 - 6), caption[:34], fill="black")
        for c, (_, images) in enumerate(columns):
            grid.paste(images[r], (label_width + c * cell, header + r * cell))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out)
    print(f"checkpoint epoch {checkpoint['epoch']} (step {checkpoint['global_step']}), "
          f"{'raw' if args.raw else 'EMA'} weights, {args.steps} steps -> {out}")


if __name__ == "__main__":
    main()
