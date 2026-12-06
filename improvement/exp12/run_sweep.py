"""Experiment 1.2: run baseline raw CFG, Guidance Interval sweep, and CFG Rescaling sweep.

Uses the exact same validation subset (128 prompts) and starting noise seed (0) as
Experiment 1.1, with Midpoint @ 40 NFEs (20 steps, dt = 0.05) so interval endpoints
like 0.15, 0.65, and 0.75 align cleanly with the time grid.

Writes, next to this file:
    exp12_latents.npz           generated (N, 4, 8, 8) latents for every config + metadata

Run from the project root:
    python -m improvement.exp12.run_sweep
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from improvement.exp11.step2_reference import make_initial_noise, pick_subset
from improvement.exp12.cfg_samplers import sample_cfg_midpoint
from unet.data import TextCache
from unet.sample import load_unet
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

# (key, label, interval, rescale_phi)
CONFIGS = [
    ("raw",           "raw [0,1]",     (0.00, 1.00), 0.0),
    ("int_0.00_0.75", "int [0,0.75]",  (0.00, 0.75), 0.0),
    ("int_0.15_0.75", "int [.15,.75]", (0.15, 0.75), 0.0),
    ("int_0.15_0.65", "int [.15,.65]", (0.15, 0.65), 0.0),
    ("rescale_0.5",   "resc phi=0.5",  (0.00, 1.00), 0.5),
    ("rescale_0.7",   "resc phi=0.7",  (0.00, 1.00), 0.7),
    ("combo",         "int+resc",      (0.15, 0.75), 0.5),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "unet_best.pt"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--guidance", type=float, nargs="+", default=[3.0, 6.0])
    parser.add_argument("--nfe", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--out", default=str(HERE / "exp12_latents.npz"))
    args = parser.parse_args()

    device = get_device(args.device)
    model, checkpoint = load_unet(args.checkpoint, device, use_ema=True)
    text = TextCache(device)
    empty_context, empty_mask = text.get([text.empty_id])

    rows, caption_ids, _ = pick_subset(args.split, args.n)
    context, mask = text.get(caption_ids)
    x0 = make_initial_noise(len(rows), args.seed)

    print(f"Exp 1.2 sweep: Midpoint @ {args.nfe} NFEs | n={len(rows)} ({args.split}), "
          f"seed={args.seed}, epoch={checkpoint['epoch']}, device={device}")

    payload = {
        "rows": rows,
        "caption_ids": caption_ids,
        "seed": np.array(args.seed, dtype=np.int64),
        "split": np.array(args.split),
        "nfe": np.array(args.nfe, dtype=np.int64),
        "guidances": np.array(args.guidance, dtype=np.float32),
        "config_keys": np.array([c[0] for c in CONFIGS]),
        "config_labels": np.array([c[1] for c in CONFIGS]),
    }

    # Unguided g=1 reference (same noise, same Midpoint NFE)
    started = time.time()
    g1_latents = sample_cfg_midpoint(
        model, x0, context, mask, empty_context, empty_mask,
        nfe=args.nfe, guidance=1.0, interval=(0.0, 1.0), rescale_phi=0.0,
        batch_size=args.batch_size,
    )
    payload["g=1"] = g1_latents
    print(f"  {'g=1':28s} std={g1_latents.std():.4f} "
          f"range=[{g1_latents.min():.2f}, {g1_latents.max():.2f}] ({time.time() - started:.1f}s)",
          flush=True)

    for g in args.guidance:
        for key, _label, interval, phi in CONFIGS:
            started = time.time()
            latents = sample_cfg_midpoint(
                model, x0, context, mask, empty_context, empty_mask,
                nfe=args.nfe, guidance=g, interval=interval, rescale_phi=phi,
                batch_size=args.batch_size,
            )
            name = f"{key}_g={g:g}"
            payload[name] = latents
            print(f"  {name:28s} std={latents.std():.4f} "
                  f"ch2_std={latents[:, 2].std():.4f} "
                  f"range=[{latents.min():.2f}, {latents.max():.2f}] ({time.time() - started:.1f}s)",
                  flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **payload)
    print(f"Saved sweep latents -> {out}")


if __name__ == "__main__":
    main()
