"""Experiment 1.1, Step 3: sweep Euler vs. 2nd-order solver (Midpoint/Heun) at matched NFEs.

Reads reference_latents.npz from Step 2 so the split, rows, captions, guidance values,
and starting Gaussian noise seed are guaranteed to match the reference endpoints.

Writes, next to this file:
    sweep_latents.npz           <solver>_nfe=<nfe>_g=<g> latents (N, 4, 8, 8) + metadata

Run from the project root:
    python -m improvement.exp11.step3_sweep
    python -m improvement.exp11.step3_sweep --rk2 midpoint --nfes 10 20 50 100
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from improvement.exp11.step2_reference import make_initial_noise, sample_ode
from unet.data import TextCache
from unet.sample import load_unet
from vae.training import get_device

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default=str(HERE / "reference_latents.npz"),
                        help="Reference .npz produced by step2_reference.py")
    parser.add_argument("--rk2", choices=["midpoint", "heun"], default=None,
                        help="2nd-order solver to compare against Euler (defaults to ref_solver)")
    parser.add_argument("--nfes", type=int, nargs="+", default=[10, 20, 50, 100],
                        help="Matched NFE budgets (must be even for RK2)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device")
    parser.add_argument("--out", default=str(HERE / "sweep_latents.npz"))
    args = parser.parse_args()

    ref_path = Path(args.ref)
    if not ref_path.exists():
        raise FileNotFoundError(f"{ref_path} not found; run step2_reference.py first")

    with np.load(ref_path) as ref:
        rows = ref["rows"]
        caption_ids = ref["caption_ids"]
        seed = int(ref["seed"])
        split = str(ref["split"])
        ref_solver = str(ref["ref_solver"])
        guidances = [float(g) for g in ref["guidances"]]
        checkpoint_path = str(ref["checkpoint"])

    rk2_solver = args.rk2 or ref_solver
    solvers = ["euler", rk2_solver]

    device = get_device(args.device)
    model, checkpoint = load_unet(checkpoint_path, device, use_ema=True)
    text = TextCache(device)
    empty_context, empty_mask = text.get([text.empty_id])
    context, mask = text.get(caption_ids)
    x0 = make_initial_noise(len(rows), seed)

    print(f"Step 3 (Sweep): solvers={solvers} | nfes={args.nfes} | guidances={guidances} | "
          f"n={len(rows)} ({split}), seed={seed}, epoch={checkpoint['epoch']}, device={device}")

    payload = {
        "rows": rows,
        "caption_ids": caption_ids,
        "seed": np.array(seed, dtype=np.int64),
        "split": np.array(split),
        "solvers": np.array(solvers),
        "nfes": np.array(args.nfes, dtype=np.int64),
        "guidances": np.array(guidances, dtype=np.float32),
    }

    for g in guidances:
        for solver in solvers:
            for nfe in args.nfes:
                started = time.time()
                latents = sample_ode(
                    model, x0, context, mask, empty_context, empty_mask,
                    solver=solver, nfe=nfe, guidance=g, batch_size=args.batch_size,
                )
                key = f"{solver}_nfe={nfe}_g={g:g}"
                payload[key] = latents
                print(f"  {key:26s} std={latents.std():.4f} "
                      f"range=[{latents.min():.2f}, {latents.max():.2f}] ({time.time() - started:.1f}s)",
                      flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **payload)
    print(f"Saved sweep latents -> {out}")


if __name__ == "__main__":
    main()
