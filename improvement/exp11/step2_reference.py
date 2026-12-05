"""Experiment 1.1, Step 2: build the "true ODE" reference endpoints (200 NFEs).

Runs a 2nd-order ODE solver (Midpoint by default, or Heun) at 200 function evaluations
(100 steps) across guidance values (1, 3, 6) on a fixed validation subset and fixed
starting noise seed. Step 3 and Step 4 reuse the exact rows, captions, and seed saved
here so every solver and NFE budget starts from the exact same noise.

Writes, next to this file:
    reference_latents.npz       ref_g=<g> latents (N, 4, 8, 8) + locked run metadata

Run from the project root:
    python -m improvement.exp11.step2_reference
    python -m improvement.exp11.step2_reference --n 128 --ref-nfe 200 --solver midpoint
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from unet.data import TextCache
from unet.flow_matching import T_MAX
from unet.minilm import DATA_DIR
from unet.sample import load_unet
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


# ---------- shared data & noise helpers ----------

def pick_subset(split, n):
    """n row indices spread evenly across the split, with their caption ids and strings."""
    meta = pd.read_parquet(DATA_DIR / f"{split}_meta.parquet")
    rows = np.linspace(0, len(meta) - 1, n).round().astype(int)
    caption_ids = meta["caption_id"].to_numpy()[rows]
    captions = meta["text"].to_numpy()[rows].tolist()
    return rows, caption_ids, captions


def make_initial_noise(n, seed):
    """(n, 4, 8, 8) starting Gaussian noise on CPU, independent of batch size."""
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randn(n, 4, 8, 8, generator=generator)


# ---------- ODE solvers (shared with Step 3) ----------

def _guided_velocity(model, x, s_val, both_context, both_mask, guidance):
    """One guided evaluation of the velocity field v(x, s) = v_empty + g * (v_caption - v_empty)."""
    batch = x.shape[0]
    t = torch.full((2 * batch,), float(s_val) * T_MAX, device=x.device)
    v_caption, v_empty = model(torch.cat([x, x]), t, both_context, both_mask).chunk(2)
    return v_empty + guidance * (v_caption - v_empty)


@torch.no_grad()
def sample_ode(model, x0, context, mask, empty_context, empty_mask,
               solver="midpoint", nfe=50, guidance=3.0, batch_size=64):
    """Integrate from s = 0 to s = 1 starting from fixed noise x0: (N, 4, 8, 8).

    NFE counts guided velocity evaluations:
      - euler:    1 NFE per step  (steps = nfe)
      - midpoint: 2 NFEs per step (steps = nfe // 2)
      - heun:     2 NFEs per step (steps = nfe // 2)
    """
    if solver == "euler":
        steps = nfe
    elif solver in ("midpoint", "heun"):
        if nfe % 2 != 0:
            raise ValueError(f"{solver} uses 2 NFEs/step, so nfe must be even (got {nfe})")
        steps = nfe // 2
    else:
        raise ValueError(f"Unknown solver: {solver!r} (choose euler, midpoint, or heun)")

    device = context.device
    times = torch.linspace(0.0, 1.0, steps + 1)
    chunks = []

    for start in range(0, len(x0), batch_size):
        end = min(start + batch_size, len(x0))
        x = x0[start:end].to(device).clone()
        ctx = context[start:end]
        msk = mask[start:end]
        batch = x.shape[0]

        both_context = torch.cat([ctx, empty_context.expand(batch, -1, -1)])
        both_mask = torch.cat([msk, empty_mask.expand(batch, -1)])

        for s_t, s_next_t in zip(times[:-1], times[1:]):
            s = float(s_t)
            s_next = float(s_next_t)
            dt = s_next - s

            if solver == "euler":
                v = _guided_velocity(model, x, s, both_context, both_mask, guidance)
                x = x + dt * v
            elif solver == "midpoint":
                v1 = _guided_velocity(model, x, s, both_context, both_mask, guidance)
                x_mid = x + 0.5 * dt * v1
                v_mid = _guided_velocity(model, x_mid, s + 0.5 * dt, both_context, both_mask, guidance)
                x = x + dt * v_mid
            elif solver == "heun":
                v1 = _guided_velocity(model, x, s, both_context, both_mask, guidance)
                x_pred = x + dt * v1
                v2 = _guided_velocity(model, x_pred, s_next, both_context, both_mask, guidance)
                x = x + 0.5 * dt * (v1 + v2)

        chunks.append(x.cpu())

    return torch.cat(chunks).numpy().astype(np.float32)


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "unet_best.pt"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--n", type=int, default=128, help="Number of validation prompts")
    parser.add_argument("--guidance", type=float, nargs="+", default=[1.0, 3.0, 6.0])
    parser.add_argument("--solver", choices=["midpoint", "heun"], default="midpoint")
    parser.add_argument("--ref-nfe", type=int, default=200, help="High-NFE reference budget")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--out", default=str(HERE / "reference_latents.npz"))
    args = parser.parse_args()

    device = get_device(args.device)
    model, checkpoint = load_unet(args.checkpoint, device, use_ema=True)
    text = TextCache(device)
    empty_context, empty_mask = text.get([text.empty_id])

    rows, caption_ids, _ = pick_subset(args.split, args.n)
    context, mask = text.get(caption_ids)
    x0 = make_initial_noise(len(rows), args.seed)

    print(f"Step 2 (Reference): {args.solver} @ {args.ref_nfe} NFEs | "
          f"n={len(rows)} ({args.split}), seed={args.seed}, epoch={checkpoint['epoch']}, device={device}")

    payload = {
        "rows": rows,
        "caption_ids": caption_ids,
        "seed": np.array(args.seed, dtype=np.int64),
        "split": np.array(args.split),
        "ref_solver": np.array(args.solver),
        "ref_nfe": np.array(args.ref_nfe, dtype=np.int64),
        "guidances": np.array(args.guidance, dtype=np.float32),
        "checkpoint": np.array(str(args.checkpoint)),
    }

    for g in args.guidance:
        started = time.time()
        latents = sample_ode(
            model, x0, context, mask, empty_context, empty_mask,
            solver=args.solver, nfe=args.ref_nfe, guidance=g, batch_size=args.batch_size,
        )
        key = f"ref_g={g:g}"
        payload[key] = latents
        print(f"  {key:10s} std={latents.std():.4f} "
              f"range=[{latents.min():.2f}, {latents.max():.2f}] ({time.time() - started:.1f}s)",
              flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **payload)
    print(f"Saved reference latents -> {out}")


if __name__ == "__main__":
    main()
