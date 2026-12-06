"""Experiment 1.1 mid-flight snapshot at s = 0.6 (before reaching the final s = 1.0 product).

Runs the exact same 8 prompts, exact same starting noise x0, and exact same step sizes as
improvement/exp11, but freezes every trajectory at s = 0.6 (e.g., step 3 of Mid 10,
step 6 of Eul 10, step 30 of Eul 50, step 60 of Ref 200).

Writes, next to this file:
    grid_s0.6_raw_g<g>.png      raw intermediate latent x_0.6 decoded through the frozen VAE
    grid_s0.6_pred_g<g>.png     one-step clean prediction x_0.6 + (1 - 0.6) * v(x_0.6, 0.6) decoded
    ode_error_s0.6.csv          latent RMSE vs Ref 200 at s = 0.6

Run from the project root:
    python -m improvement.exp11_s06.snapshot
    python -m improvement.exp11_s06.snapshot --s-stop 0.6 --guidance 1 3 6
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from improvement.exp11.step2_reference import _guided_velocity, make_initial_noise, pick_subset
from unet.data import TextCache
from unet.minilm import DATA_DIR
from unet.sample import load_unet, to_pil
from vae.frozen import decode, encode, load_frozen_decoder, load_frozen_encoder
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


@torch.no_grad()
def sample_ode_until(model, x0, context, mask, empty_context, empty_mask,
                     solver, total_nfe, guidance, s_stop):
    """Integrate along the exact total_nfe grid from s = 0 up to s = s_stop.

    Returns:
        x_stop:    (B, 4, 8, 8) intermediate latent at s = s_stop
        x1_pred:   (B, 4, 8, 8) one-step clean prediction x_stop + (1 - s_stop) * v(x_stop, s_stop)
        s_actual:  exact float s reached (equals s_stop when steps * s_stop is an integer)
    """
    steps = total_nfe if solver == "euler" else total_nfe // 2
    stop_step = int(round(steps * s_stop))
    times = torch.linspace(0.0, 1.0, steps + 1)

    device = context.device
    x = x0.to(device).clone()
    batch = x.shape[0]
    both_context = torch.cat([context, empty_context.expand(batch, -1, -1)])
    both_mask = torch.cat([mask, empty_mask.expand(batch, -1)])

    for s_t, s_next_t in zip(times[:stop_step], times[1 : stop_step + 1]):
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

    s_actual = float(times[stop_step])
    v_now = _guided_velocity(model, x, s_actual, both_context, both_mask, guidance)
    x1_pred = x + (1.0 - s_actual) * v_now
    return x, x1_pred, s_actual


def save_grid(columns, captions, title, out_path):
    cell, label_width, header = 128, 220, 26
    canvas = Image.new("RGB", (label_width + cell * len(columns), header + cell * len(captions)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), title, fill="black")
    for c, (name, _) in enumerate(columns):
        draw.text((label_width + c * cell + 4, 6), name, fill="black")
    for r, caption in enumerate(captions):
        draw.text((6, header + r * cell + cell // 2 - 6), caption[:34], fill="black")
        for c, (_, imgs) in enumerate(columns):
            canvas.paste(imgs[r], (label_width + c * cell, header + r * cell))
    canvas.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "unet_best.pt"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--n-pool", type=int, default=128, help="Matches exp11 pool size for identical rows/noise")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--s-stop", type=float, default=0.6)
    parser.add_argument("--guidance", type=float, nargs="+", default=[1.0, 3.0, 6.0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    args = parser.parse_args()

    device = get_device(args.device)
    model, _ = load_unet(args.checkpoint, device, use_ema=True)
    encoder = load_frozen_encoder(device)
    decoder = load_frozen_decoder(device)
    text = TextCache(device)
    empty_context, empty_mask = text.get([text.empty_id])

    # Exact same 8 prompts and exact same starting noise x0 as exp11/step4_measure.py
    pool_rows, pool_cids, pool_captions = pick_subset(args.split, args.n_pool)
    grid_idx = np.linspace(0, args.n_pool - 1, args.rows).round().astype(int)
    dataset_rows = pool_rows[grid_idx]
    caption_ids = pool_cids[grid_idx]
    captions = [pool_captions[i] for i in grid_idx]
    x0 = make_initial_noise(args.n_pool, args.seed)[grid_idx]

    context, mask = text.get(caption_ids)
    real = np.load(DATA_DIR / f"{args.split}_images.npy", mmap_mode="r")[dataset_rows, ..., :3]
    real = torch.from_numpy(np.asarray(real, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)
    real_imgs = to_pil(real, 4)
    vae_imgs = to_pil(decode(decoder, encode(encoder, real.to(device))), 4)

    configs = [
        ("Eul 10", "euler", 10),
        ("Mid 10", "midpoint", 10),
        ("Eul 20", "euler", 20),
        ("Mid 20", "midpoint", 20),
        ("Eul 50", "euler", 50),
        ("Mid 50", "midpoint", 50),
        ("Ref 200", "midpoint", 200),
    ]

    error_rows = []
    s_tag = f"s{args.s_stop:g}"

    for g in args.guidance:
        raw_cols = [("real", real_imgs), ("VAE", vae_imgs)]
        pred_cols = [("real", real_imgs), ("VAE", vae_imgs)]
        latents_by_name = {}

        for label, solver, total_nfe in configs:
            x_stop, x1_pred, s_actual = sample_ode_until(
                model, x0, context, mask, empty_context, empty_mask,
                solver=solver, total_nfe=total_nfe, guidance=g, s_stop=args.s_stop,
            )
            latents_by_name[label] = x_stop.cpu().numpy()
            raw_cols.append((label, to_pil(decode(decoder, x_stop), 4)))
            pred_cols.append((label, to_pil(decode(decoder, x1_pred), 4)))

        ref_lat = latents_by_name["Ref 200"]
        for label, solver, total_nfe in configs[:-1]:
            diff = latents_by_name[label] - ref_lat
            error_rows.append({
                "guidance": g,
                "s_stop": s_actual,
                "solver": solver,
                "total_nfe": total_nfe,
                "rmse_at_s": float(np.sqrt(np.mean(diff ** 2))),
                "max_abs_at_s": float(np.max(np.abs(diff))),
            })

        raw_out = HERE / f"grid_{s_tag}_raw_g{g:g}.png"
        pred_out = HERE / f"grid_{s_tag}_pred_g{g:g}.png"
        save_grid(raw_cols, captions, f"{args.split} | g={g:g} | raw x at s={s_actual:g}", raw_out)
        save_grid(pred_cols, captions, f"{args.split} | g={g:g} | x1_pred at s={s_actual:g}", pred_out)
        print(f"Saved {raw_out.name} and {pred_out.name}")

    err_df = pd.DataFrame(error_rows)
    err_csv = HERE / f"ode_error_{s_tag}.csv"
    err_df.to_csv(err_csv, index=False)
    print(f"\nSaved {err_csv.name}:")
    print(err_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
