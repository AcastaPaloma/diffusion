"""Experiment 2.2: apples-to-apples evaluation (Exp 2.1 vs. Exp 2.2 Per-Channel Norm).

Because Exp 2.2 trains in per-channel normalized coordinates, raw velocity MSE has
different channel units than Exp 2.1. To compare them fairly in the EXACT SAME
original VAE latent units, we evaluate:
  1. Per-channel clean-latent (x1) prediction MSE in original VAE units across s = 0.05..0.95:
       x1_hat = x_s + (1 - s) * v_hat  -> denormalize (for exp22) -> MSE vs real z
       -> x1_mse_comparison.csv, x1_mse_comparison.png (overall + per-channel 0..3!)
  2. Side-by-side visual grids (Exp 2.1 @ ep 29 vs. Exp 2.2 @ ep 29, same 30-epoch budget,
     same noise seed, g=1 and g=3 combo, Midpoint 40 NFEs):
       -> grid_val.png, grid_val_patterns.png, grid_val_binding.png, grid_val_unseen.png
  3. Exp 0.3 manifold stats after denormalizing back to original VAE units:
       -> manifold_comparison.csv (all channels + per-channel 0..3)

Run from the project root:
    python -m improvement.exp22.evaluate_exp22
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
from PIL import Image, ImageDraw

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from improvement.exp03.exp03 import INK, INK_2, channel_stats, load_latents
from improvement.exp11.step2_reference import make_initial_noise, pick_subset
from improvement.exp12.cfg_samplers import sample_cfg_midpoint
from improvement.exp22.channel_norm import ChannelNormalizer
from unet.data import LatentCaptionData, TextCache
from unet.flow_matching import T_MAX
from unet.minilm import DATA_DIR
from unet.sample import load_unet, to_pil
from vae.frozen import decode, encode, load_frozen_decoder, load_frozen_encoder
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GRID_COLOR, AXIS_COLOR = "#e7e7e7", "#c2c2c2"
PROBES = [round(0.05 + 0.1 * k, 2) for k in range(10)]


# ---------- 1. original-unit x1 prediction MSE per channel & s ----------

@torch.inference_mode()
def probe_x1_mse_by_channel(model, text, raw_latents, text_ids, probes,
                            normalizer=None, draws=3, seed=0, batch_size=256):
    """Per-channel MSE of implied clean latent x1_hat = x_s + (1 - s) * v_hat in ORIGINAL units."""
    device = raw_latents.device
    n = len(raw_latents)
    in_latents = normalizer.normalize(raw_latents) if normalizer is not None else raw_latents
    rows = []

    for s_val in probes:
        ch_sum = np.zeros(4, dtype=np.float64)
        count = 0
        for d in range(draws):
            gen = torch.Generator().manual_seed(seed + d * 1009)
            noise_all = torch.randn(raw_latents.shape, generator=gen)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                z_in = in_latents[start:end]
                z_raw = raw_latents[start:end]
                ctx, msk = text.get(text_ids[start:end])
                noise = noise_all[start:end].to(device)

                noisy = (1.0 - s_val) * noise + s_val * z_in
                t = torch.full((end - start,), float(s_val) * T_MAX, device=device)
                v_hat = model(noisy, t, ctx, msk)
                x1_hat = noisy + (1.0 - s_val) * v_hat
                if normalizer is not None:
                    x1_hat = normalizer.denormalize(x1_hat)

                sq_err = (x1_hat - z_raw).pow(2).mean(dim=(2, 3))  # (B, 4)
                ch_sum += sq_err.sum(dim=0).cpu().numpy()
                count += (end - start)

        ch_mse = ch_sum / count
        rows.append({
            "s": s_val,
            "all": float(ch_mse.mean()),
            "ch0": float(ch_mse[0]),
            "ch1": float(ch_mse[1]),
            "ch2": float(ch_mse[2]),
            "ch3": float(ch_mse[3]),
        })
    return pd.DataFrame(rows)


def run_x1_comparison(exp21_model, exp22_model, normalizer, text, device, draws=3, seed=0):
    val_data = LatentCaptionData("val", device)
    df21 = probe_x1_mse_by_channel(exp21_model, text, val_data.latents, val_data.text_ids,
                                   PROBES, normalizer=None, draws=draws, seed=seed)
    df22 = probe_x1_mse_by_channel(exp22_model, text, val_data.latents, val_data.text_ids,
                                   PROBES, normalizer=normalizer, draws=draws, seed=seed)

    merged = pd.DataFrame({"s": PROBES})
    for col in ("all", "ch0", "ch1", "ch2", "ch3"):
        merged[f"exp21_{col}"] = df21[col]
        merged[f"exp22_{col}"] = df22[col]
        merged[f"delta_{col}"] = df22[col] - df21[col]

    csv_path = HERE / "x1_mse_comparison.csv"
    merged.to_csv(csv_path, index=False)
    print(f"\nSaved original-unit x1 MSE comparison -> {csv_path}")
    show_cols = ["s", "exp21_all", "exp22_all", "delta_all", "delta_ch0", "delta_ch1", "delta_ch2", "delta_ch3"]
    print(merged[show_cols].to_string(index=False, float_format=lambda v: f"{v:+.4f}" if v < 0 else f"{v:.4f}"))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
    ax = axes[0]
    ax.plot(merged["s"], merged["exp21_all"], "o--", color="#8c8c8c", linewidth=1.8, label="exp 2.1 (single scale)")
    ax.plot(merged["s"], merged["exp22_all"], "o-", color="#257de0", linewidth=2.2, label="exp 2.2 (per-channel norm)")
    ax.set_title("Implied Clean-Latent MSE in Original VAE Units", fontsize=10.5, color=INK)
    ax.set_xlabel("s", fontsize=9.5, color=INK_2)
    ax.set_ylabel("E[(x1_hat - z)^2]", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    ch_colors = {"ch0": "#f47230", "ch1": "#257de0", "ch2": "#00b894", "ch3": "#8e44ad"}
    for col, color in ch_colors.items():
        ax.plot(merged["s"], merged[f"delta_{col}"], "o-", color=color, linewidth=1.8,
                label=f"{col} (exp22 - exp21)")
    ax.axhline(0.0, color=INK, linewidth=1.0)
    ax.set_title("Per-Channel Change in Clean-Latent MSE (negative = Exp 2.2 wins)", fontsize=10.5, color=INK)
    ax.set_xlabel("s", fontsize=9.5, color=INK_2)
    ax.set_ylabel("delta x1 MSE (original units)", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    for a in axes:
        a.grid(True, color=GRID_COLOR, linewidth=0.7)
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            a.spines[spine].set_color(AXIS_COLOR)

    fig.suptitle("Experiment 2.2 vs Exp 2.1 (both 30 epochs): Effect of Per-Channel Normalization",
                 fontsize=12, color=INK, y=1.01)
    fig.tight_layout()
    png_path = HERE / "x1_mse_comparison.png"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved x1 MSE plot -> {png_path}")


# ---------- 2. visual grids & manifold stats ----------

def run_visual_and_manifold(exp21_model, exp22_model, normalizer, text,
                            splits, n_rows, n_stats, nfe, seed, device):
    empty_context, empty_mask = text.get([text.empty_id])
    encoder = load_frozen_encoder(device)
    decoder = load_frozen_decoder(device)

    def dec(lat_np):
        return to_pil(decode(decoder, torch.from_numpy(lat_np).to(device)), 4)

    for split in splits:
        rows, caption_ids, captions = pick_subset(split, n_rows)
        context, mask = text.get(caption_ids)
        x0 = make_initial_noise(len(rows), seed)

        real = np.load(DATA_DIR / f"{split}_images.npy", mmap_mode="r")[rows, ..., :3]
        real = torch.from_numpy(np.asarray(real, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)
        vae_recon = decode(decoder, encode(encoder, real.to(device)))

        e21_g1 = sample_cfg_midpoint(exp21_model, x0, context, mask, empty_context, empty_mask, nfe=nfe, guidance=1.0)
        e22_g1 = normalizer.denormalize_np(
            sample_cfg_midpoint(exp22_model, x0, context, mask, empty_context, empty_mask, nfe=nfe, guidance=1.0)
        )
        e21_c3 = sample_cfg_midpoint(exp21_model, x0, context, mask, empty_context, empty_mask,
                                     nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        e22_c3 = normalizer.denormalize_np(
            sample_cfg_midpoint(exp22_model, x0, context, mask, empty_context, empty_mask,
                                nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        )

        columns = [
            ("real", to_pil(real, 4)),
            ("VAE", to_pil(vae_recon, 4)),
            ("exp21 g=1", dec(e21_g1)),
            ("exp22 g=1", dec(e22_g1)),
            ("exp21 g=3*", dec(e21_c3)),
            ("exp22 g=3*", dec(e22_c3)),
        ]

        cell, label_width, header = 128, 220, 26
        canvas = Image.new("RGB", (label_width + cell * len(columns), header + cell * n_rows), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 6), f"{split} (30ep, *=combo)", fill="black")
        for c, (name, _) in enumerate(columns):
            draw.text((label_width + c * cell + 4, 6), name, fill="black")
        for r, caption in enumerate(captions):
            draw.text((6, header + r * cell + cell // 2 - 6), caption[:34], fill="black")
            for c, (_, imgs) in enumerate(columns):
                canvas.paste(imgs[r], (label_width + c * cell, header + r * cell))

        out_path = HERE / f"grid_{split}.png"
        canvas.save(out_path)
        print(f"Saved visual grid -> {out_path}")

    # Exp 0.3 manifold comparison on val (n=128) in original VAE units
    _, val_cids, _ = pick_subset("val", n_stats)
    v_ctx, v_msk = text.get(val_cids)
    x0_val = make_initial_noise(len(val_cids), seed)
    real_val = load_latents("val")

    sources = {
        "real val": real_val,
        "exp21 g=1": sample_cfg_midpoint(exp21_model, x0_val, v_ctx, v_msk, empty_context, empty_mask, nfe=nfe, guidance=1.0),
        "exp22 g=1": normalizer.denormalize_np(
            sample_cfg_midpoint(exp22_model, x0_val, v_ctx, v_msk, empty_context, empty_mask, nfe=nfe, guidance=1.0)
        ),
        "exp21 g=3 combo": sample_cfg_midpoint(exp21_model, x0_val, v_ctx, v_msk, empty_context, empty_mask,
                                               nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5),
        "exp22 g=3 combo": normalizer.denormalize_np(
            sample_cfg_midpoint(exp22_model, x0_val, v_ctx, v_msk, empty_context, empty_mask,
                                nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        ),
    }
    stats_rows = [r for name, lat in sources.items() for r in channel_stats(lat, name)]
    mdf = pd.DataFrame(stats_rows).rename(columns={"split": "source"})
    m_csv = HERE / "manifold_comparison.csv"
    mdf.to_csv(m_csv, index=False)
    print(f"\nSaved manifold stats -> {m_csv}")
    print(mdf[mdf["channel"].isin(["all", "0", "2"])][["source", "channel", "mean", "std", "p1", "p99", "min", "max"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp21", default=str(ROOT / "improvement" / "exp21" / "models" / "unet_best.pt"))
    parser.add_argument("--exp22", default=str(HERE / "models" / "unet_best.pt"))
    parser.add_argument("--splits", nargs="+", default=["val", "val_patterns", "val_binding", "val_unseen"])
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--n-stats", type=int, default=128)
    parser.add_argument("--nfe", type=int, default=40)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    args = parser.parse_args()

    device = get_device(args.device)
    exp21_model, ckpt21 = load_unet(args.exp21, device, use_ema=True)
    exp22_model, ckpt22 = load_unet(args.exp22, device, use_ema=True)
    normalizer = ChannelNormalizer.from_state_dict(ckpt22["channel_norm"], device=device)
    text = TextCache(device)

    print(f"Comparing Exp 2.1 (epoch {ckpt21['epoch']}) vs Exp 2.2 (epoch {ckpt22['epoch']}) on {device}")
    run_x1_comparison(exp21_model, exp22_model, normalizer, text, device, draws=args.draws, seed=args.seed)
    run_visual_and_manifold(exp21_model, exp22_model, normalizer, text, args.splits,
                            args.rows, args.n_stats, args.nfe, args.seed, device)


if __name__ == "__main__":
    main()
