"""Experiment 2.1: full apples-to-apples evaluation (Baseline vs. Logit-Normal).

Reuses the entire Phase 0 + Phase 1 microscope:
  1. Training curves: uniform val_loss_ema of Baseline vs. Exp 2.1 -> training_curves.png
  2. Exp 0.2 per-s probe curve (s = 0.05..0.95, n=720, draws=3, seed=0):
       -> mse_comparison.csv, mse_comparison.png (with delta + logit-normal density overlay)
  3. Side-by-side visual grids (Baseline vs. Exp 2.1 at g=1 and g=3 combo, Midpoint 40 NFEs):
       -> grid_val.png, grid_val_patterns.png, grid_val_binding.png, grid_val_unseen.png
  4. Exp 0.3 manifold stats (real val vs. Baseline vs. Exp 2.1):
       -> manifold_comparison.csv

Run from the project root after training finishes (or mid-training on the current best):
    python -m improvement.exp21.evaluate_exp21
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
from improvement.exp21.timestep_sampling import logit_normal_pdf
from unet.data import LatentCaptionData, TextCache
from unet.flow_matching import flow_matching_loss
from unet.minilm import DATA_DIR
from unet.sample import load_unet, to_pil
from vae.frozen import decode, encode, load_frozen_decoder, load_frozen_encoder
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GRID_COLOR, AXIS_COLOR = "#e7e7e7", "#c2c2c2"
PROBES = [round(0.05 + 0.1 * k, 2) for k in range(10)]


# ---------- 1. training curves ----------

def find_latest_metrics(logs_dir):
    logs_dir = Path(logs_dir)
    files = sorted(logs_dir.glob("unet-*/metrics.csv"))
    if not files:
        files = sorted(logs_dir.glob("*/metrics.csv"))
    return files[-1] if files else None


def plot_training_curves(base_csv, exp_csv, out_path):
    if base_csv is None or not Path(base_csv).exists() or exp_csv is None or not Path(exp_csv).exists():
        print("Skipping training_curves.png (metrics.csv not found for baseline or exp21)")
        return
    base = pd.read_csv(base_csv)
    exp = pd.read_csv(exp_csv)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    # Left: apples-to-apples uniform val_loss_ema (zoomed to matched epochs + full baseline context)
    last_ep = int(exp["epoch"].max())
    base_at_last = base[base["epoch"] <= last_ep]
    ax = axes[0]
    ax.plot(base["epoch"], base["val_loss_ema"], color="#c2c2c2", linestyle="--", linewidth=1.4,
            label=f"baseline full (best {base['val_loss_ema'].min():.4f} @ ep {int(base.loc[base['val_loss_ema'].idxmin(), 'epoch'])})")
    if len(base_at_last) > 0:
        ax.plot(base_at_last["epoch"], base_at_last["val_loss_ema"], color="#666666", linewidth=2.0,
                label=f"baseline @ ep {last_ep} ({base_at_last['val_loss_ema'].iloc[-1]:.4f})")
    ax.plot(exp["epoch"], exp["val_loss_ema"], color="#257de0", linewidth=2.2,
            label=f"exp 2.1 @ ep {last_ep} (best {exp['val_loss_ema'].min():.4f} @ ep {int(exp.loc[exp['val_loss_ema'].idxmin(), 'epoch'])})")
    ax.set_title("Uniform Validation Loss (EMA) — apples-to-apples", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK_2)
    ax.set_ylabel("val_loss_ema (uniform s)", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.0)

    # Right: zoomed matched-epoch comparison (0 .. last_ep)
    ax = axes[1]
    ax.plot(exp["epoch"], exp["val_loss"], color="#f47230", alpha=0.45, linewidth=1.3, label="exp 2.1 val_loss (raw)")
    ax.plot(exp["epoch"], exp["val_loss_ema"], color="#257de0", linewidth=2.2, label="exp 2.1 val_loss_ema")
    if len(base_at_last) > 0:
        ax.plot(base_at_last["epoch"], base_at_last["val_loss_ema"], color="#666666",
                linestyle="--", linewidth=1.8, label="baseline val_loss_ema")
    ax.set_title(f"Matched-Epoch Zoom (epochs 0..{last_ep})", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    for ax in axes:
        ax.grid(True, color=GRID_COLOR, linewidth=0.7)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(AXIS_COLOR)

    fig.suptitle("Experiment 2.1: Uniform vs. Logit-Normal Timestep Sampling", fontsize=12, color=INK, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves -> {out_path}")


# ---------- 2. Exp 0.2 per-s MSE probe curve ----------

@torch.inference_mode()
def probe_mse_curve(model, text, latents, text_ids, probes, draws=3, seed=0, batch_size=256, empty=False):
    """Velocity MSE at each fixed s, using identical noise draws across s and across models."""
    device = latents.device
    n = len(latents)
    ids = np.full_like(text_ids, text.empty_id) if empty else text_ids
    results = []

    for s_val in probes:
        total, count = 0.0, 0
        for d in range(draws):
            gen = torch.Generator().manual_seed(seed + d * 1009)
            noise_all = torch.randn(latents.shape, generator=gen)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                lat = latents[start:end]
                ctx, msk = text.get(ids[start:end])
                noise = noise_all[start:end].to(device)
                s_tensor = torch.full((end - start,), float(s_val), device=device)
                loss = flow_matching_loss(model, lat, ctx, msk, s=s_tensor, noise=noise).item()
                total += loss * (end - start)
                count += (end - start)
        results.append(total / count)
    return np.array(results, dtype=np.float64)


def run_exp02_comparison(base_model, exp_model, text, device, draws=3, seed=0, ln_mean=0.0, ln_std=1.0):
    val_data = LatentCaptionData("val", device)
    train_data = LatentCaptionData("train", device)
    n_val = len(val_data)

    # Same deterministic 720-image train slice
    rng = np.random.default_rng(seed)
    train_idx = np.sort(rng.choice(len(train_data), size=n_val, replace=False))
    train_lat = train_data.latents[torch.as_tensor(train_idx, device=device)]
    train_ids = train_data.text_ids[train_idx]

    val_lat = val_data.latents
    val_ids = val_data.text_ids

    table = {"s": PROBES}
    for prefix, model in (("base", base_model), ("exp21", exp_model)):
        table[f"{prefix}_train"] = probe_mse_curve(model, text, train_lat, train_ids, PROBES, draws, seed)
        table[f"{prefix}_val"] = probe_mse_curve(model, text, val_lat, val_ids, PROBES, draws, seed)
        table[f"{prefix}_uncond"] = probe_mse_curve(model, text, val_lat, val_ids, PROBES, draws, seed, empty=True)
        table[f"{prefix}_gap"] = table[f"{prefix}_val"] - table[f"{prefix}_train"]
        table[f"{prefix}_text_gain"] = table[f"{prefix}_uncond"] - table[f"{prefix}_val"]

    df = pd.DataFrame(table)
    df["delta_val"] = df["exp21_val"] - df["base_val"]
    df["delta_uncond"] = df["exp21_uncond"] - df["base_uncond"]
    df["delta_gap"] = df["exp21_gap"] - df["base_gap"]

    csv_path = HERE / "mse_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved per-s MSE comparison -> {csv_path}")
    cols = ["s", "base_val", "exp21_val", "delta_val", "base_gap", "exp21_gap", "base_text_gain", "exp21_text_gain"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:+.4f}" if v < 0 else f"{v:.4f}"))

    # Plot 2-panel comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))

    ax = axes[0]
    ax.plot(df["s"], df["base_val"], "o--", color="#8c8c8c", linewidth=1.8, label="baseline val")
    ax.plot(df["s"], df["exp21_val"], "o-", color="#257de0", linewidth=2.2, label="exp 2.1 val")
    ax.plot(df["s"], df["base_uncond"], "s--", color="#c2c2c2", linewidth=1.4, label="baseline no-caption")
    ax.plot(df["s"], df["exp21_uncond"], "s-", color="#00b894", linewidth=1.8, label="exp 2.1 no-caption")
    ax.set_title("Per-s Velocity MSE (lower is better)", fontsize=10.5, color=INK)
    ax.set_xlabel("s  (0 = pure noise -> 1 = clean image)", fontsize=9.5, color=INK_2)
    ax.set_ylabel("MSE", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    colors = ["#00b894" if d < 0 else "#f47230" for d in df["delta_val"]]
    ax.bar(df["s"], df["delta_val"], width=0.065, color=colors, alpha=0.85, label="val MSE change (exp21 - base)")
    ax.axhline(0.0, color=INK, linewidth=1.0)
    ax.set_title("Change in Val MSE by s (negative = Exp 2.1 wins)", fontsize=10.5, color=INK)
    ax.set_xlabel("s", fontsize=9.5, color=INK_2)
    ax.set_ylabel("delta val MSE", fontsize=9.5, color=INK_2)

    # Overlay Logit-Normal training density on twin axis
    ax2 = ax.twinx()
    s_grid = np.linspace(0.01, 0.99, 200)
    ax2.plot(s_grid, logit_normal_pdf(s_grid, ln_mean, ln_std), color="#257de0",
             linestyle=":", linewidth=1.8, label="LogitNormal training density")
    ax2.set_ylabel("training p(s)", fontsize=9, color="#257de0")
    ax2.spines["top"].set_visible(False)

    for a in axes:
        a.grid(True, color=GRID_COLOR, linewidth=0.7)
        a.set_axisbelow(True)
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            a.spines[spine].set_color(AXIS_COLOR)

    fig.suptitle("Experiment 2.1 vs Baseline: Where Did Logit-Normal Help?", fontsize=12, color=INK, y=1.01)
    fig.tight_layout()
    png_path = HERE / "mse_comparison.png"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved per-s MSE plot -> {png_path}")
    return df


# ---------- 3. side-by-side visual grids + manifold stats ----------

def run_visual_and_manifold(base_model, exp_model, text, splits, n_rows, n_stats, nfe, seed, device):
    empty_context, empty_mask = text.get([text.empty_id])
    encoder = load_frozen_encoder(device)
    decoder = load_frozen_decoder(device)

    for split in splits:
        rows, caption_ids, captions = pick_subset(split, n_rows)
        context, mask = text.get(caption_ids)
        x0 = make_initial_noise(len(rows), seed)

        real = np.load(DATA_DIR / f"{split}_images.npy", mmap_mode="r")[rows, ..., :3]
        real = torch.from_numpy(np.asarray(real, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)
        vae_recon = decode(decoder, encode(encoder, real.to(device)))

        def dec(lat_np):
            return to_pil(decode(decoder, torch.from_numpy(lat_np).to(device)), 4)

        b_g1 = sample_cfg_midpoint(base_model, x0, context, mask, empty_context, empty_mask, nfe=nfe, guidance=1.0)
        e_g1 = sample_cfg_midpoint(exp_model, x0, context, mask, empty_context, empty_mask, nfe=nfe, guidance=1.0)
        b_c3 = sample_cfg_midpoint(base_model, x0, context, mask, empty_context, empty_mask,
                                   nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        e_c3 = sample_cfg_midpoint(exp_model, x0, context, mask, empty_context, empty_mask,
                                   nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)

        columns = [
            ("real", to_pil(real, 4)),
            ("VAE", to_pil(vae_recon, 4)),
            ("base g=1", dec(b_g1)),
            ("exp21 g=1", dec(e_g1)),
            ("base g=3*", dec(b_c3)),
            ("exp21 g=3*", dec(e_c3)),
        ]

        cell, label_width, header = 128, 220, 26
        canvas = Image.new("RGB", (label_width + cell * len(columns), header + cell * n_rows), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 6), f"{split} (*=combo)", fill="black")
        for c, (name, _) in enumerate(columns):
            draw.text((label_width + c * cell + 4, 6), name, fill="black")
        for r, caption in enumerate(captions):
            draw.text((6, header + r * cell + cell // 2 - 6), caption[:34], fill="black")
            for c, (_, imgs) in enumerate(columns):
                canvas.paste(imgs[r], (label_width + c * cell, header + r * cell))

        out_path = HERE / f"grid_{split}.png"
        canvas.save(out_path)
        print(f"Saved visual grid -> {out_path}")

    # Exp 0.3 manifold comparison on val (n=128)
    _, val_cids, _ = pick_subset("val", n_stats)
    v_ctx, v_msk = text.get(val_cids)
    x0_val = make_initial_noise(len(val_cids), seed)
    real_val = load_latents("val")

    sources = {
        "real val": real_val,
        "base g=1": sample_cfg_midpoint(base_model, x0_val, v_ctx, v_msk, empty_context, empty_mask, nfe=nfe, guidance=1.0),
        "exp21 g=1": sample_cfg_midpoint(exp_model, x0_val, v_ctx, v_msk, empty_context, empty_mask, nfe=nfe, guidance=1.0),
        "base g=3 combo": sample_cfg_midpoint(base_model, x0_val, v_ctx, v_msk, empty_context, empty_mask,
                                              nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5),
        "exp21 g=3 combo": sample_cfg_midpoint(exp_model, x0_val, v_ctx, v_msk, empty_context, empty_mask,
                                               nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5),
    }
    stats_rows = [r for name, lat in sources.items() for r in channel_stats(lat, name)]
    mdf = pd.DataFrame(stats_rows).rename(columns={"split": "source"})
    m_csv = HERE / "manifold_comparison.csv"
    mdf.to_csv(m_csv, index=False)
    print(f"\nSaved manifold stats -> {m_csv}")
    print(mdf[mdf["channel"] == "all"][["source", "mean", "std", "p1", "p99", "min", "max"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default=str(ROOT / "models" / "unet_best.pt"))
    parser.add_argument("--exp", default=str(HERE / "models" / "unet_best.pt"))
    parser.add_argument("--splits", nargs="+", default=["val", "val_patterns", "val_binding", "val_unseen"])
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--n-stats", type=int, default=128)
    parser.add_argument("--nfe", type=int, default=40)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    args = parser.parse_args()

    if not Path(args.exp).exists():
        raise FileNotFoundError(f"{args.exp} not found; run python -m improvement.exp21.train first")

    device = get_device(args.device)
    base_model, base_ckpt = load_unet(args.baseline, device, use_ema=True)
    exp_model, exp_ckpt = load_unet(args.exp, device, use_ema=True)
    text = TextCache(device)

    ln_mean = float(exp_ckpt.get("config", {}).get("ln_mean", 0.0))
    ln_std = float(exp_ckpt.get("config", {}).get("ln_std", 1.0))
    print(f"Comparing Baseline (epoch {base_ckpt['epoch']}) vs Exp 2.1 (epoch {exp_ckpt['epoch']}) on {device}")

    # 1. Training curves
    plot_training_curves(
        find_latest_metrics(ROOT / "logs"),
        find_latest_metrics(HERE / "logs"),
        HERE / "training_curves.png",
    )

    # 2. Exp 0.2 per-s MSE curve
    run_exp02_comparison(base_model, exp_model, text, device, draws=args.draws, seed=args.seed,
                         ln_mean=ln_mean, ln_std=ln_std)

    # 3 & 4. Visual grids + manifold stats
    run_visual_and_manifold(base_model, exp_model, text, args.splits, args.rows,
                            args.n_stats, args.nfe, args.seed, device)


if __name__ == "__main__":
    main()
