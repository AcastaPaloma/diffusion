"""Experiment 3.1: apples-to-apples evaluation of MiniLM (Exp 2.2) vs. CLIP (Exp 3.1).

Both models share the exact same LogitNormal(0, 1), Per-Channel Normalization, 30-epoch
screening budget, and seed=0. The ONLY difference is MiniLM (384d) vs. CLIP (512d).

Produces:
  1. training_curves.png        apples-to-apples normalized uniform val_loss_ema (0..29)
  2. split_mse_comparison.csv & split_mse_comparison.png
                                per-s MSE & text_gain (uncond - cond) across THREE splits:
                                val (seen prompts), val_binding (novel combos), val_unseen (novel nouns!)
  3. grid_val.png, grid_val_patterns.png, grid_val_binding.png, grid_val_unseen.png
                                side-by-side (MiniLM vs CLIP at g=1 and g=3 combo, Midpoint 40 NFEs)
  4. manifold_comparison.csv    Exp 0.3 latent stats (denormalized back to original VAE units)

Run from the project root after training finishes:
    python -m improvement.exp31.evaluate_exp31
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
from improvement.exp21.evaluate_exp21 import PROBES, find_latest_metrics, probe_mse_curve
from improvement.exp22.channel_norm import ChannelNormalizer
from improvement.exp31.clip_cache import CLIPTextCache
from improvement.exp31.model import load_clip_unet
from unet.data import TextCache
from unet.minilm import DATA_DIR
from unet.sample import load_unet, to_pil
from vae.frozen import decode, encode, load_frozen_decoder, load_frozen_encoder
from vae.loader import PixelDataLoader
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GRID_COLOR, AXIS_COLOR = "#e7e7e7", "#c2c2c2"


@torch.no_grad()
def load_normalized_split(split, encoder, normalizer, device, batch_size=256):
    """Load (or encode on the fly for val_binding/val_unseen) normalized latents + caption ids."""
    meta = pd.read_parquet(DATA_DIR / f"{split}_meta.parquet")
    text_ids = meta["caption_id"].to_numpy()

    cached = DATA_DIR / f"{split}_latents.npy"
    if cached.exists():
        raw = torch.from_numpy(np.load(cached)).to(device)
    else:
        loader = PixelDataLoader(split=split, device=device)
        chunks = []
        for start in range(0, len(loader), batch_size):
            end = min(start + batch_size, len(loader))
            chunks.append(encode(encoder, loader.load_batch(range(start, end))))
        raw = torch.cat(chunks)
    return normalizer.normalize(raw), text_ids


def plot_training_curves(e22_csv, e31_csv, out_path):
    if e22_csv is None or e31_csv is None:
        print("Skipping training_curves.png (metrics.csv missing)")
        return
    e22 = pd.read_csv(e22_csv)
    e31 = pd.read_csv(e31_csv)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))
    ax = axes[0]
    ax.plot(e22["epoch"], e22["val_loss_ema"], color="#8c8c8c", linewidth=2.0,
            label=f"exp 2.2 MiniLM (best {e22['val_loss_ema'].min():.4f})")
    ax.plot(e31["epoch"], e31["val_loss_ema"], color="#257de0", linewidth=2.2,
            label=f"exp 3.1 CLIP (best {e31['val_loss_ema'].min():.4f})")
    ax.set_title("Normalized Uniform Val Loss (EMA) — MiniLM vs CLIP", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK_2)
    ax.set_ylabel("val_loss_ema", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    ax.plot(e22["epoch"], e22["train_loss"], "--", color="#8c8c8c", linewidth=1.6, label="MiniLM train_loss")
    ax.plot(e31["epoch"], e31["train_loss"], "-", color="#257de0", linewidth=1.8, label="CLIP train_loss")
    ax.plot(e22["epoch"], e22["val_loss_ema"], ":", color="#8c8c8c", linewidth=1.6, label="MiniLM val_loss_ema")
    ax.plot(e31["epoch"], e31["val_loss_ema"], "-.", color="#257de0", linewidth=1.8, label="CLIP val_loss_ema")
    ax.set_title("Train vs Val Convergence", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    for a in axes:
        a.grid(True, color=GRID_COLOR, linewidth=0.7)
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            a.spines[spine].set_color(AXIS_COLOR)

    fig.suptitle("Experiment 3.1: MiniLM (384d) vs. CLIP (512d) Text Encoder", fontsize=12, color=INK, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves -> {out_path}")


def run_split_mse_comparison(minilm_model, clip_model, minilm_text, clip_text,
                             encoder, normalizer, device, draws=3, seed=0):
    """Compare val_mse and text_gain across val, val_binding, and val_unseen!"""
    eval_splits = ["val", "val_binding", "val_unseen"]
    all_rows = []

    for split in eval_splits:
        lat_norm, text_ids = load_normalized_split(split, encoder, normalizer, device)
        m_cond = probe_mse_curve(minilm_model, minilm_text, lat_norm, text_ids, PROBES, draws, seed)
        m_unc = probe_mse_curve(minilm_model, minilm_text, lat_norm, text_ids, PROBES, draws, seed, empty=True)
        c_cond = probe_mse_curve(clip_model, clip_text, lat_norm, text_ids, PROBES, draws, seed)
        c_unc = probe_mse_curve(clip_model, clip_text, lat_norm, text_ids, PROBES, draws, seed, empty=True)

        for i, s_val in enumerate(PROBES):
            all_rows.append({
                "split": split,
                "s": s_val,
                "minilm_mse": m_cond[i],
                "clip_mse": c_cond[i],
                "delta_mse": c_cond[i] - m_cond[i],
                "minilm_text_gain": m_unc[i] - m_cond[i],
                "clip_text_gain": c_unc[i] - c_cond[i],
                "delta_text_gain": (c_unc[i] - c_cond[i]) - (m_unc[i] - m_cond[i]),
            })

    df = pd.DataFrame(all_rows)
    csv_path = HERE / "split_mse_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved multi-split MSE & text_gain -> {csv_path}")
    for split in eval_splits:
        sub = df[df["split"] == split]
        print(f"\n  [{split}] mean delta_mse={sub['delta_mse'].mean():+.4f} | "
              f"mean text_gain: MiniLM={sub['minilm_text_gain'].mean():.4f} -> CLIP={sub['clip_text_gain'].mean():.4f} "
              f"({sub['delta_text_gain'].mean():+.4f})")

    # Plot 2x3: top row = delta_mse (CLIP - MiniLM), bottom row = text_gain (MiniLM vs CLIP)
    fig, axes = plt.subplots(2, len(eval_splits), figsize=(14.0, 7.2), sharex=True)
    for col, split in enumerate(eval_splits):
        sub = df[df["split"] == split]

        ax = axes[0, col]
        colors = ["#00b894" if d < 0 else "#f47230" for d in sub["delta_mse"]]
        ax.bar(sub["s"], sub["delta_mse"], width=0.065, color=colors, alpha=0.88)
        ax.axhline(0.0, color=INK, linewidth=1.0)
        ax.set_title(f"{split}: delta MSE (negative = CLIP wins)", fontsize=10, color=INK)
        if col == 0:
            ax.set_ylabel("CLIP - MiniLM MSE", fontsize=9.5, color=INK_2)

        ax = axes[1, col]
        ax.plot(sub["s"], sub["minilm_text_gain"], "o--", color="#8c8c8c", linewidth=1.8, label="MiniLM text_gain")
        ax.plot(sub["s"], sub["clip_text_gain"], "o-", color="#257de0", linewidth=2.2, label="CLIP text_gain")
        ax.axhline(0.0, color=AXIS_COLOR, linewidth=0.9)
        ax.set_title(f"{split}: text_gain (higher = stronger text signal)", fontsize=10, color=INK)
        ax.set_xlabel("s", fontsize=9.5, color=INK_2)
        if col == 0:
            ax.set_ylabel("uncond - cond MSE", fontsize=9.5, color=INK_2)
        if col == len(eval_splits) - 1:
            ax.legend(frameon=False, fontsize=8.5)

        for r in (0, 1):
            axes[r, col].grid(True, color=GRID_COLOR, linewidth=0.7)
            axes[r, col].set_axisbelow(True)
            for spine in ("top", "right"):
                axes[r, col].spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                axes[r, col].spines[spine].set_color(AXIS_COLOR)

    fig.suptitle("Experiment 3.1: Does CLIP Unlock Better Semantics on val, val_binding & val_unseen?",
                 fontsize=12, color=INK, y=0.99)
    fig.tight_layout()
    png_path = HERE / "split_mse_comparison.png"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved multi-split plot -> {png_path}")


def run_visual_and_manifold(minilm_model, clip_model, minilm_text, clip_text,
                            normalizer, encoder, decoder, splits, n_rows, n_stats, nfe, seed, device):
    m_empty_ctx, m_empty_msk = minilm_text.get([minilm_text.empty_id])
    c_empty_ctx, c_empty_msk = clip_text.get([clip_text.empty_id])

    def dec(lat_norm_np):
        lat_raw = normalizer.denormalize_np(lat_norm_np)
        return to_pil(decode(decoder, torch.from_numpy(lat_raw).to(device)), 4)

    for split in splits:
        rows, caption_ids, captions = pick_subset(split, n_rows)
        m_ctx, m_msk = minilm_text.get(caption_ids)
        c_ctx, c_msk = clip_text.get(caption_ids)
        x0 = make_initial_noise(len(rows), seed)

        real = np.load(DATA_DIR / f"{split}_images.npy", mmap_mode="r")[rows, ..., :3]
        real = torch.from_numpy(np.asarray(real, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)
        vae_recon = decode(decoder, encode(encoder, real.to(device)))

        m_g1 = sample_cfg_midpoint(minilm_model, x0, m_ctx, m_msk, m_empty_ctx, m_empty_msk, nfe=nfe, guidance=1.0)
        c_g1 = sample_cfg_midpoint(clip_model, x0, c_ctx, c_msk, c_empty_ctx, c_empty_msk, nfe=nfe, guidance=1.0)
        m_c3 = sample_cfg_midpoint(minilm_model, x0, m_ctx, m_msk, m_empty_ctx, m_empty_msk,
                                   nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        c_c3 = sample_cfg_midpoint(clip_model, x0, c_ctx, c_msk, c_empty_ctx, c_empty_msk,
                                   nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)

        columns = [
            ("real", to_pil(real, 4)),
            ("VAE", to_pil(vae_recon, 4)),
            ("MiniLM g=1", dec(m_g1)),
            ("CLIP g=1", dec(c_g1)),
            ("MiniLM g=3*", dec(m_c3)),
            ("CLIP g=3*", dec(c_c3)),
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
    m_vctx, m_vmsk = minilm_text.get(val_cids)
    c_vctx, c_vmsk = clip_text.get(val_cids)
    x0_val = make_initial_noise(len(val_cids), seed)
    real_val = load_latents("val")

    sources = {
        "real val": real_val,
        "MiniLM g=1": normalizer.denormalize_np(
            sample_cfg_midpoint(minilm_model, x0_val, m_vctx, m_vmsk, m_empty_ctx, m_empty_msk, nfe=nfe, guidance=1.0)
        ),
        "CLIP g=1": normalizer.denormalize_np(
            sample_cfg_midpoint(clip_model, x0_val, c_vctx, c_vmsk, c_empty_ctx, c_empty_msk, nfe=nfe, guidance=1.0)
        ),
        "MiniLM g=3 combo": normalizer.denormalize_np(
            sample_cfg_midpoint(minilm_model, x0_val, m_vctx, m_vmsk, m_empty_ctx, m_empty_msk,
                                nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        ),
        "CLIP g=3 combo": normalizer.denormalize_np(
            sample_cfg_midpoint(clip_model, x0_val, c_vctx, c_vmsk, c_empty_ctx, c_empty_msk,
                                nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        ),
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
    parser.add_argument("--minilm", default=str(ROOT / "improvement" / "exp22" / "models" / "unet_best.pt"))
    parser.add_argument("--clip", default=str(HERE / "models" / "unet_best.pt"))
    parser.add_argument("--splits", nargs="+", default=["val", "val_patterns", "val_binding", "val_unseen"])
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--n-stats", type=int, default=128)
    parser.add_argument("--nfe", type=int, default=40)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    args = parser.parse_args()

    if not Path(args.clip).exists():
        raise FileNotFoundError(f"{args.clip} not found; run python -m improvement.exp31.train first")

    device = get_device(args.device)
    minilm_model, ckpt22 = load_unet(args.minilm, device, use_ema=True)
    clip_model, ckpt31 = load_clip_unet(args.clip, device, use_ema=True)
    normalizer = ChannelNormalizer.from_state_dict(ckpt31["channel_norm"], device=device)

    minilm_text = TextCache(device)
    clip_text = CLIPTextCache(device)
    encoder = load_frozen_encoder(device)
    decoder = load_frozen_decoder(device)

    print(f"Comparing Exp 2.2 MiniLM (epoch {ckpt22['epoch']}) vs Exp 3.1 CLIP (epoch {ckpt31['epoch']}) on {device}")
    plot_training_curves(
        find_latest_metrics(ROOT / "improvement" / "exp22" / "logs"),
        find_latest_metrics(HERE / "logs"),
        HERE / "training_curves.png",
    )
    run_split_mse_comparison(minilm_model, clip_model, minilm_text, clip_text,
                             encoder, normalizer, device, draws=args.draws, seed=args.seed)
    run_visual_and_manifold(minilm_model, clip_model, minilm_text, clip_text,
                            normalizer, encoder, decoder, args.splits,
                            args.rows, args.n_stats, args.nfe, args.seed, device)


if __name__ == "__main__":
    main()
