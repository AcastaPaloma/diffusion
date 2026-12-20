"""Experiment 3.3: apples-to-apples evaluation of Exp 3.2 (13.8M) vs. Exp 3.3 (40M Scaled U-Net).

Both models share identical CLIP + pooled CLIP conditioning, LogitNormal(0, 1),
Per-Channel Normalization, 2D pos embed, AdaGN, 30-epoch screening budget, and seed=0.

Produces:
  1. training_curves.png          Full progression: Exp 2.2 -> 3.1 -> 3.2 -> 3.3
  2. split_mse_comparison.csv & split_mse_comparison.png
                                  4-split per-s MSE & text_gain (val, val_patterns, val_binding, val_unseen)
  3. grid_val.png, grid_val_patterns.png, grid_val_binding.png, grid_val_unseen.png
                                  side-by-side (Exp 3.2 vs Exp 3.3 at g=1 and g=3 combo)
  4. manifold_comparison.csv      Exp 0.3 latent stats (denormalized to original VAE units)

Run from the project root after training finishes:
    python -m improvement.exp33.evaluate_exp33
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
from improvement.exp21.evaluate_exp21 import PROBES, find_latest_metrics
from improvement.exp22.channel_norm import ChannelNormalizer
from improvement.exp31.evaluate_exp31 import load_normalized_split
from improvement.exp32.evaluate_exp32 import probe_mse_curve_pooled
from improvement.exp32.model import CLIPPooledTextCache, load_exp32_unet, sample_exp32_midpoint
from improvement.exp33.model import load_exp33_unet
from unet.minilm import DATA_DIR
from unet.sample import to_pil
from vae.frozen import decode, encode, load_frozen_decoder, load_frozen_encoder
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GRID_COLOR, AXIS_COLOR = "#e7e7e7", "#c2c2c2"


def plot_training_curves(e22_csv, e31_csv, e32_csv, e33_csv, out_path):
    if e32_csv is None or e33_csv is None:
        print("Skipping training_curves.png (metrics.csv missing)")
        return
    e32 = pd.read_csv(e32_csv)
    e33 = pd.read_csv(e33_csv)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    if e22_csv is not None:
        e22 = pd.read_csv(e22_csv)
        ax.plot(e22["epoch"], e22["val_loss_ema"], ":", color="#aaaaaa", linewidth=1.4,
                label=f"exp 2.2 MiniLM 12.3M ({e22['val_loss_ema'].min():.4f})")
    if e31_csv is not None:
        e31 = pd.read_csv(e31_csv)
        ax.plot(e31["epoch"], e31["val_loss_ema"], "--", color="#257de0", linewidth=1.6,
                label=f"exp 3.1 CLIP 12.6M ({e31['val_loss_ema'].min():.4f})")
    ax.plot(e32["epoch"], e32["val_loss_ema"], color="#00b894", linewidth=2.0,
            label=f"exp 3.2 Arch 13.8M ({e32['val_loss_ema'].min():.4f})")
    ax.plot(e33["epoch"], e33["val_loss_ema"], color="#f47230", linewidth=2.3,
            label=f"exp 3.3 Scaled 40M ({e33['val_loss_ema'].min():.4f})")
    ax.set_title("Normalized Uniform Val Loss (EMA) — Full Staircase", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK_2)
    ax.set_ylabel("val_loss_ema", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.2)

    ax = axes[1]
    ax.plot(e32["epoch"], e32["train_loss"], "--", color="#00b894", linewidth=1.6, label="exp 3.2 train_loss")
    ax.plot(e33["epoch"], e33["train_loss"], "-", color="#f47230", linewidth=1.8, label="exp 3.3 train_loss")
    ax.plot(e32["epoch"], e32["val_loss_ema"], ":", color="#00b894", linewidth=1.6, label="exp 3.2 val_loss_ema")
    ax.plot(e33["epoch"], e33["val_loss_ema"], "-.", color="#f47230", linewidth=1.8, label="exp 3.3 val_loss_ema")
    ax.set_title("Train vs Val Convergence (Exp 3.2 vs 3.3)", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    for a in axes:
        a.grid(True, color=GRID_COLOR, linewidth=0.7)
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            a.spines[spine].set_color(AXIS_COLOR)

    fig.suptitle("Experiment 3.3: Scaling U-Net Capacity (13.8M -> 40.0M Params)", fontsize=12, color=INK, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves -> {out_path}")


def run_split_mse_comparison(ref_model, e33_model, text, encoder, normalizer, device,
                             out_dir, ref_label="Exp 3.2 (13.8M)", cand_label="Exp 3.3 (40M)",
                             title_suffix="Capacity Scaling (13.8M -> 40.0M)", draws=3, seed=0):
    eval_splits = ["val", "val_patterns", "val_binding", "val_unseen"]
    all_rows = []

    for split in eval_splits:
        lat_norm, text_ids = load_normalized_split(split, encoder, normalizer, device)
        c_ref = probe_mse_curve_pooled(ref_model, text, lat_norm, text_ids, PROBES, draws, seed)
        u_ref = probe_mse_curve_pooled(ref_model, text, lat_norm, text_ids, PROBES, draws, seed, empty=True)
        c33 = probe_mse_curve_pooled(e33_model, text, lat_norm, text_ids, PROBES, draws, seed)
        u33 = probe_mse_curve_pooled(e33_model, text, lat_norm, text_ids, PROBES, draws, seed, empty=True)

        for i, s_val in enumerate(PROBES):
            all_rows.append({
                "split": split,
                "s": s_val,
                "ref_mse": c_ref[i],
                "exp33_mse": c33[i],
                "delta_mse": c33[i] - c_ref[i],
                "ref_text_gain": u_ref[i] - c_ref[i],
                "exp33_text_gain": u33[i] - c33[i],
                "delta_text_gain": (u33[i] - c33[i]) - (u_ref[i] - c_ref[i]),
            })

    df = pd.DataFrame(all_rows)
    csv_path = out_dir / "split_mse_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved 4-split MSE & text_gain -> {csv_path}")
    for split in eval_splits:
        sub = df[df["split"] == split]
        print(f"  [{split:12s}] mean delta_mse={sub['delta_mse'].mean():+.4f} | "
              f"mean text_gain: ref={sub['ref_text_gain'].mean():.4f} -> cand={sub['exp33_text_gain'].mean():.4f} "
              f"({sub['delta_text_gain'].mean():+.4f})")

    fig, axes = plt.subplots(2, len(eval_splits), figsize=(16.5, 7.0), sharex=True)
    for col, split in enumerate(eval_splits):
        sub = df[df["split"] == split]

        ax = axes[0, col]
        colors = ["#00b894" if d < 0 else "#f47230" for d in sub["delta_mse"]]
        ax.bar(sub["s"], sub["delta_mse"], width=0.065, color=colors, alpha=0.88)
        ax.axhline(0.0, color=INK, linewidth=1.0)
        ax.set_title(f"{split}: delta MSE (neg = cand wins)", fontsize=9.8, color=INK)
        if col == 0:
            ax.set_ylabel(f"{cand_label} - {ref_label} MSE", fontsize=9.5, color=INK_2)

        ax = axes[1, col]
        ax.plot(sub["s"], sub["ref_text_gain"], "o--", color="#00b894", linewidth=1.8, label=ref_label)
        ax.plot(sub["s"], sub["exp33_text_gain"], "o-", color="#f47230", linewidth=2.2, label=cand_label)
        ax.axhline(0.0, color=AXIS_COLOR, linewidth=0.9)
        ax.set_title(f"{split}: text_gain", fontsize=9.8, color=INK)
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

    fig.suptitle(f"{cand_label} vs {ref_label}: {title_suffix}",
                 fontsize=12, color=INK, y=0.99)
    fig.tight_layout()
    png_path = out_dir / "split_mse_comparison.png"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 4-split plot -> {png_path}")


def run_visual_and_manifold(ref_model, e33_model, text, normalizer, encoder, decoder,
                            splits, n_rows, n_stats, nfe, seed, device, out_dir,
                            ref_short="exp32", cand_short="exp33", header_note="30ep, *=combo"):
    empty_ctx, empty_msk, empty_pld = text.get_with_pooled([text.empty_id])

    def dec(lat_norm_np):
        lat_raw = normalizer.denormalize_np(lat_norm_np)
        return to_pil(decode(decoder, torch.from_numpy(lat_raw).to(device)), 4)

    for split in splits:
        rows, caption_ids, captions = pick_subset(split, n_rows)
        ctx, msk, pld = text.get_with_pooled(caption_ids)
        x0 = make_initial_noise(len(rows), seed)

        real = np.load(DATA_DIR / f"{split}_images.npy", mmap_mode="r")[rows, ..., :3]
        real = torch.from_numpy(np.asarray(real, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)
        vae_recon = decode(decoder, encode(encoder, real.to(device)))

        ref_g1 = sample_exp32_midpoint(ref_model, x0, ctx, msk, pld, empty_ctx, empty_msk, empty_pld,
                                       nfe=nfe, guidance=1.0)
        e33_g1 = sample_exp32_midpoint(e33_model, x0, ctx, msk, pld, empty_ctx, empty_msk, empty_pld,
                                       nfe=nfe, guidance=1.0)
        ref_c3 = sample_exp32_midpoint(ref_model, x0, ctx, msk, pld, empty_ctx, empty_msk, empty_pld,
                                       nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        e33_c3 = sample_exp32_midpoint(e33_model, x0, ctx, msk, pld, empty_ctx, empty_msk, empty_pld,
                                       nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)

        columns = [
            ("real", to_pil(real, 4)),
            ("VAE", to_pil(vae_recon, 4)),
            (f"{ref_short} g=1", dec(ref_g1)),
            (f"{cand_short} g=1", dec(e33_g1)),
            (f"{ref_short} g=3*", dec(ref_c3)),
            (f"{cand_short} g=3*", dec(e33_c3)),
        ]

        cell, label_width, header = 128, 220, 26
        canvas = Image.new("RGB", (label_width + cell * len(columns), header + cell * n_rows), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 6), f"{split} ({header_note})", fill="black")
        for c, (name, _) in enumerate(columns):
            draw.text((label_width + c * cell + 4, 6), name, fill="black")
        for r, caption in enumerate(captions):
            draw.text((6, header + r * cell + cell // 2 - 6), caption[:34], fill="black")
            for c, (_, imgs) in enumerate(columns):
                canvas.paste(imgs[r], (label_width + c * cell, header + r * cell))

        out_path = out_dir / f"grid_{split}.png"
        canvas.save(out_path)
        print(f"Saved visual grid -> {out_path}")

    _, val_cids, _ = pick_subset("val", n_stats)
    vctx, vmsk, vpld = text.get_with_pooled(val_cids)
    x0_val = make_initial_noise(len(val_cids), seed)
    real_val = load_latents("val")

    sources = {
        "real val": real_val,
        f"{ref_short} g=1": normalizer.denormalize_np(
            sample_exp32_midpoint(ref_model, x0_val, vctx, vmsk, vpld, empty_ctx, empty_msk, empty_pld,
                                  nfe=nfe, guidance=1.0)
        ),
        f"{cand_short} g=1": normalizer.denormalize_np(
            sample_exp32_midpoint(e33_model, x0_val, vctx, vmsk, vpld, empty_ctx, empty_msk, empty_pld,
                                  nfe=nfe, guidance=1.0)
        ),
        f"{ref_short} g=3 combo": normalizer.denormalize_np(
            sample_exp32_midpoint(ref_model, x0_val, vctx, vmsk, vpld, empty_ctx, empty_msk, empty_pld,
                                  nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        ),
        f"{cand_short} g=3 combo": normalizer.denormalize_np(
            sample_exp32_midpoint(e33_model, x0_val, vctx, vmsk, vpld, empty_ctx, empty_msk, empty_pld,
                                  nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        ),
    }
    stats_rows = [r for name, lat in sources.items() for r in channel_stats(lat, name)]
    mdf = pd.DataFrame(stats_rows).rename(columns={"split": "source"})
    m_csv = out_dir / "manifold_comparison.csv"
    mdf.to_csv(m_csv, index=False)
    print(f"\nSaved manifold stats -> {m_csv}")
    print(mdf[mdf["channel"] == "all"][["source", "mean", "std", "p1", "p99", "min", "max"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp32", default=str(ROOT / "improvement" / "exp32" / "models" / "unet_best.pt"))
    parser.add_argument("--ref-exp33", help="Optional Exp 3.3 checkpoint to use as reference instead of Exp 3.2")
    parser.add_argument("--exp33", default=str(HERE / "models" / "unet_best.pt"))
    parser.add_argument("--exp33-logs", help="Optional logs dir for Exp 3.3 training curves")
    parser.add_argument("--out-dir", default=str(HERE))
    parser.add_argument("--splits", nargs="+", default=["val", "val_patterns", "val_binding", "val_unseen"])
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--n-stats", type=int, default=128)
    parser.add_argument("--nfe", type=int, default=40)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not Path(args.exp33).exists():
        raise FileNotFoundError(f"{args.exp33} not found; run python -m improvement.exp33.train first")

    device = get_device(args.device)
    if args.ref_exp33:
        ref_model, ckpt_ref = load_exp33_unet(args.ref_exp33, device, use_ema=True)
        ref_label = f"Exp 3.3 (ep {ckpt_ref['epoch']})"
        ref_short = f"e33-ep{ckpt_ref['epoch']}"
    else:
        ref_model, ckpt_ref = load_exp32_unet(args.exp32, device, use_ema=True)
        ref_label = f"Exp 3.2 (ep {ckpt_ref['epoch']})"
        ref_short = "exp32"

    e33_model, ckpt33 = load_exp33_unet(args.exp33, device, use_ema=True)
    cand_label = f"Exp 3.3 (ep {ckpt33['epoch']})"
    cand_short = f"e33-ep{ckpt33['epoch']}" if args.ref_exp33 else "exp33"
    normalizer = ChannelNormalizer.from_state_dict(ckpt33["channel_norm"], device=device)

    text = CLIPPooledTextCache(device)
    encoder = load_frozen_encoder(device)
    decoder = load_frozen_decoder(device)

    print(f"Comparing {ref_label} vs {cand_label} on {device}")
    exp33_logs = Path(args.exp33_logs) if args.exp33_logs else (out_dir / "logs")
    plot_training_curves(
        find_latest_metrics(ROOT / "improvement" / "exp22" / "logs"),
        find_latest_metrics(ROOT / "improvement" / "exp31" / "logs"),
        find_latest_metrics(ROOT / "improvement" / "exp32" / "logs"),
        find_latest_metrics(exp33_logs),
        out_dir / "training_curves.png",
    )
    run_split_mse_comparison(
        ref_model, e33_model, text, encoder, normalizer, device, out_dir,
        ref_label=ref_label, cand_label=cand_label,
        title_suffix="Full 100-Epoch Scaling + Regularization" if args.ref_exp33 else "Capacity Scaling (13.8M -> 40.0M)",
        draws=args.draws, seed=args.seed,
    )
    run_visual_and_manifold(
        ref_model, e33_model, text, normalizer, encoder, decoder,
        args.splits, args.rows, args.n_stats, args.nfe, args.seed, device, out_dir,
        ref_short=ref_short, cand_short=cand_short,
        header_note=f"ep {ckpt_ref['epoch']} vs {ckpt33['epoch']}, *=combo",
    )


if __name__ == "__main__":
    main()
