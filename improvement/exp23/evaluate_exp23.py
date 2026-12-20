"""Experiment 2.3: full apples-to-apples evaluation (Exp 2.1 vs. Exp 2.3 Data Diversity).

Both runs share the exact same 30-epoch screening budget, LogitNormal(0, 1), and
original VAE latent space—so every metric is strictly apples-to-apples:
  1. Training curves: Baseline vs. Exp 2.1 vs. Exp 2.3 uniform val_loss_ema -> training_curves.png
  2. Exp 0.2 per-s probe curve (s = 0.05..0.95, n=720, draws=3, seed=0):
       -> mse_comparison.csv, mse_comparison.png (val MSE delta + overfitting gap comparison!)
  3. Side-by-side visual grids (Exp 2.1 vs. Exp 2.3 at g=1 and g=3 combo, Midpoint 40 NFEs):
       -> grid_val.png, grid_val_patterns.png, grid_val_binding.png, grid_val_unseen.png
  4. Exp 0.3 manifold stats -> manifold_comparison.csv

Run from the project root:
    python -m improvement.exp23.evaluate_exp23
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
from unet.data import LatentCaptionData, TextCache
from unet.minilm import DATA_DIR
from unet.sample import load_unet, to_pil
from vae.frozen import decode, encode, load_frozen_decoder, load_frozen_encoder
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GRID_COLOR, AXIS_COLOR = "#e7e7e7", "#c2c2c2"


def plot_training_curves(base_csv, e21_csv, e23_csv, out_path):
    base = pd.read_csv(base_csv)
    e21 = pd.read_csv(e21_csv)
    e23 = pd.read_csv(e23_csv)
    last_ep = int(e23["epoch"].max())

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))
    ax = axes[0]
    b_sub = base[base["epoch"] <= last_ep]
    ax.plot(b_sub["epoch"], b_sub["val_loss_ema"], "--", color="#8c8c8c", linewidth=1.8,
            label=f"baseline @ ep {last_ep} ({b_sub['val_loss_ema'].iloc[-1]:.4f})")
    ax.plot(e21["epoch"], e21["val_loss_ema"], color="#257de0", linewidth=2.0,
            label=f"exp 2.1 logit-norm (best {e21['val_loss_ema'].min():.4f})")
    ax.plot(e23["epoch"], e23["val_loss_ema"], color="#00b894", linewidth=2.2,
            label=f"exp 2.3 + diversity (best {e23['val_loss_ema'].min():.4f})")
    ax.set_title(f"Uniform Validation Loss (EMA, epochs 0..{last_ep})", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK_2)
    ax.set_ylabel("val_loss_ema (uniform s)", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    ax.plot(e21["epoch"], e21["train_loss"], "--", color="#257de0", linewidth=1.6, label="exp 2.1 train_loss")
    ax.plot(e23["epoch"], e23["train_loss"], "-", color="#00b894", linewidth=1.8, label="exp 2.3 train_loss")
    ax.plot(e21["epoch"], e21["val_loss_ema"], ":", color="#257de0", linewidth=1.6, label="exp 2.1 val_loss_ema")
    ax.plot(e23["epoch"], e23["val_loss_ema"], "-.", color="#00b894", linewidth=1.8, label="exp 2.3 val_loss_ema")
    ax.set_title("Train vs Val Loss (regularization check)", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    for a in axes:
        a.grid(True, color=GRID_COLOR, linewidth=0.7)
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            a.spines[spine].set_color(AXIS_COLOR)

    fig.suptitle("Experiment 2.3 vs Exp 2.1 & Baseline: Free Data Diversity", fontsize=12, color=INK, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves -> {out_path}")


def run_exp02_comparison(e21_model, e23_model, text, device, out_dir,
                         ref_label="exp 2.1", cand_label="exp 2.3", draws=3, seed=0):
    val_data = LatentCaptionData("val", device)
    train_data = LatentCaptionData("train", device)
    n_val = len(val_data)

    rng = np.random.default_rng(seed)
    train_idx = np.sort(rng.choice(len(train_data), size=n_val, replace=False))
    train_lat = train_data.latents[torch.as_tensor(train_idx, device=device)]
    train_ids = train_data.text_ids[train_idx]

    val_lat = val_data.latents
    val_ids = val_data.text_ids

    table = {"s": PROBES}
    for prefix, model in (("exp21", e21_model), ("exp23", e23_model)):
        table[f"{prefix}_train"] = probe_mse_curve(model, text, train_lat, train_ids, PROBES, draws, seed)
        table[f"{prefix}_val"] = probe_mse_curve(model, text, val_lat, val_ids, PROBES, draws, seed)
        table[f"{prefix}_uncond"] = probe_mse_curve(model, text, val_lat, val_ids, PROBES, draws, seed, empty=True)
        table[f"{prefix}_gap"] = table[f"{prefix}_val"] - table[f"{prefix}_train"]
        table[f"{prefix}_text_gain"] = table[f"{prefix}_uncond"] - table[f"{prefix}_val"]

    df = pd.DataFrame(table)
    df["delta_val"] = df["exp23_val"] - df["exp21_val"]
    df["delta_gap"] = df["exp23_gap"] - df["exp21_gap"]

    csv_path = out_dir / "mse_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved per-s MSE comparison -> {csv_path}")
    cols = ["s", "exp21_val", "exp23_val", "delta_val", "exp21_gap", "exp23_gap", "exp21_text_gain", "exp23_text_gain"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:+.4f}" if v < 0 else f"{v:.4f}"))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
    ax = axes[0]
    colors = ["#00b894" if d < 0 else "#f47230" for d in df["delta_val"]]
    ax.bar(df["s"], df["delta_val"], width=0.065, color=colors, alpha=0.85)
    ax.axhline(0.0, color=INK, linewidth=1.0)
    ax.set_title(f"Change in Val MSE ({cand_label} - {ref_label}, neg = {cand_label} wins)", fontsize=10.5, color=INK)
    ax.set_xlabel("s", fontsize=9.5, color=INK_2)
    ax.set_ylabel("delta val MSE", fontsize=9.5, color=INK_2)

    ax = axes[1]
    ax.plot(df["s"], df["exp21_gap"], "o--", color="#257de0", linewidth=1.8, label=f"{ref_label} gap (val - train)")
    ax.plot(df["s"], df["exp23_gap"], "o-", color="#00b894", linewidth=2.2, label=f"{cand_label} gap (val - train)")
    ax.axhline(0.0, color=AXIS_COLOR, linewidth=0.9)
    ax.set_title("Overfitting Gap by s (lower = less memorization)", fontsize=10.5, color=INK)
    ax.set_xlabel("s", fontsize=9.5, color=INK_2)
    ax.set_ylabel("val - train MSE", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    for a in axes:
        a.grid(True, color=GRID_COLOR, linewidth=0.7)
        a.set_axisbelow(True)
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            a.spines[spine].set_color(AXIS_COLOR)

    fig.suptitle(f"{cand_label} vs {ref_label}: Validation MSE & Memorization Gap",
                 fontsize=12, color=INK, y=1.01)
    fig.tight_layout()
    png_path = out_dir / "mse_comparison.png"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved per-s MSE plot -> {png_path}")


def run_visual_and_manifold(e21_model, e23_model, text, splits, n_rows, n_stats, nfe, seed, device,
                            out_dir, ref_short="exp21", cand_short="exp23", header_note="30ep, *=combo"):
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

        e21_g1 = sample_cfg_midpoint(e21_model, x0, context, mask, empty_context, empty_mask, nfe=nfe, guidance=1.0)
        e23_g1 = sample_cfg_midpoint(e23_model, x0, context, mask, empty_context, empty_mask, nfe=nfe, guidance=1.0)
        e21_c3 = sample_cfg_midpoint(e21_model, x0, context, mask, empty_context, empty_mask,
                                     nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        e23_c3 = sample_cfg_midpoint(e23_model, x0, context, mask, empty_context, empty_mask,
                                     nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)

        columns = [
            ("real", to_pil(real, 4)),
            ("VAE", to_pil(vae_recon, 4)),
            (f"{ref_short} g=1", dec(e21_g1)),
            (f"{cand_short} g=1", dec(e23_g1)),
            (f"{ref_short} g=3*", dec(e21_c3)),
            (f"{cand_short} g=3*", dec(e23_c3)),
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
    v_ctx, v_msk = text.get(val_cids)
    x0_val = make_initial_noise(len(val_cids), seed)
    real_val = load_latents("val")

    sources = {
        "real val": real_val,
        f"{ref_short} g=1": sample_cfg_midpoint(e21_model, x0_val, v_ctx, v_msk, empty_context, empty_mask, nfe=nfe, guidance=1.0),
        f"{cand_short} g=1": sample_cfg_midpoint(e23_model, x0_val, v_ctx, v_msk, empty_context, empty_mask, nfe=nfe, guidance=1.0),
        f"{ref_short} g=3 combo": sample_cfg_midpoint(e21_model, x0_val, v_ctx, v_msk, empty_context, empty_mask,
                                                      nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5),
        f"{cand_short} g=3 combo": sample_cfg_midpoint(e23_model, x0_val, v_ctx, v_msk, empty_context, empty_mask,
                                                       nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5),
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
    parser.add_argument("--exp21", default=str(ROOT / "improvement" / "exp21" / "models" / "unet_best.pt"))
    parser.add_argument("--exp23", default=str(HERE / "models" / "unet_best.pt"))
    parser.add_argument("--exp23-logs", help="Optional logs dir for Exp 2.3 training curves")
    parser.add_argument("--ref-label", default="exp 2.1")
    parser.add_argument("--ref-short", default="exp21")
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
    device = get_device(args.device)
    e21_model, ckpt21 = load_unet(args.exp21, device, use_ema=True)
    e23_model, ckpt23 = load_unet(args.exp23, device, use_ema=True)
    text = TextCache(device)

    ref_label = f"{args.ref_label} (ep {ckpt21['epoch']})"
    cand_label = f"exp 2.3 (ep {ckpt23['epoch']})"
    print(f"Comparing {ref_label} vs {cand_label} on {device}")
    exp23_logs = Path(args.exp23_logs) if args.exp23_logs else (out_dir / "logs")
    plot_training_curves(
        find_latest_metrics(ROOT / "logs"),
        find_latest_metrics(ROOT / "improvement" / "exp21" / "logs"),
        find_latest_metrics(exp23_logs),
        out_dir / "training_curves.png",
    )
    run_exp02_comparison(e21_model, e23_model, text, device, out_dir,
                         ref_label=ref_label, cand_label=cand_label, draws=args.draws, seed=args.seed)
    run_visual_and_manifold(e21_model, e23_model, text, args.splits, args.rows,
                            args.n_stats, args.nfe, args.seed, device, out_dir,
                            ref_short=args.ref_short, cand_short=f"e23-ep{ckpt23['epoch']}",
                            header_note=f"ep {ckpt21['epoch']} vs {ckpt23['epoch']}, *=combo")


if __name__ == "__main__":
    main()
