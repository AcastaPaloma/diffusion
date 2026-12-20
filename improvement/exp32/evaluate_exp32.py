"""Experiment 3.2: apples-to-apples evaluation of Exp 3.1 (CLIP) vs. Exp 3.2 (CLIP + Arch).

Both models share the exact same CLIP text encoder, LogitNormal(0, 1), Per-Channel Norm,
30-epoch screening budget, and seed=0. The ONLY difference is adding 2D sinusoidal pos
embeddings, AdaGN scale-and-shift, and pooled CLIP text into cond_emb.

Produces:
  1. training_curves.png          Exp 2.2 (MiniLM) vs Exp 3.1 (CLIP) vs Exp 3.2 (CLIP+Arch)
  2. split_mse_comparison.csv & split_mse_comparison.png
                                  per-s MSE & text_gain across FOUR splits:
                                  val, val_patterns (2D geometry!), val_binding, val_unseen
  3. grid_val.png, grid_val_patterns.png, grid_val_binding.png, grid_val_unseen.png
                                  side-by-side (Exp 3.1 vs Exp 3.2 at g=1 and g=3 combo)
  4. manifold_comparison.csv      Exp 0.3 latent stats (denormalized to original VAE units)

Run from the project root after training finishes:
    python -m improvement.exp32.evaluate_exp32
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
from improvement.exp31.evaluate_exp31 import load_normalized_split
from improvement.exp31.model import load_clip_unet
from improvement.exp32.model import CLIPPooledTextCache, load_exp32_unet, sample_exp32_midpoint
from improvement.exp32.train import flow_matching_loss_pooled
from unet.minilm import DATA_DIR
from unet.sample import to_pil
from vae.frozen import decode, encode, load_frozen_decoder, load_frozen_encoder
from vae.training import get_device

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GRID_COLOR, AXIS_COLOR = "#e7e7e7", "#c2c2c2"


@torch.inference_mode()
def probe_mse_curve_pooled(model, text, latents, text_ids, probes,
                           draws=3, seed=0, batch_size=256, empty=False):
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
                ctx, msk, pld = text.get_with_pooled(ids[start:end])
                noise = noise_all[start:end].to(device)
                s_tensor = torch.full((end - start,), float(s_val), device=device)
                loss = flow_matching_loss_pooled(model, lat, ctx, msk, pld, s=s_tensor, noise=noise).item()
                total += loss * (end - start)
                count += (end - start)
        results.append(total / count)
    return np.array(results, dtype=np.float64)


def plot_training_curves(e22_csv, e31_csv, e32_csv, out_path):
    if e31_csv is None or e32_csv is None:
        print("Skipping training_curves.png (metrics.csv missing)")
        return
    e31 = pd.read_csv(e31_csv)
    e32 = pd.read_csv(e32_csv)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    ax = axes[0]
    if e22_csv is not None:
        e22 = pd.read_csv(e22_csv)
        ax.plot(e22["epoch"], e22["val_loss_ema"], ":", color="#999999", linewidth=1.6,
                label=f"exp 2.2 MiniLM (best {e22['val_loss_ema'].min():.4f})")
    ax.plot(e31["epoch"], e31["val_loss_ema"], color="#257de0", linewidth=2.0,
            label=f"exp 3.1 CLIP (best {e31['val_loss_ema'].min():.4f})")
    ax.plot(e32["epoch"], e32["val_loss_ema"], color="#00b894", linewidth=2.2,
            label=f"exp 3.2 CLIP + Arch (best {e32['val_loss_ema'].min():.4f})")
    ax.set_title("Normalized Uniform Val Loss (EMA) — Progression", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK_2)
    ax.set_ylabel("val_loss_ema", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    ax.plot(e31["epoch"], e31["train_loss"], "--", color="#257de0", linewidth=1.6, label="exp 3.1 train_loss")
    ax.plot(e32["epoch"], e32["train_loss"], "-", color="#00b894", linewidth=1.8, label="exp 3.2 train_loss")
    ax.plot(e31["epoch"], e31["val_loss_ema"], ":", color="#257de0", linewidth=1.6, label="exp 3.1 val_loss_ema")
    ax.plot(e32["epoch"], e32["val_loss_ema"], "-.", color="#00b894", linewidth=1.8, label="exp 3.2 val_loss_ema")
    ax.set_title("Train vs Val Convergence (Exp 3.1 vs 3.2)", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5)

    for a in axes:
        a.grid(True, color=GRID_COLOR, linewidth=0.7)
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            a.spines[spine].set_color(AXIS_COLOR)

    fig.suptitle("Experiment 3.2: 2D Pos Embed + AdaGN + Pooled CLIP Conditioning", fontsize=12, color=INK, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves -> {out_path}")


def run_split_mse_comparison(ref_model, e32_model, text, encoder, normalizer, device,
                             out_dir, ref_is_pooled=False, ref_label="Exp 3.1", cand_label="Exp 3.2",
                             title_suffix="2D Pos Embed + AdaGN + Pooled Text", draws=3, seed=0):
    eval_splits = ["val", "val_patterns", "val_binding", "val_unseen"]
    all_rows = []

    for split in eval_splits:
        lat_norm, text_ids = load_normalized_split(split, encoder, normalizer, device)
        if ref_is_pooled:
            c_ref = probe_mse_curve_pooled(ref_model, text, lat_norm, text_ids, PROBES, draws, seed)
            u_ref = probe_mse_curve_pooled(ref_model, text, lat_norm, text_ids, PROBES, draws, seed, empty=True)
        else:
            c_ref = probe_mse_curve(ref_model, text, lat_norm, text_ids, PROBES, draws, seed)
            u_ref = probe_mse_curve(ref_model, text, lat_norm, text_ids, PROBES, draws, seed, empty=True)
        c32 = probe_mse_curve_pooled(e32_model, text, lat_norm, text_ids, PROBES, draws, seed)
        u32 = probe_mse_curve_pooled(e32_model, text, lat_norm, text_ids, PROBES, draws, seed, empty=True)

        for i, s_val in enumerate(PROBES):
            all_rows.append({
                "split": split,
                "s": s_val,
                "ref_mse": c_ref[i],
                "exp32_mse": c32[i],
                "delta_mse": c32[i] - c_ref[i],
                "ref_text_gain": u_ref[i] - c_ref[i],
                "exp32_text_gain": u32[i] - c32[i],
                "delta_text_gain": (u32[i] - c32[i]) - (u_ref[i] - c_ref[i]),
            })

    df = pd.DataFrame(all_rows)
    csv_path = out_dir / "split_mse_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved 4-split MSE & text_gain -> {csv_path}")
    for split in eval_splits:
        sub = df[df["split"] == split]
        print(f"  [{split:12s}] mean delta_mse={sub['delta_mse'].mean():+.4f} | "
              f"mean text_gain: ref={sub['ref_text_gain'].mean():.4f} -> cand={sub['exp32_text_gain'].mean():.4f} "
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
        ax.plot(sub["s"], sub["ref_text_gain"], "o--", color="#257de0", linewidth=1.8, label=ref_label)
        ax.plot(sub["s"], sub["exp32_text_gain"], "o-", color="#00b894", linewidth=2.2, label=cand_label)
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


def run_visual_and_manifold(ref_model, e32_model, text, normalizer, encoder, decoder,
                            splits, n_rows, n_stats, nfe, seed, device, out_dir,
                            ref_is_pooled=False, ref_short="exp31", cand_short="exp32",
                            header_note="30ep, *=combo"):
    empty_ctx, empty_msk, empty_pld = text.get_with_pooled([text.empty_id])

    def dec(lat_norm_np):
        lat_raw = normalizer.denormalize_np(lat_norm_np)
        return to_pil(decode(decoder, torch.from_numpy(lat_raw).to(device)), 4)

    def sample_ref(x0, ctx, msk, pld, guidance, interval=(0.0, 1.0), rescale_phi=0.0):
        if ref_is_pooled:
            return sample_exp32_midpoint(ref_model, x0, ctx, msk, pld, empty_ctx, empty_msk, empty_pld,
                                         nfe=nfe, guidance=guidance, interval=interval, rescale_phi=rescale_phi)
        return sample_cfg_midpoint(ref_model, x0, ctx, msk, empty_ctx, empty_msk,
                                   nfe=nfe, guidance=guidance, interval=interval, rescale_phi=rescale_phi)

    for split in splits:
        rows, caption_ids, captions = pick_subset(split, n_rows)
        ctx, msk, pld = text.get_with_pooled(caption_ids)
        x0 = make_initial_noise(len(rows), seed)

        real = np.load(DATA_DIR / f"{split}_images.npy", mmap_mode="r")[rows, ..., :3]
        real = torch.from_numpy(np.asarray(real, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)
        vae_recon = decode(decoder, encode(encoder, real.to(device)))

        ref_g1 = sample_ref(x0, ctx, msk, pld, guidance=1.0)
        e32_g1 = sample_exp32_midpoint(e32_model, x0, ctx, msk, pld, empty_ctx, empty_msk, empty_pld,
                                       nfe=nfe, guidance=1.0)
        ref_c3 = sample_ref(x0, ctx, msk, pld, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        e32_c3 = sample_exp32_midpoint(e32_model, x0, ctx, msk, pld, empty_ctx, empty_msk, empty_pld,
                                       nfe=nfe, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)

        columns = [
            ("real", to_pil(real, 4)),
            ("VAE", to_pil(vae_recon, 4)),
            (f"{ref_short} g=1", dec(ref_g1)),
            (f"{cand_short} g=1", dec(e32_g1)),
            (f"{ref_short} g=3*", dec(ref_c3)),
            (f"{cand_short} g=3*", dec(e32_c3)),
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
        f"{ref_short} g=1": normalizer.denormalize_np(sample_ref(x0_val, vctx, vmsk, vpld, guidance=1.0)),
        f"{cand_short} g=1": normalizer.denormalize_np(
            sample_exp32_midpoint(e32_model, x0_val, vctx, vmsk, vpld, empty_ctx, empty_msk, empty_pld,
                                  nfe=nfe, guidance=1.0)
        ),
        f"{ref_short} g=3 combo": normalizer.denormalize_np(
            sample_ref(x0_val, vctx, vmsk, vpld, guidance=3.0, interval=(0.15, 0.75), rescale_phi=0.5)
        ),
        f"{cand_short} g=3 combo": normalizer.denormalize_np(
            sample_exp32_midpoint(e32_model, x0_val, vctx, vmsk, vpld, empty_ctx, empty_msk, empty_pld,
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
    parser.add_argument("--exp31", default=str(ROOT / "improvement" / "exp31" / "models" / "unet_best.pt"))
    parser.add_argument("--ref-exp32", help="Optional Exp 3.2 checkpoint to use as reference instead of Exp 3.1")
    parser.add_argument("--exp32", default=str(HERE / "models" / "unet_best.pt"))
    parser.add_argument("--exp32-logs", help="Optional logs dir for Exp 3.2 training curves")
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
    if not Path(args.exp32).exists():
        raise FileNotFoundError(f"{args.exp32} not found; run python -m improvement.exp32.train first")

    device = get_device(args.device)
    if args.ref_exp32:
        ref_model, ckpt_ref = load_exp32_unet(args.ref_exp32, device, use_ema=True)
        ref_is_pooled = True
        ref_label = f"Exp 3.2 (ep {ckpt_ref['epoch']})"
        ref_short = f"e32-ep{ckpt_ref['epoch']}"
    else:
        ref_model, ckpt_ref = load_clip_unet(args.exp31, device, use_ema=True)
        ref_is_pooled = False
        ref_label = f"Exp 3.1 (ep {ckpt_ref['epoch']})"
        ref_short = "exp31"

    e32_model, ckpt32 = load_exp32_unet(args.exp32, device, use_ema=True)
    cand_label = f"Exp 3.2 (ep {ckpt32['epoch']})"
    cand_short = f"e32-ep{ckpt32['epoch']}" if args.ref_exp32 else "exp32"
    normalizer = ChannelNormalizer.from_state_dict(ckpt32["channel_norm"], device=device)

    text = CLIPPooledTextCache(device)
    encoder = load_frozen_encoder(device)
    decoder = load_frozen_decoder(device)

    print(f"Comparing {ref_label} vs {cand_label} on {device}")
    exp32_logs = Path(args.exp32_logs) if args.exp32_logs else (out_dir / "logs")
    plot_training_curves(
        find_latest_metrics(ROOT / "improvement" / "exp22" / "logs"),
        find_latest_metrics(ROOT / "improvement" / "exp31" / "logs"),
        find_latest_metrics(exp32_logs),
        out_dir / "training_curves.png",
    )
    run_split_mse_comparison(
        ref_model, e32_model, text, encoder, normalizer, device, out_dir,
        ref_is_pooled=ref_is_pooled, ref_label=ref_label, cand_label=cand_label,
        title_suffix="Full 100-Epoch Training + Regularization" if args.ref_exp32 else "2D Pos Embed + AdaGN + Pooled Text",
        draws=args.draws, seed=args.seed,
    )
    run_visual_and_manifold(
        ref_model, e32_model, text, normalizer, encoder, decoder,
        args.splits, args.rows, args.n_stats, args.nfe, args.seed, device, out_dir,
        ref_is_pooled=ref_is_pooled, ref_short=ref_short, cand_short=cand_short,
        header_note=f"ep {ckpt_ref['epoch']} vs {ckpt32['epoch']}, *=combo",
    )


if __name__ == "__main__":
    main()
