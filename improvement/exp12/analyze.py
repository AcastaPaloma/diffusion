"""Experiment 1.2: analyze manifold statistics, density tails, and visual grids.

Needs exp12_latents.npz from:  python -m improvement.exp12.run_sweep

Writes, next to this file:
    manifold_stats.csv          overall + per-channel stats (real val, g=1, all CFG configs)
    manifold_summary.png        bar comparison of overall std, Ch2 std, and p99-p1 tail span
    hist_g3.png, hist_g6.png    4-channel density + log-tail histograms vs real val
    grid_g3.png, grid_g6.png    8-row visual comparison across all CFG configs (same noise seed)

Run from the project root:
    python -m improvement.exp12.analyze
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
from unet.minilm import DATA_DIR
from unet.sample import to_pil
from vae.frozen import decode, encode, load_frozen_decoder, load_frozen_encoder
from vae.training import get_device

HERE = Path(__file__).resolve().parent
GRID_COLOR, AXIS_COLOR = "#e7e7e7", "#c2c2c2"


# ---------- 1. manifold stats table ----------

def build_stats_table(data, real_val, guidances, config_keys):
    rows = []
    rows.extend(channel_stats(real_val, "real val"))
    rows.extend(channel_stats(data["g=1"], "g=1"))
    for g in guidances:
        for key in config_keys:
            name = f"{key}_g={g:g}"
            rows.extend(channel_stats(data[name], name))
    return pd.DataFrame(rows).rename(columns={"split": "source"})


# ---------- 2. manifold summary chart ----------

def plot_manifold_summary(df, guidances, config_keys, config_labels, out_path):
    """Compare overall std, Ch2 std, and overall p99-p1 span against real val."""
    all_df = df[df["channel"] == "all"].set_index("source")
    ch2_df = df[df["channel"] == "2"].set_index("source")

    metrics = [
        ("Overall std (all channels)", lambda s: all_df.loc[s, "std"], all_df.loc["real val", "std"]),
        ("Channel 2 std (worst blow-up)", lambda s: ch2_df.loc[s, "std"], ch2_df.loc["real val", "std"]),
        ("Tail span: p99 - p1 (all)", lambda s: all_df.loc[s, "p99"] - all_df.loc[s, "p1"],
         all_df.loc["real val", "p99"] - all_df.loc["real val", "p1"]),
    ]

    x = np.arange(len(config_keys))
    width = 0.36
    colors = {3.0: "#257de0", 6.0: "#f47230"}

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
    for ax, (title, getter, ref_val) in zip(axes, metrics):
        for i, g in enumerate(guidances):
            vals = [getter(f"{k}_g={g:g}") for k in config_keys]
            offset = (i - (len(guidances) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width=width, label=f"g = {g:g}",
                          color=colors.get(g, "#00b894"), alpha=0.9)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.5, color=INK_2)

        ax.axhline(ref_val, color=INK, linestyle="--", linewidth=1.3, label=f"real val ({ref_val:.2f})")
        ax.set_title(title, fontsize=10.5, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(config_labels, rotation=28, ha="right", fontsize=8.5)
        ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(AXIS_COLOR)

    axes[-1].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Experiment 1.2: Do Guidance Interval & CFG Rescaling pull latents back onto the VAE manifold?",
                 fontsize=12, color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------- 3. 4-channel density & log-tail histograms ----------

def plot_histograms(data, real_val, g, out_path):
    """4-panel linear + log-tail density plot matching Exp 0.3's layout."""
    series = [
        ("real val", real_val, "#8c8c8c", True),
        (f"raw g={g:g}", data[f"raw_g={g:g}"], "#f47230", False),
        (f"int [.15,.75] g={g:g}", data[f"int_0.15_0.75_g={g:g}"], "#257de0", False),
        (f"resc phi=0.7 g={g:g}", data[f"rescale_0.7_g={g:g}"], "#00b894", False),
        (f"combo g={g:g}", data[f"combo_g={g:g}"], "#8e44ad", False),
    ]
    bins = np.linspace(-6.0, 6.0, 97)

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.6), sharex=True)
    for c in range(4):
        for row_idx, log_scale in enumerate((False, True)):
            ax = axes[row_idx, c]
            for label, arr, color, fill in series:
                vals = arr[:, c].ravel()
                if fill:
                    ax.hist(vals, bins=bins, density=True, color=color, alpha=0.35, label=label)
                else:
                    ax.hist(vals, bins=bins, density=True, histtype="step",
                            linewidth=1.5, color=color, label=label)
            if row_idx == 0:
                ax.set_title(f"channel {c}", fontsize=10.5, color=INK)
            else:
                ax.set_yscale("log")
                ax.set_ylim(1e-4, 0.7)
                ax.set_xlabel("latent value", fontsize=9, color=INK_2)
            ax.axvline(0.0, color=AXIS_COLOR, linewidth=0.8)
            ax.grid(True, color=GRID_COLOR, linewidth=0.7)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color(AXIS_COLOR)

    axes[0, 0].set_ylabel("density", fontsize=9.5, color=INK_2)
    axes[1, 0].set_ylabel("density (log scale: tails)", fontsize=9.5, color=INK_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(series), frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Experiment 1.2: Latent distributions per channel at g = {g:g} (Midpoint 40 NFEs)",
                 fontsize=12, color=INK, y=0.99)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------- 4. visual grids ----------

def save_visual_grids(data, split, rows, guidances, config_keys, config_labels, n_rows, device):
    grid_idx = np.linspace(0, len(rows) - 1, n_rows).round().astype(int)
    dataset_rows = rows[grid_idx]

    meta = pd.read_parquet(DATA_DIR / f"{split}_meta.parquet")
    captions = meta["text"].to_numpy()[dataset_rows].tolist()
    real = np.load(DATA_DIR / f"{split}_images.npy", mmap_mode="r")[dataset_rows, ..., :3]
    real = torch.from_numpy(np.asarray(real, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)

    encoder = load_frozen_encoder(device)
    decoder = load_frozen_decoder(device)
    vae_recon = decode(decoder, encode(encoder, real.to(device)))
    real_imgs = to_pil(real, 4)
    vae_imgs = to_pil(vae_recon, 4)
    g1_lat = torch.from_numpy(data["g=1"][grid_idx]).to(device)
    g1_imgs = to_pil(decode(decoder, g1_lat), 4)

    for g in guidances:
        columns = [("real", real_imgs), ("VAE", vae_imgs), ("g=1", g1_imgs)]
        for key, label in zip(config_keys, config_labels):
            lat = torch.from_numpy(data[f"{key}_g={g:g}"][grid_idx]).to(device)
            columns.append((label, to_pil(decode(decoder, lat), 4)))

        cell, label_width, header = 128, 220, 26
        canvas = Image.new("RGB", (label_width + cell * len(columns), header + cell * n_rows), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 6), f"{split} | g={g:g}", fill="black")
        for c, (name, _) in enumerate(columns):
            draw.text((label_width + c * cell + 4, 6), name, fill="black")
        for r, caption in enumerate(captions):
            draw.text((6, header + r * cell + cell // 2 - 6), caption[:34], fill="black")
            for c, (_, imgs) in enumerate(columns):
                canvas.paste(imgs[r], (label_width + c * cell, header + r * cell))

        out_path = HERE / f"grid_g{g:g}.png"
        canvas.save(out_path)
        print(f"Saved visual grid -> {out_path}")


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-file", default=str(HERE / "exp12_latents.npz"))
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--device")
    args = parser.parse_args()

    in_path = Path(args.in_file)
    if not in_path.exists():
        raise FileNotFoundError(f"{in_path} not found; run python -m improvement.exp12.run_sweep first")

    data = dict(np.load(in_path))
    rows = data["rows"]
    split = str(data["split"])
    guidances = [float(g) for g in data["guidances"]]
    config_keys = [str(k) for k in data["config_keys"]]
    config_labels = [str(l) for l in data["config_labels"]]

    real_val = load_latents(split)

    # 1. Stats table
    stats_df = build_stats_table(data, real_val, guidances, config_keys)
    stats_csv = HERE / "manifold_stats.csv"
    stats_df.to_csv(stats_csv, index=False)
    print(f"Saved manifold stats -> {stats_csv}\n")
    summary = stats_df[stats_df["channel"] == "all"][["source", "mean", "std", "p1", "p99", "min", "max"]]
    print("Manifold summary (all channels):")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()

    # 2. Summary bar chart
    summary_png = HERE / "manifold_summary.png"
    plot_manifold_summary(stats_df, guidances, config_keys, config_labels, summary_png)
    print(f"Saved summary chart -> {summary_png}")

    # 3. 4-channel histograms per guidance
    for g in guidances:
        hist_png = HERE / f"hist_g{g:g}.png"
        plot_histograms(data, real_val, g, hist_png)
        print(f"Saved histogram     -> {hist_png}")

    # 4. Visual comparison grids
    device = get_device(args.device)
    save_visual_grids(data, split, rows, guidances, config_keys, config_labels, args.rows, device)


if __name__ == "__main__":
    main()
