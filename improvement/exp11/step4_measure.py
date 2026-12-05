"""Experiment 1.1, Step 4: measure ODE error, visual grids, and latent manifold stats.

Needs reference_latents.npz (Step 2) and sweep_latents.npz (Step 3). Does no U-Net
sampling—only decodes the 8 visual rows through the frozen VAE.

Writes, next to this file:
    ode_error.csv               latent RMSE, MAE, max_abs vs Ref 200 per (guidance, solver, NFE)
    ode_error.png               RMSE vs NFE curves for Euler vs RK2, one panel per guidance
    grid_g<g>.png               real, VAE, Euler/RK2 across NFEs, and Ref 200 (same noise seed)
    manifold_stats.csv          Exp 0.3 stats (mean, std, p1, p99, min, max): real val vs Euler 50,
                                RK2 50, and Ref 200 at each guidance

Run from the project root:
    python -m improvement.exp11.step4_measure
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
SOLVER_COLORS = {"euler": "#f47230", "midpoint": "#257de0", "heun": "#00b894"}


# ---------- 1. numerical ODE error ----------

def compute_ode_errors(ref, sweep, guidances, solvers, nfes):
    """Latent RMSE, MAE, and max abs diff against the high-NFE reference endpoint."""
    records = []
    for g in guidances:
        target = ref[f"ref_g={g:g}"]
        for solver in solvers:
            for nfe in nfes:
                pred = sweep[f"{solver}_nfe={nfe}_g={g:g}"]
                diff = pred - target
                records.append({
                    "guidance": g,
                    "solver": solver,
                    "nfe": int(nfe),
                    "rmse": float(np.sqrt(np.mean(diff ** 2))),
                    "mae": float(np.mean(np.abs(diff))),
                    "max_abs": float(np.max(np.abs(diff))),
                })
    return pd.DataFrame(records)


def plot_ode_errors(df, ref_solver, ref_nfe, out_path):
    """One panel per guidance: RMSE vs NFE (log y-axis) for Euler vs RK2."""
    guidances = sorted(df["guidance"].unique())
    solvers = list(df["solver"].unique())
    fig, axes = plt.subplots(1, len(guidances), figsize=(4.6 * len(guidances), 4.0), sharey=True)
    if len(guidances) == 1:
        axes = [axes]

    for ax, g in zip(axes, guidances):
        sub = df[df["guidance"] == g]
        for solver in solvers:
            s_df = sub[sub["solver"] == solver].sort_values("nfe")
            ax.plot(
                s_df["nfe"], s_df["rmse"],
                marker="o", linewidth=2.0, markersize=5.5,
                color=SOLVER_COLORS.get(solver, INK), label=solver,
            )
        ax.set_title(f"g = {g:g}", fontsize=11, color=INK)
        ax.set_xlabel("NFE (model evaluations)", fontsize=9.5, color=INK_2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sorted(df["nfe"].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.grid(True, which="both", color=GRID_COLOR, linewidth=0.7)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(AXIS_COLOR)

    axes[0].set_ylabel(f"Latent RMSE vs {ref_solver} {ref_nfe} NFEs", fontsize=9.5, color=INK_2)
    axes[-1].legend(frameon=False, fontsize=9.5)
    fig.suptitle("Experiment 1.1: ODE discretization error vs NFE (same noise seed)",
                 fontsize=12, color=INK, y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------- 2. visual grids ----------

def save_visual_grids(ref, sweep, split, rows, guidances, solvers, nfes,
                      ref_solver, ref_nfe, n_rows, device):
    """For each guidance, save real | VAE | Euler/RK2 per NFE | Ref 200 on the same 8 prompts."""
    rk2 = [s for s in solvers if s != "euler"][0]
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

    grid_nfes = [n for n in nfes if n <= 50]
    short = {"euler": "Eul", "midpoint": "Mid", "heun": "Heun"}

    for g in guidances:
        columns = [("real", real_imgs), ("VAE", vae_imgs)]
        for nfe in grid_nfes:
            for solver in ("euler", rk2):
                lat = torch.from_numpy(sweep[f"{solver}_nfe={nfe}_g={g:g}"][grid_idx]).to(device)
                columns.append((f"{short[solver]} {nfe}", to_pil(decode(decoder, lat), 4)))
        ref_lat = torch.from_numpy(ref[f"ref_g={g:g}"][grid_idx]).to(device)
        columns.append((f"Ref {ref_nfe}", to_pil(decode(decoder, ref_lat), 4)))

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


# ---------- 3. Exp 0.3 manifold check ----------

def build_manifold_table(ref, sweep, split, guidances, solvers, nfes, ref_nfe):
    """Overall & per-channel stats comparing real val vs Euler 50, RK2 50, and Ref 200."""
    rk2 = [s for s in solvers if s != "euler"][0]
    compare_nfe = 50 if 50 in nfes else max(nfes)

    sources = {f"real {split}": load_latents(split)}
    for g in guidances:
        sources[f"euler {compare_nfe} g={g:g}"] = sweep[f"euler_nfe={compare_nfe}_g={g:g}"]
        sources[f"{rk2} {compare_nfe} g={g:g}"] = sweep[f"{rk2}_nfe={compare_nfe}_g={g:g}"]
        sources[f"ref {ref_nfe} g={g:g}"] = ref[f"ref_g={g:g}"]

    rows = [row for name, lat in sources.items() for row in channel_stats(lat, name)]
    return pd.DataFrame(rows).rename(columns={"split": "source"})


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default=str(HERE / "reference_latents.npz"))
    parser.add_argument("--sweep", default=str(HERE / "sweep_latents.npz"))
    parser.add_argument("--rows", type=int, default=8, help="Rows in each visual grid")
    parser.add_argument("--device")
    args = parser.parse_args()

    for path in (Path(args.ref), Path(args.sweep)):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run step2_reference.py and step3_sweep.py first")

    ref = dict(np.load(args.ref))
    sweep = dict(np.load(args.sweep))

    rows = ref["rows"]
    split = str(ref["split"])
    ref_solver = str(ref["ref_solver"])
    ref_nfe = int(ref["ref_nfe"])
    guidances = [float(g) for g in sweep["guidances"]]
    solvers = [str(s) for s in sweep["solvers"]]
    nfes = [int(n) for n in sweep["nfes"]]

    # 1. Numerical ODE error
    err_df = compute_ode_errors(ref, sweep, guidances, solvers, nfes)
    err_csv = HERE / "ode_error.csv"
    err_png = HERE / "ode_error.png"
    err_df.to_csv(err_csv, index=False)
    plot_ode_errors(err_df, ref_solver, ref_nfe, err_png)
    print(f"Saved ODE error table -> {err_csv}")
    print(f"Saved ODE error plot  -> {err_png}\n")
    print(err_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()

    # 2. Visual comparison grids
    device = get_device(args.device)
    save_visual_grids(ref, sweep, split, rows, guidances, solvers, nfes,
                      ref_solver, ref_nfe, args.rows, device)

    # 3. Exp 0.3 manifold check
    manifold_df = build_manifold_table(ref, sweep, split, guidances, solvers, nfes, ref_nfe)
    manifold_csv = HERE / "manifold_stats.csv"
    manifold_df.to_csv(manifold_csv, index=False)
    print(f"\nSaved manifold stats -> {manifold_csv}\n")
    summary = manifold_df[manifold_df["channel"] == "all"][["source", "mean", "std", "p1", "p99", "min", "max"]]
    print("Manifold summary (all channels):")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
