"""Experiment 0.2 baseline: velocity MSE per probe time s, as a table and a plot.

Needs these runs in mse_per_s.csv (same checkpoint, ideally the same --draws):
    python -m improvement.exp02.exp02 --split val train --n-images 720 --draws 3
    python -m improvement.exp02.exp02 --split val --condition empty --draws 3

Then:
    python improvement/exp02/plot.py
writes baseline.csv (the table) and baseline.png (the plot) next to this file.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent

# Colors and ink (fixed order, one per quantity)
TRAIN, VAL, UNCOND = "#257de0", "#f47230", "#00b894"
GAP, GAIN = "#f47230", "#00b894"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------- table ----------

def load_runs(path, checkpoint=None):
    """The raw rows, for one checkpoint (the only one, if not given)."""
    runs = pd.read_csv(path)
    if checkpoint is None:
        names = runs["checkpoint"].unique()
        if len(names) > 1:
            raise SystemExit(f"several checkpoints in {path}: {list(names)}; pick one with --checkpoint")
        checkpoint = names[0]
    return runs[runs["checkpoint"] == checkpoint], checkpoint


def curve(runs, split, condition):
    """mse indexed by s for one (split, condition)."""
    rows = runs[(runs["split"] == split) & (runs["condition"] == condition)]
    if rows.empty:
        raise SystemExit(f"no rows for split={split}, condition={condition}; run exp02.py for it first")
    return rows.set_index("s")["mse"]


def baseline_table(runs):
    """s, train_mse, val_mse, gap, uncond_val_mse, text_gain."""
    table = pd.DataFrame({
        "train_mse": curve(runs, "train", "caption"),
        "val_mse": curve(runs, "val", "caption"),
        "uncond_val_mse": curve(runs, "val", "empty"),
    }).dropna()
    table["gap"] = table["val_mse"] - table["train_mse"]
    table["text_gain"] = table["uncond_val_mse"] - table["val_mse"]
    table = table[["train_mse", "val_mse", "gap", "uncond_val_mse", "text_gain"]]
    return table.rename_axis("s").reset_index()


def run_info(runs):
    """Short description of how the numbers were measured, for the subtitle."""
    parts = []
    for split in ("train", "val"):
        rows = runs[runs["split"] == split]
        parts.append(f"{split} n={rows['n_images'].max()}")
    parts.append(f"draws={'/'.join(map(str, sorted(runs['draws'].unique())))}")
    return ", ".join(parts)


# ---------- plot ----------

def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel("s   (0 = pure noise  →  1 = clean image)", color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2)


def line(ax, x, y, color, label):
    """A 2px line with markers."""
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, label=label)


def legend_below(ax, labels=None):
    """Legend under the axes, so it never covers a line."""
    handles, default = ax.get_legend_handles_labels()
    ax.legend(handles, labels or default, frameon=False, labelcolor=INK,
              loc="upper left", bbox_to_anchor=(0, -0.16), ncol=1)


def plot_baseline(table, title, subtitle, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    s = table["s"]

    # Left: the three MSE curves
    line(left, s, table["train_mse"], TRAIN, "train")
    line(left, s, table["val_mse"], VAL, "val")
    line(left, s, table["uncond_val_mse"], UNCOND, "val, no caption")
    style(left, "Velocity MSE at each s", "MSE (lower is better)")
    legend_below(left)

    # Right: the two differences, both in MSE units, so one axis
    line(right, s, table["gap"], GAP, "gap")
    line(right, s, table["text_gain"], GAIN, "text gain")
    right.axhline(0, color=AXIS, linewidth=1)
    style(right, "Differences between the curves", "Δ MSE")
    legend_below(right, ["gap = val − train  (how much it overfits)",
                         "text gain = no caption − caption  (how much the caption helps)"])
    fig.suptitle(f"{title}\n{subtitle}", x=0.01, ha="left", fontsize=10, color=INK_2)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------- entry point ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(HERE / "mse_per_s.csv"))
    parser.add_argument("--checkpoint", help="Checkpoint name in the CSV, e.g. unet_best-ema")
    parser.add_argument("--table-out", default=str(HERE / "baseline.csv"))
    parser.add_argument("--plot-out", default=str(HERE / "baseline.png"))
    args = parser.parse_args()

    runs, checkpoint = load_runs(args.csv, args.checkpoint)
    table = baseline_table(runs)

    table.to_csv(args.table_out, index=False, float_format="%.4f")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_baseline(table, f"Experiment 0.2 baseline: {checkpoint}", run_info(runs), args.plot_out)
    print(f"\ntable -> {args.table_out}\nplot  -> {args.plot_out}")


if __name__ == "__main__":
    main()
