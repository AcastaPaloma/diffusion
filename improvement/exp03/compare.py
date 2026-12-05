"""Experiment 0.3, part 3: real vs generated latents, side by side.

Needs generated_latents.npz from:  python -m improvement.exp03.generate

Writes, next to this file:
    comparison.csv          rows = (channel, statistic), columns = real train, real val, gen ...
    comparison_hist.png     one panel per channel: density of real val vs g=1, g=3, g=6
                            (top row linear, bottom row log scale for the tails)

Run from the project root:
    python -m improvement.exp03.compare
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from improvement.exp03.exp03 import INK, INK_2, channel_stats, load_latents

HERE = Path(__file__).resolve().parent
STATS = ["mean", "std", "p1", "p99", "min", "max"]

# Real val is the reference (neutral gray, filled); generated runs take the categorical slots in order
STYLE = {
    "real val": {"color": "#8c8c8c", "fill": True},
    "gen g=1": {"color": "#257de0", "fill": False},
    "gen g=3": {"color": "#f47230", "fill": False},
    "gen g=6": {"color": "#00b894", "fill": False},
}
GRID, AXIS = "#e7e7e7", "#c2c2c2"


# ---------- data ----------

def load_all(generated_path, real_splits=("train", "val")):
    """{name: (N, 4, 8, 8)}: real splits first, then every generated run in the npz."""
    sources = {f"real {split}": load_latents(split) for split in real_splits}
    with np.load(generated_path) as generated:
        sources.update({name: generated[name] for name in generated.files})
    return sources


# ---------- table ----------

def comparison_table(sources):
    """Rows (channel, statistic), one column per source, plus the sample count."""
    long = pd.DataFrame([row for name, latents in sources.items()
                         for row in channel_stats(latents, name)])
    long = long.rename(columns={"split": "source"}).melt(
        id_vars=["source", "channel"], value_vars=STATS, var_name="stat")
    wide = long.pivot_table(index=["channel", "stat"], columns="source", values="value", sort=False)
    wide = wide[list(sources)]  # keep the source order
    order = pd.MultiIndex.from_product([["all", "0", "1", "2", "3"], STATS], names=["channel", "stat"])
    return wide.reindex(order)


def print_table(table, sources):
    counts = "  ".join(f"{name}: n={len(latents)}" for name, latents in sources.items())
    print(counts + "\n")
    print(table.to_string(float_format=lambda x: f"{x:8.3f}"))


# ---------- histogram ----------

def plot_histograms(sources, path, bins=np.linspace(-6, 6, 97)):
    """2 x 4 panels: columns are channels, top row linear density, bottom row log density."""
    names = [name for name in STYLE if name in sources]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharex=True, constrained_layout=True)
    centers = (bins[:-1] + bins[1:]) / 2

    for c in range(4):
        for r, log in enumerate((False, True)):
            ax = axes[r, c]
            for name in names:
                values = sources[name][:, c].ravel()
                density, _ = np.histogram(values, bins=bins, density=True)
                style = STYLE[name]
                if style["fill"]:
                    ax.fill_between(centers, density, step="mid", color=style["color"],
                                    alpha=0.35, linewidth=0, label=name)
                else:
                    ax.plot(centers, density, drawstyle="steps-mid", color=style["color"],
                            linewidth=2, label=name)
            if log:
                ax.set_yscale("log")
                ax.set_ylim(1e-4, None)
            ax.axvline(0, color=AXIS, linewidth=1)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=INK_2)
            if r == 0:
                ax.set_title(f"channel {c}", color=INK, fontsize=12)
            else:
                ax.set_xlabel("latent value", color=INK_2)
            if c == 0:
                ax.set_ylabel("density (log scale: tails)" if log else "density", color=INK_2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False,
               labelcolor=INK)
    sizes = ", ".join(f"{name} n={len(sources[name])}" for name in names)
    fig.suptitle(f"Experiment 0.3: latent value distributions per channel  ({sizes})",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------- entry point ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated", default=str(HERE / "generated_latents.npz"))
    parser.add_argument("--table-out", default=str(HERE / "comparison.csv"))
    parser.add_argument("--hist-out", default=str(HERE / "comparison_hist.png"))
    args = parser.parse_args()

    sources = load_all(args.generated)
    table = comparison_table(sources)
    table.to_csv(args.table_out, float_format="%.4f")
    print_table(table, sources)

    plot_histograms(sources, args.hist_out)
    print(f"\ntable -> {args.table_out}\nhist  -> {args.hist_out}")


if __name__ == "__main__":
    main()
