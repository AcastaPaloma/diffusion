"""Generalization gap per probe time: val_mse(s) - train_mse(s), read from mse_per_s.csv.

Run from anywhere:
    python improvement/exp02/diff.py
    python improvement/exp02/diff.py --condition empty
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_mse(path):
    """{(checkpoint, condition): {s: {split: mse}}}"""
    table = defaultdict(lambda: defaultdict(dict))
    with open(path, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["checkpoint"], row["condition"])
            table[key][float(row["s"])][row["split"]] = float(row["mse"])
    return table


def gaps(by_s, a="val", b="train"):
    """[(s, mse_a, mse_b, mse_a - mse_b)] for every s that has both splits."""
    return [(s, splits[a], splits[b], splits[a] - splits[b])
            for s, splits in sorted(by_s.items()) if a in splits and b in splits]


def print_gaps(title, rows, a="val", b="train"):
    print(f"\n{title}")
    print(f"{'s':>5}  {a + '_mse':>9}  {b + '_mse':>9}  {'gap':>8}  {'gap %':>6}")
    for s, mse_a, mse_b, gap in rows:
        print(f"{s:5.2f}  {mse_a:9.4f}  {mse_b:9.4f}  {gap:8.4f}  {100 * gap / mse_b:5.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(HERE / "mse_per_s.csv"))
    parser.add_argument("--condition", default="caption")
    args = parser.parse_args()

    for (checkpoint, condition), by_s in read_mse(args.csv).items():
        if condition != args.condition:
            continue
        rows = gaps(by_s)
        if not rows:
            print(f"\n{checkpoint} / {condition}: needs both val and train rows")
            continue
        print_gaps(f"{checkpoint} / {condition}: val - train", rows)


if __name__ == "__main__":
    main()
