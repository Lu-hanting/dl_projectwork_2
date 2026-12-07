"""Draw the paired small-pedestrian outcome matrix from the validation CSV."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.pairs.open(encoding="utf-8") as stream:
        counts = Counter((r["B1"], r["B2"]) for r in csv.DictReader(stream))
    states = ["TP", "T1", "T2", "T3", "T4", "T5"]
    cells = [[counts[a, b] for b in states] for a in states]
    fig, ax = plt.subplots(figsize=(6.6, 5.3), layout="constrained")
    ax.imshow(cells, cmap="Blues")
    ax.set(xticks=range(6), xticklabels=states, yticks=range(6), yticklabels=states,
           xlabel="B2 (YOLO11s + P2)", ylabel="B1 (YOLO11s)",
           title="Reasonable_small: paired outcomes per pedestrian")
    for i, row in enumerate(cells):
        for j, n in enumerate(row):
            ax.text(j, i, str(n), ha="center", va="center", color="white" if n > 100 else "black")
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
