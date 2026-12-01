# -*- coding: utf-8 -*-
"""
Reproduce publication-grade multi-panel figures directly from plot_data.json.
Style: vivid-figure-skill blue-sky palette, Times New Roman, slim light-fill/dark-edge bars,
white-edged curves, inside (a)/(b) tags and inside legends.

Usage:
    python pedestrian_yolo/results/plot_data/generate_vivid_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "axes.facecolor": "#FFFFFF",
    "figure.facecolor": "#FFFFFF",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.3,
    "axes.labelsize": 17,
    "axes.labelpad": 6,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 5.5,
    "ytick.major.size": 5.5,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "legend.fontsize": 13.5,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#D2D6DC",
    "legend.facecolor": "#FFFFFF",
    "grid.color": "#E5E7EB",
    "grid.linestyle": "--",
    "grid.linewidth": 0.9,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#377EB8"
C_RED = "#B23648"
C_GREEN = "#8AAA7B"
C_GOLD = "#B5A34F"
C_GREEN_EDGE = "#5A7F4C"


def lighten(hex_color: str, amount: float = 0.42) -> tuple:
    rgb = np.array(mcolors.to_rgb(hex_color))
    return tuple(rgb + (1.0 - rgb) * amount)


def ema(values: np.ndarray, alpha: float = 0.28) -> np.ndarray:
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", zorder=0, alpha=0.85)
    ax.set_axisbelow(True)


def main():
    here = Path(__file__).resolve().parent
    data = json.loads((here / "plot_data.json").read_text(encoding="utf-8"))
    out_dir = here.parents[2] / "03_报告" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Index summary rows by (model, regime, eval_imgsz)
    idx = {(r["model"], r["regime"], int(r["eval_imgsz"])): r for r in data["summary"]}
    models = ["yolo11n", "yolo11s", "yolo11m", "yolo11l"]
    params_m = [idx[(m, "zero-shot", 640)]["params_m"] for m in models]

    # =========================================================================
    # Figure 1: 1x2 Slim Grouped Bar Analysis (YOLO11s Diagnosis)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.1), gridspec_kw={"width_ratios": [1.10, 1.0]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.96, bottom=0.145, wspace=0.25)

    subset_keys = ["reasonable_mr_pct", "small_mr_pct", "heavy_occ_mr_pct", "all_mr_pct"]
    subset_labels = ["Reasonable", "Small", "Heavy Occ.", "All"]
    configs_a = [
        ("Zero-Shot (640)", idx[("yolo11s", "zero-shot", 640)], C_RED, C_RED),
        ("Zero-Shot (1280)", idx[("yolo11s", "zero-shot", 1280)], C_GOLD, C_GOLD),
        ("Finetuned (640)", idx[("yolo11s", "finetune_640", 640)], C_BLUE, C_BLUE),
        ("Finetuned (1280)", idx[("yolo11s", "finetune_640", 1280)], C_GREEN, C_GREEN_EDGE),
    ]

    x_a = np.arange(len(subset_keys))
    w_a, gap_a = 0.14, 0.022
    offsets_a = (np.arange(len(configs_a)) - (len(configs_a) - 1) / 2.0) * (w_a + gap_a)

    for (label, row, fill_base, edge_c), off in zip(configs_a, offsets_a):
        vals = [row[k] for k in subset_keys]
        ax1.bar(x_a + off + 0.018, vals, width=w_a, color="#D5D9E0", edgecolor="none", alpha=0.55, zorder=2)
        ax1.bar(x_a + off, vals, width=w_a, color=lighten(fill_base, 0.42), edgecolor=edge_c, linewidth=1.6, label=label, zorder=3)

    style_axes(ax1)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(subset_labels)
    ax1.set_ylabel("Miss Rate (%)")
    ax1.set_ylim(0, 126)
    ax1.set_yticks(np.arange(0, 101, 20))
    ax1.text(0.028, 0.96, "(a)", transform=ax1.transAxes, fontsize=19, fontweight="bold", va="top", ha="left", color="#111111")
    leg1 = ax1.legend(title="YOLO11s", title_fontsize=13.5, loc="upper right", bbox_to_anchor=(0.995, 0.99), ncol=2, columnspacing=0.85, handlelength=1.25, handletextpad=0.45, borderpad=0.4)
    leg1.get_title().set_fontweight("bold")

    tax_labels = ["Complete", "Loc. Error", "Low Conf.", "NMS/Amb."]
    configs_b = [
        ("Zero-Shot (640)", idx[("yolo11s", "zero-shot", 640)], C_RED, C_RED),
        ("Finetuned (640)", idx[("yolo11s", "finetune_640", 640)], C_BLUE, C_BLUE),
        ("Finetuned (1280)", idx[("yolo11s", "finetune_640", 1280)], C_GREEN, C_GREEN_EDGE),
    ]
    x_b = np.arange(len(tax_labels))
    w_b, gap_b = 0.16, 0.028
    offsets_b = (np.arange(len(configs_b)) - (len(configs_b) - 1) / 2.0) * (w_b + gap_b)

    for (label, row, fill_base, edge_c), off in zip(configs_b, offsets_b):
        vals = [row["t1_complete_miss"], row["t2_localization"], row["t3_low_confidence"], row["t4_nms_suppressed"] + row["t5_match_ambiguity"]]
        ax2.bar(x_b + off + 0.020, vals, width=w_b, color="#D5D9E0", edgecolor="none", alpha=0.55, zorder=2)
        ax2.bar(x_b + off, vals, width=w_b, color=lighten(fill_base, 0.42), edgecolor=edge_c, linewidth=1.6, label=label, zorder=3)

    style_axes(ax2)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(tax_labels)
    ax2.set_ylabel("Missed Instances (Count)")
    ax2.set_ylim(0, 470)
    ax2.set_yticks(np.arange(0, 451, 100))
    ax2.text(0.028, 0.96, "(b)", transform=ax2.transAxes, fontsize=19, fontweight="bold", va="top", ha="left", color="#111111")
    leg2 = ax2.legend(title="YOLO11s", title_fontsize=13.5, loc="upper left", bbox_to_anchor=(0.03, 0.855), ncol=1, handlelength=1.35, handletextpad=0.5, borderpad=0.45)
    leg2.get_title().set_fontweight("bold")

    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_baseline_diagnosis.{ext}", dpi=300)
    plt.close(fig)

    # =========================================================================
    # Figure 2: 1x2 Curve Analysis (Training Dynamics & Model Scaling)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.1))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.96, bottom=0.165, wspace=0.24)

    model_styles = [
        ("yolo11n", "YOLO11n (2.6M)", C_GOLD, ":", "o", 2.4, 4),
        ("yolo11s", "YOLO11s (9.5M)", C_BLUE, "-", "s", 3.0, 6),
        ("yolo11m", "YOLO11m (20.1M)", C_GREEN_EDGE, "--", "^", 2.6, 5),
        ("yolo11l", "YOLO11l (25.4M)", C_RED, "-.", "D", 2.6, 5),
    ]
    mark_idx = list(range(9, 100, 10))
    for m, label, color, ls, mk, lw, z in model_styles:
        ep = np.array(data["training_curves"][m]["epochs"])
        raw = np.array(data["training_curves"][m]["val_mAP50_95"])
        smooth = ema(raw, alpha=0.28)
        ax1.plot(ep, raw, color=color, linewidth=1.0, alpha=0.22, zorder=z - 1)
        ax1.plot(ep, smooth, color=color, linestyle=ls, linewidth=lw, marker=mk, markevery=mark_idx, markersize=7.8,
                 markerfacecolor=color, markeredgecolor="white", markeredgewidth=1.6, label=label, zorder=z)
        if m == "yolo11s":
            ax1.fill_between(ep, 0.14, smooth, color=color, alpha=0.07, zorder=1)

    style_axes(ax1)
    ax1.grid(axis="x", zorder=0, alpha=0.45)
    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("Validation mAP50-95")
    ax1.set_xlim(1, 101)
    ax1.set_xticks([1, 20, 40, 60, 80, 100])
    ax1.set_ylim(0.14, 0.515)
    ax1.set_yticks(np.arange(0.15, 0.51, 0.05))
    ax1.text(0.028, 0.96, "(a)", transform=ax1.transAxes, fontsize=19, fontweight="bold", va="top", ha="left", color="#111111")
    ax1.legend(loc="lower right", handlelength=2.2, handletextpad=0.5, borderpad=0.45)

    scaling_series = [
        ("Zero-Shot (640)", "zero-shot", 640, C_RED, "--", "o", 2.6),
        ("Zero-Shot (1280)", "zero-shot", 1280, C_GOLD, "-.", "^", 2.5),
        ("Finetuned (640)", "finetune_640", 640, C_BLUE, "-", "s", 3.0),
        ("Finetuned (1280)", "finetune_640", 1280, C_GREEN_EDGE, "-", "D", 2.7),
    ]
    ys_store = {}
    for label, regime, sz, color, ls, mk, lw in scaling_series:
        ys = np.array([idx[(m, regime, sz)]["reasonable_mr_pct"] for m in models])
        ys_store[label] = ys
        ax2.plot(params_m, ys, color=color, linestyle=ls, linewidth=lw, marker=mk, markersize=9.2,
                 markerfacecolor=color, markeredgecolor="white", markeredgewidth=1.8, label=label, zorder=5)

    ax2.fill_between(params_m, ys_store["Finetuned (640)"], ys_store["Zero-Shot (640)"], color=C_BLUE, alpha=0.07, zorder=2)

    style_axes(ax2)
    ax2.grid(axis="x", zorder=0, alpha=0.45)
    ax2.set_xlabel("Parameters (M)")
    ax2.set_ylabel("Reasonable Miss Rate (%)")
    ax2.set_xlim(0.0, 28.2)
    ax2.set_xticks([2.6, 9.5, 20.1, 25.4])
    ax2.set_xticklabels(["2.6 (n)", "9.5 (s)", "20.1 (m)", "25.4 (l)"])
    ax2.set_ylim(0, 64)
    ax2.set_yticks(np.arange(0, 61, 10))
    ax2.text(0.028, 0.96, "(b)", transform=ax2.transAxes, fontsize=19, fontweight="bold", va="top", ha="left", color="#111111")
    ax2.legend(loc="upper right", handlelength=2.2, handletextpad=0.5, borderpad=0.45)
    fig.align_xlabels([ax1, ax2])

    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_scale_and_training.{ext}", dpi=300)
    plt.close(fig)
    print("Saved figures to:", out_dir)


if __name__ == "__main__":
    main()
