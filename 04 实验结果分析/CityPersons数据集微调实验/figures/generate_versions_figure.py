# -*- coding: utf-8 -*-
"""
Draw Figure 4 (5-generation YOLO comparison: YOLOv8s / YOLOv10s / YOLO11s / YOLO12s / YOLO26s)
directly from plot_data/yolo_5versions_plot_data.json.

Usage:
    python "04 实验结果分析/CityPersons数据集微调实验/figures/generate_versions_figure.py"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

C_BLUE = "#377EB8"
C_RED = "#B23648"
C_GREEN = "#5A7F4C"
C_GOLD = "#B5A34F"
C_SLATE = "#64748B"


def lighten(hex_color: str, amount: float = 0.45) -> tuple:
    rgb = np.array(mcolors.to_rgb(hex_color))
    return tuple(rgb + (1.0 - rgb) * amount)


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, zorder=0, alpha=0.85)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-dir", default=None, help="optional folder containing times*.ttf")
    args = ap.parse_args()

    if args.font_dir:
        for ttf in sorted(Path(args.font_dir).glob("times*.ttf")):
            fm.fontManager.addfont(str(ttf))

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
        "axes.labelpad": 7,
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
        "legend.fontsize": 14,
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

    here = Path(__file__).resolve().parent
    data = json.loads((here / "plot_data" / "yolo_5versions_plot_data.json").read_text(encoding="utf-8"))
    order = ["yolov8s", "yolov10s", "yolo11s", "yolo12s", "yolo26s"]
    idx_ft640 = {r["model"]: r for r in data["summary"] if r["regime"] == "finetune_640" and int(r["eval_imgsz"]) == 640}

    models = [idx_ft640[m]["label"] for m in order]
    fps = [idx_ft640[m]["fps_b16"] for m in order]
    gflops = [idx_ft640[m]["flops_640"] for m in order]
    reas_mr = [idx_ft640[m]["reasonable_mr_pct"] for m in order]
    small_mr = [idx_ft640[m]["small_mr_pct"] for m in order]
    colors = [C_SLATE, C_GOLD, C_BLUE, C_RED, C_GREEN]
    markers = ["o", "^", "*", "s", "v"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fig.subplots_adjust(left=0.068, right=0.932, top=0.94, bottom=0.145, wspace=0.26)

    # Panel (a): Efficiency vs Miss Rate Pareto Scatter
    style_axes(ax1, grid_axis="both")
    ax1.plot([980, fps[2]], [reas_mr[2], reas_mr[2]], color=C_BLUE, ls=":", lw=1.3, alpha=0.65, zorder=2)
    ax1.plot([fps[2], fps[2]], [13.65, reas_mr[2]], color=C_BLUE, ls=":", lw=1.3, alpha=0.65, zorder=2)
    ax1.plot(fps, reas_mr, color="#CBD5E1", ls="--", lw=1.4, zorder=2)

    for m, x, y, fl, c, mk in zip(models, fps, reas_mr, gflops, colors, markers):
        if m == "YOLO11s":
            ax1.scatter([x], [y], s=760, facecolor=lighten(C_BLUE, 0.78), edgecolor="none", alpha=0.85, zorder=4)
            ax1.scatter([x], [y], s=440, facecolor=C_BLUE, edgecolor="#FFFFFF", lw=1.8, marker="*", zorder=6)
        else:
            sz = 155 + (fl - 21.0) * 14.0
            ax1.scatter([x], [y], s=sz, facecolor=lighten(c, 0.42), edgecolor=c, lw=2.2, marker=mk, zorder=5)

    offsets = {
        "YOLOv8s":  (0, 18, "center"),
        "YOLOv10s": (0, -21, "center"),
        "YOLO11s":  (-18, 22, "right"),
        "YOLO12s":  (14, 10, "left"),
        "YOLO26s":  (-4, -21, "center"),
    }
    for m, x, y, fl in zip(models, fps, reas_mr, gflops):
        dx, dy, ha = offsets[m]
        is_sel = m == "YOLO11s"
        ax1.annotate(
            f"{m} ({fl:.1f}G)", xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=15.5 if is_sel else 14.5,
            fontweight="bold" if is_sel else "normal",
            color=C_RED if is_sel else "#222222", ha=ha, va="center", zorder=8,
        )

    ax1.annotate("", xy=(1250, 13.86), xytext=(1055, 14.12), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.7), zorder=7)
    ax1.text(1155, 14.15, "Faster & Lower MR", fontsize=12.5, fontweight="bold", color="#475569", ha="center", va="bottom", zorder=7)
    ax1.set_xlim(980, 1785)
    ax1.set_ylim(13.65, 16.65)
    ax1.set_xlabel("Inference Throughput @640 (img/s, batch=16)")
    ax1.set_ylabel("Reasonable Miss Rate (%)")
    ax1.text(0.03, 0.96, "(a)", transform=ax1.transAxes, fontsize=20, fontweight="bold", color="#111111", va="top", ha="left")

    # Panel (b): Twin-Y Point-Line across 5 YOLO Generations
    x_idx = np.arange(len(models))
    style_axes(ax2, grid_axis="y")
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_RED)
    ax2.spines["left"].set_color(C_BLUE)
    ax2.axvspan(2 - 0.34, 2 + 0.34, color=lighten(C_BLUE, 0.86), zorder=1)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["right"].set_color(C_RED)
    ax2_r.spines["right"].set_linewidth(1.3)

    l1, = ax2.plot(
        x_idx, reas_mr, color=C_BLUE, lw=2.8, ls="-",
        marker="s", markersize=9.5, markerfacecolor=C_BLUE, markeredgecolor="#FFFFFF", markeredgewidth=1.8, zorder=5,
    )
    l2, = ax2_r.plot(
        x_idx, small_mr, color=C_RED, lw=2.8, ls="--",
        marker="o", markersize=9.5, markerfacecolor=C_RED, markeredgecolor="#FFFFFF", markeredgewidth=1.8, zorder=6,
    )
    ax2.set_ylim(13.4, 18.6)
    ax2_r.set_ylim(26.5, 45.5)

    for i, (r, s) in enumerate(zip(reas_mr, small_mr)):
        ax2.annotate(f"{r:.1f}%", (i, r), xytext=(0, -17), textcoords="offset points", ha="center", va="center",
                     fontsize=13, fontweight="bold" if i == 2 else "normal", color=C_BLUE, zorder=8)
        ax2_r.annotate(f"{s:.1f}%", (i, s), xytext=(0, 14), textcoords="offset points", ha="center", va="center",
                       fontsize=13, fontweight="bold" if i == 2 else "normal", color=C_RED, zorder=8)

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(["v8s", "v10s", "11s", "12s", "26s"], fontsize=15)
    ax2.get_xticklabels()[2].set_fontweight("bold")
    ax2.get_xticklabels()[2].set_color(C_BLUE)
    ax2.set_xlim(-0.45, 4.45)
    ax2.set_xlabel("YOLO Generation (s-Scale, Fine-Tuned @640)")
    ax2.set_ylabel("Reasonable Miss Rate (%)", color=C_BLUE)
    ax2_r.set_ylabel("Small Miss Rate (%)", color=C_RED, labelpad=8)
    ax2.tick_params(axis="y", colors=C_BLUE)
    ax2_r.tick_params(axis="y", colors=C_RED)
    ax2.legend([l1, l2], ["Reasonable MR (Left)", "Small MR (Right)"], loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=13.5)
    ax2.text(0.03, 0.96, "(b)", transform=ax2.transAxes, fontsize=20, fontweight="bold", color="#111111", va="top", ha="left")

    for ext in ("png", "pdf"):
        fig.savefig(here / f"fig4_yolo_versions_comparison.{ext}", dpi=300)
    plt.close(fig)
    print(f"Saved {here / 'fig4_yolo_versions_comparison.png'} (+ .pdf)")


if __name__ == "__main__":
    main()
