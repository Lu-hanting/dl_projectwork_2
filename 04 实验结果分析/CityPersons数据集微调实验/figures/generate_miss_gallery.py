# -*- coding: utf-8 -*-
"""
Draw Figure 3: one-row gallery of the five missed-detection types on CityPersons val
(YOLO11s finetune_640, evaluated at 640).

Box data come from plot_data/fig3_miss_cases.json; only the five original images
from CityPersons (leftImg8bit/val) are needed.

Usage:
    python "04 实验结果分析/CityPersons数据集微调实验/figures/generate_miss_gallery.py" --citypersons-root /path/to/CityPersons
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

C_GT = "#DC2626"    # red solid: missed ground truth
C_CAND = "#F59E0B"  # amber dashed: shifted / low-confidence / NMS-suppressed prediction
C_KEPT = "#16A34A"  # green solid: detected pedestrian (conf >= 0.25)


def draw_box(ax, box, ox, oy, color, ls="-", lw=2.5, z=5, alpha=1.0, halo=True):
    x1, y1, x2, y2 = box[:4]
    if halo:
        ax.add_patch(patches.Rectangle((x1 - ox, y1 - oy), x2 - x1, y2 - y1, linewidth=lw + 1.0,
                                       edgecolor="#000000", linestyle=ls, facecolor="none",
                                       alpha=0.32 * alpha, zorder=z - 1))
    ax.add_patch(patches.Rectangle((x1 - ox, y1 - oy), x2 - x1, y2 - y1, linewidth=lw,
                                   edgecolor=color, linestyle=ls, facecolor="none", alpha=alpha, zorder=z))


def same_box(a, b, tol=1.5):
    return b is not None and all(abs(a[i] - b[i]) <= tol for i in range(4))


def crop_square(im, focus, pad, min_side=220.0):
    W, H = im.size
    xs = [b[0] for b in focus] + [b[2] for b in focus]
    ys = [b[1] for b in focus] + [b[3] for b in focus]
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    side = min(max(span * pad, min_side), W * 0.92, H * 0.92)
    ox = max(0.0, min(W - side, cx - side / 2.0))
    oy = max(0.0, min(H - side, cy - side / 2.0))
    return im.crop((ox, oy, ox + side, oy + side)), ox, oy, side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--citypersons-root", required=True, help="folder containing leftImg8bit/val")
    ap.add_argument("--font-dir", default=None, help="optional folder with times*.ttf")
    args = ap.parse_args()

    if args.font_dir:
        for ttf in sorted(Path(args.font_dir).glob("times*.ttf")):
            fm.fontManager.addfont(str(ttf))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    here = Path(__file__).resolve().parent
    data = json.loads((here / "plot_data" / "fig3_miss_cases.json").read_text(encoding="utf-8"))
    thr = data["conf_threshold"]
    root = Path(args.citypersons_root)

    fig, axes = plt.subplots(1, 5, figsize=(16.8, 4.75))
    fig.subplots_adjust(left=0.012, right=0.988, top=0.805, bottom=0.140, wspace=0.055)

    for ax, p in zip(axes, data["panels"]):
        im = Image.open(root / p["image"]).convert("RGB")
        crop, ox, oy, side = crop_square(im, p["focus"], p["pad"])
        ax.imshow(crop)

        # All model detections (conf >= thr) inside the crop, thin green
        for d in p["detections"]:
            if d[4] < thr or d[2] <= ox or d[0] >= ox + side or d[3] <= oy or d[1] >= oy + side:
                continue
            if same_box(d, p["focal_kept"]) or same_box(d, p["cand"]):
                continue
            draw_box(ax, d, ox, oy, C_KEPT, lw=1.65, z=3, alpha=0.85, halo=False)

        # Boxes that explain the miss, drawn on top
        if p["focal_kept"] is not None:
            draw_box(ax, p["focal_kept"], ox, oy, C_KEPT, lw=2.8, z=6)
        if p["cand"] is not None:
            draw_box(ax, p["cand"], ox, oy, C_CAND, ls="--", lw=2.6, z=7)
        draw_box(ax, p["gt"], ox, oy, C_GT, lw=2.6, z=8)

        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(1.0)
        pill = dict(facecolor="#FFFFFF", edgecolor="#D0D5DD", alpha=0.93, linewidth=0.8)
        ax.text(0.035, 0.96, p["tag"], transform=ax.transAxes, fontsize=21, fontweight="bold",
                color="#111111", va="top", ha="left", zorder=10,
                bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.18", **pill))
        ax.text(0.965, 0.04, p["pill"], transform=ax.transAxes, fontsize=15.5, fontweight="bold",
                color="#111111", va="bottom", ha="right", zorder=10,
                bbox=dict(boxstyle="round,pad=0.24,rounding_size=0.18", **pill))
        ax.set_xlabel(p["caption"], fontsize=19, labelpad=10, color="#111111")

    handles = [
        patches.Patch(facecolor="none", edgecolor=C_GT, linewidth=2.6, label="Missed Ground Truth"),
        patches.Patch(facecolor="none", edgecolor=C_CAND, linewidth=2.6, linestyle="--",
                      label="Shifted / Low-Conf. / NMS-Suppressed Pred."),
        patches.Patch(facecolor="none", edgecolor=C_KEPT, linewidth=2.6, label=f"Detected Pedestrian (conf ≥ {thr})"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=3, fontsize=18.5,
               frameon=True, facecolor="#FFFFFF", edgecolor="#D8DCE3", framealpha=0.96, handlelength=1.85,
               handleheight=0.85, columnspacing=1.7, borderpad=0.50)

    for ext in ("png", "pdf"):
        fig.savefig(here / f"fig3_miss_cases_gallery.{ext}", dpi=300)
    plt.close(fig)
    print(f"saved {here / 'fig3_miss_cases_gallery.png'} (+ .pdf)")


if __name__ == "__main__":
    main()
