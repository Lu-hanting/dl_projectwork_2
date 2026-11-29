# -*- coding: utf-8 -*-
"""
基于预测缓存做评价（不重新推理）。

用法:
    python scripts/evaluate.py --pred runs/preds/fold1_test_b0_zeroshot.json
    python scripts/evaluate.py --pred ... --tier original
    python scripts/evaluate.py --pred ... --sweep 0.1,0.25,0.5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.gt import (  # noqa: E402
    filter_gt_by_tier, gt_boxes_only, load_gt, load_predictions, load_split,
    preds_to_arrays,
)
from src.eval.metrics import (  # noqa: E402
    compute_ap, compute_ap_range, compute_prf, mr_fppi_curve,
)

ASCII_ROOT = Path("E:/ped_yolo")


def fmt_pct(x):
    return f"{x*100:6.2f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tier", default="all", choices=["all", "original", "added"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--sweep", default="0.10,0.25,0.50")
    ap.add_argument("--side", default="post", choices=["post", "pre"],
                    help="使用 NMS 后（常规）或 NMS 前（不抑制）结果")
    ap.add_argument("--no-ap-range", action="store_true")
    args = ap.parse_args()

    work_root = ASCII_ROOT if (ASCII_ROOT.exists() and any(ord(c) > 127 for c in str(ROOT))) else ROOT

    cache = load_predictions(args.pred)
    stems = load_split(work_root, args.fold, args.split)

    # 防呆：缓存若未采集 pre 侧，--side pre 会静默得到"零检测"，把 T4 结论直接做废。
    # 兼容历史缓存：旧版用 -1 作"未采集"哨兵，新版用 None。
    n_pre_meta = cache["meta"].get("n_dets_pre")
    if args.side == "pre" and (n_pre_meta is None or n_pre_meta <= 0):
        sys.exit(
            f"该缓存未采集 NMS 前结果（n_dets_pre={n_pre_meta}）: {Path(args.pred).name}\n"
            f"请去掉 --side pre，或用不带 --no-pre 的方式重新推理。"
        )

    gt_all = load_gt(work_root)
    gt = filter_gt_by_tier({s: gt_all[s] for s in stems if s in gt_all}, args.tier)

    det = preds_to_arrays(cache["images"], key=args.side)
    det = {k: v for k, v in det.items() if k in gt}

    n_gt = sum(len(v["boxes"]) for v in gt.values())
    n_det = sum(len(v["scores"]) for v in det.values())

    print("=" * 70)
    print(f"  预测缓存 : {Path(args.pred).name}")
    print(f"  划分     : fold{args.fold}_{args.split}  ({len(gt)} 图)")
    print(f"  标注层级 : {args.tier}    GT 实例: {n_gt}    候选框: {n_det}")
    print(f"  NMS 侧   : {args.side}")
    print(f"  设备/耗时: {cache['meta'].get('device')}  "
          f"{cache['meta'].get('ms_per_image_post')} ms/图")
    print("=" * 70)

    # ---------- AP ----------
    ap50 = compute_ap(gt, det, iou_thr=0.5)
    if args.no_ap_range:
        ap5095 = float("nan")
    else:
        ap5095 = compute_ap_range(gt, det)["AP50_95"]

    # ---------- 置信度扫描（T3 敏感性）----------
    sweep = [float(x) for x in args.sweep.split(",")]
    print(f"\n{'conf':>6} {'P':>8} {'R':>8} {'F1':>8} {'漏检率':>8} "
          f"{'TP':>5} {'FP':>5} {'FN':>5}")
    print("-" * 70)
    rows = {}
    for c in sweep:
        r = compute_prf(gt, det, iou_thr=0.5, conf_thr=c)
        rows[c] = r
        print(f"{c:6.2f} {fmt_pct(r['precision'])} {fmt_pct(r['recall'])} "
              f"{fmt_pct(r['f1'])} {fmt_pct(r['miss_rate'])} "
              f"{r['tp']:5d} {r['fp']:5d} {r['fn']:5d}")

    # ---------- 汇总 ----------
    base = rows.get(args.conf) or compute_prf(gt, det, iou_thr=0.5, conf_thr=args.conf)
    mr = mr_fppi_curve(gt, det, iou_thr=0.5)

    print("\n" + "=" * 70)
    print("  主指标")
    print("=" * 70)
    print(f"  AP50            : {ap50:.4f}")
    if not np.isnan(ap5095):
        print(f"  AP50-95         : {ap5095:.4f}")
    print(f"  Precision@{args.conf:<4} : {base['precision']:.4f}")
    print(f"  Recall@{args.conf:<4}    : {base['recall']:.4f}")
    print(f"  F1@{args.conf:<4}        : {base['f1']:.4f}")
    print(f"  漏检率 MR       : {base['miss_rate']:.4f}   (FN={base['fn']}/{base['n_gt']})")
    print(f"  每图误检 FPPI   : {base['fp_per_image']:.2f}")
    print(f"  对数平均漏检率  : {mr['log_avg_mr']:.4f}   (MR^-2，越小越好)")
    print("=" * 70)


if __name__ == "__main__":
    main()
