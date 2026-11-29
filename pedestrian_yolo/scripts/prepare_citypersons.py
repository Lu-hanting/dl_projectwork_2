# -*- coding: utf-8 -*-
"""
CityPersons 数据准备：解析官方标注 -> 统一 GT + YOLO 标签 + 图像列表 + 统计。

用法:
    # 最省事：官方仓库自带的 val_gt.json（COCO 风格，仅 val，约 900 KB）
    python scripts/prepare_citypersons.py --ann <CityPersons>/evaluation/val_gt.json \
        --img-root E:/cityscapes/leftImg8bit --split val

    # gtBboxCityPersons（每图一个 JSON，含 train）
    python scripts/prepare_citypersons.py --ann E:/citypersons/gtBboxCityPersons/val \
        --img-root E:/cityscapes/leftImg8bit --split val --labels

标注来源三选一（自动识别）:
    (a) evaluation/val_gt.json        COCO 风格，官方仓库自带，仅 val  ← 推荐先用
    (b) gtBbox_cityPersons_trainval.zip  每图一个 JSON（cityscapes packageID=28，2.2 MB）
    (c) gtFine_trainvaltest.zip       仅有可见区域多边形，可见比靠交叠估计（精度下降）

图像来源:
    Cityscapes leftImg8bit（约 11 GB，需注册）。
    只做评价也至少要 val 的 500 张；训练才需要 train 的 2 975 张。

⚠️ 路径必须 ASCII，否则 cv2.imread 返回 None（与 Penn-Fudan 同样的坑）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.citypersons import (  # noqa: E402
    SUBSETS, load_annotations, parse_record, resolve_image_path,
    save_prepared, subset_mask,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="标注：json 文件或目录")
    ap.add_argument("--img-root", required=True, help="leftImg8bit 根目录（其下为 train/val/test）")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--out", default="data/citypersons/processed")
    ap.add_argument("--labels", action="store_true", help="同时生成 YOLO 训练标签")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张（调试用）")
    ap.add_argument("--no-check-images", action="store_true",
                    help="不校验图像是否存在（只做标注统计时用）")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    img_root = Path(args.img_root)

    print("=" * 74)
    print("  CityPersons 数据准备（协议对齐官方 eval_MR_multisetup.py）")
    print("=" * 74)
    print(f"  标注   : {args.ann}")
    print(f"  图像根 : {img_root}")
    print(f"  划分   : {args.split}")
    print("=" * 74)

    records = load_annotations(args.ann)
    if args.limit:
        records = records[: args.limit]
    print(f"[1/4] 读入 {len(records)} 条标注记录")

    # ---------------- 解析 ----------------
    parsed, missing_img, bad = [], [], 0
    for rec in records:
        try:
            p = parse_record(rec)
        except Exception as e:
            bad += 1
            if bad <= 3:
                print(f"  ! 跳过异常记录: {e}")
            continue
        if not args.no_check_images:
            img_path = resolve_image_path(p["image_id"], img_root, args.split)
            if not img_path.exists():
                missing_img.append(p["image_id"])
                continue
            p["image_path"] = img_path.as_posix()
        parsed.append(p)

    if bad:
        print(f"      异常记录 {bad} 条（已跳过）")
    if missing_img:
        print(f"  ⚠ 找不到图像的记录 {len(missing_img)} 条，例如: {missing_img[:3]}")
        print(f"     检查 --img-root 是否指向 leftImg8bit 本身（其下应有 {args.split}/）")
        print(f"     或加 --no-check-images 只做标注统计")
    if not parsed:
        sys.exit("\n没有可用记录，请检查 --ann 与 --img-root")

    src = parsed[0].get("source", "citypersons")
    n_est = sum(p.get("n_vis_estimated", 0) for p in parsed)
    n_gt_all = sum(len(p["gt"]) for p in parsed)
    if n_est == 0:
        vis_msg = "官方定义（bboxVis）"
    else:
        vis_msg = (f"⚠ {n_est}/{n_gt_all} 个 GT 缺可见信息，用交叠估计"
                   if n_est < n_gt_all else "⚠ 全部由交叠估计（精度下降）")
    print(f"      来源: {src}   可见比: {vis_msg}")
    if args.no_check_images:
        print("      （已跳过图像校验）")
    else:
        print(f"      成功配对 {len(parsed)} 张图")

    # ---------------- 写出 GT ----------------
    gt_path = save_prepared(out / f"gt_{args.split}.json", parsed)
    print(f"[2/4] GT 写出: {gt_path}")

    # ---------------- 统计 ----------------
    n_gt = sum(len(p["gt"]) for p in parsed)
    n_ig = sum(len(p["ignore"]) for p in parsed)
    heights = np.array([m["height"] for p in parsed for m in p["gt_meta"]], dtype=float)
    vis = np.array([m["vis_ratio"] for p in parsed for m in p["gt_meta"]], dtype=float)

    print(f"[3/4] 统计")
    print(f"      有效行人 GT : {n_gt}    ignore 区域 : {n_ig}")
    print(f"      每图人数    : {n_gt/len(parsed):.2f}")
    if heights.size:
        print(f"      框高 (px)   : min={heights.min():.0f} p25={np.percentile(heights,25):.0f} "
              f"p50={np.percentile(heights,50):.0f} p75={np.percentile(heights,75):.0f} "
              f"max={heights.max():.0f}")
        print(f"      可见比      : p50={np.percentile(vis,50):.2f} "
              f"p10={np.percentile(vis,10):.2f}  <0.65 占 {(vis<0.65).mean()*100:.1f}%")

    print(f"\n      官方四子集规模（对齐 eval_MR_multisetup.py）:")
    print(f"      {'子集':<26}{'GT数':>8}{'每图':>8}{'占比':>8}")
    subset_counts = {}
    for name, spec in SUBSETS.items():
        c = 0
        for p in parsed:
            if len(p["gt"]):
                c += int(subset_mask(p["gt_meta"], name).sum())
        subset_counts[name] = c
        rng = (f"h[{spec['min_h']:.0f},{spec['max_h'] if np.isfinite(spec['max_h']) else 'inf'})"
               f" vis[{spec['min_vis']:.2f},{spec['max_vis'] if np.isfinite(spec['max_vis']) else 'inf'})")
        print(f"      {name:<26}{c:>8}{c/len(parsed):>8.2f}"
              f"{(c/n_gt*100 if n_gt else 0):>7.1f}%   {rng}")

    # ---------------- YOLO 标签（可选）----------------
    if args.labels:
        lbl_dir = out / f"labels_{args.split}"
        lbl_dir.mkdir(parents=True, exist_ok=True)
        lst_dir = out / "lists"
        lst_dir.mkdir(parents=True, exist_ok=True)
        lines_out, n_empty = [], 0
        for p in parsed:
            W, H = p["width"], p["height"]
            lines = []
            for b in p["gt"]:
                x1, y1, x2, y2 = b
                cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                if bw > 0 and bh > 0:
                    lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            if not lines:
                n_empty += 1
            (lbl_dir / f"{p['image_id']}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            if p.get("image_path"):
                lines_out.append(p["image_path"])
        if lines_out:
            (lst_dir / f"{args.split}.txt").write_text("\n".join(lines_out) + "\n", encoding="utf-8")
        print(f"\n[4/4] YOLO 标签: {lbl_dir}（{len(parsed)} 个，无目标 {n_empty} 个）")
        print("      ⚠ ignore 区域无法写入标准 YOLO 标签，训练时会被当作背景。")
        print("        这是 YOLO 在 CityPersons 上的已知精度损失来源，论文中应说明。")
    else:
        print(f"\n[4/4] 未生成 YOLO 标签（加 --labels 生成；仅做评价不需要）")

    summary = {
        "split": args.split, "source": src,
        "n_vis_estimated": n_est,
        "n_images": len(parsed), "n_gt": n_gt, "n_ignore": n_ig,
        "persons_per_image": round(n_gt / len(parsed), 3),
        "subsets": subset_counts,
        "height": {"min": float(heights.min()), "p50": float(np.percentile(heights, 50)),
                   "max": float(heights.max())} if heights.size else None,
        "vis_ratio": {"p10": float(np.percentile(vis, 10)),
                      "p50": float(np.percentile(vis, 50))} if vis.size else None,
        "missing_images": len(missing_img),
    }
    (out / f"summary_{args.split}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "=" * 74)
    print(f"  摘要: {out / f'summary_{args.split}.json'}")
    print(f"  下一步: python scripts/pilot_citypersons.py --gt {gt_path.as_posix()} "
          f"--img-root {img_root.as_posix()} --split {args.split}")
    print("=" * 74)


if __name__ == "__main__":
    main()
