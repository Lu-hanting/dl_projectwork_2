# -*- coding: utf-8 -*-
"""
Penn-Fudan 数据准备：解析 PASCAL 标注 -> YOLO 格式，生成 5 折划分，并输出统计。

用法:
    python src/data/prepare.py --root . --folds 5 --seed 42

输出:
    data/processed/images/*.png
    data/processed/labels/*.txt        (YOLO: cls cx cy w h, 归一化)
    data/processed/splits/fold{k}_{train,val,test}.txt
    data/processed/stats.json
    data/processed/pennfudan.yaml      (Ultralytics 数据集配置)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

BBOX_RE = re.compile(
    r"Bounding box for object\s+(\d+).*?\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)"
)
SIZE_RE = re.compile(r"Image size \(X x Y x C\)\s*:\s*(\d+)\s*x\s*(\d+)")


def parse_annotation(txt_path: Path):
    """解析 PASCAL 风格标注，返回 (width, height, [ (x1,y1,x2,y2), ... ])。"""
    text = txt_path.read_text(encoding="utf-8", errors="ignore")
    m = SIZE_RE.search(text)
    if not m:
        raise ValueError(f"未找到图像尺寸: {txt_path}")
    img_w, img_h = int(m.group(1)), int(m.group(2))
    boxes = []
    for mm in BBOX_RE.finditer(text):
        _, x1, y1, x2, y2 = mm.groups()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return img_w, img_h, boxes


def mask_boxes(mask_path: Path):
    """从实例掩码还原外接框，用于与标注交叉校验。"""
    arr = np.array(Image.open(mask_path))
    boxes = []
    for inst in np.unique(arr):
        if inst == 0:
            continue
        ys, xs = np.where(arr == inst)
        if xs.size == 0:
            continue
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return boxes


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def make_folds(n_items: int, items_by_stratum, k: int, seed: int):
    """按"每图人数"分层，做确定性的 k 折划分（图像级，禁止跨折）。"""
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for _, ids in sorted(items_by_stratum.items()):
        ids = list(ids)
        rng.shuffle(ids)
        # 把该层样本尽量均分到各折
        for i, item in enumerate(ids):
            folds[i % k].append(item)
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="项目根目录")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.15, help="从训练折中再切验证集的比例")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    raw = root / "data" / "raw" / "PennFudanPed"
    out = root / "data" / "processed"
    img_out, lbl_out, split_out = out / "images", out / "labels", out / "splits"
    for p in (img_out, lbl_out, split_out):
        p.mkdir(parents=True, exist_ok=True)

    ann_dir, mask_dir, png_dir = raw / "Annotation", raw / "PedMasks", raw / "PNGImages"
    stems = sorted(p.stem for p in png_dir.glob("*.png"))
    print(f"[1/5] 发现 {len(stems)} 幅图像")

    records, mismatches, box_heights, box_widths, per_image = [], [], [], [], {}
    for stem in stems:
        ann = ann_dir / f"{stem}.txt"
        if not ann.exists():
            print(f"  ! 缺标注: {stem}")
            continue
        w, h, boxes = parse_annotation(ann)
        mboxes = mask_boxes(mask_dir / f"{stem}_mask.png") if (mask_dir / f"{stem}_mask.png").exists() else []

        # 交叉校验：每个标注框应在掩码框中找到 IoU>0.9 的对应
        for b in boxes:
            best = max((iou(b, mb) for mb in mboxes), default=0.0)
            if best < 0.9:
                mismatches.append({"stem": stem, "box": b, "best_iou": round(best, 4)})

        records.append({"stem": stem, "width": w, "height": h, "boxes": boxes})
        per_image[stem] = len(boxes)
        for (x1, y1, x2, y2) in boxes:
            box_heights.append(y2 - y1)
            box_widths.append(x2 - x1)

    print(f"[2/5] 解析完成：{len(records)} 图 / {sum(per_image.values())} 个实例")
    print(f"      掩码-标注不一致框数: {len(mismatches)}")

    # ---------------- 标注层级（原始 / 补标）----------------
    added_set = set()
    added_file = raw / "added-object-list.txt"
    if added_file.exists():
        for line in added_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                added_set.add((parts[0], int(parts[1])))

    for rec in records:
        # 标注文件中的 pedestrian 序号从 1 开始，与 boxes 顺序一致
        rec["tiers"] = [
            "added" if (f"{rec['stem']}.png", i + 1) in added_set else "original"
            for i in range(len(rec["boxes"]))
        ]
    n_added = sum(t == "added" for r in records for t in r["tiers"])
    print(f"      标注层级: 原始 {sum(len(r['boxes']) for r in records) - n_added} / 补标 {n_added}")

    # ---------------- 写出 YOLO 格式 ----------------
    for rec in records:
        stem, w, h = rec["stem"], rec["width"], rec["height"]
        shutil.copy2(png_dir / f"{stem}.png", img_out / f"{stem}.png")
        lines = []
        for (x1, y1, x2, y2) in rec["boxes"]:
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (lbl_out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"[3/5] YOLO 标签写出至 {lbl_out}")

    # ---------------- 写出 GT（像素坐标 + 标注层级）----------------
    gt_json = {
        rec["stem"]: {
            "width": rec["width"], "height": rec["height"],
            "boxes": [[int(v) for v in b] for b in rec["boxes"]],
            "tiers": rec["tiers"],
        }
        for rec in records
    }
    (out / "gt.json").write_text(
        json.dumps(gt_json, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"      GT 与标注层级: {out / 'gt.json'}")

    # ---------------- 统计 ----------------
    bh = np.array(box_heights, dtype=float)
    bw = np.array(box_widths, dtype=float)
    area = bh * bw
    sqrt_area = np.sqrt(area)
    ar = bw / np.maximum(bh, 1e-9)

    def pct(a, q):
        return float(np.percentile(a, q))

    counts = Counter(per_image.values())
    stats = {
        "num_images": len(records),
        "num_instances": int(bh.size),
        "persons_per_image": dict(sorted(counts.items())),
        "mean_persons_per_image": round(float(np.mean(list(per_image.values()))), 3),
        "box_height": {
            "min": float(bh.min()), "max": float(bh.max()),
            "mean": round(float(bh.mean()), 2),
            "p05": round(pct(bh, 5), 1), "p25": round(pct(bh, 25), 1),
            "p50": round(pct(bh, 50), 1), "p75": round(pct(bh, 75), 1),
            "p95": round(pct(bh, 95), 1),
        },
        "box_width": {"min": float(bw.min()), "max": float(bw.max()), "mean": round(float(bw.mean()), 2)},
        "sqrt_area": {
            "min": round(float(sqrt_area.min()), 1), "max": round(float(sqrt_area.max()), 1),
            "p25": round(pct(sqrt_area, 25), 1), "p50": round(pct(sqrt_area, 50), 1),
            "p75": round(pct(sqrt_area, 75), 1),
        },
        "aspect_ratio_w_over_h": {"mean": round(float(ar.mean()), 3), "p50": round(pct(ar, 50), 3)},
        # COCO 绝对分箱：small<32^2, medium<96^2, large>=96^2
        "coco_scale_bins": {
            "small_area_lt_32sq": int((area < 32 ** 2).sum()),
            "medium_32sq_to_96sq": int(((area >= 32 ** 2) & (area < 96 ** 2)).sum()),
            "large_area_ge_96sq": int((area >= 96 ** 2).sum()),
        },
        "official_claim_check": {
            "claimed_height_range": [180, 390],
            "frac_within_180_390": round(float(((bh >= 180) & (bh <= 390)).mean()), 4),
            "frac_below_180": round(float((bh < 180).mean()), 4),
            "frac_above_390": round(float((bh > 390).mean()), 4),
        },
        "mask_vs_annotation_mismatch": len(mismatches),
        "image_sizes": {
            "min": [min(r["width"] for r in records), min(r["height"] for r in records)],
            "max": [max(r["width"] for r in records), max(r["height"] for r in records)],
        },
        "mismatch_examples": mismatches[:10],
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/5] 统计写入 {out / 'stats.json'}")

    # ---------------- 分层 k 折划分 ----------------
    by_stratum = defaultdict(list)
    for stem, n in per_image.items():
        by_stratum[min(n, 4)].append(stem)
    folds = make_folds(len(per_image), by_stratum, args.folds, args.seed)

    all_ids = sorted(per_image)
    rng = random.Random(args.seed)
    for k, test_ids in enumerate(folds, 1):
        test_set = set(test_ids)
        pool = [s for s in all_ids if s not in test_set]
        rng.shuffle(pool)
        n_val = max(1, int(round(len(pool) * args.val_ratio)))
        val_ids, train_ids = pool[:n_val], pool[n_val:]
        for name, ids in (("train", train_ids), ("val", val_ids), ("test", sorted(test_set))):
            (split_out / f"fold{k}_{name}.txt").write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8")
        print(f"      fold{k}: train={len(train_ids)} val={len(val_ids)} test={len(test_set)}")
    print(f"[5/5] 划分写出至 {split_out}")

    # Ultralytics 配置（默认指向 fold1，便于先跑通）
    yaml_text = f"""# Penn-Fudan for Ultralytics YOLO
# 注意: train/val 由 scripts/make_fold_yaml.py 按折生成
path: {out.as_posix()}
train: images
val: images
names:
  0: person
"""
    (out / "pennfudan.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"      数据集配置: {out / 'pennfudan.yaml'}")

    # 控制台摘要
    print("\n" + "=" * 62)
    print("数据集统计摘要")
    print("=" * 62)
    print(f"图像数          : {stats['num_images']}")
    print(f"实例数          : {stats['num_instances']}")
    print(f"每图人数分布    : {stats['persons_per_image']}  (均值 {stats['mean_persons_per_image']})")
    print(f"框高 (px)       : min={stats['box_height']['min']:.0f} "
          f"p50={stats['box_height']['p50']} max={stats['box_height']['max']:.0f}")
    print(f"框高 p05~p95    : {stats['box_height']['p05']} ~ {stats['box_height']['p95']}")
    print(f"sqrt(area)      : {stats['sqrt_area']['min']} ~ {stats['sqrt_area']['max']} "
          f"(p50={stats['sqrt_area']['p50']})")
    print(f"COCO 分箱       : {stats['coco_scale_bins']}")
    print(f"落在[180,390]   : {stats['official_claim_check']['frac_within_180_390']*100:.1f}%")
    print(f"低于180px       : {stats['official_claim_check']['frac_below_180']*100:.1f}%")
    print(f"高于390px       : {stats['official_claim_check']['frac_above_390']*100:.1f}%")
    print("=" * 62)


if __name__ == "__main__":
    main()
