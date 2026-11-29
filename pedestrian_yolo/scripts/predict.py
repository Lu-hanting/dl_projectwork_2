# -*- coding: utf-8 -*-
"""
推理并缓存预测结果。

用法:
    # B0 零样本（COCO 权重，不微调）在 fold1 测试集上
    python scripts/predict.py --fold 1 --split test --tag b0_zeroshot

    # 指定已微调的权重
    python scripts/predict.py --fold 1 --split test --model runs/train_fold1/weights/best.pt --tag b1

    # 不保存 NMS 前结果（省一半推理时间）
    python scripts/predict.py --fold 1 --split test --tag b0 --no-pre
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.gt import load_split                       # noqa: E402
from src.infer.predict import run_inference              # noqa: E402

ASCII_ROOT = Path("E:/ped_yolo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--model", default="weights/yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.01, help="低阈值，供 T1-T4 候选分析")
    ap.add_argument("--iou-post", type=float, default=0.7)
    ap.add_argument("--iou-pre", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-pre", action="store_true", help="不采集 NMS 前结果")
    ap.add_argument("--tag", default="", help="实验标签，用于缓存命名")
    ap.add_argument("--out", default="", help="缓存输出目录，默认 runs/preds")
    args = ap.parse_args()

    # 训练/推理一律走 ASCII 路径（Windows cv2 中文路径限制）
    work_root = ASCII_ROOT if (ASCII_ROOT.exists() and any(ord(c) > 127 for c in str(ROOT))) else ROOT

    stems = load_split(work_root, args.fold, args.split)
    img_dir = work_root / "data" / "processed" / "images"
    paths = []
    for s in stems:
        p = img_dir / f"{s}.png"
        if not p.exists():
            sys.exit(f"图像缺失: {p}")
        paths.append(p)

    tag = args.tag or Path(args.model).stem
    print("=" * 66)
    print(f"  model  : {args.model}")
    print(f"  split  : fold{args.fold}_{args.split}  ({len(paths)} 张)")
    print(f"  imgsz  : {args.imgsz}   conf: {args.conf}   pre-NMS: {not args.no_pre}")
    print(f"  tag    : {tag}")
    print("=" * 66)

    out = run_inference(
        model_path=(work_root / args.model) if not Path(args.model).is_absolute() else Path(args.model),
        image_paths=paths,
        imgsz=args.imgsz,
        conf=args.conf,
        iou_post=args.iou_post,
        iou_pre=args.iou_pre,
        device=args.device,
        batch=args.batch,
        capture_pre=not args.no_pre,
    )

    out_dir = Path(args.out) if args.out else work_root / "runs" / "preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"fold{args.fold}_{args.split}_{tag}.json"

    from src.data.gt import save_predictions
    save_predictions(dst, out["images"], out["meta"])

    m = out["meta"]
    print(f"\n  图像数        : {m['n_images']}")
    print(f"  NMS 后检测框  : {m['n_dets_post']}")
    if m.get("n_dets_pre") is not None:
        print(f"  NMS 前检测框  : {m['n_dets_pre']}")
        print(f"  被 NMS 抑制   : {m['n_suppressed']}  ({m['n_suppressed']/max(m['n_dets_pre'],1)*100:.1f}%)")
    else:
        print("  NMS 前检测框  : (未采集，--no-pre)")
    print(f"  单图耗时      : {m['ms_per_image_post']} ms  (device={m['device']})")
    print(f"\n  缓存已写入: {dst}")


if __name__ == "__main__":
    main()
