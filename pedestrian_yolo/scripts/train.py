# -*- coding: utf-8 -*-
"""
YOLO11s 行人检测训练入口（GPU/CPU 自适应）。

用法:
    # 自动选设备（有卡用卡，无卡用 CPU）
    python scripts/train.py --fold 1

    # 指定 GPU / CPU
    python scripts/train.py --fold 1 --device 0
    python scripts/train.py --fold 1 --device cpu

    # 冒烟测试（1 epoch，小尺寸，验证流水线）
    python scripts/train.py --fold 1 --smoke
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ASCII_ROOT = Path("E:/ped_yolo")


def pick_device(pref: str) -> str:
    import torch
    if pref != "auto":
        return pref
    return "0" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--data", default=None, help="自定义数据集 yaml（如 citypersons.yaml），传入时优先于 --fold")
    ap.add_argument("--model", default="weights/yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=None, help="默认 640（smoke 模式下默认 320）")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=0, help="0=自动（按显存/内存推断）")
    ap.add_argument("--device", default="auto", help="auto | 0 | cpu")
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--project", default=None, help="输出父目录（默认 runs）")
    ap.add_argument("--name", default=None)
    ap.add_argument("--smoke", action="store_true", help="冒烟测试：1 epoch + 320 尺寸")
    args = ap.parse_args()

    import torch
    root = Path(__file__).resolve().parent.parent
    ascii_root = ASCII_ROOT

    # 路径安全：训练必须走 ASCII 路径
    if any(ord(c) > 127 for c in str(root)):
        if not ascii_root.exists():
            sys.exit(
                f"项目路径含中文，且 ASCII 联接不存在。\n"
                f'请先执行: New-Item -ItemType Junction -Path "{ascii_root}" -Target "{root}"'
            )
        work_root = ascii_root
    else:
        work_root = root

    device = pick_device(args.device)

    # CPU 时把线程数拉满（ultralytics 默认可能只用 1 线程）
    if device == "cpu":
        n_threads = min(os.cpu_count() or 4, 8)
        torch.set_num_threads(n_threads)
        print(f"[info] CPU 模式，torch 线程数设为 {n_threads}")

    if args.data:
        yaml_path = Path(args.data)
        if not yaml_path.is_absolute():
            yaml_path = work_root / yaml_path
        if not yaml_path.exists():
            sys.exit(f"数据集配置不存在: {yaml_path}")
    else:
        yaml_path = work_root / "data" / "processed" / f"fold{args.fold}.yaml"
        if not yaml_path.exists():
            sys.exit(f"折配置不存在: {yaml_path}\n请先运行 scripts/make_fold_yaml.py")

    model_path = work_root / args.model
    if not model_path.exists():
        sys.exit(f"权重不存在: {model_path}")

    # 冒烟测试：仅限制 epochs；imgsz 若显式指定则尊重之
    epochs = 1 if args.smoke else args.epochs
    if args.imgsz is not None:
        imgsz = args.imgsz
    else:
        imgsz = 320 if args.smoke else 640
    tag = yaml_path.stem if args.data else f"fold{args.fold}"
    name = args.name or f"{'smoke' if args.smoke else Path(args.model).stem}_{tag}"
    batch = args.batch
    if batch == 0:
        batch = 4 if device == "cpu" else 16
    workers = args.workers
    if workers == -1:
        workers = 0 if device == "cpu" else 8

    print("=" * 66)
    print(f"  model    : {model_path.name}")
    print(f"  data     : {yaml_path}")
    print(f"  device   : {device}")
    print(f"  imgsz    : {imgsz}   epochs: {epochs}   batch: {batch}   workers: {workers}")
    print(f"  run name : {name}")
    print("=" * 66)

    from ultralytics import YOLO
    model = YOLO(model_path.as_posix())
    model.train(
        data=yaml_path.as_posix(),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        seed=args.seed,
        patience=args.patience,
        project=(Path(args.project) if args.project else (work_root / "runs")).as_posix(),
        name=name,
        exist_ok=True,
        pretrained=True,
        val=True,
        plots=True,
        verbose=True,
        single_cls=True,   # 单类：全部映射为 person
    )
    print(f"\n[done] 结果目录: {work_root / 'runs' / name}")


if __name__ == "__main__":
    main()
