# -*- coding: utf-8 -*-
"""
环境自检：驱动 / CUDA / 设备 / 数据 / 权重 / 路径。

用法:
    python scripts/check_env.py
    python scripts/check_env.py --ascii-root E:/ped_yolo
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def ok(msg): print(f"  [OK]   {msg}")
def warn(msg): print(f"  [WARN] {msg}")
def err(msg): print(f"  [FAIL] {msg}")


def section(t): print(f"\n{'=' * 66}\n{t}\n{'=' * 66}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--ascii-root", default="E:/ped_yolo")
    ap.add_argument("--model", default="weights/yolo11s.pt")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    ascii_root = Path(args.ascii_root)
    problems = []

    # ---------------- python / packages ----------------
    section("1. Python 与依赖")
    print(f"  python      : {sys.version.split()[0]}  ({sys.executable})")
    try:
        import torch, ultralytics
        print(f"  torch       : {torch.__version__}")
        print(f"  ultralytics : {ultralytics.__version__}")
        print(f"  torch CUDA  : {torch.version.cuda}   cudnn={torch.backends.cudnn.version()}")
    except Exception as e:
        err(f"导入失败: {e}")
        problems.append("packages")
        print()
        return

    # ---------------- driver ----------------
    section("2. NVIDIA 驱动（无显卡时 nvidia-smi 报权限错误属正常）")
    smi = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
    print(f"  nvidia-smi  : {'存在' if smi.exists() else '不存在'}  ({smi})")
    for dll in ("nvml.dll", "nvcuda.dll", "nvapi64.dll"):
        p = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / dll
        print(f"  {dll:<12}: {'存在' if p.exists() else '不存在'}")
    if smi.exists():
        try:
            r = subprocess.run([str(smi), "-L"], capture_output=True, text=True, timeout=25)
            out = (r.stdout or r.stderr or "").strip()
            if "GPU 0" in out or "GeForce" in out:
                ok("已检测到 GPU：")
                for line in out.splitlines():
                    print("         " + line)
            else:
                warn("nvidia-smi 未列出 GPU —— 驱动在，但显卡当前未接入（外接显卡属正常）")
        except Exception as e:
            warn(f"nvidia-smi 调用异常: {e}")

    # ---------------- device ----------------
    section("3. 计算设备")
    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        n = torch.cuda.device_count()
        ok(f"CUDA 可用，设备数 {n}")
        for i in range(n):
            prop = torch.cuda.get_device_properties(i)
            print(f"         [{i}] {prop.name}  {prop.total_memory/1024**3:.1f} GB  sm_{prop.major}{prop.minor}")
        print(f"  建议 device = '0'")
        device = "0"
    else:
        warn("CUDA 不可用 —— 当前将使用 CPU 训练")
        print("         若外接 RTX 3070 已接入仍为 False，请确认：")
        print("         1) 显卡已通电并被设备管理器识别为 NVIDIA 显示适配器")
        print("         2) 驱动版本 >= 525（本机 torch 为 cu126 构建，需驱动支持 CUDA 12.x）")
        print(f"  建议 device = 'cpu'（torch 线程数 {torch.get_num_threads()}）")
        device = "cpu"

    # ---------------- path (non-ASCII trap) ----------------
    section("4. 路径检查（Windows cv2 中文路径陷阱）")
    print(f"  项目真实路径 : {root}")
    print(f"  ASCII 联接   : {ascii_root}  {'可访问' if ascii_root.exists() else '不可访问'}")
    if any(ord(c) > 127 for c in str(root)):
        warn("项目路径含非 ASCII 字符 —— 训练必须走 ASCII 联接路径，否则 cv2.imread 返回 None")
        if not ascii_root.exists():
            err("ASCII 联接不存在，请创建：")
            print(f'         New-Item -ItemType Junction -Path "{ascii_root}" -Target "{root}"')
            problems.append("ascii-link")
        else:
            ok("ASCII 联接可用")
    else:
        ok("项目路径为纯 ASCII，无此问题")

    # 实测 cv2 能否读图
    try:
        import cv2
        img_dir = ascii_root / "data" / "processed" / "images"
        sample = next(iter(sorted(img_dir.glob("*.png"))), None)
        if sample is not None:
            im = cv2.imread(sample.as_posix())
            if im is None:
                err(f"cv2.imread 读取失败: {sample}")
                problems.append("cv2-read")
            else:
                ok(f"cv2 读图正常 {sample.name} -> {im.shape}")
    except Exception as e:
        warn(f"cv2 检查跳过: {e}")

    # ---------------- dataset ----------------
    section("5. 数据集")
    proc = root / "data" / "processed"
    stats_file = proc / "stats.json"
    if stats_file.exists():
        st = json.loads(stats_file.read_text(encoding="utf-8"))
        print(f"  图像 {st['num_images']} 幅 / 实例 {st['num_instances']} 个")
        print(f"  每图人数 {st['persons_per_image']}  均值 {st['mean_persons_per_image']}")
        print(f"  框高(px) min={st['box_height']['min']:.0f} p50={st['box_height']['p50']} "
              f"max={st['box_height']['max']:.0f}")
        print(f"  COCO 分箱 {st['coco_scale_bins']}")
        print(f"  落在[180,390] {st['official_claim_check']['frac_within_180_390']*100:.1f}%")
        ok("stats.json 存在")
    else:
        err("stats.json 缺失，请先运行 src/data/prepare.py")
        problems.append("stats")

    n_img = len(list((proc / "images").glob("*.png"))) if (proc / "images").exists() else 0
    n_lbl = len(list((proc / "labels").glob("*.txt"))) if (proc / "labels").exists() else 0
    print(f"  images={n_img}  labels={n_lbl}")
    if n_img == 0 or n_img != n_lbl:
        err("图像与标签数量不一致或为空")
        problems.append("dataset")
    else:
        ok("图像与标签一一对应")

    yamls = sorted(proc.glob("fold*.yaml"))
    if yamls:
        ok(f"折配置 {len(yamls)} 个: {[y.name for y in yamls]}")
        try:
            from ultralytics.data.utils import check_det_dataset
            d = check_det_dataset(yamls[0].as_posix())
            ok(f"check_det_dataset 通过: names={d['names']}")
        except Exception as e:
            err(f"check_det_dataset 失败: {e}")
            problems.append("yaml")
    else:
        warn("未找到 fold*.yaml，请运行 scripts/make_fold_yaml.py")

    # ---------------- weights ----------------
    section("6. 权重")
    w = root / args.model
    if w.exists():
        try:
            from ultralytics import YOLO
            m = YOLO(w.as_posix())
            n = sum(p.numel() for p in m.model.parameters())
            ok(f"{w.name}  {w.stat().st_size/1024**2:.1f} MB  {n/1e6:.2f}M 参数  task={m.task}")
        except Exception as e:
            err(f"权重加载失败: {e}")
            problems.append("weights")
    else:
        err(f"权重缺失: {w}")
        problems.append("weights")

    # ---------------- summary ----------------
    section("结论")
    print(f"  推荐 device: {device}")
    if problems:
        print(f"  存在 {len(problems)} 项待处理: {problems}")
    else:
        ok("全部检查通过，可开始训练")
    print()


if __name__ == "__main__":
    main()
