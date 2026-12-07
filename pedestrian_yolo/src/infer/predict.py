# -*- coding: utf-8 -*-
"""
推理封装：一次前向，同时产出 **NMS 前** 与 **NMS 后** 两套结果。

为什么要两套
------------
漏检分型 T4（NMS 抑制型）要求判断"某框在 NMS 前存在、NMS 后消失"。
做法：对同一批原始预测跑两次 NMS——
    post: iou=0.7（常规）
    pre : iou=1.0（IoU 不可能 >1，故不抑制任何框）
两者之差即被 NMS 删掉的框。

注意 max_det 必须放大，否则 pre 结果会被 300 的上限截断，
导致 T4 统计失真。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

MAX_DET_FULL = 100_000


def pick_device(pref: str = "auto") -> str:
    import torch
    if pref != "auto":
        return pref
    return "0" if torch.cuda.is_available() else "cpu"


def _as_xyxy(r) -> Dict[str, np.ndarray]:
    """把单张图的 ultralytics Result 转成 numpy 数组。"""
    boxes = getattr(r, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "classes": np.zeros(0, dtype=int)}
    xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float64)
    conf = boxes.conf.detach().cpu().numpy().astype(np.float64)
    cls = boxes.cls.detach().cpu().numpy().astype(int)
    return {"boxes": xyxy, "scores": conf, "classes": cls}


def run_inference(
    model_path: str | Path,
    image_paths: Sequence[str | Path],
    imgsz: int = 640,
    conf: float = 0.01,
    iou_post: float = 0.7,
    iou_pre: float = 1.0,
    device: str = "auto",
    batch: int = 8,
    capture_pre: bool = True,
    person_only: bool = True,
    verbose: bool = False,
) -> Dict:
    """
    对一批图像推理，返回可直接缓存的 dict。

    返回:
        {"meta": {...}, "images": {stem: {"path","width","height","post":{...},"pre":{...}}}}
    """
    from ultralytics import YOLO

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"权重不存在: {model_path}")

    image_paths = [Path(p) for p in image_paths]
    if not image_paths:
        raise ValueError("图像列表为空")

    device = pick_device(device)
    if device == "cpu":
        import torch
        torch.set_num_threads(min(8, torch.get_num_threads() or 8))

    model = YOLO(model_path.as_posix())
    classes = [0] if person_only else None

    common = dict(
        imgsz=imgsz, conf=conf, device=device, batch=batch,
        verbose=verbose, max_det=MAX_DET_FULL, classes=classes,
    )

    path_strs = list(map(str, image_paths))
    bs = max(int(batch), 1)
    images: Dict[str, Dict] = {}

    t0 = time.time()
    for start in range(0, len(path_strs), bs):
        chunk_paths = image_paths[start : start + bs]
        chunk_strs = path_strs[start : start + bs]
        res_post = model.predict(chunk_strs, iou=iou_post, **common)
        for p_img, r in zip(chunk_paths, res_post):
            h, w = r.orig_shape[:2]
            images[p_img.stem] = {
                "path": str(p_img),
                "width": int(w), "height": int(h),
                "post": _as_xyxy(r),
            }
    t_post = time.time() - t0

    t_pre = 0.0
    if capture_pre:
        t1 = time.time()
        for start in range(0, len(path_strs), bs):
            chunk_paths = image_paths[start : start + bs]
            chunk_strs = path_strs[start : start + bs]
            res_pre = model.predict(chunk_strs, iou=iou_pre, **common)
            for p_img, r in zip(chunk_paths, res_pre):
                images[p_img.stem]["pre"] = _as_xyxy(r)
        t_pre = time.time() - t1

    n_post = sum(len(v["post"]["boxes"]) for v in images.values())
    # 未采集 pre 时用 None（而非 -1）：调用方据此判断"pre 是否可用"，
    # 混用哨兵值会让 n_suppressed 的计算与打印出现 NoneType 运算错误。
    n_pre = sum(len(v["pre"]["boxes"]) for v in images.values()) if capture_pre else None

    meta = {
        "model": model_path.name,
        "imgsz": imgsz, "conf": conf,
        "iou_post": iou_post, "iou_pre": iou_pre,
        "device": device, "batch": batch,
        "person_only": person_only,
        "n_images": len(images),
        "n_dets_post": n_post,
        "n_dets_pre": n_pre,
        "n_suppressed": (n_pre - n_post) if capture_pre else None,
        "seconds_post": round(t_post, 2),
        "seconds_pre": round(t_pre, 2),
        "ms_per_image_post": round(t_post / max(len(images), 1) * 1000, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return {"meta": meta, "images": images}
