# -*- coding: utf-8 -*-
"""
检测框匹配：IoU 计算与贪心一对一匹配。

设计要点
--------
1. 匹配采用 COCO 口径：按置信度降序遍历检测框，每个检测框在**全部** GT 中找
   IoU 最大的一个；若 IoU >= 阈值且该 GT 尚未被更高分的检测框占用，记为 TP，
   否则记为 FP（重复检测）。
2. 同时返回"未匹配 GT 列表"，供漏检分型（T1-T4）使用。
3. 纯 numpy 实现，不依赖 torch，便于单测与快速迭代。

坐标约定：所有框为 (x1, y1, x2, y2) 的绝对像素坐标。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

EPS = 1e-12


def as_boxes(x) -> np.ndarray:
    """统一转成 (N,4) float64 数组。"""
    if x is None:
        return np.zeros((0, 4), dtype=np.float64)
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    return arr.reshape(-1, 4)


def box_area(boxes: np.ndarray) -> np.ndarray:
    """(N,4) -> (N,) 面积。"""
    boxes = as_boxes(boxes)
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    w = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return w * h


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """计算两组框的 IoU 矩阵，返回 (len(a), len(b))。"""
    a = as_boxes(a)
    b = as_boxes(b)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    area_a = box_area(a)[:, None]
    area_b = box_area(b)[None, :]

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]

    union = area_a + area_b - inter
    return inter / np.maximum(union, EPS)


def ignore_mask(
    det_boxes: np.ndarray,
    ignore_boxes: Optional[np.ndarray],
    iou_thr: float = 0.5,
    exclude: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    判定哪些检测框落进了 **ignore 区域**（既不记 TP 也不记 FP）。

    CityPersons / Caltech 协议要求：命中 ignore 区域（人群、骑行者、坐姿者、
    海报雕像等假人、以及不属于当前评测子集的行人）的检测框必须被**丢弃**，
    而不是计为误检。否则子集评测的精度会被系统性低估。

    参数:
        det_boxes    (M,4) 检测框
        ignore_boxes (I,4) ignore 区域；None 或空表示该图无 ignore
        iou_thr      与 ignore 区域判定的 IoU 阈值（通常与 GT 匹配阈值一致）
        exclude      (M,) bool，为 True 的框不参与判定（通常是已匹配为 TP 的框）

    返回:
        (M,) bool，True 表示该检测框应被忽略
    """
    det_boxes = as_boxes(det_boxes)
    n = det_boxes.shape[0]
    mask = np.zeros(n, dtype=bool)
    if n == 0 or ignore_boxes is None:
        return mask
    ig = as_boxes(ignore_boxes)
    if ig.shape[0] == 0:
        return mask
    mask = box_iou(det_boxes, ig).max(axis=1) >= iou_thr
    if exclude is not None:
        mask &= ~np.asarray(exclude, dtype=bool)
    return mask


def match_image(
    gt_boxes: np.ndarray,
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    iou_thr: float = 0.5,
    ignore_boxes: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    单图贪心一对一匹配（COCO 口径），可选 ignore 区域支持。

    返回 dict:
        det_tp        (M,)   bool，检测框是否为 TP
        det_gt_idx    (M,)   int，每个检测框匹配到的 GT 索引，-1 表示未匹配
        det_best_iou  (M,)   float，每个检测框与最佳 GT 的 IoU
        gt_matched    (K,)   bool，每个 GT 是否被匹配
        gt_best_iou   (K,)   float，每个 GT 与最佳检测框的 IoU
        gt_best_det   (K,)   int，每个 GT 的最佳检测框索引，-1 表示无检测框
        det_ignore    (M,)   bool，检测框命中 ignore 区域（非 TP，但不计 FP）

    匹配优先级：**先匹配 GT，未匹配上再看是否落进 ignore**。
    因此一个既覆盖 GT 又覆盖 ignore 区域的框仍会被记为 TP（GT 优先），
    这与 COCO / CityPersons 官方评测一致。
    """
    gt_boxes = as_boxes(gt_boxes)
    det_boxes = as_boxes(det_boxes)
    det_scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)

    n_gt, n_det = gt_boxes.shape[0], det_boxes.shape[0]
    if n_det != det_scores.shape[0]:
        raise ValueError(f"检测框数 {n_det} 与分数数 {det_scores.shape[0]} 不一致")

    det_tp = np.zeros(n_det, dtype=bool)
    det_gt_idx = np.full(n_det, -1, dtype=np.int64)
    det_best_iou = np.zeros(n_det, dtype=np.float64)
    gt_matched = np.zeros(n_gt, dtype=bool)
    gt_best_iou = np.zeros(n_gt, dtype=np.float64)
    gt_best_det = np.full(n_gt, -1, dtype=np.int64)

    if n_gt == 0 or n_det == 0:
        det_ignore = ignore_mask(det_boxes, ignore_boxes, iou_thr)
        return {
            "det_tp": det_tp, "det_gt_idx": det_gt_idx, "det_best_iou": det_best_iou,
            "gt_matched": gt_matched, "gt_best_iou": gt_best_iou, "gt_best_det": gt_best_det,
            "det_ignore": det_ignore,
        }

    ious = box_iou(det_boxes, gt_boxes)          # (M, K)

    # GT 侧视角：与每个 GT 最接近的检测框（不受匹配顺序影响）
    gt_best_det = ious.argmax(axis=0).astype(np.int64)
    gt_best_iou = ious.max(axis=0)

    # 按分数降序贪心匹配
    order = np.argsort(-det_scores, kind="stable")
    for di in order:
        row = ious[di]
        gi = int(row.argmax())
        best = float(row[gi])
        det_best_iou[di] = best
        if best >= iou_thr and not gt_matched[gi]:
            gt_matched[gi] = True
            det_tp[di] = True
            det_gt_idx[di] = gi
        else:
            # 记录"最近 GT"，即使被判为 FP（重复检测时用于分型）
            det_gt_idx[di] = gi if best >= iou_thr else -1

    # 未匹配上 GT 的框，再看是否落进 ignore 区域
    det_ignore = ignore_mask(det_boxes, ignore_boxes, iou_thr, exclude=det_tp)

    return {
        "det_tp": det_tp, "det_gt_idx": det_gt_idx, "det_best_iou": det_best_iou,
        "gt_matched": gt_matched, "gt_best_iou": gt_best_iou, "gt_best_det": gt_best_det,
        "det_ignore": det_ignore,
    }


def match_dataset(
    gt_by_image: Dict[str, Dict],
    det_by_image: Dict[str, Dict],
    iou_thr: float = 0.5,
) -> Dict[str, Dict]:
    """
    对整个数据集做匹配。

    gt_by_image[img_id]  : {"boxes": (K,4), 可选 "ignore_boxes": (I,4)}
    det_by_image[img_id] : {"boxes": (M,4), "scores": (M,)}

    返回 img_id -> match_image 的结果。图像集合取两者并集（缺失侧视为空）。
    """
    out: Dict[str, Dict] = {}
    for img_id in sorted(set(gt_by_image) | set(det_by_image)):
        g = gt_by_image.get(img_id, {})
        d = det_by_image.get(img_id, {})
        out[img_id] = match_image(
            g.get("boxes", np.zeros((0, 4))),
            d.get("boxes", np.zeros((0, 4))),
            d.get("scores", np.zeros((0,))),
            iou_thr=iou_thr,
            ignore_boxes=g.get("ignore_boxes"),
        )
    return out


def global_counts(matches: Dict[str, Dict]) -> Dict[str, int]:
    """汇总 TP / FP / FN 与 GT 总数（命中 ignore 的检测框不计入 n_det）。"""
    tp = sum(int(m["det_tp"].sum()) for m in matches.values())
    n_ignore = sum(int(m["det_ignore"].sum()) for m in matches.values() if "det_ignore" in m)
    n_det = sum(int(m["det_tp"].size) for m in matches.values()) - n_ignore
    n_gt = sum(int(m["gt_matched"].size) for m in matches.values())
    fp = n_det - tp
    fn = n_gt - tp
    return {"tp": tp, "fp": fp, "fn": fn, "n_det": n_det, "n_gt": n_gt, "n_ignore": n_ignore}
