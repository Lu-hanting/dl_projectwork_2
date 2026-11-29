# -*- coding: utf-8 -*-
"""
检测指标：AP / P / R / F1 / MR-FPPI。

口径说明
--------
- AP 采用 COCO 的 **101 点插值**（recall 阈值 linspace(0,1,101)）。
- 匹配为贪心一对一（见 matching.py）。
- MR-FPPI：miss rate vs False Positives Per Image，行人检测经典口径；
  对数平均漏检率（log-average miss rate, MR^-2）在 [1e-2, 1e0] 上取 9 个
  对数等距点求 MR 平均。
- 所有指标对"空 GT / 空检测"有明确定义，不返回 NaN。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .matching import as_boxes, match_dataset, match_image

EPS = 1e-12


# ------------------------------------------------------------------ AP 核心
def _pr_curve(
    tp_flags: np.ndarray, n_gt: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    由按分数降序排列的 TP 标记，计算用于绘图的 precision / recall 曲线。

    注意：返回的数组首元素为 (recall=0, precision=0) 哨兵，仅供绘图；
    计算 AP 请用 average_precision（它按 recall 阈值插值，不依赖该哨兵）。
    """
    tp_flags = np.asarray(tp_flags, dtype=np.float64).reshape(-1)
    if tp_flags.size == 0 or n_gt == 0:
        return np.zeros(1), np.zeros(1)

    ctp = np.cumsum(tp_flags)
    cfp = np.cumsum(1.0 - tp_flags)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, EPS)

    mrec = np.concatenate(([0.0], recall))
    mpre = np.concatenate(([0.0], precision))
    # 单调化（precision 包络）
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    return mpre, mrec


def average_precision(
    tp_flags: np.ndarray, n_gt: int, method: str = "coco101"
) -> float:
    """
    由降序 TP 标记计算 AP。

    实现要点：不使用 precision 前置哨兵（那会让 recall=0 处恒得 1.0，
    凭空抬高 1/101 ≈ 0.0099），而是在单调化的 precision 包络上按 recall
    阈值做 searchsorted 插值。

    method:
        "coco101"       COCO 官方 101 点插值（默认，与 pycocotools 一致）
        "voc_all"       VOC 全点插值
        "ultralytics"   复刻 ultralytics.utils.metrics.compute_ap，
                        用于与训练日志中的 mAP 对齐

    ⚠️ 与 Ultralytics 的已知差异
    ----------------------------
    Ultralytics 在 mrec 末尾追加 [recall[-1], 1.0]、mpre 追加 [0, 0]，使
    recall=1.0 处的插值精度被拉为 0，再用梯形积分。结果是**完美检测也只
    得 0.995 而非 1.0**，整体系统性偏低约 0.005。
    本项目默认按 COCO 定义实现（完美检测 = 1.0），与官方评测口径一致；
    若需与 Ultralytics 训练日志对比，请显式传 method="ultralytics"。
    """
    if n_gt == 0:
        return 0.0
    tp_flags = np.asarray(tp_flags, dtype=np.float64).reshape(-1)
    if tp_flags.size == 0:
        return 0.0

    ctp = np.cumsum(tp_flags)
    cfp = np.cumsum(1.0 - tp_flags)
    rec = ctp / max(n_gt, 1)
    prec = ctp / np.maximum(ctp + cfp, EPS)

    if method == "ultralytics":
        mrec = np.concatenate(([0.0], rec, [rec[-1] if rec.size else 1.0], [1.0]))
        mpre_u = np.concatenate(([1.0], prec, [0.0], [0.0]))
        mpre_u = np.flip(np.maximum.accumulate(np.flip(mpre_u)))
        x = np.linspace(0.0, 1.0, 101)
        trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        return float(trapz(np.interp(x, mrec, mpre_u), x))

    # precision 包络（从右往左取累计最大，保证单调不增）
    mpre = np.maximum.accumulate(prec[::-1])[::-1].copy()

    if method == "coco101":
        r_thr = np.linspace(0.0, 1.0, 101)
    elif method == "voc_all":
        r_thr = np.unique(rec)
    else:
        raise ValueError(f"未知 AP 方法: {method}")

    # rec 单调不减，可直接 searchsorted
    idx = np.searchsorted(rec, r_thr, side="left")
    in_range = idx < mpre.size
    vals = np.where(in_range, mpre[np.minimum(idx, mpre.size - 1)], 0.0)
    return float(vals.mean())


def _flatten_sorted(
    gt_by_image: Dict[str, Dict],
    det_by_image: Dict[str, Dict],
    iou_thr: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    返回 (tp_flags, scores, n_gt)，按分数降序排列，供 AP 计算。

    命中 ignore 区域的检测框被**完全剔除**（既不参与排序，也不计 FP），
    这是 COCO / CityPersons 的标准做法；无 ignore 时行为与旧版一致。
    """
    matches = match_dataset(gt_by_image, det_by_image, iou_thr=iou_thr)
    tps, scs = [], []
    n_gt = 0
    for img_id, m in matches.items():
        n_gt += int(m["gt_matched"].size)
        det = det_by_image.get(img_id, {})
        scores = np.asarray(det.get("scores", np.zeros(0)), dtype=np.float64).reshape(-1)
        if m["det_tp"].size:
            keep = ~m.get("det_ignore", np.zeros(m["det_tp"].size, dtype=bool))
            if keep.any():
                tps.append(m["det_tp"][keep])
                scs.append(scores[keep])
    if not tps:
        return np.zeros(0), np.zeros(0), n_gt
    tp_flags = np.concatenate(tps)
    scores = np.concatenate(scs)
    order = np.argsort(-scores, kind="stable")
    return tp_flags[order], scores[order], n_gt


def compute_ap(
    gt_by_image: Dict[str, Dict],
    det_by_image: Dict[str, Dict],
    iou_thr: float = 0.5,
    method: str = "coco101",
) -> float:
    """单一 IoU 阈值下的 AP。"""
    tp_flags, _, n_gt = _flatten_sorted(gt_by_image, det_by_image, iou_thr)
    return average_precision(tp_flags, n_gt, method=method)


def compute_ap_range(
    gt_by_image: Dict[str, Dict],
    det_by_image: Dict[str, Dict],
    thresholds: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """
    AP50 / AP75 / AP50-95 等。

    注意：每个阈值都需重新匹配，故成本约为单阈值的 len(thresholds) 倍。
    """
    if thresholds is None:
        thresholds = np.arange(0.5, 1.0, 0.05).tolist()
    aps = [compute_ap(gt_by_image, det_by_image, iou_thr=float(t), method="coco101")
           for t in thresholds]
    out = {"AP50": float(aps[0]) if thresholds[0] == 0.5 else float("nan"),
           "AP50_95": float(np.mean(aps))}
    if 0.75 in [round(t, 2) for t in thresholds]:
        idx = [round(t, 2) for t in thresholds].index(0.75)
        out["AP75"] = float(aps[idx])
    return out


# ------------------------------------------------------------------ P / R / F1
def compute_prf(
    gt_by_image: Dict[str, Dict],
    det_by_image: Dict[str, Dict],
    iou_thr: float = 0.5,
    conf_thr: float = 0.25,
) -> Dict[str, float]:
    """
    在给定置信度阈值下统计 P / R / F1。

    检测框先按 conf_thr 过滤，再匹配。
    """
    det_filt = {}
    for img_id, d in det_by_image.items():
        boxes = as_boxes(d.get("boxes"))
        scores = np.asarray(d.get("scores", np.zeros(0)), dtype=np.float64).reshape(-1)
        keep = scores >= conf_thr
        det_filt[img_id] = {"boxes": boxes[keep], "scores": scores[keep]}

    matches = match_dataset(gt_by_image, det_filt, iou_thr=iou_thr)
    tp = sum(int(m["det_tp"].sum()) for m in matches.values())
    n_ignore = sum(int(m["det_ignore"].sum()) for m in matches.values() if "det_ignore" in m)
    # 命中 ignore 的框不计入检测总数，故也不计 FP
    n_det = sum(int(m["det_tp"].size) for m in matches.values()) - n_ignore
    n_gt = sum(int(m["gt_matched"].size) for m in matches.values())
    fp, fn = n_det - tp, n_gt - tp

    precision = tp / max(tp + fp, EPS) if (tp + fp) else 0.0
    recall = tp / max(n_gt, EPS) if n_gt else 0.0
    f1 = (2 * precision * recall / max(precision + recall, EPS)) if (precision + recall) else 0.0
    return {
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "tp": tp, "fp": fp, "fn": fn, "n_gt": n_gt, "n_det": n_det, "n_ignore": n_ignore,
        "miss_rate": float(fn / n_gt) if n_gt else 0.0,
        "fp_per_image": float(fp / max(len(matches), 1)),
    }


# ------------------------------------------------------------------ MR-FPPI
FPPI_REF = np.logspace(np.log10(1e-2), np.log10(1e0), 9)   # 行人检测惯例 9 点


def mr_fppi_curve(
    gt_by_image: Dict[str, Dict],
    det_by_image: Dict[str, Dict],
    iou_thr: float = 0.5,
) -> Dict[str, np.ndarray | float]:
    """
    计算 MR-FPPI 曲线与对数平均漏检率。

    返回:
        fppi        (P,)  每图误检数
        miss_rate   (P,)  对应漏检率
        log_avg_mr  标量  对数平均漏检率（MR^-2），越小越好
        mr_at_fppi  与 FPPI_REF 对应的漏检率（用于插值/对照）
    """
    matches = match_dataset(gt_by_image, det_by_image, iou_thr=iou_thr)

    n_gt = sum(int(m["gt_matched"].size) for m in matches.values())
    n_img = len(matches)
    if n_gt == 0 or n_img == 0:
        return {"fppi": np.zeros(1), "miss_rate": np.ones(1),
                "log_avg_mr": 1.0, "mr_at_fppi": np.ones_like(FPPI_REF)}

    # 全局按分数降序排列（MR-FPPI 依赖工作点顺序）
    # 命中 ignore 区域的框被剔除，不计入 FPPI 的分子
    tp_list, sc_list = [], []
    for img_id, m in matches.items():
        det = det_by_image.get(img_id, {})
        scores = np.asarray(det.get("scores", np.zeros(0)), dtype=np.float64).reshape(-1)
        if m["det_tp"].size:
            keep = ~m.get("det_ignore", np.zeros(m["det_tp"].size, dtype=bool))
            if keep.any():
                tp_list.append(m["det_tp"][keep].astype(np.float64))
                sc_list.append(scores[keep])
    if not tp_list:
        return {"fppi": np.zeros(1), "miss_rate": np.ones(1),
                "log_avg_mr": 1.0, "mr_at_fppi": np.ones_like(FPPI_REF)}

    tp = np.concatenate(tp_list)
    scores = np.concatenate(sc_list)
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1.0 - tp)
    recall = cum_tp / n_gt
    miss = 1.0 - recall
    fppi = cum_fp / n_img

    # 每个 FPPI 水平取**最小**漏检率（即该工作点下最优的 MR）
    # 注意：不能直接用 np.unique 取首点——FPPI 全为 0 时会错误保留最差工作点
    uniq_f, inv = np.unique(fppi, return_inverse=True)
    uniq_m = np.full(uniq_f.size, np.inf, dtype=np.float64)
    np.minimum.at(uniq_m, inv, miss)

    # 随 FPPI 增大，可达的最小 MR 单调不增
    uniq_m = np.minimum.accumulate(uniq_m)

    mr_at = np.interp(FPPI_REF, uniq_f, uniq_m, left=uniq_m[0], right=uniq_m[-1])
    log_avg = float(np.mean(mr_at))
    return {"fppi": fppi, "miss_rate": miss, "log_avg_mr": log_avg, "mr_at_fppi": mr_at}


# ------------------------------------------------------------------ 一站式
def evaluate(
    gt_by_image: Dict[str, Dict],
    det_by_image: Dict[str, Dict],
    conf_thr: float = 0.25,
    iou_thr: float = 0.5,
    compute_ap_range_flag: bool = True,
) -> Dict[str, float]:
    """汇总一次完整评价。"""
    out = compute_prf(gt_by_image, det_by_image, iou_thr=iou_thr, conf_thr=conf_thr)
    out["AP50"] = compute_ap(gt_by_image, det_by_image, iou_thr=0.5)
    if compute_ap_range_flag:
        out.update({k: v for k, v in
                    compute_ap_range(gt_by_image, det_by_image).items()
                    if k not in out})
    mr = mr_fppi_curve(gt_by_image, det_by_image, iou_thr=iou_thr)
    out["log_avg_mr"] = float(mr["log_avg_mr"])
    return out
