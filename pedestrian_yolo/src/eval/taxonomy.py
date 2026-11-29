# -*- coding: utf-8 -*-
"""
漏检分型（T1–T4）判定。

对应提纲 4.3 节的四类定义，另加一个必须单列的第 5 类。

定义（对每个在工作阈值 τ 下未被匹配的真值框 g）
------------------------------------------------
设 D_low 为低阈值候选集（NMS 后，conf ≥ cand_thr，默认 0.01），
u(g) = max_{d∈D_low} IoU(g, d) 为该 GT 在候选集中的最佳定位质量。

    T1 完全漏检      u(g) < 0.1          网络根本没在该处响应
    T2 定位偏差      0.1 ≤ u(g) < 0.5     有响应但框不准
    T3 置信度不足    u(g) ≥ 0.5 且最佳候选 score < τ     找对了但不敢报
    T4 NMS 抑制      u(g) ≥ 0.5、score ≥ τ，但该框 NMS 前存在、NMS 后消失
    T5 匹配歧义      u(g) ≥ 0.5、score ≥ τ，且 NMS 后也存在，
                     但该框被贪心匹配分给了**另一个** GT

为什么必须有 T5
---------------
贪心一对一匹配是"一个框只能给一个 GT"。在拥挤场景（CityPersons 每图约 6.5 人、
CrowdHuman 约 22.6 人）中，两个相邻行人的框高度重叠，一个高分框常常同时覆盖两人，
于是只能判给其中一人，另一人被记为漏检。

**这不是模型失败，而是"用矩形框表示遮挡关系"的固有局限**（见数据集说明 6.2 节）。
把它混进 T1–T4 会系统性高估漏检率、并让归因结论失真。因此单列为 T5，
并在报告中明确"T5 不计入模型漏检"。

统计口径
--------
- 各类之和 = τ 下的漏检总数（FN）
- 报告时同时给出占比与绝对数；样本数 < 10 的类别应标注"探索性"
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .matching import as_boxes, box_iou, match_dataset

CATEGORIES = [
    "T1_complete_miss",
    "T2_localization",
    "T3_low_confidence",
    "T4_nms_suppressed",
    "T5_match_ambiguity",
]

CATEGORY_CN = {
    "T1_complete_miss": "T1 完全漏检",
    "T2_localization": "T2 定位偏差",
    "T3_low_confidence": "T3 置信度不足",
    "T4_nms_suppressed": "T4 NMS 抑制",
    "T5_match_ambiguity": "T5 匹配歧义（非模型漏检）",
}

#: 分型阈值（与 configs/base.yaml 的 error_taxonomy 保持一致）
T1_IOU = 0.1
T2_IOU = 0.5


def classify_image(
    gt_boxes: np.ndarray,
    det_pre: Dict[str, np.ndarray],
    det_post: Dict[str, np.ndarray],
    iou_thr: float = 0.5,
    tau: float = 0.25,
    cand_thr: float = 0.01,
) -> List[Dict]:
    """
    对单张图的所有 GT 做分型。

    参数:
        gt_boxes  (K,4) 真值框
        det_pre   低阈值候选集（NMS 前/不抑制）：{"boxes","scores"}
        det_post  常规 NMS 后结果：{"boxes","scores"}
        iou_thr   GT 匹配阈值（0.5）
        tau       工作阈值（0.25）
        cand_thr  候选集阈值（0.01）

    返回: 每个 GT 一条记录 {gt_idx, category, best_iou, best_score, matched}
    """
    gt_boxes = as_boxes(gt_boxes)
    K = gt_boxes.shape[0]
    if K == 0:
        return []

    # 工作阈值下的匹配结果
    post_b = as_boxes(det_post.get("boxes"))
    post_s = np.asarray(det_post.get("scores", np.zeros(0)), dtype=np.float64).reshape(-1)
    keep_post = post_s >= tau
    post_b, post_s = post_b[keep_post], post_s[keep_post]

    matches = match_dataset(
        {"img": {"boxes": gt_boxes}},
        {"img": {"boxes": post_b, "scores": post_s}},
        iou_thr=iou_thr,
    )["img"]
    gt_matched = matches["gt_matched"]

    # 候选集（低阈值）
    pre_b = as_boxes(det_pre.get("boxes"))
    pre_s = np.asarray(det_pre.get("scores", np.zeros(0)), dtype=np.float64).reshape(-1)
    keep_c = pre_s >= cand_thr
    pre_b, pre_s = pre_b[keep_c], pre_s[keep_c]

    ious_cand = box_iou(gt_boxes, pre_b) if pre_b.shape[0] else np.zeros((K, 0))
    ious_post = box_iou(gt_boxes, post_b) if post_b.shape[0] else np.zeros((K, 0))

    out: List[Dict] = []
    for k in range(K):
        if gt_matched[k]:
            out.append({"gt_idx": k, "category": None, "matched": True,
                        "best_iou": float(ious_cand[k].max()) if ious_cand.shape[1] else 0.0,
                        "best_score": float("nan")})
            continue

        if ious_cand.shape[1] == 0:
            out.append({"gt_idx": k, "category": "T1_complete_miss", "matched": False,
                        "best_iou": 0.0, "best_score": 0.0})
            continue

        bi = int(ious_cand[k].argmax())
        u = float(ious_cand[k, bi])
        s = float(pre_s[bi])

        if u < T1_IOU:
            cat = "T1_complete_miss"
        elif u < T2_IOU:
            cat = "T2_localization"
        elif s < tau:
            cat = "T3_low_confidence"
        else:
            # 候选集里有高分且定位达标的框，但工作阈值下仍未匹配该 GT
            post_hit = bool(ious_post.shape[1] and ious_post[k].max() >= iou_thr)
            cat = "T5_match_ambiguity" if post_hit else "T4_nms_suppressed"

        out.append({"gt_idx": k, "category": cat, "matched": False,
                    "best_iou": u, "best_score": s})
    return out


def classify_dataset(
    gt_by_image: Dict[str, Dict],
    pre_by_image: Dict[str, Dict],
    post_by_image: Dict[str, Dict],
    iou_thr: float = 0.5,
    tau: float = 0.25,
    cand_thr: float = 0.01,
) -> Dict:
    """
    对整个数据集分型，返回统计汇总。

    返回:
        {
          "n_gt": int, "n_matched": int, "n_miss": int,
          "counts": {category: int},
          "ratios": {category: float},        # 占漏检总数的比例
          "per_image": {img_id: [records]},
          "by_category": {category: [{img,gt_idx,best_iou,best_score}, ...]},
        }
    """
    per_image: Dict[str, List[Dict]] = {}
    n_gt = n_matched = 0

    for img_id in sorted(gt_by_image):
        g = gt_by_image[img_id]
        recs = classify_image(
            g.get("boxes", np.zeros((0, 4))),
            pre_by_image.get(img_id, {"boxes": np.zeros((0, 4)), "scores": np.zeros(0)}),
            post_by_image.get(img_id, {"boxes": np.zeros((0, 4)), "scores": np.zeros(0)}),
            iou_thr=iou_thr, tau=tau, cand_thr=cand_thr,
        )
        per_image[img_id] = recs
        n_gt += len(recs)
        n_matched += sum(1 for r in recs if r["matched"])

    counts = {c: 0 for c in CATEGORIES}
    by_category: Dict[str, List[Dict]] = {c: [] for c in CATEGORIES}
    for img_id, recs in per_image.items():
        for r in recs:
            if r["category"]:
                counts[r["category"]] += 1
                by_category[r["category"]].append({"img": img_id, **r})

    n_miss = sum(counts.values())
    ratios = {c: (counts[c] / n_miss if n_miss else 0.0) for c in CATEGORIES}
    return {
        "n_gt": n_gt, "n_matched": n_matched, "n_miss": n_miss,
        "miss_rate": (n_miss / n_gt) if n_gt else 0.0,
        "counts": counts, "ratios": ratios,
        "per_image": per_image, "by_category": by_category,
    }


def format_table(result: Dict) -> str:
    """把分型结果格式化为可直接贴进论文的文本表。"""
    lines = []
    n_gt, n_miss = result["n_gt"], result["n_miss"]
    lines.append(f"GT {n_gt} 个，漏检 {n_miss} 个（漏检率 {result['miss_rate']*100:.1f}%）")
    lines.append(f"{'类型':<26}{'数量':>6}{'占漏检':>9}{'占GT':>8}")
    lines.append("-" * 50)
    for c in CATEGORIES:
        n = result["counts"][c]
        pct = result["ratios"][c] * 100
        pct_gt = (n / n_gt * 100) if n_gt else 0.0
        flag = "  ⚠样本少" if 0 < n < 10 else ""
        lines.append(f"{CATEGORY_CN[c]:<26}{n:>6}{pct:>8.1f}%{pct_gt:>7.1f}%{flag}")
    lines.append("-" * 50)
    t5 = result["counts"]["T5_match_ambiguity"]
    if t5:
        lines.append(f"注：T5 共 {t5} 个，属匹配歧义而非模型漏检；"
                     f"剔除后模型漏检为 {n_miss - t5} 个"
                     f"（{(n_miss - t5)/n_gt*100:.1f}%）。")
    return "\n".join(lines)
