# -*- coding: utf-8 -*-
"""
漏检分型（T1–T5）自检。

每个类别都用**构造的已知答案**验证：给定一组 GT 与预测，
期望被分到哪一个类别。分型一旦错，整章归因结论全部作废。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.taxonomy import (  # noqa: E402
    CATEGORIES, classify_dataset, classify_image, format_table,
)

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


def no_det():
    return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0)}


def det(boxes, scores):
    return {"boxes": np.asarray(boxes, dtype=float).reshape(-1, 4),
            "scores": np.asarray(scores, dtype=float).reshape(-1)}


GT = np.array([[0, 0, 100, 100]], dtype=float)
TAU = 0.25


def cat_of(gt, pre, post, **kw):
    opts = dict(iou_thr=0.5, tau=TAU, cand_thr=0.01)
    opts.update(kw)
    r = classify_image(gt, pre, post, **opts)
    return r[0]["category"] if r else None


print("=" * 66)
print("1. 单类构造验证（每类一个已知答案）")
print("=" * 66)

# --- 已检出：post 中有 IoU>=0.5 且 score>=tau 的框
check("已检出 → category 为 None",
      cat_of(GT, det(GT, [0.9]), det(GT, [0.9])) is None)

# --- T1：候选集中完全没有响应
far = np.array([[900, 900, 1000, 1000]], dtype=float)
check("T1 完全漏检（候选集无响应）",
      cat_of(GT, det(far, [0.9]), det(far, [0.9])) == "T1_complete_miss",
      f"got {cat_of(GT, det(far, [0.9]), det(far, [0.9]))}")

# --- T2：IoU = 0.4，落在 [0.1, 0.5)
box40 = np.array([[0, 0, 100, 40]], dtype=float)   # IoU = 4000/10000 = 0.4
check("T2 定位偏差（IoU=0.4）",
      cat_of(GT, det(box40, [0.9]), det(box40, [0.9])) == "T2_localization",
      f"got {cat_of(GT, det(box40, [0.9]), det(box40, [0.9]))}")

# --- T3：IoU=1.0 但分数 0.1 < tau
check("T3 置信度不足（IoU=1.0, score=0.1<tau）",
      cat_of(GT, det(GT, [0.10]), det(GT, [0.10])) == "T3_low_confidence",
      f"got {cat_of(GT, det(GT, [0.10]), det(GT, [0.10]))}")

# --- T4：pre 中有高分框，post 中消失（模拟被 NMS 抑制）
check("T4 NMS 抑制（pre 有、post 无）",
      cat_of(GT, det(GT, [0.9]), no_det()) == "T4_nms_suppressed",
      f"got {cat_of(GT, det(GT, [0.9]), no_det())}")

# --- T5：两个相邻 GT，一个框同时覆盖，贪心只能给一个
gt2 = np.array([[0, 0, 100, 100], [10, 0, 110, 100]], dtype=float)
box_mid = np.array([[5, 0, 105, 100]], dtype=float)   # 与两个 GT 的 IoU 都 ≈0.905
r = classify_image(gt2, det(box_mid, [0.9]), det(box_mid, [0.9]), iou_thr=0.5, tau=TAU)
check("T5：GT0 已匹配", r[0]["matched"] is True)
check("T5：GT1 被邻居抢走匹配 → T5",
      r[1]["category"] == "T5_match_ambiguity", f"got {r[1]['category']}")

print("\n" + "=" * 66)
print("2. 边界与退化情形")
print("=" * 66)

# IoU 恰好 0.1：应进入 T2（u >= 0.1）
# [0,0,100,h] 与 [0,0,100,100] 的 IoU = h/100，h=10 → 0.1
box10 = np.array([[0, 0, 100, 10]], dtype=float)
c = cat_of(GT, det(box10, [0.9]), det(box10, [0.9]))
check("IoU=0.1 边界 → T2（含下界）", c == "T2_localization", f"got {c}")

# 候选集为空
check("候选集为空 → T1", cat_of(GT, no_det(), no_det()) == "T1_complete_miss")

# 空 GT
check("空 GT 返回空列表",
      classify_image(np.zeros((0, 4)), no_det(), no_det(), 0.5, TAU) == [])

# 分数恰好等于 tau：应算"达到阈值"（>=），故走 T4/T5 分支而非 T3
c = cat_of(GT, det(GT, [0.25]), no_det())
check("score=tau 边界 → 不算 T3（走 T4）", c == "T4_nms_suppressed", f"got {c}")

# cand_thr 过滤：候选分数低于 cand_thr 时不应被看到
c = cat_of(GT, det(GT, [0.005]), no_det(), cand_thr=0.01)
check("候选低于 cand_thr → 视作 T1", c == "T1_complete_miss", f"got {c}")

print("\n" + "=" * 66)
print("3. 数据集级汇总")
print("=" * 66)

gt_by = {
    "a": {"boxes": np.array([[0, 0, 100, 100]], dtype=float)},
    "b": {"boxes": np.array([[0, 0, 100, 100]], dtype=float)},
    "c": {"boxes": np.array([[0, 0, 100, 100]], dtype=float)},
    "d": {"boxes": np.array([[0, 0, 100, 100]], dtype=float)},
}
pre_by = {
    "a": det(GT, [0.9]),                    # 已检出
    "b": det(far, [0.9]),                   # T1
    "c": det(box40, [0.9]),                 # T2
    "d": det(GT, [0.9]),                    # T4（post 空）
}
post_by = {
    "a": det(GT, [0.9]),
    "b": det(far, [0.9]),
    "c": det(box40, [0.9]),
    "d": no_det(),
}
res = classify_dataset(gt_by, pre_by, post_by, iou_thr=0.5, tau=TAU)
check("GT 总数 = 4", res["n_gt"] == 4, f"got {res['n_gt']}")
check("已匹配 = 1", res["n_matched"] == 1, f"got {res['n_matched']}")
check("漏检 = 3", res["n_miss"] == 3, f"got {res['n_miss']}")
check("T1 = 1", res["counts"]["T1_complete_miss"] == 1)
check("T2 = 1", res["counts"]["T2_localization"] == 1)
check("T4 = 1", res["counts"]["T4_nms_suppressed"] == 1)
check("T3 = 0", res["counts"]["T3_low_confidence"] == 0)
check("各类之和 = 漏检数", sum(res["counts"].values()) == res["n_miss"])
check("占比之和 = 1.0", abs(sum(res["ratios"].values()) - 1.0) < 1e-9,
      f"got {sum(res['ratios'].values()):.6f}")

print("\n" + "=" * 66)
print("4. 报告格式")
print("=" * 66)
tbl = format_table(res)
check("format_table 可渲染", "T1 完全漏检" in tbl and "漏检率" in tbl)
print()
for line in tbl.splitlines():
    print("  " + line)

print("\n" + "=" * 66)
if FAIL == 0:
    print(f"  全部通过：{PASS} 项  [T1–T5 分型可信]")
else:
    print(f"  通过 {PASS} 项，失败 {FAIL} 项  [禁止用于真实数据]")
print("=" * 66)
sys.exit(0 if FAIL == 0 else 1)
