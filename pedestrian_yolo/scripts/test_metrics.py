# -*- coding: utf-8 -*-
"""评价内核自检 —— 提纲 G1 关卡。

原则：先用"已知答案"的构造样本验证指标实现，再信任真实实验结论。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.matching import box_iou, global_counts, match_dataset, match_image  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    average_precision, compute_ap, compute_ap_range, compute_prf,
    evaluate, mr_fppi_curve,
)

PASS, FAIL = 0, 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


def close(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


def section(t):
    print(f"\n{'-' * 66}\n{t}\n{'-' * 66}")


# ============================================================ 1. IoU
section("1. IoU 计算")
a = np.array([[0, 0, 10, 10]])
b = np.array([[0, 0, 10, 10]])
check("完全重合 IoU=1", close(box_iou(a, b)[0, 0], 1.0))

b2 = np.array([[5, 0, 15, 10]])
check("半重叠 IoU=1/3", close(box_iou(a, b2)[0, 0], 1 / 3), f"got {box_iou(a, b2)[0,0]:.4f}")

b3 = np.array([[20, 20, 30, 30]])
check("不相交 IoU=0", close(box_iou(a, b3)[0, 0], 0.0))

check("空输入返回 (0,M)", box_iou(np.zeros((0, 4)), b).shape == (0, 1))

# ============================================================ 2. 匹配
section("2. 贪心一对一匹配")
gt = np.array([[0, 0, 100, 100], [200, 200, 300, 300]], dtype=float)
det = np.array([[0, 0, 100, 100], [200, 200, 300, 300]], dtype=float)
sc = np.array([0.9, 0.8])
m = match_image(gt, det, sc, iou_thr=0.5)
check("2 GT 2 正确检测 -> TP=2", int(m["det_tp"].sum()) == 2)
check("全部 GT 被匹配", bool(m["gt_matched"].all()))

# 重复检测：两个框打同一个 GT
det_dup = np.array([[0, 0, 100, 100], [1, 1, 101, 101]], dtype=float)
sc_dup = np.array([0.9, 0.85])
m2 = match_image(gt[:1], det_dup, sc_dup, iou_thr=0.5)
check("重复检测 -> TP=1 FP=1", int(m2["det_tp"].sum()) == 1)
check("重复检测第二个为 FP", m2["det_tp"][1] == False)  # noqa: E712

# 阈值敏感性：IoU≈0.6 的偏移框
det_shift = np.array([[0, 0, 100, 60]], dtype=float)   # 与 [0,0,100,100] 的 IoU = 0.6
iou_v = box_iou(det_shift, gt[:1])[0, 0]
check("构造框 IoU≈0.6", close(iou_v, 0.6, tol=1e-3), f"iou={iou_v:.4f}")
check("IoU=0.6 在阈值0.5 下为 TP", bool(match_image(gt[:1], det_shift, np.array([0.9]), 0.5)["det_tp"][0]))
check("IoU=0.6 在阈值0.75 下为 FP", not bool(match_image(gt[:1], det_shift, np.array([0.9]), 0.75)["det_tp"][0]))

# 拥挤：两个 GT 高度重叠，一个检测框只能匹配一个
gt_crowd = np.array([[0, 0, 100, 100], [10, 0, 110, 100]], dtype=float)
det_one = np.array([[5, 0, 105, 100]], dtype=float)
mc = match_image(gt_crowd, det_one, np.array([0.9]), iou_thr=0.5)
check("拥挤场景 1 检测 -> TP=1 FN=1", int(mc["det_tp"].sum()) == 1 and int(mc["gt_matched"].sum()) == 1)

# 空情形
me = match_image(np.zeros((0, 4)), np.zeros((0, 4)), np.zeros(0), 0.5)
check("空 GT 空检测不报错", me["det_tp"].size == 0 and me["gt_matched"].size == 0)

# ============================================================ 3. AP 解析解
section("3. AP 解析解验证（101 点插值）")
# 构造：2 GT；检测序列 TP(0.9), FP(0.8), TP(0.7)
# 期望 AP = (51*1.0 + 50*(2/3)) / 101 = 0.8350
tp_flags = np.array([1, 0, 1], dtype=float)
ap = average_precision(tp_flags, n_gt=2)
expected = (51 * 1.0 + 50 * (2 / 3)) / 101
check("构造序列 AP 等于解析解", close(ap, expected, tol=1e-6),
      f"got {ap:.6f}, expect {expected:.6f}")

# 单 GT 单 TP -> AP=1
check("单 GT 单 TP -> AP=1", close(average_precision(np.array([1.0]), 1), 1.0))
# 无 TP -> AP=0
check("全 FP -> AP=0", close(average_precision(np.array([0.0, 0.0]), 2), 0.0))

# ============================================================ 4. GT 当预测
section("4. 【关键】GT 当预测输入 -> AP 必须为 1.0")
rng = np.random.default_rng(0)
gt_by, det_by = {}, {}
for i in range(30):
    n = rng.integers(1, 5)
    boxes = []
    for _ in range(n):
        x, y = rng.uniform(0, 400, 2)
        w, h = rng.uniform(40, 120, 2)
        boxes.append([x, y, x + w, y + h])
    boxes = np.array(boxes)
    gt_by[f"img{i}"] = {"boxes": boxes}
    det_by[f"img{i}"] = {"boxes": boxes.copy(), "scores": np.full(len(boxes), 0.99)}

ap50 = compute_ap(gt_by, det_by, iou_thr=0.5)
res = evaluate(gt_by, det_by, conf_thr=0.25)
check("AP50 = 1.0", close(ap50, 1.0), f"got {ap50:.6f}")
check("AP50-95 = 1.0", close(res.get("AP50_95", -1), 1.0), f"got {res.get('AP50_95', -1):.6f}")
check("Precision = 1.0", close(res["precision"], 1.0), f"got {res['precision']:.6f}")
check("Recall = 1.0", close(res["recall"], 1.0), f"got {res['recall']:.6f}")
check("漏检数 = 0", res["fn"] == 0, f"fn={res['fn']}")
check("误检数 = 0", res["fp"] == 0, f"fp={res['fp']}")
check("对数平均漏检率 = 0", close(res["log_avg_mr"], 0.0), f"got {res['log_avg_mr']:.6f}")

# ============================================================ 5. 空与随机
section("5. 退化情形")
empty_det = {k: {"boxes": np.zeros((0, 4)), "scores": np.zeros(0)} for k in gt_by}
r0 = evaluate(gt_by, empty_det, conf_thr=0.25)
check("无任何检测 -> AP50=0", close(r0["AP50"], 0.0))
check("无任何检测 -> Recall=0", close(r0["recall"], 0.0))
check("无任何检测 -> 漏检数=GT数", r0["fn"] == r0["n_gt"], f"fn={r0['fn']} n_gt={r0['n_gt']}")

# 随机框（放在远处，避免偶然命中）
rand_det = {}
for k, g in gt_by.items():
    n = len(g["boxes"])
    rand_det[k] = {"boxes": np.tile([900, 900, 1000, 1000], (n, 1)).astype(float),
                   "scores": np.full(n, 0.9)}
rr = evaluate(gt_by, rand_det, conf_thr=0.25, compute_ap_range_flag=False)
check("随机框 AP50 ≈ 0", rr["AP50"] < 1e-6, f"got {rr['AP50']:.8f}")
check("随机框 Recall = 0", close(rr["recall"], 0.0))

# ============================================================ 6. 已知漏检率
section("6. 已知漏检率验证")
gt_one = {"a": {"boxes": np.array([[0, 0, 100, 100], [200, 200, 300, 300]], dtype=float)}}
# 只检出第一个
det_one = {"a": {"boxes": np.array([[0, 0, 100, 100]], dtype=float), "scores": np.array([0.9])}}
p1 = compute_prf(gt_one, det_one, iou_thr=0.5, conf_thr=0.25)
check("2 GT 检出 1 个 -> Recall=0.5", close(p1["recall"], 0.5), f"got {p1['recall']:.4f}")
check("2 GT 检出 1 个 -> 漏检率=0.5", close(p1["miss_rate"], 0.5), f"got {p1['miss_rate']:.4f}")

# 置信度阈值效应：低分检测被 conf 过滤掉
det_low = {"a": {"boxes": np.array([[0, 0, 100, 100]], dtype=float), "scores": np.array([0.10])}}
p_low = compute_prf(gt_one, det_low, iou_thr=0.5, conf_thr=0.25)
check("低分检测被 conf=0.25 过滤 -> Recall=0", close(p_low["recall"], 0.0))
p_low2 = compute_prf(gt_one, det_low, iou_thr=0.5, conf_thr=0.05)
check("同一检测在 conf=0.05 下 -> Recall=0.5", close(p_low2["recall"], 0.5),
      "（T3 置信度不足型漏检的可复现基础）")

# ============================================================ 7. MR-FPPI
section("7. MR-FPPI")
mr = mr_fppi_curve(gt_by, det_by, iou_thr=0.5)
check("完美检测 MR^-2 = 0", close(mr["log_avg_mr"], 0.0), f"got {mr['log_avg_mr']:.6f}")
mr2 = mr_fppi_curve(gt_by, empty_det, iou_thr=0.5)
check("无检测 MR^-2 = 1", close(mr2["log_avg_mr"], 1.0), f"got {mr2['log_avg_mr']:.6f}")
check("mr_at_fppi 长度 = 9", len(mr["mr_at_fppi"]) == 9)

# ============================================================ 8. 汇总
section("8. global_counts 一致性")
matches = match_dataset(gt_by, det_by, iou_thr=0.5)
c = global_counts(matches)
check("TP+FN = GT 总数", c["tp"] + c["fn"] == c["n_gt"], f"{c['tp']}+{c['fn']}={c['n_gt']}")
check("TP+FP = 检测总数", c["tp"] + c["fp"] == c["n_det"], f"{c['tp']}+{c['fp']}={c['n_det']}")

# ============================================================
print("\n" + "=" * 66)
if FAIL == 0:
    print(f"  全部通过：{PASS} 项  [G1 关卡：可信任该评价内核]")
else:
    print(f"  通过 {PASS} 项，失败 {FAIL} 项  [G1 未通过，禁止继续]")
print("=" * 66)
sys.exit(0 if FAIL == 0 else 1)
