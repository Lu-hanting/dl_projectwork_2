# -*- coding: utf-8 -*-
"""
交叉验证：用独立实现校验本项目的 IoU 与 AP，避免"自说自话"。

对照对象
--------
1. torchvision.ops.box_iou      -> 校验 src/eval/matching.py 的 box_iou
2. ultralytics.utils.metrics.ap_per_class -> 校验 src/eval/metrics.py 的 AP
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.matching import box_iou as my_box_iou                      # noqa: E402
from src.eval.metrics import average_precision as my_ap                 # noqa: E402

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


# ============================================================ 1. IoU 对照
print("=" * 66)
print("1. box_iou 对照 torchvision.ops.box_iou")
print("=" * 66)
try:
    import torch
    from torchvision.ops import box_iou as tv_iou

    rng = np.random.default_rng(42)
    max_err = 0.0
    for trial in range(50):
        n, m = rng.integers(1, 12), rng.integers(1, 12)
        xy = rng.uniform(0, 300, (n + m, 2))
        wh = rng.uniform(5, 120, (n + m, 2))
        boxes = np.concatenate([xy, xy + wh], axis=1)
        a, b = boxes[:n], boxes[n:n + m]

        mine = my_box_iou(a, b)
        ref = tv_iou(torch.as_tensor(a, dtype=torch.float32),
                     torch.as_tensor(b, dtype=torch.float32)).numpy()
        max_err = max(max_err, float(np.abs(mine - ref).max()))

    check("50 组随机框，最大误差 < 1e-5", max_err < 1e-5, f"max_err={max_err:.2e}")

    # 边界情形
    edge_a = np.array([[0, 0, 10, 10], [5, 5, 5, 5], [0, 0, 0, 10]], dtype=float)
    edge_b = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)
    mine_e = my_box_iou(edge_a, edge_b)
    ref_e = tv_iou(torch.as_tensor(edge_a, dtype=torch.float32),
                   torch.as_tensor(edge_b, dtype=torch.float32)).numpy()
    check("退化框（零宽/零高）与 torchvision 一致",
          np.allclose(mine_e, ref_e, atol=1e-5), f"max_err={np.abs(mine_e-ref_e).max():.2e}")
except ImportError as e:
    print(f"  [SKIP] 缺少依赖: {e}")

# ============================================================ 2. AP 对照
print("\n" + "=" * 66)
print("2. average_precision 对照 COCO 定义（暴力枚举）与 ultralytics 实现")
print("=" * 66)


def ap_coco_bruteforce(tp_flags, n_gt):
    """COCO 101 点插值定义：对每个 recall 阈值取 >= 该阈值的最大精度。"""
    tp_flags = np.asarray(tp_flags, dtype=float)
    if tp_flags.size == 0 or n_gt == 0:
        return 0.0
    ctp, cfp = np.cumsum(tp_flags), np.cumsum(1 - tp_flags)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    total = 0.0
    for r in np.linspace(0, 1, 101):
        mask = rec >= r
        total += prec[mask].max() if mask.any() else 0.0
    return total / 101


def ap_ultralytics_style(tp_flags, n_gt):
    """复刻 ultralytics.utils.metrics.compute_ap 的实现，用于证明差异来源。"""
    tp_flags = np.asarray(tp_flags, dtype=float)
    if tp_flags.size == 0 or n_gt == 0:
        return 0.0
    ctp, cfp = np.cumsum(tp_flags), np.cumsum(1 - tp_flags)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(np.interp(x, mrec, mpre), x))


rng = np.random.default_rng(7)
cases = [
    ("全 TP", 1.0, 200, 200),
    ("混合 70%", 0.7, 200, 300),
    ("混合 30%", 0.3, 200, 400),
    ("稀疏 5%", 0.05, 200, 500),
    ("无 TP", 0.0, 200, 300),
]

print("  --- 2a. 本项目 vs COCO 暴力定义（必须完全一致）---")
worst_coco = 0.0
for name, rate, n_gt, n_det in cases:
    tp_flags = (rng.random(n_det) < rate)
    if tp_flags.sum() > n_gt:
        tp_flags[np.where(tp_flags)[0][n_gt:]] = False
    mine = my_ap(tp_flags.astype(float), n_gt)
    ref = ap_coco_bruteforce(tp_flags, n_gt)
    d = abs(mine - ref)
    worst_coco = max(worst_coco, d)
    check(f"{name}: {mine:.6f} vs COCO {ref:.6f}", d < 1e-9, f"diff={d:.2e}")
check("与 COCO 定义完全一致", worst_coco < 1e-9, f"worst={worst_coco:.2e}")

print("\n  --- 2b. 复刻 ultralytics 算法（证明差异来源）---")
try:
    from ultralytics.utils.metrics import ap_per_class

    worst_ul = 0.0
    for name, rate, n_gt, n_det in cases:
        tp_flags = (rng.random(n_det) < rate)
        if tp_flags.sum() > n_gt:
            tp_flags[np.where(tp_flags)[0][n_gt:]] = False
        # conf 取严格降序，使 ap_per_class 内部的 argsort(-conf) 成为恒等排序，
        # 从而保证它与本项目的"已按分数降序"假设在同一序列上比较
        conf = np.linspace(1.0, 0.0, n_det)
        cls = np.zeros(n_det, dtype=int)
        target_cls = np.zeros(n_gt, dtype=int)

        replica = ap_ultralytics_style(tp_flags, n_gt)
        res = ap_per_class(tp_flags.reshape(-1, 1).astype(bool), conf, cls, target_cls)
        ul = float(res[5].mean())
        d = abs(replica - ul)
        worst_ul = max(worst_ul, d)
        check(f"{name}: 复刻 {replica:.6f} vs ultralytics {ul:.6f}", d < 1e-9, f"diff={d:.2e}")
    check("成功复刻 ultralytics AP 算法", worst_ul < 1e-9, f"worst={worst_ul:.2e}")

    print("\n  --- 2c. 差异性质说明 ---")
    # 完美检测时 ultralytics 给出 0.995 而非 1.0
    perfect = np.ones(200, dtype=float)
    mine_p = my_ap(perfect, 200)
    ul_p = ap_ultralytics_style(perfect, 200)
    print(f"    完美检测：本项目 {mine_p:.6f}（=1.0，符合 COCO），"
          f"ultralytics {ul_p:.6f}")
    check("本项目完美检测 AP = 1.0", abs(mine_p - 1.0) < 1e-12)
    check("ultralytics 完美检测 AP ≈ 0.995（其已知实现偏差）", abs(ul_p - 0.995) < 1e-3,
          f"got {ul_p:.6f}")
    print("    结论：ultralytics 在 mrec 末尾追加 [recall[-1], 1.0] 配 [0,0]，")
    print("          使 recall=1.0 处插值精度被拉为 0，再用梯形积分，故系统性偏低约 0.005。")
    print("          本项目按 COCO 定义实现，与官方评测一致；与训练日志对比时需注意该差异。")
except ImportError as e:
    print(f"  [SKIP] 缺少 ultralytics: {e}")

# ============================================================
print("\n" + "=" * 66)
if FAIL == 0:
    print(f"  交叉验证通过：{PASS} 项")
else:
    print(f"  通过 {PASS} 项，失败 {FAIL} 项")
print("=" * 66)
sys.exit(0 if FAIL == 0 else 1)
