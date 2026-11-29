# -*- coding: utf-8 -*-
"""
ignore region、官方评测子集、CityPersons 解析的自检（G1 关卡扩展）。

原则同 test_metrics.py：**先用已知答案的构造样本验证，再信任真实实验**。
这套逻辑一旦出错，CityPersons 上的全部指标都会错，而且错误很隐蔽
（指标看起来"正常"，只是偏低或偏高）。所以必须先钉死。

子集协议严格对齐官方 eval_MR_multisetup.py：
    HtRng  = [[50,inf], [50,75], [50,inf], [20,inf]]
    VisRng = [[0.65,inf], [0.65,inf], [0.2,0.65], [0.2,inf]]
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.citypersons import (  # noqa: E402
    EXP_FILTER, SUBSETS, build_eval_boxes, filter_dets_by_height,
    load_annotations, parse_record, resolve_subset, subset_mask,
)
from src.eval.matching import global_counts, ignore_mask, match_dataset, match_image  # noqa: E402
from src.eval.metrics import compute_ap, compute_prf, mr_fppi_curve  # noqa: E402

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


def section(t):
    print(f"\n{'-' * 66}\n{t}\n{'-' * 66}")


# ============================================================ 1. ignore_mask 基础
section("1. ignore_mask 基础语义")

det = np.array([[0, 0, 100, 100], [500, 500, 600, 600]], dtype=float)
ig = np.array([[0, 0, 100, 100]], dtype=float)

m = ignore_mask(det, ig, iou_thr=0.5)
check("完全重合 → 命中 ignore", bool(m[0]))
check("远处框 → 不命中", not bool(m[1]))
check("ignore 为空 → 全 False", not ignore_mask(det, np.zeros((0, 4))).any())
check("ignore 为 None → 全 False", not ignore_mask(det, None).any())
check("exclude 生效 → 被排除的框不命中",
      not bool(ignore_mask(det, ig, 0.5, exclude=np.array([True, False]))[0]))

det_half = np.array([[50, 0, 150, 100]], dtype=float)
check("IoU=1/3 < 0.5 → 不命中", not bool(ignore_mask(det_half, ig, 0.5)[0]))
det_06 = np.array([[0, 0, 100, 60]], dtype=float)
check("IoU=0.6 >= 0.5 → 命中", bool(ignore_mask(det_06, ig, 0.5)[0]))


# ============================================================ 2. GT 优先于 ignore
section("2. 匹配优先级：GT 优先于 ignore")

gt = np.array([[0, 0, 100, 100]], dtype=float)
r = match_image(gt, det, np.array([0.9, 0.8]), iou_thr=0.5,
                ignore_boxes=np.array([[0, 0, 100, 100]], dtype=float))
check("既覆盖 GT 又覆盖 ignore → 仍判 TP", bool(r["det_tp"][0]))
check("该框不被标记为 ignore", not bool(r["det_ignore"][0]))
check("远处框判 FP 且非 ignore", (not r["det_tp"][1]) and (not r["det_ignore"][1]))

r2 = match_image(np.zeros((0, 4)), det, np.array([0.9, 0.8]), iou_thr=0.5, ignore_boxes=ig)
check("无 GT 时命中 ignore 的框被标记", bool(r2["det_ignore"][0]))
check("无 GT 时远处框为 FP", not bool(r2["det_ignore"][1]))

r3 = match_image(gt, np.zeros((0, 4)), np.zeros(0), 0.5, ignore_boxes=ig)
check("空检测不报错", r3["det_tp"].size == 0 and r3["det_ignore"].size == 0)


# ============================================================ 3. 指标层已知答案
section("3. 指标层已知答案（核心）")

gt2 = {"a": {"boxes": np.array([[0, 0, 100, 100], [300, 0, 400, 100]], dtype=float),
             "ignore_boxes": np.array([[600, 0, 700, 100]], dtype=float)}}
det2 = {"a": {"boxes": np.array([[0, 0, 100, 100], [300, 0, 400, 100],
                                 [600, 0, 700, 100], [900, 0, 1000, 100]], dtype=float),
              "scores": np.array([0.9, 0.8, 0.7, 0.6])}}

r = compute_prf(gt2, det2, iou_thr=0.5, conf_thr=0.25)
check("TP = 2", r["tp"] == 2, f"got {r['tp']}")
check("FP = 1（ignore 框不计）", r["fp"] == 1, f"got {r['fp']}")
check("n_ignore = 1", r["n_ignore"] == 1, f"got {r['n_ignore']}")
check("Recall = 1.0", abs(r["recall"] - 1.0) < 1e-9, f"got {r['recall']:.4f}")
check("Precision = 2/3（若 ignore 未生效会得 0.5）",
      abs(r["precision"] - 2 / 3) < 1e-9, f"got {r['precision']:.4f}")

gt2b = {"a": {"boxes": gt2["a"]["boxes"]}}
r_nb = compute_prf(gt2b, det2, iou_thr=0.5, conf_thr=0.25)
check("去掉 ignore 后 FP=2、P=0.5（证明差异来自 ignore）",
      r_nb["fp"] == 2 and abs(r_nb["precision"] - 0.5) < 1e-9,
      f"fp={r_nb['fp']} p={r_nb['precision']:.4f}")

ap_ig = compute_ap(gt2, det2, iou_thr=0.5)
check("含 ignore 的 AP50 = 1.0", abs(ap_ig - 1.0) < 1e-9, f"got {ap_ig:.6f}")

mr_ig = mr_fppi_curve(gt2, det2, iou_thr=0.5)
mr_nb = mr_fppi_curve(gt2b, det2, iou_thr=0.5)
check("MR-FPPI 对数平均漏检率 = 0", abs(mr_ig["log_avg_mr"]) < 1e-9,
      f"got {mr_ig['log_avg_mr']:.6f}")
check("ignore 生效后 FPPI 严格更低",
      mr_ig["fppi"].max() < mr_nb["fppi"].max(),
      f"{mr_ig['fppi'].max():.3f} < {mr_nb['fppi'].max():.3f}")

c = global_counts(match_dataset(gt2, det2, iou_thr=0.5))
check("global_counts: TP+FP = 有效检测数", c["tp"] + c["fp"] == c["n_det"], f"{c}")
check("global_counts: TP+FN = GT 数", c["tp"] + c["fn"] == c["n_gt"], f"{c}")


# ============================================================ 4. 官方子集协议
section("4. 官方子集协议（vis_ratio + 高度区间）")

# (height, vis_ratio) 构造
meta = [
    {"height": 49.9, "vis_ratio": 1.00},   # 0: 高度不够 → 仅 All? 49.9>=20 是
    {"height": 50.0, "vis_ratio": 1.00},   # 1: Reasonable / All
    {"height": 75.0, "vis_ratio": 1.00},   # 2: Reasonable / All（75 不在 small）
    {"height": 100.0, "vis_ratio": 0.649}, # 3: heavy / All
    {"height": 100.0, "vis_ratio": 0.65},  # 4: Reasonable / All（0.65 不属 heavy）
    {"height": 15.0, "vis_ratio": 1.00},   # 5: 哪个都不在（高度<20）
    {"height": 60.0, "vis_ratio": 0.50},   # 6: heavy / All
]

m_r = subset_mask(meta, "reasonable")
check("Reasonable = [F,T,T,F,T,F,F]", list(m_r) == [False, True, True, False, True, False, False],
      f"got {list(m_r)}")

m_s = subset_mask(meta, "reasonable_small")
check("Reasonable_small = [F,T,F,F,F,F,F]", list(m_s) == [False, True, False, False, False, False, False],
      f"got {list(m_s)}")

m_h = subset_mask(meta, "reasonable_occ_heavy")
check("Reasonable_occ=heavy = [F,F,F,T,F,F,T]", list(m_h) == [False, False, False, True, False, False, True],
      f"got {list(m_h)}")

m_a = subset_mask(meta, "all")
check("All = [T,T,T,T,T,F,T]", list(m_a) == [True, True, True, True, True, False, True],
      f"got {list(m_a)}")

check("别名 small → reasonable_small", resolve_subset("small") == "reasonable_small")
check("别名 heavy → reasonable_occ_heavy", resolve_subset("heavy") == "reasonable_occ_heavy")
check("别名 reasonable_occ=heavy 可解析",
      resolve_subset("reasonable_occ=heavy") == "reasonable_occ_heavy")
try:
    resolve_subset("bogus")
    check("非法子集名应报错", False)
except ValueError:
    check("非法子集名给出报错", True)

# 与官方常量比对，防止后续误改
check("Reasonable: h>=50 且 vis>=0.65",
      SUBSETS["reasonable"]["min_h"] == 50 and SUBSETS["reasonable"]["min_vis"] == 0.65)
check("Reasonable_occ=heavy: vis∈[0.2,0.65)",
      SUBSETS["reasonable_occ_heavy"]["min_vis"] == 0.2
      and SUBSETS["reasonable_occ_heavy"]["max_vis"] == 0.65)
check("All: h>=20 且 vis>=0.2",
      SUBSETS["all"]["min_h"] == 20 and SUBSETS["all"]["min_vis"] == 0.2)


# ============================================================ 5. 检测框高度过滤
section("5. 检测框按高度过滤（expFilter=1.25）")

d = {"boxes": np.array([[0, 0, 20, 40],      # h=40  官方用 >=，40>=50/1.25=40 → 保留
                        [0, 0, 20, 41],      # h=41  → 保留
                        [0, 0, 20, 90],      # h=90  small 上限 75*1.25=93.75，90<93.75 → 保留
                        [0, 0, 20, 100]], dtype=float),  # h=100 small 下排除
     "scores": np.array([0.9, 0.8, 0.7, 0.6])}

f_all = filter_dets_by_height(d, "reasonable")
check("Reasonable: h>=40 全留（4 个）", f_all["boxes"].shape[0] == 4,
      f"got {f_all['boxes'].shape[0]}")

f_small = filter_dets_by_height(d, "reasonable_small")
# small: 40 <= h < 93.75 → 40, 41, 90 保留，100 排除
check("Reasonable_small 保留 h∈[40,93.75) 的 3 个", f_small["boxes"].shape[0] == 3,
      f"got {f_small['boxes'].shape[0]}")

f_heavy = filter_dets_by_height(d, "reasonable_occ_heavy")
check("heavy 同 Reasonable 的高度区间（4 个）", f_heavy["boxes"].shape[0] == 4,
      f"got {f_heavy['boxes'].shape[0]}")
check("expFilter 常量为 1.25", EXP_FILTER == 1.25)


# ============================================================ 6. CityPersons 解析
section("6. CityPersons 记录解析（bbox/bboxVis）")

rec = {
    "image_id": "aachen_000000_000019_gtBboxCityPersons",
    "imgHeight": 1024, "imgWidth": 2048,
    "objects": [
        # 有效行人，高 100，可见比 1.0
        {"label": "pedestrian", "ignore": 0,
         "bbox": [100, 100, 50, 100], "bboxVis": [100, 100, 50, 100]},
        # 有效行人，高 40（低于 50，不属 Reasonable）
        {"label": "pedestrian", "ignore": 0, "bbox": [300, 300, 30, 40],
         "bboxVis": [300, 300, 30, 40]},
        # 有效行人，重遮挡：可见 20x100 / 完整 60x120 → vis=0.278
        {"label": "pedestrian", "ignore": 0, "bbox": [500, 100, 60, 120],
         "bboxVis": [500, 100, 20, 120]},
        # 骑行者 → ignore
        {"label": "rider", "ignore": 0, "bbox": [700, 100, 80, 150]},
        # 假人 / ignore 标志 → ignore
        {"label": "pedestrian", "ignore": 1, "bbox": [900, 100, 50, 110]},
    ],
}
p = parse_record(rec)
check("image_id 已剥离后缀", p["image_id"] == "aachen_000000_000019", f"got {p['image_id']}")
check("有效 GT 数 = 3", len(p["gt"]) == 3, f"got {len(p['gt'])}")
check("ignore 区域数 = 2", len(p["ignore"]) == 2, f"got {len(p['ignore'])}")
check("尺寸解析正确", p["width"] == 2048 and p["height"] == 1024)
check("bbox 按 xywh 解析（100,100,50,100 → 100,100,150,200）",
      np.allclose(p["gt"][0], [100, 100, 150, 200]), f"got {p['gt'][0]}")
check("可见比由 bboxVis 推算（20*120/(60*120)=0.333）",
      abs(p["gt_meta"][2]["vis_ratio"] - 20 / 60) < 1e-6,
      f"got {p['gt_meta'][2]['vis_ratio']:.4f}")
check("vis_known = True", p["vis_known"] is True)

gt_r, ig_r = build_eval_boxes(p, "reasonable")
# 只有高 100、vis=1.0 的那个属 Reasonable；重遮挡者 vis=0.333 属 heavy，不在 Reasonable
check("Reasonable: GT = 1（高 100 且 vis=1.0）", gt_r.shape[0] == 1, f"got {gt_r.shape[0]}")
check("Reasonable: 子集外 2 人并入 ignore（2+2=4）", ig_r.shape[0] == 4, f"got {ig_r.shape[0]}")

gt_h, _ = build_eval_boxes(p, "reasonable_occ_heavy")
check("heavy: GT = 1（重遮挡者）", gt_h.shape[0] == 1, f"got {gt_h.shape[0]}")

gt_s, _ = build_eval_boxes(p, "reasonable_small")
check("small: GT = 0（无 50~75 高的人）", gt_s.shape[0] == 0, f"got {gt_s.shape[0]}")

gt_a, _ = build_eval_boxes(p, "all")
check("All: GT = 3", gt_a.shape[0] == 3, f"got {gt_a.shape[0]}")

_, ig_no = build_eval_boxes(p, "reasonable", others_as_ignore=False)
check("others_as_ignore=False → ignore 只有 2", ig_no.shape[0] == 2, f"got {ig_no.shape[0]}")


# ============================================================ 7. COCO 风格 JSON
section("7. COCO 风格 val_gt.json 读取")

coco = {
    "categories": [{"id": 1, "name": "pedestrian"}, {"id": 2, "name": "rider"},
                   {"id": 5, "name": "people group"}],
    "images": [{"id": 1, "im_name": "frankfurt_000000_000294_leftImg8bit.png",
                "height": 1024, "width": 2048}],
    "annotations": [
        {"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0, "ignore": 0,
         "bbox": [947, 406, 17, 40], "vis_bbox": [950, 407, 14, 39],
         "height": 40, "vis_ratio": 0.802941176471},
        {"id": 2, "image_id": 1, "category_id": 1, "iscrowd": 0, "ignore": 1,
         "bbox": [100, 100, 40, 100], "vis_bbox": [100, 100, 40, 100],
         "height": 100, "vis_ratio": 1.0},
        {"id": 3, "image_id": 1, "category_id": 2, "iscrowd": 0, "ignore": 0,
         "bbox": [300, 100, 60, 120], "vis_bbox": [300, 100, 60, 120],
         "height": 120, "vis_ratio": 1.0},
    ],
}
with tempfile.TemporaryDirectory() as td:
    fp = Path(td) / "val_gt.json"
    fp.write_text(json.dumps(coco), encoding="utf-8")
    recs = load_annotations(fp)
    check("COCO 风格识别为 1 条记录", len(recs) == 1, f"got {len(recs)}")
    pr = parse_record(recs[0])
    check("image_id 剥离 _leftImg8bit",
          pr["image_id"] == "frankfurt_000000_000294", f"got {pr['image_id']}")
    check("有效 GT = 1（ignore=1 的不算）", len(pr["gt"]) == 1, f"got {len(pr['gt'])}")
    check("ignore 区域 = 2（ignore 行人 + rider）", len(pr["ignore"]) == 2,
          f"got {len(pr['ignore'])}")
    check("bbox 解析为 xywh（947,406,17,40 → 947,406,964,446）",
          np.allclose(pr["gt"][0], [947, 406, 964, 446]), f"got {pr['gt'][0]}")
    check("vis_ratio 直接采用（0.803）",
          abs(pr["gt_meta"][0]["vis_ratio"] - 0.802941176471) < 1e-9,
          f"got {pr['gt_meta'][0]['vis_ratio']:.6f}")


# ============================================================ 8. 端到端
section("8. 端到端：子集评测不把子集外人员算作漏检")

gt_e = {"img": {"boxes": np.array([[0, 0, 50, 100], [200, 200, 20, 30]], dtype=float)}}
det_e = {"img": {"boxes": np.array([[0, 0, 50, 100]], dtype=float),
                 "scores": np.array([0.9])}}
r_all = compute_prf(gt_e, det_e, iou_thr=0.5, conf_thr=0.25)
check("不分子集时漏检率 = 0.5（小个子被算漏检）",
      abs(r_all["miss_rate"] - 0.5) < 1e-9, f"got {r_all['miss_rate']:.3f}")

gt_e2 = {"img": {"boxes": np.array([[0, 0, 50, 100]], dtype=float),
                 "ignore_boxes": np.array([[200, 200, 220, 230]], dtype=float)}}
r_sub = compute_prf(gt_e2, det_e, iou_thr=0.5, conf_thr=0.25)
check("按子集评测漏检率 = 0（小个子被 ignore）",
      abs(r_sub["miss_rate"]) < 1e-9, f"got {r_sub['miss_rate']:.3f}")


# ============================================================
print("\n" + "=" * 66)
if FAIL == 0:
    print(f"  全部通过：{PASS} 项  [ignore / 官方子集 / 解析逻辑可信]")
else:
    print(f"  通过 {PASS} 项，失败 {FAIL} 项  [禁止用于真实数据]")
print("=" * 66)
sys.exit(0 if FAIL == 0 else 1)
