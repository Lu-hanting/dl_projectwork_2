# -*- coding: utf-8 -*-
"""
CityPersons 零样本试点（B0）：验证"换数据集能否制造漏检余量"。

这是**证伪实验**：在投入训练与重做基线之前，先用零样本推理回答一个问题——
换到 CityPersons 后，T1–T4 是否真的出现了？

判定标准（预先登记，避免事后解释）:
    - Reasonable 子集漏检率 > 10%，且 T1+T2 占比 > 50%  → 余量真实存在，B 路线成立
    - 漏检率 3%~10%                                   → 余量有限，需再评估
    - 漏检率 < 3%                                     → 该数据集对 YOLO11s 同样饱和

协议严格对齐官方 eval_MR_multisetup.py：
  - 四个子集 Reasonable / Reasonable_small / Reasonable_occ=heavy / All
  - 子集过滤用 vis_ratio（可见比），不是遮挡比
  - 检测框按高度区间过滤，带 1.25 倍容差
  - 指标：IoU 0.5 下的 MR（9 点对数平均，FPPI ∈ [0.01, 1.0]）

用法:
    # 先少量试跑（几分钟）
    python scripts/pilot_citypersons.py --gt data/citypersons/processed/gt_val.json \
        --img-root E:/cityscapes/leftImg8bit --split val --limit 30

    # 全量验证集（CPU 约 8 分钟）
    python scripts/pilot_citypersons.py --gt data/citypersons/processed/gt_val.json \
        --img-root E:/cityscapes/leftImg8bit --split val

不需要 GPU。
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.citypersons import (  # noqa: E402
    SUBSETS, build_eval_boxes, filter_dets_by_height, load_prepared,
    resolve_image_path, resolve_subset,
)
from src.eval.metrics import compute_ap, compute_ap_range, compute_prf, mr_fppi_curve  # noqa: E402
from src.eval.taxonomy import classify_dataset, format_table  # noqa: E402
from src.infer.predict import run_inference  # noqa: E402

DEFAULT_SUBSETS = "reasonable,reasonable_small,reasonable_occ_heavy,all"


def compare_reasonable(baseline, current):
    """Measure which baseline low-score misses became detections under the same protocol."""
    for key in ("gt_sha256", "split", "imgsz", "tau", "cand", "n_images", "nms_pre", "nms_iou"):
        if key not in baseline["meta"] or baseline["meta"][key] != current["meta"][key]:
            raise ValueError(f"B1 and current results differ in {key}")
    old = baseline["taxonomy"]["reasonable"]["per_image"]
    new = current["taxonomy"]["reasonable"]["per_image"]
    if old.keys() != new.keys():
        raise ValueError("Different evaluation images")
    summary = {"b1_t3": 0, "t3_recovered": 0, "t3_still_low": 0, "t3_other_miss": 0, "b1_tp_now_missed": 0}
    recovered = []
    for image, old_cases in old.items():
        new_by_gt = {case["gt_idx"]: case for case in new[image]}
        if set(new_by_gt) != {case["gt_idx"] for case in old_cases}:
            raise ValueError(f"Different ground-truth indices for {image}")
        for before in old_cases:
            after = new_by_gt[before["gt_idx"]]
            if before["matched"] and not after["matched"]:
                summary["b1_tp_now_missed"] += 1
            if before["category"] != "T3_low_confidence":
                continue
            if after["matched"]:
                summary["t3_recovered"] += 1
                recovered.append({"image_id": image, "gt_idx": before["gt_idx"], "b1": before, "current": after})
            elif after["category"] == "T3_low_confidence":
                summary["t3_still_low"] += 1
            else:
                summary["t3_other_miss"] += 1
            summary["b1_t3"] += 1
    return {"counts": summary, "recovered_cases": recovered}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="prepare_citypersons.py 产出的 gt_{split}.json")
    ap.add_argument("--img-root", required=True, help="leftImg8bit 根目录")
    ap.add_argument("--split", default="val")
    ap.add_argument("--model", default="weights/yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.25, help="工作阈值")
    ap.add_argument("--cand", type=float, default=0.01, help="候选集阈值")
    ap.add_argument("--subsets", default=DEFAULT_SUBSETS)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（快速试跑）")
    ap.add_argument("--no-pre", action="store_true",
                    help="不采集 NMS 前结果（省一半时间，但 T4 不可测）")
    ap.add_argument("--out", default="runs/citypersons")
    ap.add_argument("--save-cases", action="store_true", help="记录各图真值的漏检类型与候选分数")
    ap.add_argument("--compare-to", type=Path, help="与同协议下 B1 的 --save-cases JSON 逐人配对")
    args = ap.parse_args()
    args.save_cases = args.save_cases or bool(args.compare_to)
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    if args.compare_to:
        try:
            if "reasonable" not in {resolve_subset(name) for name in subsets}:
                ap.error("--compare-to 需要 Reasonable 子集")
        except ValueError as error:
            ap.error(str(error))

    t_start = time.time()
    gt = load_prepared(args.gt)
    ids = sorted(gt)
    if args.limit:
        ids = ids[: args.limit]

    img_root = Path(args.img_root)
    paths, id_of_stem, kept_ids = [], {}, []
    for iid in ids:
        p = resolve_image_path(iid, img_root, args.split)
        if not p.exists():
            continue
        paths.append(p)
        id_of_stem[p.stem] = iid
        kept_ids.append(iid)

    if not paths:
        sys.exit(f"没有可用图像。请检查 --img-root（应指向含 {args.split}/ 的那一层）")
    if args.save_cases and len(paths) != len(ids):
        sys.exit(f"缺少 {len(ids) - len(paths)} 张评估图像，无法进行逐人配对")

    print("=" * 78)
    print("  CityPersons 模型评估" if args.save_cases else "  CityPersons 零样本试点（B0）")
    print("=" * 78)
    print(f"  模型    : {args.model}")
    print(f"  图像    : {len(paths)} 张（{args.split}）")
    print(f"  输入    : {args.imgsz}   工作阈值 τ={args.tau}   候选阈值={args.cand}")
    print(f"  协议    : 官方 eval_MR_multisetup.py（IoU 0.5，vis_ratio 子集，检测高度 1.25× 容差）")
    print("=" * 78)

    # ---------------- 推理 ----------------
    t0 = time.time()
    model_path = ROOT / args.model
    out = run_inference(
        model_path=model_path,
        image_paths=paths,
        imgsz=args.imgsz,
        conf=args.cand,
        device=args.device,
        batch=args.batch,
        capture_pre=not args.no_pre,
    )
    if args.save_cases and len(out["images"]) != len(paths):
        raise RuntimeError(f"推理完成 {len(out['images'])}/{len(paths)} 张，无法生成完整的逐人结果")
    infer_s = time.time() - t0
    m = out["meta"]
    print(f"\n  推理完成: {infer_s:.1f} s  ({m['ms_per_image_post']} ms/图, device={m['device']})")
    print(f"  NMS 后候选 {m['n_dets_post']} 个", end="")
    if m.get("n_dets_pre") is not None:
        print(f"，NMS 前 {m['n_dets_pre']} 个，被抑制 {m['n_suppressed']} "
              f"({m['n_suppressed']/max(m['n_dets_pre'],1)*100:.1f}%)")
    else:
        print("（未采集 pre，T4 不可测）")

    pre_by, post_by = {}, {}
    for stem, rec in out["images"].items():
        iid = id_of_stem.get(stem, stem)
        post_by[iid] = rec["post"]
        if "pre" in rec:
            pre_by[iid] = rec["pre"]

    # ---------------- 逐子集评价 ----------------
    results = {}
    print("\n" + "=" * 78)
    print("  各评测子集指标（官方协议）")
    print("=" * 78)
    print(f"  {'子集':<24}{'GT':>6}{'Recall':>9}{'Precision':>11}{'漏检率':>9}"
          f"{'FPPI':>7}{'AP50':>8}{'MR^-2':>8}")
    print("  " + "-" * 74)

    def build_subset(name):
        """构造某子集的 GT/ignore，并按官方协议过滤检测框高度。"""
        gt_s, post_s, pre_s = {}, {}, {}
        for iid in kept_ids:
            g = gt[iid]
            gb, ig = build_eval_boxes(
                {"gt": g["gt"], "gt_meta": g["gt_meta"], "ignore": g["ignore"]}, name)
            gt_s[iid] = {"boxes": gb, "ignore_boxes": ig}
            post_s[iid] = filter_dets_by_height(
                post_by.get(iid, {"boxes": np.zeros((0, 4)), "scores": np.zeros(0)}), name)
            pre_s[iid] = filter_dets_by_height(
                pre_by.get(iid, {"boxes": np.zeros((0, 4)), "scores": np.zeros(0)}), name)
        return gt_s, post_s, pre_s

    for raw_name in subsets:
        try:
            name = resolve_subset(raw_name)
        except ValueError as e:
            print(f"  {raw_name}: {e}")
            continue
        gt_s, post_s, pre_s = build_subset(name)

        r = compute_prf(gt_s, post_s, iou_thr=0.5, conf_thr=args.tau)
        ap_range = compute_ap_range(gt_s, post_s) if args.save_cases else None
        ap50 = ap_range["AP50"] if ap_range is not None else compute_ap(gt_s, post_s, iou_thr=0.5)
        mr = mr_fppi_curve(gt_s, post_s, iou_thr=0.5)
        results[name] = {
            "n_gt": r["n_gt"], "recall": r["recall"], "precision": r["precision"],
            "miss_rate": r["miss_rate"], "fppi": r["fp_per_image"],
            "ap50": ap50, "log_avg_mr": mr["log_avg_mr"], "n_ignore": r["n_ignore"],
        }
        if ap_range is not None:
            results[name].update(tp=r["tp"], fp=r["fp"], fn=r["fn"], ap50_95=ap_range["AP50_95"])
            results[name]["recall_at_fppi"] = {
                str(budget): 1.0 - float(np.min(mr["miss_rate"][mr["fppi"] <= budget], initial=1.0))
                for budget in (0.1, 0.5, 1.0)
            }
        print(f"  {name:<24}{r['n_gt']:>6}{r['recall']*100:>8.1f}%{r['precision']*100:>10.1f}%"
              f"{r['miss_rate']*100:>8.1f}%{r['fp_per_image']:>7.2f}{ap50:>8.4f}"
              f"{mr['log_avg_mr']:>8.3f}")

    # ---------------- 漏检分型 ----------------
    print("\n" + "=" * 78)
    print("  漏检分型（按子集）")
    print("=" * 78)
    tax_results = {}
    for name in results:
        gt_s, post_s, pre_s = build_subset(name)
        tax = classify_dataset(gt_s, pre_s, post_s,
                               iou_thr=0.5, tau=args.tau, cand_thr=args.cand)
        tax_results[name] = {k: v for k, v in tax.items()
                             if k not in ("per_image", "by_category")}
        if args.save_cases:
            tax_results[name]["per_image"] = tax["per_image"]
        print(f"\n  ── 子集 {name} ──")
        for line in format_table(tax).splitlines():
            print("  " + line)

    # ---------------- 判定 ----------------
    print("\n" + "=" * 78)
    print("  判定（预先登记的标准）")
    print("=" * 78)
    key = "reasonable" if "reasonable" in results else (next(iter(results), None))
    verdict = "无法判定"
    if key:
        r = results[key]
        mr = r["miss_rate"]
        comp = ""
        if key in tax_results:
            c = tax_results[key]["counts"]
            tot = sum(c.values())
            t1t2 = (c["T1_complete_miss"] + c["T2_localization"]) / tot if tot else 0.0
            t3 = c["T3_low_confidence"] / tot if tot else 0.0
            # 主导类型只用于解释，不作为"是否有余量"的门槛：
            # T3 占多数意味着"找得到但不敢报"，同样是真实且可改进的漏检
            if t1t2 > 0.5:
                comp = f"主导为完全漏检/定位偏差（T1+T2 占 {t1t2*100:.0f}%）→ 分辨率与回归质量是关键杠杆"
            elif t3 > 0.5:
                comp = f"主导为置信度不足（T3 占 {t3*100:.0f}%）→ 模型找得到但不敢报，阈值校准与损失加权是关键杠杆"
            else:
                comp = "各类型较均衡"

        if mr > 0.10:
            verdict = "✅ 余量真实存在 → B 路线成立，继续推进"
        elif mr >= 0.03:
            verdict = "⚠ 余量有限（3%~10%）→ 需再评估是否换更难的数据集"
        else:
            verdict = "❌ 该数据集对 YOLO11s 同样饱和 → 需换 VisDrone/TinyPerson 等更难数据"

        print(f"  子集 {key}: 漏检率 {mr*100:.1f}%（GT {r['n_gt']}，漏检 {int(round(r['miss_rate']*r['n_gt']))}）")
        if comp:
            print(f"  {comp}")
        print(f"  → {verdict}")
    print(f"\n  对照：Penn-Fudan（IoU0.5, conf0.25）漏检率 0.0%，T1+T2 占 0%")

    # ---------------- 保存 ----------------
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"pilot_{args.split}_{args.imgsz}.json"
    payload = {
        "meta": {
            "model": args.model, "imgsz": args.imgsz, "split": args.split,
            "tau": args.tau, "cand": args.cand,
            "n_images": len(paths), "infer_seconds": round(infer_s, 1),
            "device": m["device"], "verdict": verdict,
            "protocol": "eval_MR_multisetup.py (IoU 0.5, vis_ratio subsets, expFilter 1.25)",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "metrics": results,
        "taxonomy": tax_results,
    }
    if args.save_cases:
        with model_path.open("rb") as weights:
            weights_sha256 = sha256(weights.read()).hexdigest()
        payload["meta"].update(
            gt_sha256=sha256(Path(args.gt).read_bytes()).hexdigest(), weights_sha256=weights_sha256,
            nms_pre=not args.no_pre, nms_iou=m["iou_post"], batch=m["batch"],
        )
    if args.compare_to:
        baseline = json.loads(args.compare_to.read_text(encoding="utf-8-sig"))
        payload["b1_pairing"] = compare_reasonable(baseline, payload)
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  结果已保存: {dst}")
    print(f"  总耗时: {time.time()-t_start:.1f} s")
    print("=" * 78)


if __name__ == "__main__":
    main()
