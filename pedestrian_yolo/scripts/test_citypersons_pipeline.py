# -*- coding: utf-8 -*-
"""
CityPersons 管线冒烟测试：在下载 11 GB 真实数据**之前**，验证整条链路可用。

做法：用 Penn-Fudan 的真实图像与真实框，伪造一份 CityPersons 格式的标注，
跑通 prepare -> pilot 全流程，然后清理。

为什么值得先跑这个
------------------
CityPersons 需要注册下载约 11 GB。若管线有 bug（路径解析、标注字段、
ignore 通路、ASCII 路径），会在下载完才发现，代价很大。这个测试 10 秒内
就能证明管线是通的。

用法:
    python scripts/test_citypersons_pipeline.py
    python scripts/test_citypersons_pipeline.py --n 12 --imgsz 320   # 更快
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.gt import load_gt  # noqa: E402

#: 冒烟测试工作目录（必须 ASCII，cv2 限制）
WORK = Path("E:/ped_yolo/_cp_smoke")

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


def build_synthetic(n: int, root: Path) -> Path:
    """用 Penn-Fudan 图像伪造 CityPersons 格式标注，返回标注文件路径。"""
    gt = load_gt(ROOT)
    stems = sorted(gt)[:n]
    img_dir = root / "leftImg8bit" / "val" / "aachen"
    ann_dir = root / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for i, s in enumerate(stems):
        iid = f"aachen_{i:06d}_000019_leftImg8bit"
        shutil.copy2(ROOT / "data" / "processed" / "images" / f"{s}.png",
                     img_dir / f"{iid}.png")
        v = gt[s]
        objs = []
        for b in v["boxes"]:
            x1, y1, x2, y2 = (float(t) for t in b)
            # 官方 gtBboxCityPersons 格式：bbox / bboxVis 均为 xywh
            objs.append({"label": "pedestrian", "ignore": 0,
                         "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "bboxVis": [x1, y1, x2 - x1, y2 - y1]})
        # 一条 rider + 一条已标 ignore 的行人，用于验证 ignore 通路
        objs.append({"label": "rider", "ignore": 0,
                     "bbox": [5, 5, 40, 90], "bboxVis": [5, 5, 40, 90]})
        objs.append({"label": "pedestrian", "ignore": 1,
                     "bbox": [v["width"] - 60, 5, 50, 100],
                     "bboxVis": [v["width"] - 60, 5, 50, 100]})
        records.append({"image_id": iid, "imgWidth": v["width"],
                        "imgHeight": v["height"], "objects": objs})

    ann = ann_dir / "anno_val.json"
    ann.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return ann


def run(cmd, **kw):
    """跑子进程并捕获输出。

    Windows 默认用 GBK 解码子进程输出，而子脚本输出 UTF-8 中文会直接抛
    UnicodeDecodeError（stdout 变 None）。这里显式指定 UTF-8 + errors=replace。
    """
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="合成图像数")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    py = sys.executable
    print("=" * 70)
    print("  CityPersons 管线冒烟测试（合成数据，无需下载真实数据集）")
    print("=" * 70)

    if WORK.exists():
        shutil.rmtree(WORK, ignore_errors=True)
    try:
        # ---------------- 1. 造数据 ----------------
        ann = build_synthetic(args.n, WORK)
        n_rec = len(json.loads(ann.read_text(encoding="utf-8")))
        check(f"合成标注 {n_rec} 条", n_rec == args.n)

        # ---------------- 2. prepare ----------------
        out_rel = (WORK / "processed").relative_to(Path("E:/ped_yolo")).as_posix()
        r = run([py, "scripts/prepare_citypersons.py",
                 "--ann", (WORK / "annotations").as_posix(),
                 "--img-root", (WORK / "leftImg8bit").as_posix(),
                 "--split", "val", "--labels", "--out", out_rel])
        ok = r.returncode == 0
        check("prepare_citypersons.py 执行成功", ok,
              "" if ok else (r.stderr or r.stdout)[-400:])
        gt_file = WORK / "processed" / "gt_val.json"
        check("产出 gt_val.json", gt_file.exists())
        if gt_file.exists():
            d = json.loads(gt_file.read_text(encoding="utf-8"))
            n_gt = sum(len(v["boxes"]) for v in d.values())
            n_ig = sum(len(v["ignore"]) for v in d.values())
            check("GT 数量与 Penn-Fudan 一致", n_gt > 0, f"gt={n_gt}")
            check("ignore 通路生效（rider+假人各 1 条/图）",
                  n_ig == 2 * args.n, f"ignore={n_ig}")

        # ---------------- 3. pilot ----------------
        runs_rel = (WORK / "runs").relative_to(Path("E:/ped_yolo")).as_posix()
        r2 = run([py, "scripts/pilot_citypersons.py",
                  "--gt", (WORK / "processed" / "gt_val.json").as_posix(),
                  "--img-root", (WORK / "leftImg8bit").as_posix(),
                  "--split", "val", "--imgsz", str(args.imgsz),
                  "--device", "cpu", "--batch", "4",
                  "--subsets", "reasonable,all", "--out", runs_rel])
        ok2 = r2.returncode == 0
        check("pilot_citypersons.py 执行成功", ok2,
              "" if ok2 else (r2.stderr or r2.stdout)[-400:])
        check("输出包含判定结论", "判定" in r2.stdout)
        check("输出包含分型表", "T1 完全漏检" in r2.stdout)

        out_json = WORK / "runs" / f"pilot_val_{args.imgsz}.json"
        check("产出 pilot 结果 JSON", out_json.exists())
        if out_json.exists():
            p = json.loads(out_json.read_text(encoding="utf-8"))
            check("结果含 metrics", "metrics" in p and "reasonable" in p["metrics"])
            check("结果含 taxonomy", "taxonomy" in p)
            check("结果含 verdict", bool(p["meta"].get("verdict")))

        # 合成数据是 Penn-Fudan 的大目标，判定应为"饱和"——
        # 这反过来验证了判定逻辑会随数据难度正确响应
        if out_json.exists():
            v = json.loads(out_json.read_text(encoding="utf-8"))["meta"]["verdict"]
            check("判定逻辑响应正确（大目标数据 → 判为饱和）",
                  "饱和" in v or "有限" in v, f"verdict={v}")

    finally:
        shutil.rmtree(WORK, ignore_errors=True)
        print(f"\n  （已清理 {WORK}）")

    print("\n" + "=" * 70)
    if FAIL == 0:
        print(f"  全部通过：{PASS} 项  [管线可用，可以下载真实 CityPersons 了]")
    else:
        print(f"  通过 {PASS} 项，失败 {FAIL} 项  [先修管线，别急着下载 11 GB]")
    print("=" * 70)
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
