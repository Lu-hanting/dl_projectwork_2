# -*- coding: utf-8 -*-
"""
把 CityPersons 转成 Ultralytics 可直接训练的目录结构。

为什么需要这一步
----------------
Ultralytics 从图像路径推导标签路径：把路径里的 `/images/` 换成 `/labels/`。
本项目原先把标签平铺在 `labels_train/`，与图像目录不构成这种对应关系，
训练时**一张标签都找不到**（不会报错，只会静默地当成"无目标"训练）。

因此这里建标准结构：

    J:/cp_yolo/
    ├── images/train  →  联接（junction）到 leftImg8bit/train
    ├── images/val    →  联接（junction）到 leftImg8bit/val
    ├── labels/train/<city>/<id>.txt
    ├── labels/val/<city>/<id>.txt
    └── citypersons.yaml

**用目录联接而非复制**：省 10 GB 空间，且不产生第二份数据。
放在 ASCII 盘符（默认 J:）而非项目目录，因为 cv2.imread 读不了中文路径。

用法:
    python scripts/make_citypersons_yolo.py \
        --gt-dir data/citypersons/processed \
        --img-root J:/dataset/leftImg8bit_trainvaltest/leftImg8bit \
        --out J:/cp_yolo
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.citypersons import load_prepared  # noqa: E402


def make_junction(link: Path, target: Path) -> None:
    """建目录软链（Linux）或目录联接（Windows）。已存在则跳过。"""
    if link.exists() or link.is_symlink():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        r = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"建联接失败 {link} -> {target}: {r.stdout} {r.stderr}")
    else:
        link.symlink_to(target.resolve(), target_is_directory=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", default="data/citypersons/processed")
    ap.add_argument("--img-root", required=True, help="leftImg8bit 根目录")
    ap.add_argument("--out", default="J:/cp_yolo", help="输出根（必须 ASCII）")
    args = ap.parse_args()

    gt_dir = ROOT / args.gt_dir
    out = Path(args.out)
    img_root = Path(args.img_root)

    if any(ord(c) > 127 for c in str(out)):
        sys.exit(f"输出路径必须 ASCII（cv2 限制）: {out}")

    print("=" * 70)
    print(f"  GT 目录 : {gt_dir}")
    print(f"  图像根  : {img_root}")
    print(f"  输出    : {out}")
    print("=" * 70)

    n_total = 0
    for split in ("train", "val"):
        gt_file = gt_dir / f"gt_{split}.json"
        if not gt_file.exists():
            print(f"  ! 跳过 {split}：缺 {gt_file.name}")
            continue
        gt = load_prepared(gt_file)

        # 图像目录用联接，不复制（省 10 GB）
        make_junction(out / "images" / split, img_root / split)
        print(f"  images/{split} → 联接已就绪")

        # 标签按 {split}/{city}/{id}.txt 写出，与图像路径一一对应
        lbl_dir = out / "labels" / split
        if lbl_dir.exists():
            shutil.rmtree(lbl_dir)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        n_img, n_box, n_empty = 0, 0, 0
        img_list = []
        for image_id, rec in gt.items():
            city = image_id.split("_")[0]
            (lbl_dir / city).mkdir(parents=True, exist_ok=True)
            W, H = rec["width"], rec["height"]
            lines = []
            for x1, y1, x2, y2 in rec["gt"]:
                cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                if bw > 0 and bh > 0:
                    lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            if not lines:
                n_empty += 1
            n_box += len(lines)
            # 标签文件名必须与**图像文件名主干**一致（含 _leftImg8bit）：
            # Ultralytics 由图像路径替换 /images/→/labels/ 并换扩展名得到标签路径，
            # 少这个后缀就一张都对不上。
            (lbl_dir / city / f"{image_id}_leftImg8bit.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            # 图像列表必须写**字面**路径（含 /images/ 组件）且用 Windows 原生分隔符：
            # img2label_paths 按 os.sep（反斜杠）切分，正斜杠不会触发替换。
            img_list.append(str(out / "images" / split / city / f"{image_id}_leftImg8bit.png"))
            n_img += 1

        lst_dir = out / "lists"
        lst_dir.mkdir(parents=True, exist_ok=True)
        (lst_dir / f"{split}.txt").write_text("\n".join(img_list) + "\n", encoding="utf-8")
        print(f"  labels/{split}: {n_img} 个标签文件（{n_box} 个框，{n_empty} 个空）")
        print(f"  lists/{split}.txt: {len(img_list)} 行")
        n_total += n_img

    # 数据集 yaml —— 用 txt 列表而非目录，原因见上
    yaml_text = (
        "# CityPersons for Ultralytics YOLO (single class: pedestrian)\n"
        "# 由 scripts/make_citypersons_yolo.py 生成\n"
        "# train/val 用 txt 列表（不是目录）：列表里保留了 /images/ 组件，\n"
        "# 否则 Ultralytics 解析联接后路径变化，会找不到标签。\n"
        "# 注意：ignore 区域未写入标签（YOLO 格式无此概念），训练时被当作背景\n"
        f"path: {out.as_posix()}\n"
        "train: lists/train.txt\n"
        "val: lists/val.txt\n"
        "names:\n"
        "  0: pedestrian\n"
    )
    yaml_path = out / "citypersons.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"\n  数据集配置: {yaml_path}")
    print("=" * 70)
    print(f"  共 {n_total} 张。训练示例:")
    print(f"    python scripts\\train.py --data {yaml_path.as_posix()} --epochs 100 --imgsz 640")
    print("=" * 70)


if __name__ == "__main__":
    main()
