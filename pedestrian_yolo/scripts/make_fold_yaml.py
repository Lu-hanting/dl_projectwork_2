# -*- coding: utf-8 -*-
"""
为每一折生成 Ultralytics 数据集 yaml。

关键：Windows 下 cv2.imread 无法读取含中文的绝对路径，因此 yaml 与图像列表
统一使用 ASCII 联接路径（默认 E:/ped_yolo/...），而划分文件仍从项目真实目录读取。

用法:
    python scripts/make_fold_yaml.py --folds 5
    python scripts/make_fold_yaml.py --ascii-root E:/ped_yolo
"""
from __future__ import annotations

import argparse
from pathlib import Path

ASCII_ROOT = Path("E:/ped_yolo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="项目真实根目录（可含中文）")
    ap.add_argument("--ascii-root", default=str(ASCII_ROOT),
                    help="指向项目根的 ASCII 联接路径（cv2 可读）")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    ascii_root = Path(args.ascii_root)
    proc = root / "data" / "processed"
    ascii_proc = ascii_root / "data" / "processed"

    if any(ord(c) > 127 for c in str(ascii_proc)):
        raise SystemExit(
            f"ASCII 路径仍含非 ASCII 字符: {ascii_proc}\n"
            "请先创建联接: New-Item -ItemType Junction -Path E:\\ped_yolo -Target <项目根>"
        )
    if not ascii_proc.exists():
        raise SystemExit(f"ASCII 路径不可访问: {ascii_proc}（请检查联接是否已创建）")

    split_dir = proc / "splits"
    list_dir = proc / "lists"
    list_dir.mkdir(parents=True, exist_ok=True)

    for k in range(1, args.folds + 1):
        counts = {}
        for name in ("train", "val", "test"):
            stems = [s.strip() for s in
                     (split_dir / f"fold{k}_{name}.txt").read_text(encoding="utf-8").splitlines()
                     if s.strip()]
            paths = []
            for s in stems:
                p_ascii = ascii_proc / "images" / f"{s}.png"
                if not p_ascii.exists():
                    raise FileNotFoundError(f"图像不可访问: {p_ascii}")
                paths.append(p_ascii.as_posix())
            (list_dir / f"fold{k}_{name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
            counts[name] = len(paths)

        yaml_text = (
            f"# auto-generated: Penn-Fudan fold{k} (single class: person)\n"
            f"# NOTE: path must stay ASCII (cv2 cannot read non-ASCII abs paths on Windows)\n"
            f"path: {ascii_proc.as_posix()}\n"
            f"train: lists/fold{k}_train.txt\n"
            f"val: lists/fold{k}_val.txt\n"
            f"test: lists/fold{k}_test.txt\n"
            f"names:\n"
            f"  0: person\n"
        )
        (proc / f"fold{k}.yaml").write_text(yaml_text, encoding="utf-8")
        print(f"fold{k}.yaml  train={counts['train']} val={counts['val']} test={counts['test']}")

    print(f"\nyaml 已生成: {proc}")
    print(f"训练时使用 ASCII 路径: {ascii_root}")


if __name__ == "__main__":
    main()
