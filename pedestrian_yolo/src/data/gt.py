# -*- coding: utf-8 -*-
"""
GT 与预测缓存的统一读写。

约定
----
- 图像以 **stem** 为键（如 "FudanPed00001"）。
- 框统一为绝对像素坐标 (x1, y1, x2, y2)。
- GT 额外携带 `tiers`（original / added），用于标注层级分层。
- 预测缓存同时保存 NMS 前（pre）与 NMS 后（post）结果，
  二者之差即被 NMS 抑制的框，用于隔离 T4。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROC = Path("data/processed")


# ------------------------------------------------------------------ GT
def load_gt(root: Path | str = ".") -> Dict[str, Dict]:
    """
    读取 data/processed/gt.json，返回
        stem -> {"boxes": (K,4) float, "tiers": List[str], "width": int, "height": int}
    """
    root = Path(root)
    p = root / PROC / "gt.json"
    if not p.exists():
        raise FileNotFoundError(
            f"缺少 {p}，请先运行: python src/data/prepare.py --root ."
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for stem, rec in raw.items():
        out[stem] = {
            "boxes": np.asarray(rec["boxes"], dtype=np.float64).reshape(-1, 4),
            "tiers": list(rec.get("tiers", ["original"] * len(rec["boxes"]))),
            "width": int(rec["width"]),
            "height": int(rec["height"]),
        }
    return out


def subset_gt(gt: Dict[str, Dict], stems: List[str]) -> Dict[str, Dict]:
    """按 stem 列表取 GT 子集。"""
    return {s: gt[s] for s in stems if s in gt}


def gt_boxes_only(gt: Dict[str, Dict]) -> Dict[str, Dict]:
    """裁剪为评价内核需要的 {boxes} 形式。"""
    return {k: {"boxes": v["boxes"]} for k, v in gt.items()}


def filter_gt_by_tier(
    gt: Dict[str, Dict], tier: str = "all"
) -> Dict[str, Dict]:
    """
    按标注层级过滤 GT。

    tier: "all" | "original" | "added"
    """
    if tier == "all":
        return {k: {"boxes": v["boxes"]} for k, v in gt.items()}

    out = {}
    for stem, rec in gt.items():
        mask = np.array([t == tier for t in rec["tiers"]], dtype=bool)
        out[stem] = {"boxes": rec["boxes"][mask]}
    return out


# ------------------------------------------------------------------ 划分
def load_split(root: Path | str, fold: int, split: str) -> List[str]:
    """读取 data/processed/splits/fold{k}_{split}.txt（stem 列表）。"""
    p = Path(root) / PROC / "splits" / f"fold{fold}_{split}.txt"
    if not p.exists():
        raise FileNotFoundError(f"缺少划分文件: {p}")
    return [s.strip() for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]


# ------------------------------------------------------------------ 预测缓存
def _json_default(o):
    """让 numpy 类型可被 json 序列化。"""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return round(float(o), 6)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"不可序列化类型: {type(o).__name__}")


def _round_boxes(images: Dict[str, Dict], ndigits: int = 2) -> Dict[str, Dict]:
    """降低坐标精度，显著减小缓存体积（对指标无实质影响）。"""
    out = {}
    for stem, rec in images.items():
        r = dict(rec)
        for key in ("pre", "post"):
            if key in r and isinstance(r[key], dict):
                d = dict(r[key])
                if isinstance(d.get("boxes"), np.ndarray):
                    d["boxes"] = np.round(d["boxes"], ndigits)
                if isinstance(d.get("scores"), np.ndarray):
                    d["scores"] = np.round(d["scores"], 6)
                r[key] = d
        out[stem] = r
    return out


def save_predictions(
    path: Path | str,
    images: Dict[str, Dict],
    meta: Dict,
) -> Path:
    """把预测结果写为 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "images": _round_boxes(images)}
    path.write_text(
        json.dumps(payload, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    return path


def load_predictions(path: Path | str) -> Dict[str, Dict]:
    """读取预测缓存，返回 {"meta":..., "images": {stem: {...}}}。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"预测缓存不存在: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def preds_to_arrays(images: Dict[str, Dict], key: str = "post") -> Dict[str, Dict]:
    """
    把缓存的某一侧（pre / post）转成评价内核需要的 {boxes, scores}。
    """
    out = {}
    for stem, rec in images.items():
        d = rec.get(key, {})
        boxes = np.asarray(d.get("boxes", []), dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(d.get("scores", []), dtype=np.float64).reshape(-1)
        out[stem] = {"boxes": boxes, "scores": scores}
    return out
