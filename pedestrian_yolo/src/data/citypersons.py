# -*- coding: utf-8 -*-
"""
CityPersons 标注解析、官方评测子集、ignore 区域构造。

本模块的协议**严格对齐官方评测脚本**
`eval_MR_multisetup.py`（cvgroup-njust/CityPersons），关键定义：

    HtRng  = [[50, inf], [50, 75], [50, inf], [20, inf]]
    VisRng = [[0.65, inf], [0.65, inf], [0.2, 0.65], [0.2, inf]]
    Setup  = ['Reasonable', 'Reasonable_small', 'Reasonable_occ=heavy', 'All']

**注意两个容易搞错的点**（本模块初版曾在此出错）：

1. 子集过滤用的是 **可见比 vis_ratio = 可见面积/完整面积**，不是遮挡比。
   Reasonable 要求 `vis_ratio ≥ 0.65`，等价于 `遮挡比 ≤ 0.35` —— 这才是原论文
   正文写的 "occlusion ratio [0, 0.35]"。若按遮挡比 0.65 去筛，子集会大一圈。
2. 检测框也要按高度区间过滤，且带 1.25 倍容差（`expFilter`）：
   `min_h/1.25 ≤ det_height < max_h*1.25`。漏掉这步会让 MR 偏低。

支持的标注来源（自动识别）
--------------------------
(a) **COCO 风格 JSON**：`evaluation/val_gt.json`（官方仓库自带，仅 val，911 KB）
    —— 最省事，推荐先用它跑通
(b) **gtBboxCityPersons**：`gtBbox_cityPersons_trainval.zip` 解压后每图一个 JSON
    （cityscapes packageID=28，2.2 MB），字段 bbox/bboxVis（xywh）
(c) **gtFine polygons**：`gtFine_trainvaltest.zip`，仅有可见区域多边形，
    可见比无法按官方定义计算，改用 GT 间交叠估计（精度下降，须在论文声明）
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ------------------------------------------------------------------ 官方评测协议
#: 官方四个评测子集：(min_h, max_h, min_vis, max_vis)
#: 来源：eval_MR_multisetup.py 的 HtRng / VisRng / SetupLbl
SUBSETS = {
    "reasonable":           dict(min_h=50.0, max_h=np.inf, min_vis=0.65, max_vis=np.inf),
    "reasonable_small":     dict(min_h=50.0, max_h=75.0,   min_vis=0.65, max_vis=np.inf),
    "reasonable_occ_heavy": dict(min_h=50.0, max_h=np.inf, min_vis=0.20, max_vis=0.65),
    "all":                  dict(min_h=20.0, max_h=np.inf, min_vis=0.20, max_vis=np.inf),
}

#: 常用别名（含旧版本命名），统一映射到官方键
SUBSET_ALIASES = {
    "reasonable": "reasonable",
    "reasonable_small": "reasonable_small",
    "reasonable_occ=heavy": "reasonable_occ_heavy",
    "reasonable_occheavy": "reasonable_occ_heavy",
    "all": "all",
    "small": "reasonable_small",
    "heavy": "reasonable_occ_heavy",
}

#: 官方检测框高度过滤的容差倍数
EXP_FILTER = 1.25

#: 官方类别：1=pedestrian 参与 GT，其余全部进 ignore
GT_CATEGORY_ID = 1
CATEGORY_NAMES = {
    1: "pedestrian", 2: "rider", 3: "sitting person",
    4: "other person", 5: "people group", 0: "ignore region",
}

#: 允许作为"行人"标签的字符串
PEDESTRIAN_LABELS = {"pedestrian", "pedestrians", "person"}

#: Cityscapes gtFine 回退路径的标签集合
GTFINE_GT_LABELS = {"person"}
GTFINE_IGNORE_LABELS = {"person group", "rider", "rider group"}

#: 从文件名剥掉的后缀，用于还原 image_id
_ID_SUFFIXES = (
    "_gtBboxCityPersons", "_gtFine_polygons", "_gtFine_instanceIds",
    "_gtFine_labelIds", "_gtFine_color", "_leftImg8bit",
)


def resolve_subset(name: str) -> str:
    """把别名解析为官方子集键。"""
    key = str(name).strip().lower()
    if key in SUBSETS:
        return key
    if key in SUBSET_ALIASES:
        return SUBSET_ALIASES[key]
    raise ValueError(f"未知子集 {name}，可选: {sorted(set(SUBSET_ALIASES))}")


# ------------------------------------------------------------------ 工具
def _strip_id_suffix(name: str) -> str:
    """把 `aachen_000000_000019_gtBboxCityPersons` / `..._leftImg8bit.png` 还原为 image_id。"""
    s = str(name).strip()
    # 先去掉图片扩展名：val_gt.json 的 im_name 带 ".png"，不先去掉会让后缀匹配全部失效
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
        if s.endswith(ext):
            s = s[: -len(ext)]
            break
    changed = True
    while changed:
        changed = False
        for suf in _ID_SUFFIXES:
            if s.endswith(suf):
                s = s[: -len(suf)]
                changed = True
    return s


def _box_from_obj(
    o: Dict, visible: bool = False, allow_zero: bool = False
) -> Optional[Tuple[float, float, float, float]]:
    """
    从 object 取框，统一为 (x1,y1,x2,y2)。**按字段名区分坐标约定，不做猜测**：

        x1/y1/x2/y2 或 x1v/y1v/x2v/y2v  → 已是 xyxy
        bbox / bboxVis                   → xywh（Cityscapes / CityPersons 惯例）
        box                              → xyxy

    allow_zero=True 时允许零面积框。可见框需要它：`bboxVis` 宽度为 0 表示
    **完全被遮挡**（可见面积 0），这是有意义的取值，不能当作"无信息"丢弃。
    """
    xyxy_keys = [("x1v", "y1v", "x2v", "y2v"), ("x1", "y1", "x2", "y2")] if visible \
        else [("x1", "y1", "x2", "y2")]
    xywh_keys = ["bboxVis"] if visible else ["bbox"]

    for k in xyxy_keys:
        if all(kk in o for kk in k):
            x1, y1, x2, y2 = (float(o[kk]) for kk in k)
            if allow_zero:
                if x2 >= x1 and y2 >= y1:
                    return (x1, y1, x2, y2)
            elif x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)

    for key in xywh_keys:
        b = o.get(key)
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            x, y, w, h = (float(v) for v in b[:4])
            if allow_zero:
                if w >= 0 and h >= 0:
                    return (x, y, x + w, y + h)
            elif w > 0 and h > 0:
                return (x, y, x + w, y + h)

    if "box" in o:
        b = o["box"]
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            x1, y1, x2, y2 = (float(v) for v in b[:4])
            if x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)
    return None


def _polygon_box(poly) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(poly, (list, tuple)) or not poly:
        return None
    try:
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
    except (TypeError, ValueError, IndexError):
        return None
    return (min(xs), min(ys), max(xs), max(ys)) if xs else None


def vis_ratio_of(o: Dict, full: Tuple[float, float, float, float]) -> Optional[float]:
    """
    取可见比 = 可见面积 / 完整面积。**确实没有可见信息时**才返回 None。

    优先级：vis_ratio 字段 → occlusion 字段取反 → bboxVis 推算。
    注意 `bboxVis` 宽度为 0 表示完全被遮挡（可见面积 0），返回 0.0 而非 None。
    """
    if o.get("vis_ratio") is not None:
        try:
            return float(np.clip(float(o["vis_ratio"]), 0.0, 1.0))
        except (TypeError, ValueError):
            pass
    if o.get("occlusion") is not None:
        try:
            return float(np.clip(1.0 - float(o["occlusion"]), 0.0, 1.0))
        except (TypeError, ValueError):
            pass
    # allow_zero：退化可见框（宽或高为 0）是合法信息，代表完全遮挡
    vis = _box_from_obj(o, visible=True, allow_zero=True)
    if vis is None:
        return None
    fa = max((full[2] - full[0]) * (full[3] - full[1]), 1e-9)
    va = max((vis[2] - vis[0]) * (vis[3] - vis[1]), 0.0)
    return float(np.clip(va / fa, 0.0, 1.0))


def _is_gtfine_record(rec: Dict) -> bool:
    objs = rec.get("objects") or []
    if not objs:
        return False
    first = objs[0]
    return isinstance(first, dict) and "polygon" in first and "bbox" not in first


def estimate_occlusion_from_overlap(boxes: Sequence[Tuple[float, float, float, float]]) -> List[float]:
    """
    用同图 GT 框之间的最大交叠比估计遮挡（仅在无可见框信息时使用）。

    局限：只反映"标注间遮挡"，且会**低估**真实遮挡（可见框被遮挡时本身已变小）。
    """
    n = len(boxes)
    out = [0.0] * n
    for i in range(n):
        x1, y1, x2, y2 = boxes[i]
        area = max((x2 - x1) * (y2 - y1), 1e-9)
        best = 0.0
        for j in range(n):
            if i == j:
                continue
            a1, b1, a2, b2 = boxes[j]
            iw = max(0.0, min(x2, a2) - max(x1, a1))
            ih = max(0.0, min(y2, b2) - max(y1, b1))
            best = max(best, (iw * ih) / area)
        out[i] = float(np.clip(best, 0.0, 1.0))
    return out


# ------------------------------------------------------------------ 读取
def _iter_records(obj) -> List[Dict]:
    """把任意布局的 JSON 归一化为记录列表。"""
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict)]
    if isinstance(obj, dict):
        if "images" in obj and "annotations" in obj:
            raise ValueError("COCO_COCO")   # 由 load_coco_annotations 处理
        for key in ("annotations", "images", "records", "data"):
            if key in obj and isinstance(obj[key], list):
                return [r for r in obj[key] if isinstance(r, dict)]
        if "objects" in obj:
            return [obj]
        vals = [v for v in obj.values() if isinstance(v, dict) and "objects" in v]
        if vals:
            return vals
    raise ValueError(
        "无法识别的标注布局。支持：\n"
        "  (a) COCO 风格 {images, annotations, categories}（官方 val_gt.json）\n"
        "  (b) gtBboxCityPersons 每图一个 JSON（含 objects/bbox/bboxVis）\n"
        "  (c) gtFine polygons（含 objects/polygon）"
    )


def load_coco_annotations(path: str | Path) -> List[Dict]:
    """
    读官方 `evaluation/val_gt.json`（COCO 风格），转成统一记录格式。

    该文件字段：images[{id, im_name, height, width}]、
    annotations[{image_id, category_id, bbox(xywh), vis_bbox(xywh), height, vis_ratio, ignore}]。
    """
    d = json.loads(Path(path).read_text(encoding="utf-8", errors="ignore"))
    if not (isinstance(d, dict) and "images" in d and "annotations" in d):
        raise ValueError(f"不是 COCO 风格 JSON: {path}")

    imgs = {im["id"]: im for im in d["images"]}
    cat_name = {c["id"]: c.get("name", "") for c in d.get("categories", [])}
    by_img = defaultdict(list)
    for a in d["annotations"]:
        by_img[a["image_id"]].append(a)

    records = []
    for iid, im in imgs.items():
        objs = []
        for a in by_img.get(iid, []):
            name = str(cat_name.get(a.get("category_id"), "")).strip().lower()
            bbox = a.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            x, y, w, h = (float(v) for v in bbox[:4])
            if w <= 0 or h <= 0:
                continue
            o = {
                "label": "pedestrian" if name == "pedestrian" else name,
                "ignore": int(a.get("ignore", 0) or a.get("iscrowd", 0) or 0),
                "bbox": [x, y, w, h],
            }
            if a.get("vis_bbox"):
                o["bboxVis"] = list(a["vis_bbox"])
            if a.get("vis_ratio") is not None:
                o["vis_ratio"] = a["vis_ratio"]
            objs.append(o)
        records.append({
            "image_id": _strip_id_suffix(im.get("im_name") or str(iid)),
            "imgWidth": im.get("width"), "imgHeight": im.get("height"),
            "objects": objs,
        })
    return records


def load_annotations(path: str | Path) -> List[Dict]:
    """
    读取 CityPersons 标注，返回记录列表。**自动识别** COCO 风格 / 目录 / 单文件列表。

    path 可以是 .json 文件，也可以是目录（目录下所有 .json 会合并）。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"标注路径不存在: {path}")

    if path.is_file():
        try:
            return load_coco_annotations(path)
        except ValueError:
            obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            recs = _iter_records(obj)
            for r in recs:
                if r.get("image_id"):
                    r["image_id"] = _strip_id_suffix(r["image_id"])
            return recs

    files = sorted(path.rglob("*.json"))
    if not files:
        raise FileNotFoundError(f"目录下没有 .json: {path}")
    records: List[Dict] = []
    for f in files:
        obj = json.loads(f.read_text(encoding="utf-8", errors="ignore"))
        try:
            recs = _iter_records(obj)
        except ValueError:
            recs = []
        if not recs:
            continue
        for r in recs:
            if not r.get("image_id"):
                r["image_id"] = f.stem
            r["image_id"] = _strip_id_suffix(r["image_id"])
        records.extend(recs)
    return records


# ------------------------------------------------------------------ 解析单条记录
def parse_record(rec: Dict) -> Dict:
    """
    解析单条记录（自动识别 CityPersons / gtFine）。

    返回:
        {
          "image_id", "width", "height",
          "gt":       [(x1,y1,x2,y2), ...]        有效行人框
          "gt_meta":  [{height, width, vis_ratio, occlusion}, ...]
          "ignore":   [(x1,y1,x2,y2), ...]        ignore 区域框
          "source":   "citypersons" | "gtfine",
          "vis_known": bool                        可见比是否为官方定义所得
        }
    """
    image_id = _strip_id_suffix(rec.get("image_id") or rec.get("id") or rec.get("name") or "")
    if not image_id:
        raise ValueError("记录缺少 image_id")

    W = rec.get("imgWidth") or rec.get("width")
    H = rec.get("imgHeight") or rec.get("height")

    gtfine = _is_gtfine_record(rec)
    gt, gt_meta, ignore = [], [], []
    unknown_vis: List[int] = []   # 仅这些 GT 的可见比需要估计，其余保留原值

    for o in rec.get("objects", []) or []:
        label = str(o.get("label", "")).strip().lower()

        if gtfine:
            if label not in GTFINE_GT_LABELS and label not in GTFINE_IGNORE_LABELS:
                continue
            box = _box_from_obj(o, visible=False) or _polygon_box(o.get("polygon"))
            if box is None:
                continue
            if label in GTFINE_GT_LABELS:
                gt.append(box)
                gt_meta.append({"height": box[3] - box[1], "width": box[2] - box[0],
                                "vis_ratio": 1.0, "occlusion": 0.0})
                unknown_vis.append(len(gt_meta) - 1)
            else:
                ignore.append(box)
            continue

        full = _box_from_obj(o, visible=False)
        if full is None:
            continue

        is_ped = label in PEDESTRIAN_LABELS or label == ""
        if is_ped and int(o.get("ignore", 0) or 0) == 0:
            vr = vis_ratio_of(o, full)
            if vr is None:
                unknown_vis.append(len(gt_meta))
                vr = 1.0
            gt.append(full)
            gt_meta.append({"height": full[3] - full[1], "width": full[2] - full[0],
                            "vis_ratio": vr, "occlusion": 1.0 - vr})
        else:
            # 骑行者 / 坐姿 / 人群 / 假人 / 已标 ignore 的行人 → ignore
            ignore.append(full)

    # 只对**确实缺可见信息**的 GT 用交叠估计，不能整图覆盖
    # （曾经整图覆盖的写法会把有 bboxVis 的 GT 也改掉，导致子集统计偏移）
    if unknown_vis:
        est = estimate_occlusion_from_overlap(gt)
        for i in unknown_vis:
            occ = est[i]
            gt_meta[i]["occlusion"] = occ
            gt_meta[i]["vis_ratio"] = float(np.clip(1.0 - occ, 0.0, 1.0))

    vis_known = not unknown_vis
    if W is None or H is None:
        raise ValueError(f"{image_id}: 记录缺少图像尺寸")
    return {"image_id": image_id, "width": int(W), "height": int(H),
            "gt": gt, "gt_meta": gt_meta, "ignore": ignore,
            "source": "gtfine" if gtfine else "citypersons",
            "vis_known": bool(vis_known), "n_vis_estimated": len(unknown_vis)}


# ------------------------------------------------------------------ 子集
def subset_mask(meta: Sequence[Dict], subset: str) -> np.ndarray:
    """
    返回布尔掩码，标记哪些 GT 属于给定官方子集。

    判定（与 eval_MR_multisetup.py 一致）：
        min_h <= height < max_h  且  min_vis <= vis_ratio < max_vis
    """
    key = resolve_subset(subset)
    spec = SUBSETS[key]

    h = np.array([m["height"] for m in meta], dtype=np.float64)
    v = np.array([m.get("vis_ratio", 1.0) for m in meta], dtype=np.float64)

    return ((h >= spec["min_h"]) & (h < spec["max_h"])
            & (v >= spec["min_vis"]) & (v < spec["max_vis"]))


def build_eval_boxes(
    parsed: Dict,
    subset: str = "reasonable",
    others_as_ignore: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    构造某子集下的 (GT 框, ignore 框)。

    子集外的人员默认并入 ignore —— 官方协议如此，否则"太小/太遮挡"的行人
    会被当成漏检来惩罚模型。
    """
    gt = np.asarray(parsed["gt"], dtype=np.float64).reshape(-1, 4)
    ig = np.asarray(parsed["ignore"], dtype=np.float64).reshape(-1, 4)

    if gt.shape[0] == 0:
        return gt, ig

    m = subset_mask(parsed["gt_meta"], subset)
    kept = gt[m]
    if others_as_ignore and (~m).any():
        ig = np.concatenate([ig, gt[~m]], axis=0)
    return kept, ig


def filter_dets_by_height(
    det: Dict[str, np.ndarray], subset: str, exp_filter: float = EXP_FILTER
) -> Dict[str, np.ndarray]:
    """
    按官方协议过滤检测框高度：min_h/expFilter <= h < max_h*expFilter。

    官方评测会丢弃高度落在区间外的检测框；漏掉这步会让 MR 偏低。
    """
    spec = SUBSETS[resolve_subset(subset)]
    boxes = np.asarray(det.get("boxes", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(det.get("scores", np.zeros(0)), dtype=np.float64).reshape(-1)
    if boxes.shape[0] == 0:
        return {"boxes": boxes, "scores": scores}
    h = boxes[:, 3] - boxes[:, 1]
    keep = (h >= spec["min_h"] / exp_filter) & (h < spec["max_h"] * exp_filter)
    return {"boxes": boxes[keep], "scores": scores[keep]}


# ------------------------------------------------------------------ 预处理产物读写
def save_prepared(path: str | Path, records: List[Dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        r["image_id"]: {
            "width": r["width"], "height": r["height"],
            "boxes": [list(map(float, b)) for b in r["gt"]],
            "meta": r["gt_meta"],
            "ignore": [list(map(float, b)) for b in r["ignore"]],
            "source": r.get("source", "citypersons"),
            "vis_known": r.get("vis_known", True),
        }
        for r in records
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def load_prepared(path: str | Path) -> Dict[str, Dict]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        out[k] = {
            "width": int(v["width"]), "height": int(v["height"]),
            "gt": np.asarray(v.get("boxes", []), dtype=np.float64).reshape(-1, 4),
            "gt_meta": list(v.get("meta", [])),
            "ignore": np.asarray(v.get("ignore", []), dtype=np.float64).reshape(-1, 4),
            "source": v.get("source", "citypersons"),
            "vis_known": v.get("vis_known", True),
        }
    return out


# ------------------------------------------------------------------ 图像路径
def resolve_image_path(image_id: str, img_root: str | Path, split: str = "val") -> Path:
    """
    把 image_id 解析为 Cityscapes leftImg8bit 下的图像路径。

    兼容带/不带 `_leftImg8bit` 后缀；优先 `{split}/{city}/`，找不到再全目录兜底。
    """
    img_root = Path(img_root)
    stem = _strip_id_suffix(image_id)
    fname = f"{stem}_leftImg8bit.png"

    city = stem.split("_")[0]
    cand = img_root / split / city / fname
    if cand.exists():
        return cand

    for p in img_root.rglob(fname):
        return p
    return cand
