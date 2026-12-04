from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.io import loadmat
from ultralytics.data.dataset import YOLODataset

from src.data.citypersons import (
    PEDESTRIAN_LABELS,
    _box_from_obj,
    _strip_id_suffix,
    load_annotations,
    parse_record,
    save_prepared,
)

Box = tuple[float, float, float, float]
EXPECTED_IMAGES = {"train": 2975, "val": 500}


def load_source(path: Path, split: str) -> list[dict[str, Any]]:
    if path.suffix != ".mat":
        return load_annotations(path)

    source_rows = loadmat(path, simplify_cells=True)[f"anno_{split}_aligned"]
    records = []
    for source in source_rows:
        objects = []
        for annotation in np.asarray(source["bbs"], dtype=np.int32).reshape(-1, 10):
            objects.append({
                "label": "pedestrian" if annotation[0] == 1 else "ignore",
                "bbox": annotation[1:5].tolist(),
                "bboxVis": annotation[6:10].tolist(),
            })
        records.append({
            "image_id": source["im_name"], "width": 2048, "height": 1024,
            "objects": objects,
        })
    return records


def pair_record(
    record: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[int, Box, Box | None]]]:
    ground_truth = parse_record(record)
    pairs = []
    for object_index, annotation in enumerate(record.get("objects", [])):
        label = str(annotation.get("label", "")).strip().lower()
        if (label and label not in PEDESTRIAN_LABELS) or int(annotation.get("ignore", 0) or 0):
            continue
        full_box = _box_from_obj(annotation)
        if full_box is None:
            continue
        # Only use actual visible-box fields, never overlap estimates or a full-box fallback.
        visible_annotation = {key: annotation[key] for key in ("bboxVis", "x1v", "y1v", "x2v", "y2v") if key in annotation}
        visible_box = _box_from_obj(visible_annotation, visible=True, allow_zero=True)
        pairs.append((object_index, full_box, visible_box))

    if [full_box for _, full_box, _ in pairs] != ground_truth["gt"]:
        raise ValueError(f"Full and visible annotations are misaligned for {ground_truth['image_id']}")
    return ground_truth, pairs


def yolo_box(box: Box, width: int, height: int) -> list[float]:
    left, top, right, bottom = box
    return [
        (left + right) / (2 * width), (top + bottom) / (2 * height),
        (right - left) / width, (bottom - top) / height,
    ]


def visible_corners(box: Box | None, width: int, height: int) -> list[list[float]]:
    if box is None or not all(math.isfinite(coordinate) for coordinate in box):
        return [[0.0, 0.0, 0.0]] * 4
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        return [[0.0, 0.0, 0.0]] * 4
    return [
        [left / width, top / height, 1.0], [right / width, top / height, 1.0],
        [right / width, bottom / height, 1.0], [left / width, bottom / height, 1.0],
    ]


def prepare_split(
    source: Path, images: Path, output: Path, split: str, allow_subset: bool,
) -> Counter[str]:
    records = load_source(source, split)
    if not allow_subset and len(records) != EXPECTED_IMAGES[split]:
        raise ValueError(f"{split}: expected {EXPECTED_IMAGES[split]} annotations, found {len(records)}")

    source_images = (images / split).resolve(strict=True)
    link = output / "images" / split
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(source_images, target_is_directory=True)
    if link.resolve() != source_images:
        raise ValueError(f"{link} points to a different image split")

    manifest, image_paths, ground_truth_rows = {}, [], []
    counts: Counter[str] = Counter()
    for record in records:
        ground_truth, pairs = pair_record(record)
        image_stem = _strip_id_suffix(ground_truth["image_id"])
        image_name = f"{image_stem}_leftImg8bit.png"
        city = image_stem.split("_", 1)[0]
        image_file = link / city / image_name
        if not image_file.is_file():
            raise FileNotFoundError(image_file)
        if image_name in manifest:
            raise ValueError(f"Duplicate image annotation: {image_name}")
        width, height = ground_truth["width"], ground_truth["height"]

        instance_rows, label_lines, seen_full_boxes = [], [], set()
        for object_index, full_box, visible_box in pairs:
            rounded_box = tuple(round(value, 6) for value in yolo_box(full_box, width, height))
            if rounded_box in seen_full_boxes:
                raise ValueError(f"Duplicate normalized training box in {image_name}: {rounded_box}")
            seen_full_boxes.add(rounded_box)
            corners = visible_corners(visible_box, width, height)
            instance_rows.append({"source_index": object_index, "full": rounded_box, "corners": corners})
            label_lines.append("0 " + " ".join(f"{value:.6f}" for value in rounded_box))
            counts["pedestrians"] += 1
            if visible_box is None:
                counts["visible_missing"] += 1
            elif not corners[0][2]:
                counts["visible_invalid_or_zero"] += 1
            else:
                counts["visible_valid"] += 1

        label_file = output / "labels" / split / city / f"{image_file.stem}.txt"
        label_file.parent.mkdir(parents=True, exist_ok=True)
        label_file.write_text("".join(line + "\n" for line in label_lines), encoding="utf-8")
        manifest[image_name] = instance_rows
        image_paths.append(str(image_file))
        ground_truth_rows.append(ground_truth)

    (output / f"{split}.txt").write_text("\n".join(image_paths) + "\n", encoding="utf-8")
    (output / f"visible_{split}.json").write_text(json.dumps(manifest), encoding="utf-8")
    save_prepared(output / f"gt_{split}.json", ground_truth_rows)
    counts["images"] = len(image_paths)
    return counts


class DualBoxDataset(YOLODataset):
    """Carry visible-box corners through the standard per-instance geometry and collation."""

    def __init__(self, *args: Any, visible_manifest: Path, **kwargs: Any) -> None:
        self.visible_manifest = json.loads(visible_manifest.read_text(encoding="utf-8"))
        # Corner order is irrelevant after min/max reconstruction. Preserve all four on flips.
        kwargs["data"] = {**kwargs["data"], "flip_idx": [0, 1, 2, 3]}
        super().__init__(*args, **kwargs)

    def get_labels(self) -> list[dict[str, Any]]:
        labels = super().get_labels()
        for label in labels:
            image_name = Path(label["im_file"]).name
            instances = self.visible_manifest[image_name]
            expected_boxes = np.asarray([row["full"] for row in instances], dtype=np.float32).reshape(-1, 4)
            current_boxes = label["bboxes"]
            if current_boxes.shape != expected_boxes.shape or not np.allclose(current_boxes, expected_boxes, atol=1e-6, rtol=0):
                raise ValueError(f"Training boxes and visible metadata differ for {image_name}")
            label["keypoints"] = np.asarray([row["corners"] for row in instances], dtype=np.float32).reshape(-1, 4, 3)
        return labels

    def build_transforms(self, hyp: Any = None) -> Any:
        transforms = super().build_transforms(hyp)
        transforms[-1].return_keypoint = True
        return transforms

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        visible_corners_by_image = []
        for sample in batch:
            corners = sample.pop("keypoints").reshape(-1, 4, 3)
            if len(corners) != len(sample["bboxes"]):
                raise ValueError(f"Augmentation misaligned visible boxes in {sample.get('im_file')}")
            visible_corners_by_image.append(corners)
        collated = YOLODataset.collate_fn(batch)
        collated["keypoints"] = torch.cat(visible_corners_by_image, dim=0)
        return collated


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare paired CityPersons annotations")
    parser.add_argument("--images", type=Path, required=True, help="Directory containing train/ and val/")
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--val-annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-subset", action="store_true", help="Permit a small smoke-test dataset")
    arguments = parser.parse_args()

    output = arguments.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in ("train", "val"):
        source = getattr(arguments, f"{split}_annotations")
        report[split] = prepare_split(source, arguments.images, output, split, arguments.allow_subset)

    config = {"path": str(output), "train": "train.txt", "val": "val.txt", "names": {0: "pedestrian"}}
    (output / "citypersons.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    audit = json.dumps(report, indent=2)
    (output / "annotation_audit.json").write_text(audit, encoding="utf-8")
    print(audit)


if __name__ == "__main__":
    main()
