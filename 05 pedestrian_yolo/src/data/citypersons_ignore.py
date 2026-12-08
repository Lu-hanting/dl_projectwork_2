"""CityPersons training dataset with augmented ignore boxes."""

import json
from pathlib import Path

import numpy as np
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import img2label_paths


class CityPersonsIgnoreDataset(YOLODataset):
    def get_labels(self):
        labels = super().get_labels()
        self.ignore_by_image = {}
        image_paths = [label["im_file"] for label in labels]
        for image_path, label_path in zip(image_paths, img2label_paths(image_paths)):
            sidecar = Path(label_path).with_suffix(".ignore.json")
            if not sidecar.is_file():
                raise FileNotFoundError(f"{sidecar}: rerun make_citypersons_yolo.py with --with-ignore")
            boxes = np.asarray(json.loads(sidecar.read_text(encoding="utf-8")), dtype=np.float32)
            if boxes.shape == (0,):
                boxes = boxes.reshape(0, 4)
            if (boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all()
                    or (boxes < 0).any() or (boxes > 1).any() or (boxes[:, 2:] <= 0).any()):
                raise ValueError(f"Invalid normalized xywh ignore boxes in {sidecar}")
            self.ignore_by_image[image_path] = boxes
        return labels

    def update_labels_info(self, label):
        boxes = self.ignore_by_image[label["im_file"]]
        if len(boxes):
            if not label["normalized"] or label["bbox_format"] != "xywh" or len(label.get("segments", [])):
                raise ValueError("CityPersons ignore requires normalized xywh detection labels")
            # The marker follows the same spatial transforms as pedestrian labels.
            label["bboxes"] = np.concatenate((label["bboxes"], boxes))
            marker = np.full((len(boxes), 1), -1, dtype=np.float32)
            label["cls"] = np.concatenate((label["cls"], marker))
        return super().update_labels_info(label)

    @staticmethod
    def collate_fn(batch):
        merged = YOLODataset.collate_fn(batch)
        ignored = merged["cls"].flatten() == -1
        merged["ignore_bboxes"] = merged["bboxes"][ignored]
        merged["ignore_batch_idx"] = merged["batch_idx"][ignored]
        for key in ("bboxes", "cls", "batch_idx"):
            merged[key] = merged[key][~ignored]
        return merged
