"""Regression tests and a synthetic CityPersons-shaped fixture."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_citypersons import compare_reasonable
from src.data.citypersons_ignore import CityPersonsIgnoreDataset
from src.improve1 import ImprovedDetectionLoss, negative_ignore_mask, quality_targets


def make_fixture(root):
    gt_root = root / "gt"
    gt_root.mkdir(parents=True)
    img_root = root / "leftImg8bit"
    for split, city in (("train", "sample"), ("val", "other")):
        images = img_root / split / city
        images.mkdir(parents=True)
        records = {}
        for index in range(4):
            image_id = f"{city}_000000_{index:06d}"
            image = np.full((64, 128, 3), 80, dtype=np.uint8)
            image[6:58, 24:56] = [180, 210, 220]
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise RuntimeError("Could not encode the smoke fixture")
            encoded.tofile(images / f"{image_id}_leftImg8bit.png")
            records[image_id] = {
                "width": 128, "height": 64, "boxes": [[24, 6, 56, 58]],
                "meta": [{"height": 52, "vis_ratio": 1.0}],
                "ignore": [[16, 8, 64, 56], [-3, 0, 8, 16]] if index == 0 else [],
            }
        (gt_root / f"gt_{split}.json").write_text(json.dumps(records), encoding="utf-8")
    output = root / "dataset"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/make_citypersons_yolo.py"), "--gt-dir", str(gt_root),
         "--img-root", str(img_root), "--out", str(output), "--with-ignore"],
        check=True,
    )
    return output


class Improve1Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        torch.set_num_threads(1)
        cls.model = DetectionModel("yolo11s.yaml", nc=1, verbose=False)
        cls.model.args = get_cfg()
        cls.preds = {
            "feats": [torch.zeros(2, 1, size, size) for size in (8, 4, 2)],
            "boxes": torch.randn(2, 64, 84, requires_grad=True),
            "scores": torch.randn(2, 1, 84, requires_grad=True),
        }
        cls.batch = {
            "batch_idx": torch.tensor([0]), "cls": torch.tensor([[0.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.625]]),
            "ignore_batch_idx": torch.tensor([0, 1]),
            "ignore_bboxes": torch.tensor([[0.5, 0.5, 0.85, 0.85], [0.5, 0.5, 1.0, 1.0]]),
        }

    def test_mask_respects_foreground_and_image(self):
        mask = negative_ignore_mask(
            torch.tensor([[4.0, 4.0], [10.0, 10.0], [40.0, 40.0]]),
            torch.tensor([[True, False, False], [False, False, False]]),
            torch.tensor([[0.25, 0.25, 0.4, 0.4]]),
            torch.tensor([0]), torch.tensor([40.0, 40.0, 40.0, 40.0]),
        )
        self.assertEqual(mask.tolist(), [[False, True, False], [False, False, False]])

    def test_quality_only_changes_matches_without_box_grad(self):
        scores = torch.tensor([[[0.4], [0.4], [0.0]]])
        fg = torch.tensor([[True, True, False]])
        gt = torch.tensor([[[0.0, 0.0, 4.0, 4.0]]]).expand(1, 3, 4)
        pred = torch.tensor([[[0.0, 0.0, 4.0, 4.0], [0, 0, 2, 2], [0, 0, 4, 4]]], requires_grad=True)
        target = quality_targets(scores, fg, pred, gt, 0.5)
        torch.testing.assert_close(target.flatten(), torch.tensor([0.7, 0.325, 0.0]))
        self.assertFalse(target.requires_grad)

    def test_loss_ablation_and_gradient(self):
        assigned, expected, _ = v8DetectionLoss(self.model).get_assigned_targets_and_loss(self.preds, self.batch)
        self.assertTrue(assigned[0].any())
        for use_ignore, weight in ((False, 0.0), (True, 0.0), (False, 0.5), (True, 0.5)):
            with self.subTest(ignore=use_ignore, weight=weight):
                custom = ImprovedDetectionLoss(self.model, use_ignore=use_ignore, quality_weight=weight)
                new_assigned, actual, _ = custom.get_assigned_targets_and_loss(self.preds, self.batch)
                for left, right in zip(new_assigned, assigned):
                    torch.testing.assert_close(left, right, rtol=0, atol=0)
                torch.testing.assert_close(actual[[0, 2]], expected[[0, 2]], rtol=0, atol=0)
                if not use_ignore and not weight:
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if use_ignore:
                    grad, = torch.autograd.grad(actual[1], self.preds["scores"], retain_graph=True)
                    self.assertEqual(torch.count_nonzero(grad[1]).item(), 0)
                    self.assertGreater(torch.count_nonzero(grad[0, 0, assigned[0][0]]).item(), 0)
                    anchors = assigned[3] * assigned[4]
                    outside = (anchors[:, 0] < 4.8) & ~assigned[0][0]
                    self.assertTrue(outside.any())
                    self.assertGreater(torch.count_nonzero(grad[0, 0, outside]).item(), 0)

    def test_empty_targets_all_background_ignored(self):
        batch = {
            "batch_idx": torch.empty(0), "cls": torch.empty(0, 1), "bboxes": torch.empty(0, 4),
            "ignore_batch_idx": torch.tensor([0, 1]),
            "ignore_bboxes": torch.tensor([[0.5, 0.5, 1.0, 1.0]] * 2),
        }
        criterion = ImprovedDetectionLoss(self.model, use_ignore=True, quality_weight=0.5)
        loss, _ = criterion(self.preds, batch)
        torch.testing.assert_close(loss, torch.zeros(3), rtol=0, atol=0)
        grad, = torch.autograd.grad(loss.sum(), self.preds["scores"], retain_graph=True)
        self.assertEqual(torch.count_nonzero(grad).item(), 0)

    def test_conversion_resize_padding_and_flip(self):
        with tempfile.TemporaryDirectory() as directory:
            output = make_fixture(Path(directory))
            config = get_cfg(overrides={
                "mosaic": 0.0, "fliplr": 1.0, "flipud": 0.0, "scale": 0.0, "translate": 0.0,
            })
            dataset = CityPersonsIgnoreDataset(
                img_path=str(output / "lists/train.txt"), data={"names": {0: "pedestrian"}, "channels": 3},
                imgsz=128, hyp=config, batch_size=2, augment=True, task="detect",
            )
            batch = dataset.collate_fn([dataset[0], dataset[1]])
            self.assertEqual(batch["cls"].flatten().tolist(), [0, 0])
            self.assertEqual(batch["ignore_batch_idx"].tolist(), [0, 0])
            actual = batch["ignore_bboxes"][0]
            torch.testing.assert_close(actual[[0, 1, 3]], torch.tensor([1 - 40 / 128, 0.5, 48 / 128]))
            torch.testing.assert_close(batch["ignore_bboxes"][1, 0], torch.tensor(1 - 4 / 128))
            torch.testing.assert_close(batch["bboxes"][0, 0], torch.tensor(1 - 40 / 128))

    def test_pairing_separates_recovery_from_other_misses(self):
        meta = {"gt_sha256": "fixture", "split": "val", "imgsz": 640, "tau": 0.25,
                "cand": 0.01, "n_images": 1, "nms_pre": True, "nms_iou": 0.7}

        def cases(categories):
            rows = [{"gt_idx": idx, "category": cat, "matched": cat is None} for idx, cat in enumerate(categories)]
            return {"meta": meta, "taxonomy": {"reasonable": {"per_image": {"image": rows}}}}

        t3 = "T3_low_confidence"
        result = compare_reasonable(cases([t3, t3, t3, None]), cases([None, "T2_localization", t3, t3]))
        self.assertEqual(result["counts"], {"b1_t3": 3, "t3_recovered": 1, "t3_still_low": 1,
                                            "t3_other_miss": 1, "b1_tp_now_missed": 1})
        self.assertEqual(result["recovered_cases"][0]["gt_idx"], 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.fixture:
        print(make_fixture(args.fixture.absolute()) / "citypersons.yaml")
    else:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
