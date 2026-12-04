from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.data.citypersons import build_eval_boxes, filter_dets_by_height, load_prepared, resolve_image_path
from src.eval.matching import match_image
from src.eval.metrics import compute_ap, compute_prf, mr_fppi_curve
from src.eval.taxonomy import classify_dataset
from src.infer.predict import run_inference

SUBSETS = ("reasonable", "reasonable_occ_heavy")
WORKING_CONFIDENCE = 0.25
CANDIDATE_CONFIDENCE = 0.01
MATCH_IOU = 0.50


def evaluate_model(model: Path, ground_truth: dict, images: Path, device: str, batch: int) -> dict[str, Any]:
    paths = [resolve_image_path(image_id, images, "val") for image_id in ground_truth]
    predictions = run_inference(model, paths, imgsz=640, conf=CANDIDATE_CONFIDENCE, device=device, batch=batch)
    reports = {}
    for subset in SUBSETS:
        ground_subset, pre_subset, post_subset = {}, {}, {}
        for (image_id, image_gt), image_path in zip(ground_truth.items(), paths, strict=True):
            boxes, ignore_boxes = build_eval_boxes(image_gt, subset)
            ground_subset[image_id] = {"boxes": boxes, "ignore_boxes": ignore_boxes}
            image_predictions = predictions["images"][image_path.stem]
            pre_subset[image_id] = filter_dets_by_height(image_predictions["pre"], subset)
            post_subset[image_id] = filter_dets_by_height(image_predictions["post"], subset)

        metrics = compute_prf(ground_subset, post_subset, iou_thr=MATCH_IOU, conf_thr=WORKING_CONFIDENCE)
        metrics["ap50"] = compute_ap(ground_subset, post_subset, iou_thr=MATCH_IOU)
        metrics["log_avg_mr"] = mr_fppi_curve(ground_subset, post_subset, iou_thr=MATCH_IOU)["log_avg_mr"]
        taxonomy = classify_dataset(
            ground_subset, pre_subset, post_subset, iou_thr=MATCH_IOU,
            tau=WORKING_CONFIDENCE, cand_thr=CANDIDATE_CONFIDENCE,
        )
        images_report = {}
        for image_id, image_gt in ground_subset.items():
            detections = post_subset[image_id]
            keep = detections["scores"] >= WORKING_CONFIDENCE
            boxes, scores = detections["boxes"][keep], detections["scores"][keep]
            matches = match_image(image_gt["boxes"], boxes, scores, iou_thr=MATCH_IOU, ignore_boxes=image_gt["ignore_boxes"])
            false_positives = ~(matches["det_tp"] | matches["det_ignore"])
            images_report[image_id] = {
                "targets": [
                    {**target, "best_score": None if target["matched"] else target["best_score"],
                     "gt_box": image_gt["boxes"][target["gt_idx"]].tolist()}
                    for target in taxonomy["per_image"][image_id]
                ],
                "false_positives": [
                    {"box": box.tolist(), "score": float(score)}
                    for box, score in zip(boxes[false_positives], scores[false_positives], strict=True)
                ],
            }
        reports[subset] = {"metrics": metrics, "miss_types": taxonomy["counts"], "images": images_report}
    return {"model": str(model), "inference": predictions["meta"], "subsets": reports}


def changes_by_image(baseline: dict, improved: dict) -> list[dict[str, Any]]:
    baseline_images = baseline["subsets"]["reasonable_occ_heavy"]["images"]
    improved_images = improved["subsets"]["reasonable_occ_heavy"]["images"]
    changes = []
    for image_id, old_image in baseline_images.items():
        new_image = improved_images[image_id]
        for old_target, new_target in zip(old_image["targets"], new_image["targets"], strict=True):
            assert old_target["gt_box"] == new_target["gt_box"]
            if old_target["matched"] != new_target["matched"] or old_target["category"] != new_target["category"]:
                changes.append({"image": image_id, "baseline": old_target, "improved": new_target})
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare B1 and improvement 3 on identical CityPersons images")
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--improved", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=4)
    arguments = parser.parse_args()

    ground_truth = load_prepared(arguments.gt)
    baseline = evaluate_model(arguments.baseline, ground_truth, arguments.images, arguments.device, arguments.batch)
    improved = evaluate_model(arguments.improved, ground_truth, arguments.images, arguments.device, arguments.batch)
    report = {"baseline": baseline, "improved": improved, "heavy_target_changes": changes_by_image(baseline, improved)}
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for model_report in (baseline, improved):
        subset_result = model_report["subsets"]["reasonable_occ_heavy"]
        print(model_report["model"], subset_result["metrics"], subset_result["miss_types"], flush=True)


if __name__ == "__main__":
    main()
