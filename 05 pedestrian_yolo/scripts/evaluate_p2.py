"""Compare B1 and B2 on CityPersons with the project's matching and miss taxonomy."""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.citypersons import SUBSETS, build_eval_boxes, filter_dets_by_height, load_prepared, resolve_image_path
from src.eval.matching import match_image
from src.eval.metrics import compute_ap, compute_prf, mr_fppi_curve
from src.eval.taxonomy import classify_image
from src.infer.predict import run_inference


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def count_false_positives(gt, ignore, post):
    selected = post["scores"] >= 0.25
    matched = match_image(gt, post["boxes"][selected], post["scores"][selected], ignore_boxes=ignore)
    errors = matched["det_best_iou"][~(matched["det_tp"] | matched["det_ignore"])]
    return {
        "fp": len(errors),
        "low_overlap": int((errors < 0.1).sum()),
        "partial_overlap": int(((errors >= 0.1) & (errors < 0.5)).sum()),
        "duplicate": int((errors >= 0.5).sum()),
    }


def evaluate_subset(group, subset, prepared, paths, predictions, pedestrians, scenes):
    truths, detections, counts = {}, {}, Counter()
    for image_id, path in paths.items():
        boxes, ignore = build_eval_boxes(prepared[image_id], subset)
        item = predictions[path.stem]
        post = filter_dets_by_height(item["post"], subset)
        pre = filter_dets_by_height(item["pre"], subset)
        truths[image_id] = {"boxes": boxes, "ignore_boxes": ignore}
        detections[image_id] = post
        for record in classify_image(boxes, pre, post):
            category = (record["category"] or "TP").split("_")[0]
            counts[category] += 1
            if subset == "reasonable_small":
                index = record["gt_idx"]
                row = pedestrians.setdefault((image_id, index), {"image": image_id, "gt_idx": index})
                row[group] = category
                row[group + "_best_candidate_iou"] = record["best_iou"]
                row[group + "_miss_candidate_score"] = "" if record["matched"] else record["best_score"]
        if subset == "reasonable_small":
            errors = count_false_positives(boxes, ignore, post)
            scenes[image_id].update({group + "_" + key: value for key, value in errors.items()})

    metrics = compute_prf(truths, detections)
    curve = mr_fppi_curve(truths, detections)
    assert sum(counts.values()) == metrics["n_gt"] and counts["TP"] == metrics["tp"]
    row = dict(model=group, subset=subset, **metrics, ap50=compute_ap(truths, detections), mr=curve["log_avg_mr"])
    row.update({key: counts[key] for key in ("T1", "T2", "T3", "T4", "T5")})
    for budget in (0.1, 0.5, 0.602, 1.0):
        miss_rates = curve["miss_rate"][curve["fppi"] <= budget]
        row[f"recall_at_fppi_{budget}"] = 1 - float(min(miss_rates, default=1))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("b1", "b2", "gt", "img-root", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    prepared = load_prepared(args.gt)
    paths = {i: resolve_image_path(i, args.img_root, "val") for i in sorted(prepared)}
    if len(paths) != 500 or not all(path.is_file() for path in paths.values()):
        parser.error("Expected the full CityPersons validation split (500 images).")
    pedestrians, metrics = {}, []
    scenes = {i: {"image": i} for i in paths}
    for group, weights in (("B1", args.b1), ("B2", args.b2)):
        pred = run_inference(weights, list(paths.values()), imgsz=640, conf=0.01, device=args.device, batch=4)["images"]
        for subset in SUBSETS:
            row = evaluate_subset(group, subset, prepared, paths, pred, pedestrians, scenes)
            metrics.append(row)
            print(group, subset, "TP", row["tp"], "FN", row["fn"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_table(args.out / "subset_metrics.csv", metrics)
    write_table(args.out / "paired_small.csv", list(pedestrians.values()))
    write_table(args.out / "false_positives_by_image.csv", list(scenes.values()))


if __name__ == "__main__":
    main()
