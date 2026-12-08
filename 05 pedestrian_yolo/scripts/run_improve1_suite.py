"""Train and evaluate the four CityPersons improvement 1 variants on one device."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("both", "base", "ignore", "quality")


def run_script(script, arguments, log):
    print(f"Running {script}. Log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, arguments)],
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True,
        )


def evaluate(weights, output, args, baseline=None):
    command = ["--gt", args.gt, "--img-root", args.img_root, "--model", weights,
               "--imgsz", 640, "--device", args.device, "--batch", 4, "--save-cases", "--out", output]
    if baseline is not None:
        command.extend(["--compare-to", baseline])
    output.mkdir(parents=True, exist_ok=True)
    run_script("pilot_citypersons.py", command, output / "evaluation.log")
    return output / "pilot_val_640.json"


def consolidate(evaluation, variant, run=None):
    result = json.loads(evaluation.read_text(encoding="utf-8"))
    if result["meta"]["n_images"] != 500:
        raise ValueError(f"Expected 500 images in {evaluation}")
    meta = result["meta"]
    meta["model"] = Path(meta["model"]).name
    meta.pop("verdict", None)
    row = {"model": variant, "meta": meta, "metrics": result["metrics"]}
    row["miss_types"] = {name: counts["counts"] for name, counts in result["taxonomy"].items()}
    if run is not None:
        with (run / "results.csv").open(encoding="utf-8", newline="") as stream:
            epochs = list(csv.DictReader(stream))
        row["epochs_completed"] = int(epochs[-1]["epoch"])
        row["changes"] = json.loads((run / "improve1.json").read_text(encoding="utf-8"))
        row["changes"]["initial_model"] = Path(row["changes"]["initial_model"]).name
        row["paired_with_b1"] = result["b1_pairing"]["counts"]
    return row


def write_summary(output, settings, models, variants=VARIANTS):
    temporary = output.with_suffix(".tmp")
    summary = {"training": settings, "variants": list(variants), "models": models}
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)

    lines = [
        "# 改进一 · Reasonable 子集对照",
        "",
        f"已完成 {len(models) - 1} / {len(variants)} 组本次安排的训练与复评。全部模型评估 500 张 CityPersons 验证图。",
        "",
        "| 模型 | 实跑轮数 | 召回率 | 漏检人数 | 低分漏检 | 每图误报 | AP50 | 召回率（每图误报 ≤ 0.5） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        metric = model["metrics"]["reasonable"]
        low_score = model["miss_types"]["reasonable"]["T3_low_confidence"]
        lines.append(
            f"| {model['model']} | {model.get('epochs_completed', '组内权重')} | {metric['recall']:.1%} | "
            f"{metric['fn']} | {low_score} | {metric['fppi']:.3f} | {metric['ap50']:.4f} | "
            f"{metric['recall_at_fppi']['0.5']:.1%} |"
        )
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "gt", "img-root", "weights", "b1", "project", "summary"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants):
        parser.error("Each variant may only be requested once.")
    for key in ("data", "gt", "img_root", "weights", "b1", "project", "summary"):
        setattr(args, key, getattr(args, key).resolve())
    args.project.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    expected = {"imgsz": 640, "batch": args.batch, "workers": args.workers, "epochs": args.epochs, "seed": 0,
                "amp": True, "patience": 30}
    baseline = evaluate(args.b1, args.project / "evaluation" / "b1", args)
    summary = [consolidate(baseline, "B1")]
    write_summary(args.summary, expected, summary, args.variants)
    for variant in args.variants:
        run = args.project / variant
        completion = run / "improve1.json"
        if not run.exists():
            run_script("train_improve1.py", ["--data", args.data, "--model", args.weights,
                       "--variant", variant, "--device", args.device, "--batch", args.batch,
                       "--workers", args.workers, "--epochs", args.epochs, "--project", args.project],
                       args.project / f"{variant}.log")
        if not completion.is_file():
            raise RuntimeError(f"Training did not finish in {run}")
        settings = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
        if Path(settings["data"]).resolve() != args.data or (ROOT / settings["model"]).resolve() != args.weights:
            raise ValueError(f"Training inputs differ in {run}")
        if any(settings[key] != value for key, value in expected.items()):
            raise ValueError(f"Training settings differ in {run}")
        evaluated = evaluate(run / "weights" / "best.pt", args.project / "evaluation" / variant, args, baseline)
        summary.append(consolidate(evaluated, variant, run))
        write_summary(args.summary, expected, summary, args.variants)
    print(f"Finished evaluation of B1 and {', '.join(args.variants)}. Summary: {args.summary}", flush=True)


if __name__ == "__main__":
    main()
