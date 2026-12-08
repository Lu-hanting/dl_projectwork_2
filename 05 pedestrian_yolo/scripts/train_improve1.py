"""Train one controlled ablation of CityPersons improvement 1."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="citypersons.yaml")
    parser.add_argument("--model", default=str(ROOT / "weights/yolo11s.pt"))
    parser.add_argument("--resume", type=Path, help="Resume from weights/last.pt in an existing run directory")
    parser.add_argument("--variant", choices=("base", "ignore", "quality", "both"), default="both")
    parser.add_argument("--quality-weight", type=float, default=0.5)
    parser.add_argument("--device", default="0", help="single device, e.g. 0 or cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, help="Data-loader workers (default 4 for new runs; keep checkpoint value on resume)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=Path, default=ROOT / "runs" / "improve1")
    parser.add_argument("--name", help="run directory name, defaults to variant")
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=None,
                        help="Override the tensor memory layout, including when resuming across platforms")
    parser.add_argument("--smoke", action="store_true", help="one epoch without AMP")
    args = parser.parse_args()
    if "," in args.device or not 0.0 < args.quality_weight <= 1.0:
        parser.error("Use one device and a quality weight in (0, 1].")
    if args.workers is not None and args.workers < 0:
        parser.error("--workers must be nonnegative.")
    if not args.data.is_file():
        parser.error(f"Dataset YAML not found: {args.data}")
    if args.resume and (args.smoke or not args.resume.is_file()
                        or (args.resume.parent.name, args.resume.name) != ("weights", "last.pt")):
        parser.error("Resume requires an existing weights/last.pt and cannot be combined with --smoke.")
    if not args.resume and not args.smoke and not args.model.endswith(".pt"):
        parser.error("A formal comparison requires pretrained .pt weights.")
    if not args.resume and args.model.endswith(".pt") and not Path(args.model).is_file():
        parser.error(f"Model weights not found: {args.model}")

    import torch
    from ultralytics import YOLO, __version__
    from src.improve1_trainer import Improve1Trainer

    if __version__ != "8.4.224":
        parser.error(f"Expected ultralytics==8.4.224, found {__version__}")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    use_ignore = args.variant in ("ignore", "both")
    weight = args.quality_weight if args.variant in ("quality", "both") else 0.0
    trainer = partial(Improve1Trainer, use_ignore=use_ignore, quality_weight=weight)
    overrides = {key: value for key, value in (("channels_last", args.channels_last), ("workers", args.workers))
                 if value is not None}
    if args.resume:
        checkpoint = args.resume.resolve()
        model = YOLO(str(checkpoint))
        state = model.ckpt
        if not state or state.get("epoch", -1) < 0 or state.get("optimizer") is None:
            parser.error(f"The checkpoint does not contain training state: {checkpoint}")
        model.train(
            trainer=trainer, data=str(args.data.resolve()), device=args.device,
            resume=str(checkpoint), save_dir=str(checkpoint.parent.parent),
            **overrides,
        )
    else:
        model = YOLO(args.model)
        overrides.setdefault("workers", 4)
        model.train(
            trainer=trainer, data=str(args.data.resolve()), project=str(args.project.resolve()),
            name=args.name or args.variant, device=args.device, single_cls=True, batch=args.batch,
            imgsz=args.imgsz, epochs=1 if args.smoke else args.epochs,
            seed=args.seed, patience=30, optimizer="auto", lr0=0.01, lrf=0.01, warmup_epochs=3.0,
            amp=not args.smoke, close_mosaic=0 if args.smoke else 10, plots=False, val=True, exist_ok=False,
            **overrides,
        )
    provenance = {"variant": args.variant, "ignore": use_ignore, "quality_weight": weight, "ultralytics": __version__,
                  "initial_model": args.model, "smoke": args.smoke}
    if args.resume:
        provenance["resumed_from"] = str(checkpoint)
    (Path(model.trainer.save_dir) / "improve1.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
