from __future__ import annotations

import argparse
import math
from copy import copy
from functools import partial
from pathlib import Path
from typing import Any

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model

from occlusion.annotations import DualBoxDataset
from occlusion.losses import OcclusionDetectionModel


class OcclusionTrainer(DetectionTrainer):
    def __init__(self, *args: Any, loss_weights: tuple[float, float, float], **kwargs: Any) -> None:
        self.occlusion_weights = loss_weights
        super().__init__(*args, **kwargs)

    def get_model(self, cfg: Any = None, weights: Any = None, verbose: bool = True) -> OcclusionDetectionModel:
        model = OcclusionDetectionModel(
            cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose,
            loss_weights=self.occlusion_weights,
        )
        self.set_model_names_for_load(model)
        if weights is not None:
            model.load(weights)
        return model

    def build_dataset(
        self, img_path: str, mode: str = "train", batch: int | None = None,
    ) -> Any:
        if not self.occlusion_weights[0]:
            return super().build_dataset(img_path, mode, batch)

        training = mode == "train"
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        visible_manifest = Path(self.data["path"]) / f"visible_{mode}.json"
        return DualBoxDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=training,
            hyp=copy(self.args),
            rect=self.args.rect or not training,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls,
            stride=stride,
            pad=0.0 if training else 0.5,
            task="detect",
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if training else 1.0,
            visible_manifest=visible_manifest,
        )


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11s with optional visible-box and repulsion losses")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--visible-weight", type=nonnegative_float, default=0.0)
    parser.add_argument("--repgt-weight", type=nonnegative_float, default=0.0)
    parser.add_argument("--repbox-weight", type=nonnegative_float, default=0.0)
    arguments = parser.parse_args()

    weights = (arguments.visible_weight, arguments.repgt_weight, arguments.repbox_weight)
    visible_weight, repgt_weight, repbox_weight = weights
    model_path = arguments.model.resolve(strict=True)
    data_path = arguments.data.resolve(strict=True)
    print(f"Loss weights: visible={visible_weight}, RepGT={repgt_weight}, RepBox={repbox_weight}", flush=True)
    custom_trainer = partial(OcclusionTrainer, loss_weights=weights) if any(weights) else None
    model = YOLO(str(model_path))
    model.train(
        trainer=custom_trainer,
        data=str(data_path), model=str(model_path),
        project=str(arguments.project.resolve()), name=arguments.name,
        device=arguments.device, batch=arguments.batch, epochs=arguments.epochs,
        imgsz=arguments.imgsz, workers=arguments.workers, seed=arguments.seed,
        mosaic=arguments.mosaic, close_mosaic=arguments.close_mosaic,
        fraction=arguments.fraction, amp=arguments.amp,
        deterministic=True, patience=30, single_cls=True, plots=False,
    )


if __name__ == "__main__":
    main()
