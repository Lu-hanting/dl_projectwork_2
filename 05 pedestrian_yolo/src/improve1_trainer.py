"""Connect the improved data and criterion to the detection trainer."""

from ultralytics.data.build import get_split_fraction
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import colorstr
from ultralytics.utils.torch_utils import unwrap_model

from src.data.citypersons_ignore import CityPersonsIgnoreDataset
from src.improve1 import ImprovedDetectionLoss


class Improve1Trainer(DetectionTrainer):
    def __init__(self, *args, use_ignore=False, quality_weight=0.0, **kwargs):
        self.use_ignore = use_ignore
        self.quality_weight = quality_weight
        super().__init__(*args, **kwargs)

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train" or not self.use_ignore:
            return super().build_dataset(img_path, mode, batch)

        args = self.args
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return CityPersonsIgnoreDataset(
            img_path=img_path, imgsz=args.imgsz, batch_size=batch, augment=True,
            hyp=args, rect=args.rect, cache=args.cache or None, single_cls=args.single_cls,
            stride=stride, pad=0.0, prefix=colorstr("train: "), task="detect",
            classes=args.classes, data=self.data,
            fraction=1.0 if self.data.get("complete") else get_split_fraction(args.fraction, "train"),
            tile=args.tile,
        )

    def _setup_train(self):
        super()._setup_train()
        # EMA was created by super(). Leave its validation loss and checkpoint class stock.
        model = unwrap_model(self.model)
        if model.end2end:
            raise ValueError("Improve1 is implemented for the non-end-to-end YOLO11 detect head")
        if self.use_ignore or self.quality_weight:
            model.criterion = ImprovedDetectionLoss(
                model, use_ignore=self.use_ignore, quality_weight=self.quality_weight,
            )
