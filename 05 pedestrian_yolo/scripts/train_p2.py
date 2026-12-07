"""Fine-tune the COCO-initialized P2 detector on CityPersons."""
import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "weights/yolo11s-citypersons-p2-init.pt")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--name", default="E2_640_formal_amp")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if not args.model.is_file() or not args.data.is_file():
        parser.error("--model and --data must point to the initializer and dataset YAML.")
    model = YOLO(str(args.model))
    if model.model.stride.tolist() != [4, 8, 16, 32]:
        parser.error("Expected a four-scale P2 detector.")
    config = yaml.safe_load((ROOT / "configs/citypersons-p2-train.yaml").read_text())
    model.train(**config, data=str(args.data.resolve()), device=args.device,
                project=str(args.project.resolve()), name=args.name, exist_ok=False)


if __name__ == "__main__":
    main()
