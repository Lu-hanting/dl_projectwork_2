from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from occlusion.annotations import prepare_split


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
