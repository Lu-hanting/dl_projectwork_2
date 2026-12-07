from __future__ import annotations

import argparse
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, is_zipfile

from PIL import Image
from scipy.io import loadmat


def unwrap_archive(archive_path: Path) -> Path:
    with ZipFile(archive_path) as archive:
        entries = archive.infolist()
        if len(entries) != 1 or entries[0].is_dir():
            return archive_path
        inner_path = archive_path.with_name("citypersons-inner.zip")
        if not is_zipfile(inner_path):
            partial = inner_path.with_suffix(".zip.part")
            with archive.open(entries[0]) as source, partial.open("wb") as target:
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
            if not is_zipfile(partial):
                raise ValueError("The Kaggle bundle's nested member is not a ZIP archive")
            partial.replace(inner_path)
        return inner_path


def extract_images(archive_path: Path, annotation_path: Path, output: Path) -> None:
    source_path = unwrap_archive(archive_path)
    with ZipFile(source_path) as archive:
        entries_by_name = {}
        for entry in archive.infolist():
            file_name = PurePosixPath(entry.filename).name
            if file_name.endswith("_leftImg8bit.png"):
                if file_name in entries_by_name:
                    raise ValueError(f"Image appears more than once in Kaggle ZIP: {file_name}")
                entries_by_name[file_name] = entry

        for split, expected in {"train": 2975, "val": 500}.items():
            split_rows = loadmat(annotation_path / f"anno_{split}.mat", simplify_cells=True)[f"anno_{split}_aligned"]
            assert len(split_rows) == expected
            names = [row["im_name"] for row in split_rows]
            missing = sorted(set(names) - entries_by_name.keys())
            if missing:
                raise ValueError(f"{split}: Kaggle ZIP is missing {len(missing)} official images, e.g. {missing[:4]}")

        for split in ("train", "val"):
            split_rows = loadmat(annotation_path / f"anno_{split}.mat", simplify_cells=True)[f"anno_{split}_aligned"]
            split_rows.sort(key=lambda row: entries_by_name[row["im_name"]].header_offset)
            total = len(split_rows)
            for index, row in enumerate(split_rows, 1):
                image_name, city = row["im_name"], row["cityname"]
                relative_directory = output / split / city
                relative_directory.mkdir(parents=True, exist_ok=True)
                destination = relative_directory / image_name
                archive_entry = entries_by_name[image_name]
                if not (destination.is_file() and destination.stat().st_size == archive_entry.file_size):
                    partial = destination.with_suffix(".png.part")
                    with archive.open(archive_entry) as source, partial.open("wb") as target:
                        shutil.copyfileobj(source, target, length=1024 * 1024)
                    partial.replace(destination)
                with Image.open(destination) as image:
                    if image.size != (2048, 1024):
                        raise ValueError(f"Unexpected resolution {image.size} in {image_name}")
                if index % 250 == 0 or index == total:
                    print(f"{split}: {index}/{total}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    arguments = parser.parse_args()
    extract_images(arguments.archive, arguments.annotations, arguments.images)


if __name__ == "__main__":
    main()
