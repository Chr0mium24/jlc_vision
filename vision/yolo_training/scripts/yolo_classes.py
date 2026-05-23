from __future__ import annotations

from pathlib import Path

import yaml


CLASSES = ("circle", "triangle", "rectangle", "paper")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}
COLORS = (
    (70, 220, 70),
    (0, 180, 255),
    (255, 120, 60),
    (210, 90, 255),
)


def write_dataset_yaml(path: Path, dataset_root: Path) -> None:
    data = {
        "path": dataset_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "task": "segment",
        "names": {index: name for index, name in enumerate(CLASSES)},
    }
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=False)
