from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml


CLASSES = ("circle", "triangle", "rectangle")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_yolo_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    if not path.exists():
        return []
    labels = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        labels.append((int(parts[0]), *(float(value) for value in parts[1:])))
    return labels


def write_yolo_labels(path: Path, labels: list[tuple[int, float, float, float, float]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for class_id, xc, yc, width, height in labels:
            f.write(f"{class_id} {xc:.6f} {yc:.6f} {width:.6f} {height:.6f}\n")


def yolo_to_corners(label: tuple[int, float, float, float, float], image_w: int, image_h: int) -> np.ndarray:
    _class_id, xc, yc, width, height = label
    x0 = (xc - width / 2.0) * image_w
    y0 = (yc - height / 2.0) * image_h
    x1 = (xc + width / 2.0) * image_w
    y1 = (yc + height / 2.0) * image_h
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def corners_to_yolo(class_id: int, corners: np.ndarray, image_w: int, image_h: int) -> tuple[int, float, float, float, float] | None:
    x0 = float(np.clip(corners[:, 0].min(), 0, image_w - 1))
    y0 = float(np.clip(corners[:, 1].min(), 0, image_h - 1))
    x1 = float(np.clip(corners[:, 0].max(), 0, image_w - 1))
    y1 = float(np.clip(corners[:, 1].max(), 0, image_h - 1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return (class_id, (x0 + x1) / 2 / image_w, (y0 + y1) / 2 / image_h, (x1 - x0) / image_w, (y1 - y0) / image_h)


def random_homography(rng: np.random.Generator, width: int, height: int, max_perspective: float) -> np.ndarray:
    margin_x = width * max_perspective
    margin_y = height * max_perspective
    src = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    dst = src + rng.uniform([-margin_x, -margin_y], [margin_x, margin_y], src.shape).astype(np.float32)

    angle = float(rng.uniform(-5.0, 5.0))
    scale = float(rng.uniform(0.92, 1.08))
    center = (width / 2.0, height / 2.0)
    affine = cv2.getRotationMatrix2D(center, angle, scale)
    affine_h = np.vstack([affine, [0.0, 0.0, 1.0]]).astype(np.float32)
    perspective = cv2.getPerspectiveTransform(src, dst)
    return affine_h @ perspective


def augment_image_and_labels(
    image: np.ndarray,
    labels: list[tuple[int, float, float, float, float]],
    rng: np.random.Generator,
    max_perspective: float,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    height, width = image.shape[:2]
    matrix = random_homography(rng, width, height, max_perspective)
    border_value = tuple(int(v) for v in np.median(image.reshape(-1, 3), axis=0))
    augmented = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=border_value)

    out_labels: list[tuple[int, float, float, float, float]] = []
    for label in labels:
        class_id = label[0]
        corners = yolo_to_corners(label, width, height).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
        out_label = corners_to_yolo(class_id, projected, width, height)
        if out_label is not None:
            out_labels.append(out_label)

    alpha = float(rng.uniform(0.82, 1.18))
    beta = float(rng.uniform(-18, 18))
    augmented = cv2.convertScaleAbs(augmented, alpha=alpha, beta=beta)
    augmented = np.clip(augmented.astype(np.float32) + rng.normal(0, rng.uniform(0.0, 7.0), augmented.shape), 0, 255).astype(
        np.uint8
    )
    if rng.random() < 0.35:
        augmented = cv2.GaussianBlur(augmented, (0, 0), float(rng.uniform(0.2, 0.9)))
    return augmented, out_labels


def image_label_pairs(dataset: Path, split: str) -> list[tuple[Path, Path]]:
    image_dir = dataset / "images" / split
    label_dir = dataset / "labels" / split
    if not image_dir.exists():
        return []
    pairs = []
    for image_path in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS):
        pairs.append((image_path, label_dir / f"{image_path.stem}.txt"))
    return pairs


def copy_sample(
    image_path: Path,
    label_path: Path,
    out_dataset: Path,
    split: str,
    stem: str,
    labels: list[tuple[int, float, float, float, float]] | None = None,
    image: np.ndarray | None = None,
    jpeg_quality: int = 95,
) -> None:
    out_image = out_dataset / "images" / split / f"{stem}.jpg"
    out_label = out_dataset / "labels" / split / f"{stem}.txt"
    out_image.parent.mkdir(parents=True, exist_ok=True)
    out_label.parent.mkdir(parents=True, exist_ok=True)

    if image is None:
        image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    cv2.imwrite(str(out_image), image, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    write_yolo_labels(out_label, read_yolo_labels(label_path) if labels is None else labels)


def merge_split(args: argparse.Namespace, split: str, rng: np.random.Generator) -> None:
    counter = 0
    for dataset_name, dataset in (("synthetic", args.synthetic), ("manual", args.manual)):
        for image_path, label_path in image_label_pairs(dataset, split):
            copy_sample(image_path, label_path, args.out, split, f"{counter:07d}_{dataset_name}_{image_path.stem}", jpeg_quality=args.jpeg_quality)
            counter += 1

            if dataset_name != "manual":
                continue

            labels = read_yolo_labels(label_path)
            if not labels and not args.augment_negatives:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            for aug_index in range(args.manual_augments):
                augmented, aug_labels = augment_image_and_labels(image, labels, rng, args.max_perspective)
                copy_sample(
                    image_path,
                    label_path,
                    args.out,
                    split,
                    f"{counter:07d}_manual_aug{aug_index}_{image_path.stem}",
                    labels=aug_labels,
                    image=augmented,
                    jpeg_quality=args.jpeg_quality,
                )
                counter += 1

    print(f"{split}={counter}")


def write_dataset_yaml(path: Path, dataset_root: Path) -> None:
    data = {
        "path": dataset_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": {index: name for index, name in enumerate(CLASSES)},
    }
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge synthetic and manual YOLO datasets, optionally augmenting manual samples.")
    parser.add_argument("--synthetic", type=Path, default=Path("dataset"))
    parser.add_argument("--manual", type=Path, default=Path("manual_dataset"))
    parser.add_argument("--out", type=Path, default=Path("mixed_dataset"))
    parser.add_argument("--data", type=Path, default=Path("mixed_dataset.yaml"))
    parser.add_argument("--manual-augments", type=int, default=3, help="augmented copies per manual image")
    parser.add_argument("--max-perspective", type=float, default=0.055)
    parser.add_argument("--augment-negatives", action="store_true")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--seed", type=int, default=20260523)
    parser.add_argument("--clean", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.clean and args.out.exists():
        shutil.rmtree(args.out)
    rng = np.random.default_rng(args.seed)
    merge_split(args, "train", rng)
    merge_split(args, "val", rng)
    write_dataset_yaml(args.data, args.out)
    print(args.out)
    print(args.data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

