from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from yolo_classes import write_dataset_yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class SegmentLabel:
    class_id: int
    points: np.ndarray

    def to_line(self) -> str:
        coords = " ".join(f"{value:.6f}" for value in self.points.reshape(-1))
        return f"{self.class_id} {coords}\n"


def read_yolo_labels(path: Path) -> list[SegmentLabel]:
    if not path.exists():
        return []
    labels: list[SegmentLabel] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        class_id = int(parts[0])
        values = [float(value) for value in parts[1:]]
        if len(values) == 4:
            xc, yc, width, height = values
            points = np.array(
                [
                    [xc - width / 2, yc - height / 2],
                    [xc + width / 2, yc - height / 2],
                    [xc + width / 2, yc + height / 2],
                    [xc - width / 2, yc + height / 2],
                ],
                dtype=np.float32,
            )
        elif len(values) >= 6 and len(values) % 2 == 0:
            points = np.array(values, dtype=np.float32).reshape(-1, 2)
        else:
            continue
        labels.append(SegmentLabel(class_id, np.clip(points, 0.0, 1.0)))
    return labels


def write_yolo_labels(path: Path, labels: list[SegmentLabel]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for label in labels:
            f.write(label.to_line())


def normalized_to_pixels(points: np.ndarray, image_w: int, image_h: int) -> np.ndarray:
    return points * np.array([image_w, image_h], dtype=np.float32)


def pixels_to_normalized(points: np.ndarray, image_w: int, image_h: int) -> np.ndarray:
    clipped = points.astype(np.float32).copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, image_w - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], 0, image_h - 1)
    return clipped / np.array([image_w, image_h], dtype=np.float32)


def random_homography(
    rng: np.random.Generator,
    width: int,
    height: int,
    max_perspective: float,
    max_rotation: float,
) -> np.ndarray:
    margin_x = width * max_perspective
    margin_y = height * max_perspective
    src = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    dst = src + rng.uniform([-margin_x, -margin_y], [margin_x, margin_y], src.shape).astype(np.float32)

    angle = float(rng.uniform(-max_rotation, max_rotation))
    scale = float(rng.uniform(0.92, 1.08))
    center = (width / 2.0, height / 2.0)
    affine = cv2.getRotationMatrix2D(center, angle, scale)
    affine_h = np.vstack([affine, [0.0, 0.0, 1.0]]).astype(np.float32)
    perspective = cv2.getPerspectiveTransform(src, dst)
    return affine_h @ perspective


def augment_image_and_labels(
    image: np.ndarray,
    labels: list[SegmentLabel],
    rng: np.random.Generator,
    max_perspective: float,
    max_rotation: float,
    mirror_prob: float,
) -> tuple[np.ndarray, list[SegmentLabel]]:
    height, width = image.shape[:2]
    matrix = random_homography(rng, width, height, max_perspective, max_rotation)
    border_value = tuple(int(v) for v in np.median(image.reshape(-1, 3), axis=0))
    augmented = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=border_value)
    should_mirror = rng.random() < mirror_prob
    if should_mirror:
        augmented = cv2.flip(augmented, 1)

    out_labels: list[SegmentLabel] = []
    for label in labels:
        pixel_points = normalized_to_pixels(label.points, width, height).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(pixel_points, matrix).reshape(-1, 2)
        if should_mirror:
            projected[:, 0] = width - 1 - projected[:, 0]
        if len(projected) >= 3 and cv2.contourArea(projected.reshape(-1, 1, 2).astype(np.float32)) >= 12.0:
            out_labels.append(SegmentLabel(label.class_id, pixels_to_normalized(projected, width, height)))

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
    labels: list[SegmentLabel] | None = None,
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
                augmented, aug_labels = augment_image_and_labels(
                    image,
                    labels,
                    rng,
                    args.max_perspective,
                    args.max_rotation,
                    args.mirror_prob,
                )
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge synthetic and manual YOLO segmentation datasets, optionally augmenting manual samples.")
    parser.add_argument("--synthetic", type=Path, default=Path("dataset"))
    parser.add_argument("--manual", type=Path, default=Path("manual_dataset"))
    parser.add_argument("--out", type=Path, default=Path("mixed_dataset"))
    parser.add_argument("--data", type=Path, default=Path("mixed_dataset.yaml"))
    parser.add_argument("--manual-augments", type=int, default=3, help="augmented copies per manual image")
    parser.add_argument("--max-perspective", type=float, default=0.055)
    parser.add_argument("--max-rotation", type=float, default=15.0, help="maximum absolute rotation angle for manual augments")
    parser.add_argument("--mirror-prob", type=float, default=0.5, help="probability of horizontal mirror flip per manual augment")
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
