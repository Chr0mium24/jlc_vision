from __future__ import annotations

import argparse
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from target_vision.cli import (
    A4_HEIGHT_MM,
    A4_WIDTH_MM,
    DEFAULT_STROKE_MM,
    MM_PER_INCH,
    SHAPES,
    TargetSpec,
    render_target_image,
)
from yolo_classes import CLASS_TO_ID, CLASSES, write_dataset_yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DISTRACTOR_TEXT = ("A", "B", "C", "MAP", "JLC", "START", "END", "1", "2", "3")


@dataclass(frozen=True)
class LabelBox:
    class_id: int
    xc: float
    yc: float
    width: float
    height: float


def mm_to_px(mm: float, dpi: int) -> int:
    return int(round(mm / MM_PER_INCH * dpi))


def shape_bbox_points(spec: TargetSpec, dpi: int, image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape[:2]
    cx = width / 2.0
    cy = height / 2.0
    pad = mm_to_px(spec.stroke_mm / 2.0 + 1.0, dpi)

    if spec.shape == "circle":
        radius = mm_to_px(spec.circle_diameter_mm / 2.0, dpi)
        x0, x1 = cx - radius - pad, cx + radius + pad
        y0, y1 = cy - radius - pad, cy + radius + pad
    elif spec.shape == "rectangle":
        rect_w = mm_to_px(spec.rectangle_width_mm, dpi)
        rect_h = mm_to_px(spec.rectangle_height_mm, dpi)
        x0, x1 = cx - rect_w / 2.0 - pad, cx + rect_w / 2.0 + pad
        y0, y1 = cy - rect_h / 2.0 - pad, cy + rect_h / 2.0 + pad
    elif spec.shape == "triangle":
        tri_h = mm_to_px(spec.triangle_height_mm, dpi)
        tri_w = 2 * tri_h / math.sqrt(3)
        x0, x1 = cx - tri_w / 2.0 - pad, cx + tri_w / 2.0 + pad
        y0, y1 = cy - tri_h / 2.0 - pad, cy + tri_h / 2.0 + pad
    else:
        raise ValueError(f"unsupported shape: {spec.shape}")

    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def load_background_paths(background_dir: Path | None) -> list[Path]:
    if background_dir is None:
        return []
    return sorted(path for path in background_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def read_background(path: Path, width: int, height: int) -> np.ndarray | None:
    image = cv2.imread(str(path))
    if image is None:
        return None
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def make_background(
    rng: np.random.Generator,
    width: int,
    height: int,
    background_paths: list[Path] | None = None,
) -> np.ndarray:
    if background_paths and rng.random() < 0.72:
        background = read_background(Path(rng.choice(background_paths)), width, height)
        if background is not None:
            return background

    base = rng.uniform(145, 220)
    image = np.full((height, width, 3), base, dtype=np.float32)
    x_gradient = rng.uniform(-35, 35) * np.linspace(-1, 1, width, dtype=np.float32)[None, :, None]
    y_gradient = rng.uniform(-28, 28) * np.linspace(-1, 1, height, dtype=np.float32)[:, None, None]
    image += x_gradient + y_gradient

    for _ in range(rng.integers(5, 18)):
        color = float(rng.uniform(70, 210))
        p1 = (int(rng.integers(-width // 4, width)), int(rng.integers(-height // 4, height)))
        p2 = (int(rng.integers(0, width + width // 4)), int(rng.integers(0, height + height // 4)))
        cv2.line(image, p1, p2, (color, color, color), int(rng.integers(1, 4)), cv2.LINE_AA)

    for _ in range(rng.integers(0, 3)):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        w = int(rng.integers(width * 0.03, width * 0.12))
        h = int(rng.integers(height * 0.22, height * 0.55))
        cv2.rectangle(image, (x, y), (min(width - 1, x + w), min(height - 1, y + h)), (245, 245, 245), -1)

    image += rng.normal(0, rng.uniform(2.0, 9.0), image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def make_negative_sample(
    rng: np.random.Generator,
    image_size: tuple[int, int],
    background_paths: list[Path] | None = None,
) -> np.ndarray:
    width, height = image_size
    image = make_background(rng, width, height, background_paths)

    for _ in range(rng.integers(4, 12)):
        color = tuple(int(v) for v in rng.uniform(0, 80, 3))
        x0 = int(rng.integers(0, width))
        y0 = int(rng.integers(0, height))
        x1 = int(rng.integers(0, width))
        y1 = int(rng.integers(0, height))
        cv2.line(image, (x0, y0), (x1, y1), color, int(rng.integers(2, 8)), cv2.LINE_AA)

    for text in rng.choice(["MAP", "A4", "TARGET", "JLC"], size=int(rng.integers(0, 3)), replace=True):
        pos = (int(rng.integers(10, max(11, width - 180))), int(rng.integers(50, max(51, height - 20))))
        scale = float(rng.uniform(0.9, 2.4))
        cv2.putText(image, str(text), pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), int(rng.integers(2, 6)), cv2.LINE_AA)

    return image


def draw_field_map_noise(image: np.ndarray, rng: np.random.Generator, color: tuple[int, int, int] = (25, 25, 25)) -> None:
    height, width = image.shape[:2]
    margin = int(min(width, height) * rng.uniform(0.08, 0.18))
    cv2.rectangle(image, (margin, margin), (width - margin, height - margin), color, int(rng.integers(2, 6)), cv2.LINE_AA)

    for _ in range(rng.integers(3, 9)):
        x0 = int(rng.integers(margin, max(margin + 1, width - margin)))
        y0 = int(rng.integers(margin, max(margin + 1, height - margin)))
        x1 = int(rng.integers(margin, max(margin + 1, width - margin)))
        y1 = int(rng.integers(margin, max(margin + 1, height - margin)))
        cv2.line(image, (x0, y0), (x1, y1), color, int(rng.integers(2, 7)), cv2.LINE_AA)

    for _ in range(rng.integers(1, 5)):
        x = int(rng.integers(margin, max(margin + 1, width - margin)))
        y = int(rng.integers(margin, max(margin + 1, height - margin)))
        w = int(rng.integers(width * 0.08, width * 0.24))
        h = int(rng.integers(height * 0.05, height * 0.16))
        cv2.rectangle(image, (x, y), (min(width - margin, x + w), min(height - margin, y + h)), color, int(rng.integers(2, 6)), cv2.LINE_AA)


def render_text_distractor_page(rng: np.random.Generator, dpi: int) -> np.ndarray:
    width = mm_to_px(A4_WIDTH_MM, dpi)
    height = mm_to_px(A4_HEIGHT_MM, dpi)
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    border = max(1, mm_to_px(15.0, dpi))
    image[:border, :] = 0
    image[height - border :, :] = 0
    image[:, :border] = 0
    image[:, width - border :] = 0

    if rng.random() < 0.55:
        draw_field_map_noise(image, rng)

    for _ in range(rng.integers(1, 5)):
        text = str(rng.choice(DISTRACTOR_TEXT))
        scale = float(rng.uniform(2.4, 7.0)) * dpi / 150.0
        thickness = max(2, int(round(rng.integers(3, 9) * dpi / 150.0)))
        size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        x = int(rng.integers(border + 12, max(border + 13, width - border - size[0] - 12)))
        y = int(rng.integers(border + size[1] + 12, max(border + size[1] + 13, height - border - 12)))
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)

    return image


def random_paper_quad(rng: np.random.Generator, canvas_w: int, canvas_h: int) -> np.ndarray:
    paper_w = float(rng.uniform(canvas_w * 0.34, canvas_w * 0.66))
    paper_h = paper_w * (A4_HEIGHT_MM / A4_WIDTH_MM)
    if paper_h > canvas_h * 0.82:
        paper_h = canvas_h * float(rng.uniform(0.56, 0.82))
        paper_w = paper_h * (A4_WIDTH_MM / A4_HEIGHT_MM)

    cx = float(rng.uniform(canvas_w * 0.36, canvas_w * 0.64))
    cy = float(rng.uniform(canvas_h * 0.40, canvas_h * 0.62))
    rect = np.array(
        [
            [-paper_w / 2, -paper_h / 2],
            [paper_w / 2, -paper_h / 2],
            [paper_w / 2, paper_h / 2],
            [-paper_w / 2, paper_h / 2],
        ],
        dtype=np.float32,
    )
    angle = float(rng.uniform(-18, 18) * math.pi / 180)
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=np.float32)
    dst = rect @ rot.T + np.array([cx, cy], dtype=np.float32)
    perspective = rng.uniform(0.02, 0.16)
    dst += rng.uniform(-paper_w * perspective, paper_w * perspective, dst.shape).astype(np.float32)
    dst[:, 0] = np.clip(dst[:, 0], 8, canvas_w - 9)
    dst[:, 1] = np.clip(dst[:, 1], 8, canvas_h - 9)
    return dst


def paste_paper_on_background(
    paper: np.ndarray,
    rng: np.random.Generator,
    image_size: tuple[int, int],
    background_paths: list[Path] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    canvas_w, canvas_h = image_size
    target_h, target_w = paper.shape[:2]
    src = np.array([[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]], dtype=np.float32)
    dst = random_paper_quad(rng, canvas_w, canvas_h)
    matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    image = make_background(rng, canvas_w, canvas_h, background_paths).astype(np.float32)
    warped = cv2.warpPerspective(paper, matrix, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(
        np.full((target_h, target_w), 255, dtype=np.uint8),
        matrix,
        (canvas_w, canvas_h),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    image[mask > 0] = warped[mask > 0].astype(np.float32)
    image *= rng.uniform(0.84, 1.14)
    image += rng.normal(0, rng.uniform(2.0, 10.0), image.shape)
    if rng.random() < 0.45:
        image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.2, 1.1)))
    return np.clip(image, 0, 255).astype(np.uint8), dst


def make_bordered_text_negative(
    rng: np.random.Generator,
    image_size: tuple[int, int],
    dpi: int,
    background_paths: list[Path] | None = None,
) -> tuple[np.ndarray, LabelBox | None]:
    canvas_w, canvas_h = image_size
    paper = render_text_distractor_page(rng, dpi)
    image, paper_points = paste_paper_on_background(paper, rng, image_size, background_paths)

    if rng.random() < 0.45:
        draw_field_map_noise(image, rng, color=(30, 30, 30))

    box = yolo_box_from_points(paper_points, canvas_w, canvas_h)
    return image, LabelBox(CLASS_TO_ID["paper"], *box) if box is not None else None


def yolo_box_from_points(points: np.ndarray, canvas_w: int, canvas_h: int) -> tuple[float, float, float, float] | None:
    x0 = max(0.0, float(points[:, 0].min()))
    y0 = max(0.0, float(points[:, 1].min()))
    x1 = min(float(canvas_w - 1), float(points[:, 0].max()))
    y1 = min(float(canvas_h - 1), float(points[:, 1].max()))
    if x1 <= x0 or y1 <= y0:
        return None
    return ((x0 + x1) / 2 / canvas_w, (y0 + y1) / 2 / canvas_h, (x1 - x0) / canvas_w, (y1 - y0) / canvas_h)


def synthesize_sample(
    shape: str,
    rng: np.random.Generator,
    image_size: tuple[int, int],
    dpi: int,
    border_mm: float,
    background_paths: list[Path] | None = None,
) -> tuple[np.ndarray, list[LabelBox]]:
    canvas_w, canvas_h = image_size
    spec = TargetSpec(shape=shape, stroke_mm=DEFAULT_STROKE_MM, border_mm=border_mm)
    target = render_target_image(spec, dpi=dpi)
    target_h, target_w = target.shape[:2]
    src = np.array([[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]], dtype=np.float32)
    dst = random_paper_quad(rng, canvas_w, canvas_h)
    matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))

    image = make_background(rng, canvas_w, canvas_h, background_paths).astype(np.float32)
    warped = cv2.warpPerspective(target, matrix, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(
        np.full((target_h, target_w), 255, dtype=np.uint8),
        matrix,
        (canvas_w, canvas_h),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    image[mask > 0] = warped[mask > 0].astype(np.float32)

    if rng.random() < 0.35:
        x = int(rng.integers(0, canvas_w))
        y = int(rng.integers(0, canvas_h))
        w = int(rng.integers(canvas_w * 0.04, canvas_w * 0.16))
        h = int(rng.integers(canvas_h * 0.04, canvas_h * 0.18))
        color = tuple(float(v) for v in rng.uniform(35, 235, 3))
        cv2.rectangle(image, (x, y), (min(canvas_w - 1, x + w), min(canvas_h - 1, y + h)), color, -1)

    image *= rng.uniform(0.84, 1.14)
    image += rng.normal(0, rng.uniform(2.0, 10.0), image.shape)
    if rng.random() < 0.45:
        image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.2, 1.1)))
    image = np.clip(image, 0, 255).astype(np.uint8)

    bbox_points = shape_bbox_points(spec, dpi, target.shape)
    projected = cv2.perspectiveTransform(bbox_points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    shape_box = yolo_box_from_points(projected, canvas_w, canvas_h)
    paper_box = yolo_box_from_points(dst, canvas_w, canvas_h)
    labels: list[LabelBox] = []
    if shape_box is not None:
        labels.append(LabelBox(CLASS_TO_ID[shape], *shape_box))
    if paper_box is not None:
        labels.append(LabelBox(CLASS_TO_ID["paper"], *paper_box))
    return image, labels


def write_split(out_dir: Path, split: str, count: int, args: argparse.Namespace, rng: np.random.Generator) -> None:
    images_dir = out_dir / "images" / split
    labels_dir = out_dir / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    canvas_size = (args.width, args.height)
    written = 0
    attempts = 0
    while written < count:
        attempts += 1
        if attempts > count * 8:
            raise RuntimeError(f"failed to synthesize enough valid {split} samples")
        labels: list[LabelBox] = []
        if rng.random() < args.negative_ratio:
            shape = "negative"
            if rng.random() < args.bordered_text_negative_ratio:
                shape = "bordered_text_negative"
                image, paper_label = make_bordered_text_negative(rng, canvas_size, args.dpi, args.background_paths)
                if paper_label is not None:
                    labels.append(paper_label)
            else:
                image = make_negative_sample(rng, canvas_size, args.background_paths)
        else:
            shape = str(rng.choice(SHAPES))
            image, labels = synthesize_sample(shape, rng, canvas_size, args.dpi, args.border_mm, args.background_paths)
            shape_labels = [label for label in labels if label.class_id != CLASS_TO_ID["paper"]]
            if not shape_labels or shape_labels[0].width < 0.02 or shape_labels[0].height < 0.02:
                continue

        stem = f"{split}_{written:06d}_{shape}"
        cv2.imwrite(str(images_dir / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        with (labels_dir / f"{stem}.txt").open("w", encoding="utf-8") as f:
            for label in labels:
                f.write(f"{label.class_id} {label.xc:.6f} {label.yc:.6f} {label.width:.6f} {label.height:.6f}\n")
        written += 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a synthetic YOLO dataset for JLC target shapes and A4 paper boxes.")
    parser.add_argument("--out", type=Path, default=Path("dataset"))
    parser.add_argument("--count", type=int, default=3000, help="number of training images")
    parser.add_argument("--val-count", type=int, default=600, help="number of validation images")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--border-mm", type=float, default=0.0, help="optional A4 paper border width; default is borderless")
    parser.add_argument("--seed", type=int, default=20260523)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--negative-ratio", type=float, default=0.15, help="fraction of empty-label background images")
    parser.add_argument(
        "--bordered-text-negative-ratio",
        type=float,
        default=0.45,
        help="fraction of shape-negative samples containing labeled A4 paper with text/map distractors",
    )
    parser.add_argument("--background-dir", type=Path, help="optional real background photos to mix into synthetic samples")
    parser.add_argument("--clean", action="store_true", help="delete the output dataset before generating")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.clean and args.out.exists():
        shutil.rmtree(args.out)

    rng = np.random.default_rng(args.seed)
    args.background_paths = load_background_paths(args.background_dir)
    if args.background_dir is not None:
        print(f"backgrounds={len(args.background_paths)}")
    write_split(args.out, "train", args.count, args, rng)
    write_split(args.out, "val", args.val_count, args, rng)
    write_dataset_yaml(Path("dataset.yaml"), args.out)
    print(args.out)
    print("dataset.yaml")
    print(f"classes={', '.join(CLASSES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
