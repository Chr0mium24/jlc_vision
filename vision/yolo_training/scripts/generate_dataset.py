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
)
from yolo_classes import CLASS_TO_ID, CLASSES, write_dataset_yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DISTRACTOR_TEXT = ("A", "B", "C", "MAP", "JLC", "START", "END", "1", "2", "3")
CIRCLE_MIN_SEGMENT_POINTS = 24
CIRCLE_MAX_SEGMENT_POINTS = 72
NORMAL_PAPER_MIN_WIDTH_RATIO = 0.32
FAR_PAPER_MIN_WIDTH_RATIO = 0.08
FAR_PAPER_MAX_WIDTH_RATIO = 0.22
CIRCLE_DIAMETER_RANGE_MM = (45.0, 120.0)
TRIANGLE_HEIGHT_RANGE_MM = (45.0, 120.0)
RECTANGLE_WIDTH_RANGE_MM = (65.0, 150.0)
RECTANGLE_HEIGHT_RANGE_MM = (35.0, 100.0)
STROKE_RANGE_MM = (2.5, 5.0)


@dataclass(frozen=True)
class LabelSegment:
    class_id: int
    points: np.ndarray

    def to_yolo_line(self) -> str:
        coords = " ".join(f"{value:.6f}" for value in self.points.reshape(-1))
        return f"{self.class_id} {coords}\n"


def mm_to_px(mm: float, dpi: int) -> int:
    return int(round(mm / MM_PER_INCH * dpi))


def rotate_points(points: np.ndarray, center: tuple[float, float], angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-6:
        return points.astype(np.float32)
    angle = math.radians(angle_deg)
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=np.float32)
    return (points.astype(np.float32) - np.array(center, dtype=np.float32)) @ rot.T + np.array(center, dtype=np.float32)


def ellipse_point_count(radius_x: float, radius_y: float) -> int:
    if radius_x <= 0 or radius_y <= 0:
        return CIRCLE_MIN_SEGMENT_POINTS
    perimeter = math.pi * (3 * (radius_x + radius_y) - math.sqrt((3 * radius_x + radius_y) * (radius_x + 3 * radius_y)))
    return int(np.clip(round(perimeter / 13.0), CIRCLE_MIN_SEGMENT_POINTS, CIRCLE_MAX_SEGMENT_POINTS))


def load_background_paths(background_dir: Path | None) -> list[Path]:
    if background_dir is None:
        return []
    return sorted(path for path in background_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def read_background(path: Path, width: int, height: int) -> np.ndarray | None:
    image = cv2.imread(str(path))
    if image is None:
        return None
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def draw_rotated_box(
    image: np.ndarray,
    center: tuple[float, float],
    size: tuple[float, float],
    angle: float,
    color: tuple[int, int, int],
    thickness: int,
) -> np.ndarray:
    box = cv2.boxPoints((center, size, angle)).astype(np.int32)
    cv2.polylines(image, [box], True, color, thickness, cv2.LINE_AA)
    return box.astype(np.float32)


def make_white_field_background(rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    base = rng.uniform(156, 190)
    image = np.full((height, width, 3), base, dtype=np.float32)
    horizon = int(height * rng.uniform(0.18, 0.34))
    floor = np.linspace(1.04, 0.82, height - horizon, dtype=np.float32)[:, None, None]
    image[horizon:] *= floor

    for _ in range(rng.integers(4, 9)):
        table_w = int(rng.integers(width * 0.08, width * 0.22))
        table_h = int(rng.integers(height * 0.025, height * 0.07))
        x = int(rng.integers(-table_w // 2, width - table_w // 2))
        y = int(rng.integers(0, max(1, horizon + height * 0.10)))
        shade = float(rng.uniform(92, 145))
        cv2.rectangle(image, (x, y), (x + table_w, y + table_h), (shade, shade, shade), -1, cv2.LINE_AA)
        for leg_x in (x + table_w * 0.2, x + table_w * 0.8):
            cv2.line(image, (int(leg_x), y + table_h), (int(leg_x + rng.uniform(-12, 12)), y + table_h + int(height * 0.16)), (80, 80, 80), 2, cv2.LINE_AA)

    field_top = int(height * rng.uniform(0.32, 0.48))
    left_top = int(width * rng.uniform(0.12, 0.26))
    right_top = int(width * rng.uniform(0.72, 0.90))
    left_bottom = int(width * rng.uniform(-0.06, 0.08))
    right_bottom = int(width * rng.uniform(0.92, 1.08))
    field = np.array(
        [[left_top, field_top], [right_top, field_top], [right_bottom, height + 10], [left_bottom, height + 10]],
        dtype=np.int32,
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, field, 255, cv2.LINE_AA)

    white = np.full((height, width, 3), rng.uniform(226, 244), dtype=np.float32)
    x_gradient = rng.uniform(-10, 12) * np.linspace(-1, 1, width, dtype=np.float32)[None, :, None]
    y_gradient = rng.uniform(-18, 10) * np.linspace(-1, 1, height, dtype=np.float32)[:, None, None]
    white += x_gradient + y_gradient

    for _ in range(rng.integers(5, 12)):
        x0 = int(rng.integers(left_bottom, right_bottom))
        x1 = int(rng.integers(left_top, right_top))
        y0 = int(rng.integers(field_top, height))
        y1 = int(rng.integers(field_top, height))
        color = float(rng.uniform(188, 222))
        cv2.line(white, (x0, y0), (x1, y1), (color, color, color), int(rng.integers(1, 3)), cv2.LINE_AA)

    for _ in range(rng.integers(5, 10)):
        center = (float(rng.uniform(width * 0.14, width * 0.86)), float(rng.uniform(field_top + 25, height * 0.94)))
        size = (float(rng.uniform(width * 0.055, width * 0.16)), float(rng.uniform(height * 0.045, height * 0.13)))
        angle = float(rng.uniform(-24, 24))
        box = draw_rotated_box(white, center, size, angle, (35, 35, 35), int(rng.integers(2, 5)))
        text = str(rng.choice(("START", "END", "A", "B", "1", "2", "3")))
        text_pos = tuple(np.round(box.mean(axis=0) + rng.uniform(-18, 18, 2)).astype(int))
        cv2.putText(white, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.35, 0.65)), (55, 55, 55), 1, cv2.LINE_AA)

    for _ in range(rng.integers(1, 4)):
        p1 = (int(rng.integers(width * 0.24, width * 0.76)), int(rng.integers(field_top, height * 0.78)))
        p2 = (int(rng.integers(width * 0.24, width * 0.76)), int(rng.integers(field_top, height * 0.96)))
        cv2.line(white, p1, p2, (80, 80, 80), int(rng.integers(1, 3)), cv2.LINE_AA)

    for _ in range(rng.integers(1, 4)):
        center = (int(rng.integers(width * 0.18, width * 0.82)), int(rng.integers(field_top, height * 0.82)))
        cv2.circle(white, center, int(rng.integers(5, 13)), (105, 105, 115), -1, cv2.LINE_AA)

    alpha = (cv2.GaussianBlur(mask, (0, 0), 2.0).astype(np.float32) / 255.0)[..., None]
    image = image * (1.0 - alpha) + white * alpha
    image += rng.normal(0, rng.uniform(1.5, 5.5), image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def make_background(
    rng: np.random.Generator,
    width: int,
    height: int,
    background_paths: list[Path] | None = None,
    white_field_background_ratio: float = 0.0,
) -> np.ndarray:
    if rng.random() < white_field_background_ratio:
        return make_white_field_background(rng, width, height)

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
    white_field_background_ratio: float = 0.0,
) -> np.ndarray:
    width, height = image_size
    image = make_background(rng, width, height, background_paths, white_field_background_ratio)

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


def random_paper_quad(
    rng: np.random.Generator,
    canvas_w: int,
    canvas_h: int,
    margin_ratio: float = 0.06,
    far_sample: bool = False,
) -> np.ndarray:
    margin = float(min(canvas_w, canvas_h) * max(0.0, margin_ratio))
    available_w = max(32.0, canvas_w - 2 * margin)
    available_h = max(32.0, canvas_h - 2 * margin)
    max_paper_h = available_h * 0.82
    max_paper_w = min(available_w * 0.78, max_paper_h * (A4_WIDTH_MM / A4_HEIGHT_MM))
    max_paper_w = max(36.0, max_paper_w)
    short_side = min(canvas_w, canvas_h)
    if far_sample:
        min_paper_w = max(36.0, short_side * FAR_PAPER_MIN_WIDTH_RATIO)
        max_paper_w = min(max_paper_w, max(min_paper_w + 1.0, short_side * FAR_PAPER_MAX_WIDTH_RATIO))
    else:
        min_paper_w = max(48.0, short_side * NORMAL_PAPER_MIN_WIDTH_RATIO)
    if min_paper_w > max_paper_w:
        min_paper_w = max_paper_w * 0.62

    for _ in range(120):
        paper_w = float(rng.uniform(min_paper_w, max_paper_w))
        paper_h = paper_w * (A4_HEIGHT_MM / A4_WIDTH_MM)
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
        dst = rect @ rot.T
        perspective = rng.uniform(0.02, 0.16)
        dst += rng.uniform(
            [-paper_w * perspective, -paper_h * perspective],
            [paper_w * perspective, paper_h * perspective],
            dst.shape,
        ).astype(np.float32)

        min_xy = dst.min(axis=0)
        max_xy = dst.max(axis=0)
        low = np.array([margin - min_xy[0], margin - min_xy[1]], dtype=np.float32)
        high = np.array([canvas_w - margin - max_xy[0], canvas_h - margin - max_xy[1]], dtype=np.float32)
        if np.all(low <= high):
            center = rng.uniform(low, high).astype(np.float32)
            return dst + center

    raise RuntimeError("failed to place A4 paper inside the requested safe margin")


def apply_motion_blur(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    short_side = min(image.shape[:2])
    max_length = max(13, int(round(short_side * 0.045)))
    length = int(rng.integers(9, max_length + 1))
    if length % 2 == 0:
        length += 1

    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    angle = float(rng.uniform(0.0, 180.0))
    matrix = cv2.getRotationMatrix2D((length / 2.0 - 0.5, length / 2.0 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (length, length), flags=cv2.INTER_LINEAR)
    kernel_sum = float(kernel.sum())
    if kernel_sum <= 0:
        return image
    kernel /= kernel_sum
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def draw_partial_occluder(image: np.ndarray, rng: np.random.Generator, paper_points: np.ndarray) -> None:
    canvas_h, canvas_w = image.shape[:2]
    points = paper_points.astype(np.float32)
    paper_center = points.mean(axis=0)
    edge_index = int(rng.integers(0, 4))
    start = points[edge_index]
    end = points[(edge_index + 1) % 4]
    edge = end - start
    edge_len = float(np.linalg.norm(edge))
    if edge_len < 8:
        return

    along = edge / edge_len
    center = start + edge * float(rng.uniform(0.22, 0.78))
    inward = paper_center - center
    inward_len = float(np.linalg.norm(inward))
    if inward_len > 1:
        inward /= inward_len
    center = center + inward * edge_len * float(rng.uniform(0.05, 0.18))

    occluder_w = edge_len * float(rng.uniform(0.20, 0.42))
    occluder_h = edge_len * float(rng.uniform(0.08, 0.20))
    angle = math.degrees(math.atan2(float(along[1]), float(along[0]))) + float(rng.uniform(-15, 15))
    box = cv2.boxPoints((tuple(center), (occluder_w, occluder_h), angle)).astype(np.int32)

    mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, box, 255, cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (0, 0), float(rng.uniform(1.2, 3.5)))
    alpha = (mask.astype(np.float32) / 255.0) * float(rng.uniform(0.88, 1.0))
    color_choices = np.array(
        [
            [80, 120, 185],
            [95, 145, 215],
            [60, 60, 70],
            [210, 210, 210],
            [45, 85, 155],
        ],
        dtype=np.float32,
    )
    color = color_choices[int(rng.integers(0, len(color_choices)))]
    image[:] = image * (1.0 - alpha[..., None]) + color * alpha[..., None]


def random_target_spec(shape: str, rng: np.random.Generator, border_mm: float, dynamic_shapes: bool) -> tuple[TargetSpec, float]:
    if not dynamic_shapes:
        return TargetSpec(shape=shape, stroke_mm=DEFAULT_STROKE_MM, border_mm=border_mm), 0.0

    stroke_mm = float(rng.uniform(*STROKE_RANGE_MM))
    rotation_deg = float(rng.uniform(0.0, 360.0)) if shape in {"triangle", "rectangle"} else 0.0
    spec = TargetSpec(shape=shape, stroke_mm=stroke_mm, border_mm=border_mm)
    if shape == "circle":
        spec = TargetSpec(
            shape=shape,
            stroke_mm=stroke_mm,
            border_mm=border_mm,
            circle_diameter_mm=float(rng.uniform(*CIRCLE_DIAMETER_RANGE_MM)),
        )
    elif shape == "triangle":
        spec = TargetSpec(
            shape=shape,
            stroke_mm=stroke_mm,
            border_mm=border_mm,
            triangle_height_mm=float(rng.uniform(*TRIANGLE_HEIGHT_RANGE_MM)),
        )
    elif shape == "rectangle":
        spec = TargetSpec(
            shape=shape,
            stroke_mm=stroke_mm,
            border_mm=border_mm,
            rectangle_width_mm=float(rng.uniform(*RECTANGLE_WIDTH_RANGE_MM)),
            rectangle_height_mm=float(rng.uniform(*RECTANGLE_HEIGHT_RANGE_MM)),
        )
    return spec, rotation_deg


def render_synthetic_target_image(spec: TargetSpec, dpi: int, rotation_deg: float = 0.0) -> np.ndarray:
    width = mm_to_px(A4_WIDTH_MM, dpi)
    height = mm_to_px(A4_HEIGHT_MM, dpi)
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    center = (width / 2.0, height / 2.0)
    thickness = max(1, mm_to_px(spec.stroke_mm, dpi))

    if spec.border_mm > 0:
        border = max(1, mm_to_px(spec.border_mm, dpi))
        image[:border, :] = 0
        image[height - border :, :] = 0
        image[:, :border] = 0
        image[:, width - border :] = 0

    if spec.shape == "circle":
        radius = mm_to_px(spec.circle_diameter_mm / 2.0, dpi)
        cv2.circle(image, (int(round(center[0])), int(round(center[1]))), radius, (0, 0, 0), thickness, lineType=cv2.LINE_AA)
        return image

    if spec.shape == "rectangle":
        rect_w = mm_to_px(spec.rectangle_width_mm, dpi)
        rect_h = mm_to_px(spec.rectangle_height_mm, dpi)
        points = np.array(
            [
                [center[0] - rect_w / 2, center[1] - rect_h / 2],
                [center[0] + rect_w / 2, center[1] - rect_h / 2],
                [center[0] + rect_w / 2, center[1] + rect_h / 2],
                [center[0] - rect_w / 2, center[1] + rect_h / 2],
            ],
            dtype=np.float32,
        )
        cv2.polylines(image, [np.round(rotate_points(points, center, rotation_deg)).astype(np.int32)], True, (0, 0, 0), thickness, lineType=cv2.LINE_AA)
        return image

    if spec.shape == "triangle":
        tri_h = mm_to_px(spec.triangle_height_mm, dpi)
        tri_w = 2 * tri_h / math.sqrt(3)
        points = np.array(
            [
                [center[0], center[1] - tri_h / 2],
                [center[0] - tri_w / 2, center[1] + tri_h / 2],
                [center[0] + tri_w / 2, center[1] + tri_h / 2],
            ],
            dtype=np.float32,
        )
        cv2.polylines(image, [np.round(rotate_points(points, center, rotation_deg)).astype(np.int32)], True, (0, 0, 0), thickness, lineType=cv2.LINE_AA)
        return image

    raise ValueError(f"unsupported shape: {spec.shape}")


def shape_contour_points(spec: TargetSpec, dpi: int, image_shape: tuple[int, int], rotation_deg: float = 0.0) -> np.ndarray:
    height, width = image_shape[:2]
    cx = width / 2.0
    cy = height / 2.0
    center = (cx, cy)
    pad = mm_to_px(spec.stroke_mm / 2.0 + 1.0, dpi)

    if spec.shape == "circle":
        radius = mm_to_px(spec.circle_diameter_mm / 2.0, dpi) + pad
        angles = np.linspace(0, 2 * math.pi, ellipse_point_count(radius, radius), endpoint=False)
        return np.column_stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)]).astype(np.float32)

    if spec.shape == "rectangle":
        rect_w = mm_to_px(spec.rectangle_width_mm, dpi) + 2 * pad
        rect_h = mm_to_px(spec.rectangle_height_mm, dpi) + 2 * pad
        points = np.array(
            [
                [cx - rect_w / 2, cy - rect_h / 2],
                [cx + rect_w / 2, cy - rect_h / 2],
                [cx + rect_w / 2, cy + rect_h / 2],
                [cx - rect_w / 2, cy + rect_h / 2],
            ],
            dtype=np.float32,
        )
        return rotate_points(points, center, rotation_deg).astype(np.float32)

    if spec.shape == "triangle":
        tri_h = mm_to_px(spec.triangle_height_mm, dpi) + 2 * pad
        tri_w = 2 * tri_h / math.sqrt(3)
        points = np.array(
            [
                [cx, cy - tri_h / 2],
                [cx - tri_w / 2, cy + tri_h / 2],
                [cx + tri_w / 2, cy + tri_h / 2],
            ],
            dtype=np.float32,
        )
        return rotate_points(points, center, rotation_deg).astype(np.float32)

    raise ValueError(f"unsupported shape: {spec.shape}")


def segment_from_points(class_id: int, points: np.ndarray, canvas_w: int, canvas_h: int) -> LabelSegment | None:
    if len(points) < 3:
        return None
    clipped = points.astype(np.float32).copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, canvas_w - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], 0, canvas_h - 1)
    if cv2.contourArea(clipped.reshape(-1, 1, 2)) < 12.0:
        return None
    normalized = clipped / np.array([canvas_w, canvas_h], dtype=np.float32)
    return LabelSegment(class_id, normalized)


def paste_paper_on_background(
    paper: np.ndarray,
    rng: np.random.Generator,
    image_size: tuple[int, int],
    background_paths: list[Path] | None = None,
    paper_margin_ratio: float = 0.06,
    far_sample: bool = False,
    motion_blur_ratio: float = 0.0,
    white_field_background_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    canvas_w, canvas_h = image_size
    target_h, target_w = paper.shape[:2]
    src = np.array([[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]], dtype=np.float32)
    dst = random_paper_quad(rng, canvas_w, canvas_h, paper_margin_ratio, far_sample)
    matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    image = make_background(rng, canvas_w, canvas_h, background_paths, white_field_background_ratio).astype(np.float32)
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
    image = np.clip(image, 0, 255).astype(np.uint8)
    if rng.random() < motion_blur_ratio:
        image = apply_motion_blur(image, rng)
    return image, dst


def make_bordered_text_negative(
    rng: np.random.Generator,
    image_size: tuple[int, int],
    dpi: int,
    background_paths: list[Path] | None = None,
    paper_margin_ratio: float = 0.06,
    far_sample: bool = False,
    motion_blur_ratio: float = 0.0,
    white_field_background_ratio: float = 0.0,
) -> tuple[np.ndarray, list[LabelSegment]]:
    canvas_w, canvas_h = image_size
    paper = render_text_distractor_page(rng, dpi)
    image, paper_points = paste_paper_on_background(
        paper,
        rng,
        image_size,
        background_paths,
        paper_margin_ratio,
        far_sample,
        motion_blur_ratio,
        white_field_background_ratio,
    )

    if rng.random() < 0.45:
        draw_field_map_noise(image, rng, color=(30, 30, 30))

    paper_segment = segment_from_points(CLASS_TO_ID["paper"], paper_points, canvas_w, canvas_h)
    return image, [paper_segment] if paper_segment is not None else []


def synthesize_sample(
    shape: str,
    rng: np.random.Generator,
    image_size: tuple[int, int],
    dpi: int,
    border_mm: float,
    dynamic_shapes: bool,
    dynamic_shape_ratio: float,
    background_paths: list[Path] | None = None,
    paper_margin_ratio: float = 0.06,
    occlusion_ratio: float = 0.35,
    far_sample: bool = False,
    motion_blur_ratio: float = 0.08,
    white_field_background_ratio: float = 0.0,
) -> tuple[np.ndarray, list[LabelSegment]]:
    canvas_w, canvas_h = image_size
    use_dynamic_shape = dynamic_shapes and rng.random() < dynamic_shape_ratio
    spec, shape_rotation_deg = random_target_spec(shape, rng, border_mm, use_dynamic_shape)
    target = render_synthetic_target_image(spec, dpi=dpi, rotation_deg=shape_rotation_deg)
    target_h, target_w = target.shape[:2]
    src = np.array([[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]], dtype=np.float32)
    dst = random_paper_quad(rng, canvas_w, canvas_h, paper_margin_ratio, far_sample)
    matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))

    image = make_background(rng, canvas_w, canvas_h, background_paths, white_field_background_ratio).astype(np.float32)
    warped = cv2.warpPerspective(target, matrix, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(
        np.full((target_h, target_w), 255, dtype=np.uint8),
        matrix,
        (canvas_w, canvas_h),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    image[mask > 0] = warped[mask > 0].astype(np.float32)

    if rng.random() < occlusion_ratio:
        draw_partial_occluder(image, rng, dst)

    image *= rng.uniform(0.84, 1.14)
    image += rng.normal(0, rng.uniform(2.0, 10.0), image.shape)
    if rng.random() < 0.45:
        image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.2, 1.1)))
    image = np.clip(image, 0, 255).astype(np.uint8)
    if rng.random() < motion_blur_ratio:
        image = apply_motion_blur(image, rng)

    shape_points = shape_contour_points(spec, dpi, target.shape, shape_rotation_deg)
    projected_shape = cv2.perspectiveTransform(shape_points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    shape_segment = segment_from_points(CLASS_TO_ID[shape], projected_shape, canvas_w, canvas_h)
    paper_segment = segment_from_points(CLASS_TO_ID["paper"], dst, canvas_w, canvas_h)
    return image, [segment for segment in (shape_segment, paper_segment) if segment is not None]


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
        segments: list[LabelSegment] = []
        if rng.random() < args.negative_ratio:
            shape = "negative"
            if rng.random() < args.bordered_text_negative_ratio:
                shape = "bordered_text_negative"
                image, segments = make_bordered_text_negative(
                    rng,
                    canvas_size,
                    args.dpi,
                    args.background_paths,
                    args.paper_margin_ratio,
                    rng.random() < args.far_sample_ratio,
                    args.motion_blur_ratio,
                    args.white_field_background_ratio,
                )
            else:
                image = make_negative_sample(rng, canvas_size, args.background_paths, args.white_field_background_ratio)
        else:
            shape = str(rng.choice(SHAPES))
            image, segments = synthesize_sample(
                shape,
                rng,
                canvas_size,
                args.dpi,
                args.border_mm,
                args.dynamic_shapes,
                args.dynamic_shape_ratio,
                args.background_paths,
                args.paper_margin_ratio,
                args.occlusion_ratio,
                rng.random() < args.far_sample_ratio,
                args.motion_blur_ratio,
                args.white_field_background_ratio,
            )
            if not any(segment.class_id == CLASS_TO_ID[shape] for segment in segments):
                continue

        stem = f"{split}_{written:06d}_{shape}"
        cv2.imwrite(str(images_dir / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        with (labels_dir / f"{stem}.txt").open("w", encoding="utf-8") as f:
            for segment in segments:
                f.write(segment.to_yolo_line())
        written += 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a synthetic YOLO segmentation dataset for JLC targets and A4 paper contours.")
    parser.add_argument("--out", type=Path, default=Path("dataset"))
    parser.add_argument("--data", type=Path, default=Path("dataset.yaml"), help="output dataset YAML path")
    parser.add_argument("--count", type=int, default=3000, help="number of training images")
    parser.add_argument("--val-count", type=int, default=600, help="number of validation images")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--border-mm", type=float, default=0.0, help="optional A4 paper border width; default is borderless")
    parser.add_argument(
        "--dynamic-shapes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="randomize target shape size and in-paper orientation within the contest limits",
    )
    parser.add_argument(
        "--dynamic-shape-ratio",
        type=float,
        default=0.25,
        help="fraction of positive samples using randomized shape size/orientation; the rest use the three canonical target patterns",
    )
    parser.add_argument(
        "--paper-margin-ratio",
        type=float,
        default=0.06,
        help="minimum safe margin around generated A4 paper as a fraction of the shorter image side",
    )
    parser.add_argument(
        "--occlusion-ratio",
        type=float,
        default=0.35,
        help="fraction of positive samples with a partial occluder; labels keep the full A4 4-point contour",
    )
    parser.add_argument(
        "--far-sample-ratio",
        type=float,
        default=0.12,
        help="fraction of A4 samples rendered as distant/small paper",
    )
    parser.add_argument(
        "--motion-blur-ratio",
        type=float,
        default=0.08,
        help="fraction of A4 samples with light directional motion blur",
    )
    parser.add_argument(
        "--white-field-background-ratio",
        type=float,
        default=0.22,
        help="fraction of samples using a white field/table background with map-like distractors",
    )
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
    write_dataset_yaml(args.data, args.out)
    print(args.out)
    print(args.data)
    print(f"classes={', '.join(CLASSES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
