from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


MM_PER_INCH = 25.4
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
DEFAULT_STROKE_MM = 4.0
DEFAULT_BORDER_MM = 15.0
DEFAULT_DPI = 300
DEFAULT_YOLO_WEIGHTS = Path(__file__).resolve().parents[1] / "yolo_training" / "best.pt"
DEFAULT_YOLO_IMGSZ = 640
DEFAULT_YOLO_CONF = 0.35
DEFAULT_YOLO_CENTER_RADIUS = 0.30
SHAPES = ("circle", "triangle", "rectangle")
PAPER_MODES = ("auto", "bordered", "borderless")
YOLO_MODES = ("auto", "on", "off")
YOLO_CLASS_NAMES = {0: "circle", 1: "triangle", 2: "rectangle"}
EXPECTED_SHAPE_BBOX_MM = {
    "circle": (120.0, 120.0),
    "triangle": (2 * 120.0 / math.sqrt(3), 120.0),
    "rectangle": (150.0, 100.0),
}


@dataclass(frozen=True)
class TargetSpec:
    shape: str
    stroke_mm: float = DEFAULT_STROKE_MM
    border_mm: float = 0.0
    circle_diameter_mm: float = 120.0
    triangle_height_mm: float = 120.0
    rectangle_width_mm: float = 150.0
    rectangle_height_mm: float = 100.0


@dataclass(frozen=True)
class YoloShapeHint:
    label: str
    confidence: float
    box: tuple[float, float, float, float]
    center: tuple[float, float]


@dataclass
class DetectionResult:
    label: str
    contour: np.ndarray
    rectified_contour: np.ndarray | None
    paper_quad: np.ndarray | None
    rectified: np.ndarray | None
    rectified_to_image: np.ndarray | None
    rectified_size: tuple[int, int] | None
    confidence: float
    shape_center: tuple[float, float] | None = None
    yolo_hint: YoloShapeHint | None = None


def mm_to_px(mm: float, dpi: int) -> int:
    return int(round(mm / MM_PER_INCH * dpi))


def mm_to_pt(mm: float) -> float:
    return mm / MM_PER_INCH * 72.0


def shape_list(value: str) -> list[str]:
    if value == "all":
        return list(SHAPES)
    if value not in SHAPES:
        raise argparse.ArgumentTypeError(f"shape must be one of {', '.join(SHAPES)} or all")
    return [value]


def yolo_label_for_class(class_id: int, names: object) -> str | None:
    if isinstance(names, dict):
        name = str(names.get(class_id, names.get(str(class_id), ""))).lower()
        if name in SHAPES:
            return name
    elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        name = str(names[class_id]).lower()
        if name in SHAPES:
            return name
    return YOLO_CLASS_NAMES.get(class_id)


class YoloShapeDetector:
    def __init__(
        self,
        weights: Path,
        imgsz: int = DEFAULT_YOLO_IMGSZ,
        conf: float = DEFAULT_YOLO_CONF,
        device: str | None = None,
    ) -> None:
        if not weights.exists():
            raise FileNotFoundError(weights)
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "YOLO support requires ultralytics. Run from vision/yolo_training with uv, "
                "or install the YOLO training environment."
            ) from exc

        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.conf = conf
        self.device = device

    def predict(
        self,
        image: np.ndarray,
        expected_center: tuple[float, float] | None = None,
        center_radius_ratio: float = DEFAULT_YOLO_CENTER_RADIUS,
    ) -> YoloShapeHint | None:
        kwargs: dict[str, object] = {
            "imgsz": self.imgsz,
            "conf": self.conf,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device

        result = self.model.predict(image, **kwargs)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return None

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        names = getattr(result, "names", None)
        height, width = image.shape[:2]
        image_area = max(float(width * height), 1.0)
        expected = np.array(expected_center, dtype=np.float32) if expected_center is not None else None
        max_center_distance = max(8.0, min(width, height) * center_radius_ratio)

        scored: list[tuple[float, YoloShapeHint]] = []
        for box, confidence, class_id in zip(xyxy, confs, classes):
            label = yolo_label_for_class(int(class_id), names)
            if label is None:
                continue

            x1, y1, x2, y2 = [float(value) for value in box]
            if x2 <= x1 or y2 <= y1:
                continue
            center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)

            center_score = 1.0
            if expected is not None:
                distance = float(np.linalg.norm(center - expected))
                if distance > max_center_distance:
                    continue
                center_score = 1.0 - distance / max_center_distance

            box_area_ratio = max((x2 - x1) * (y2 - y1), 1.0) / image_area
            size_score = 1.0 / (1.0 + max(0.0, box_area_ratio - 0.18) * 4.0)
            score = float(confidence) * (0.62 + 0.38 * center_score) * size_score
            scored.append(
                (
                    score,
                    YoloShapeHint(
                        label=label,
                        confidence=float(confidence),
                        box=(x1, y1, x2, y2),
                        center=(float(center[0]), float(center[1])),
                    ),
                )
            )

        if not scored:
            return None
        return max(scored, key=lambda item: item[0])[1]


def render_target_image(spec: TargetSpec, dpi: int = DEFAULT_DPI) -> np.ndarray:
    width = mm_to_px(A4_WIDTH_MM, dpi)
    height = mm_to_px(A4_HEIGHT_MM, dpi)
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    center = (width // 2, height // 2)
    thickness = max(1, mm_to_px(spec.stroke_mm, dpi))

    if spec.border_mm > 0:
        border = max(1, mm_to_px(spec.border_mm, dpi))
        image[:border, :] = 0
        image[height - border :, :] = 0
        image[:, :border] = 0
        image[:, width - border :] = 0

    if spec.shape == "circle":
        radius = mm_to_px(spec.circle_diameter_mm / 2, dpi)
        cv2.circle(image, center, radius, (0, 0, 0), thickness, lineType=cv2.LINE_AA)
    elif spec.shape == "rectangle":
        rect_w = mm_to_px(spec.rectangle_width_mm, dpi)
        rect_h = mm_to_px(spec.rectangle_height_mm, dpi)
        top_left = (center[0] - rect_w // 2, center[1] - rect_h // 2)
        bottom_right = (center[0] + rect_w // 2, center[1] + rect_h // 2)
        cv2.rectangle(image, top_left, bottom_right, (0, 0, 0), thickness, lineType=cv2.LINE_AA)
    elif spec.shape == "triangle":
        tri_h = mm_to_px(spec.triangle_height_mm, dpi)
        tri_w = int(round(2 * tri_h / math.sqrt(3)))
        points = np.array(
            [
                [center[0], center[1] - tri_h // 2],
                [center[0] - tri_w // 2, center[1] + tri_h // 2],
                [center[0] + tri_w // 2, center[1] + tri_h // 2],
            ],
            dtype=np.int32,
        )
        cv2.polylines(image, [points], True, (0, 0, 0), thickness, lineType=cv2.LINE_AA)
    else:
        raise ValueError(f"unsupported shape: {spec.shape}")

    return image


def write_target_pdf(spec: TargetSpec, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_w, page_h = A4
    c = canvas.Canvas(str(output_path), pagesize=A4)
    c.setTitle(f"JLC target {spec.shape}")
    c.setStrokeColorRGB(0, 0, 0)
    c.setFillColorRGB(1, 1, 1)
    c.setLineWidth(mm_to_pt(spec.stroke_mm))

    if spec.border_mm > 0:
        c.setLineWidth(mm_to_pt(spec.border_mm))
        half_border = mm_to_pt(spec.border_mm) / 2
        c.rect(half_border, half_border, page_w - 2 * half_border, page_h - 2 * half_border, stroke=1, fill=0)
        c.setLineWidth(mm_to_pt(spec.stroke_mm))

    cx = page_w / 2
    cy = page_h / 2

    if spec.shape == "circle":
        radius = mm_to_pt(spec.circle_diameter_mm / 2)
        c.circle(cx, cy, radius, stroke=1, fill=0)
    elif spec.shape == "rectangle":
        width = mm_to_pt(spec.rectangle_width_mm)
        height = mm_to_pt(spec.rectangle_height_mm)
        c.rect(cx - width / 2, cy - height / 2, width, height, stroke=1, fill=0)
    elif spec.shape == "triangle":
        height = mm_to_pt(spec.triangle_height_mm)
        width = 2 * height / math.sqrt(3)
        path = c.beginPath()
        path.moveTo(cx, cy + height / 2)
        path.lineTo(cx - width / 2, cy - height / 2)
        path.lineTo(cx + width / 2, cy - height / 2)
        path.close()
        c.drawPath(path, stroke=1, fill=0)
    else:
        raise ValueError(f"unsupported shape: {spec.shape}")

    c.showPage()
    c.save()


def generate_targets(out_dir: Path, shapes: Iterable[str], dpi: int, stroke_mm: float, border_mm: float = 0.0) -> list[Path]:
    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for shape in shapes:
        spec = TargetSpec(shape=shape, stroke_mm=stroke_mm, border_mm=border_mm)
        suffix = "_bordered" if border_mm > 0 else ""
        pdf_path = out_dir / f"target_{shape}_a4{suffix}.pdf"
        png_path = out_dir / f"target_{shape}_a4{suffix}_{dpi}dpi.png"
        write_target_pdf(spec, pdf_path)
        cv2.imwrite(str(png_path), render_target_image(spec, dpi))
        written.extend([pdf_path, png_path])
    return written


def simulate_camera_view(
    target: np.ndarray,
    seed: int | None = None,
    canvas_size: tuple[int, int] = (1600, 1200),
    perspective: float = 0.14,
    noise_sigma: float = 10.0,
    blur_sigma: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    canvas_w, canvas_h = canvas_size
    bg = np.full((canvas_h, canvas_w, 3), 182, dtype=np.float32)

    x_gradient = np.linspace(-18, 18, canvas_w, dtype=np.float32)[None, :, None]
    y_gradient = np.linspace(16, -16, canvas_h, dtype=np.float32)[:, None, None]
    bg += x_gradient + y_gradient
    bg += rng.normal(0, 3.0, bg.shape)

    target_h, target_w = target.shape[:2]
    src = np.array(
        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float32,
    )

    paper_w = float(rng.uniform(canvas_w * 0.34, canvas_w * 0.48))
    paper_h = paper_w * (A4_HEIGHT_MM / A4_WIDTH_MM)
    cx = float(rng.uniform(canvas_w * 0.46, canvas_w * 0.54))
    cy = float(rng.uniform(canvas_h * 0.48, canvas_h * 0.56))
    rect = np.array(
        [
            [-paper_w / 2, -paper_h / 2],
            [paper_w / 2, -paper_h / 2],
            [paper_w / 2, paper_h / 2],
            [-paper_w / 2, paper_h / 2],
        ],
        dtype=np.float32,
    )
    angle = float(rng.uniform(-8, 8) * math.pi / 180)
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=np.float32)
    dst = rect @ rot.T + np.array([cx, cy], dtype=np.float32)
    jitter = np.array([paper_w, paper_h], dtype=np.float32) * perspective
    dst += rng.uniform(-jitter, jitter, dst.shape).astype(np.float32)
    dst[:, 0] = np.clip(dst[:, 0], 24, canvas_w - 24)
    dst[:, 1] = np.clip(dst[:, 1], 24, canvas_h - 24)

    matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped = cv2.warpPerspective(target, matrix, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(
        np.full((target_h, target_w), 255, dtype=np.uint8),
        matrix,
        (canvas_w, canvas_h),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )

    image = bg
    image[mask > 0] = warped[mask > 0].astype(np.float32)

    light = np.linspace(0.88, 1.08, canvas_w, dtype=np.float32)[None, :, None]
    image *= light
    image += rng.normal(0, noise_sigma, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)

    if blur_sigma > 0:
        image = cv2.GaussianBlur(image, (0, 0), blur_sigma)

    return image, dst.astype(np.float32)


def order_quad(points: np.ndarray) -> np.ndarray:
    pts = points.reshape(-1, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(diff)]
    ordered[3] = pts[np.argmax(diff)]
    return ordered


def quad_metrics(quad: np.ndarray) -> tuple[float, float, float, float]:
    top = float(np.linalg.norm(quad[1] - quad[0]))
    right = float(np.linalg.norm(quad[2] - quad[1]))
    bottom = float(np.linalg.norm(quad[2] - quad[3]))
    left = float(np.linalg.norm(quad[3] - quad[0]))
    width = max(top, bottom)
    height = max(left, right)
    return top, right, width, height


def rectified_dimensions_for_quad(quad: np.ndarray, width: int) -> tuple[int, int]:
    top, right, _, _ = quad_metrics(quad)
    if top >= right:
        return int(round(width * A4_HEIGHT_MM / A4_WIDTH_MM)), width
    return width, int(round(width * A4_HEIGHT_MM / A4_WIDTH_MM))


def warp_quad_patch(image: np.ndarray, quad: np.ndarray, width: int = 360) -> np.ndarray:
    rect_width, rect_height = rectified_dimensions_for_quad(quad, width)
    dst = np.array(
        [[0, 0], [rect_width - 1, 0], [rect_width - 1, rect_height - 1], [0, rect_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(image, matrix, (rect_width, rect_height), flags=cv2.INTER_LINEAR)


def candidate_mark_score(image: np.ndarray, quad: np.ndarray) -> float:
    patch = warp_quad_patch(image, quad, width=360)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    x0, x1 = int(width * 0.12), int(width * 0.88)
    y0, y1 = int(height * 0.14), int(height * 0.86)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0

    blurred = cv2.GaussianBlur(roi, (3, 3), 0)
    edges = cv2.Canny(blurred, 35, 110)
    edge_ratio = float(np.count_nonzero(edges)) / float(edges.size)
    dark_limit = min(150, max(75, int(np.percentile(roi, 20)) - 8))
    dark = (roi < dark_limit).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_score = 0.0
    roi_area = roi.shape[0] * roi.shape[1]
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < roi_area * 0.0004:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < roi.shape[1] * 0.04 or h < roi.shape[0] * 0.04:
            continue
        contour_score = max(contour_score, min(area / roi_area, 0.04))
    return edge_ratio + contour_score


def paper_candidate_score(image: np.ndarray, quad: np.ndarray, area: float) -> float | None:
    image_h, image_w = image.shape[:2]
    x, y, w, h = cv2.boundingRect(quad.astype(np.int32))
    if x <= 2 or y <= 2 or x + w >= image_w - 2 or y + h >= image_h - 2:
        return None

    _, _, width, height = quad_metrics(quad)
    if width < 1 or height < 1:
        return None
    aspect = max(width, height) / min(width, height)
    if not 1.05 <= aspect <= 2.80:
        return None

    mask = np.zeros((image_h, image_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_value = float(cv2.mean(hsv[:, :, 2], mask=mask)[0])
    mean_saturation = float(cv2.mean(hsv[:, :, 1], mask=mask)[0])
    mean_gray = float(cv2.mean(gray, mask=mask)[0])
    saturated_ratio = float(np.count_nonzero((hsv[:, :, 1] > 115) & (mask > 0))) / max(float(np.count_nonzero(mask)), 1.0)
    if mean_value < 120 or mean_saturation > 95:
        return None
    if saturated_ratio > 0.018:
        return None

    center = quad.mean(axis=0)
    expanded = ((quad - center) * 1.22 + center).astype(np.int32)
    expanded[:, 0] = np.clip(expanded[:, 0], 0, image_w - 1)
    expanded[:, 1] = np.clip(expanded[:, 1], 0, image_h - 1)
    ring_mask = np.zeros((image_h, image_w), dtype=np.uint8)
    cv2.fillConvexPoly(ring_mask, expanded, 255)
    ring_mask = cv2.bitwise_and(ring_mask, cv2.bitwise_not(mask))
    ring_pixels = int(np.count_nonzero(ring_mask))
    ring_gray = float(cv2.mean(gray, mask=ring_mask)[0]) if ring_pixels else mean_gray - 12.0
    contrast = mean_gray - ring_gray

    mark_score = candidate_mark_score(image, quad)
    if contrast < 5.0 and mark_score < 0.014:
        return None
    if mark_score < 0.004:
        return None

    image_center = np.array([image_w / 2, image_h / 2], dtype=np.float32)
    quad_center = quad.mean(axis=0)
    center_score = 1.0 - min(float(np.linalg.norm(quad_center - image_center) / np.linalg.norm(image_center)), 1.0)
    expected_aspect = A4_HEIGHT_MM / A4_WIDTH_MM
    aspect_score = max(0.0, 1.0 - abs(aspect - expected_aspect) / 1.20)
    brightness_score = min(mean_gray / 220.0, 1.25)
    saturation_score = max(0.35, 1.0 - mean_saturation / 120.0)
    contrast_score = min(max(contrast, 0.0) / 26.0, 1.4)
    mark_weight = min(mark_score / 0.035, 1.8)
    return (
        area
        * (0.25 + 0.25 * center_score + 0.20 * aspect_score + 0.30 * mark_weight)
        * brightness_score
        * saturation_score
        * (0.55 + 0.45 * contrast_score)
    )


def collect_paper_candidates(image: np.ndarray, mask: np.ndarray) -> list[tuple[float, np.ndarray]]:
    image_h, image_w = image.shape[:2]
    image_area = image_h * image_w
    kernel_size = max(5, int(round(min(image_h, image_w) * 0.009)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    clean_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * 0.003 or area > image_area * 0.78:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.025 * peri, True)
        quads: list[np.ndarray] = []
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quads.append(order_quad(approx))

        rect = cv2.minAreaRect(contour)
        box_area = rect[1][0] * rect[1][1]
        if box_area > 0 and area / box_area > 0.18:
            quads.append(order_quad(cv2.boxPoints(rect)))

        for quad in quads:
            score = paper_candidate_score(image, quad, area)
            if score is not None:
                candidates.append((score, quad))
    return candidates


def find_paper_quad(image: np.ndarray) -> np.ndarray | None:
    image_h, image_w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    otsu_value, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 151, -7)
    value_threshold = max(135, int(np.percentile(value, 72)), int(otsu_value) - 8)
    low_saturation = saturation < 95
    bright_and_neutral = ((value > value_threshold) & low_saturation).astype(np.uint8) * 255
    relaxed_white = ((value > max(120, int(np.percentile(value, 64)))) & (saturation < 70)).astype(np.uint8) * 255
    threshold_white = cv2.bitwise_and(adaptive, bright_and_neutral)

    candidates: list[tuple[float, np.ndarray]] = []
    for mask in (threshold_white, bright_and_neutral, relaxed_white):
        candidates.extend(collect_paper_candidates(image, mask))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def border_candidate_score(image: np.ndarray, quad: np.ndarray, area: float) -> float | None:
    image_h, image_w = image.shape[:2]
    x, y, w, h = cv2.boundingRect(quad.astype(np.int32))
    if w < image_w * 0.12 or h < image_h * 0.12:
        return None

    _, _, width, height = quad_metrics(quad)
    if width < 1 or height < 1:
        return None
    aspect = max(width, height) / min(width, height)
    expected_aspect = A4_HEIGHT_MM / A4_WIDTH_MM
    if abs(aspect - expected_aspect) > 0.35:
        return None

    patch = warp_quad_patch(image, quad, width=420)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    patch_h, patch_w = gray.shape[:2]
    border_px = max(4, int(round(min(patch_w, patch_h) * DEFAULT_BORDER_MM / min(A4_WIDTH_MM, A4_HEIGHT_MM))))

    border_mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.rectangle(border_mask, (0, 0), (patch_w - 1, patch_h - 1), 255, border_px)
    inner_margin = max(border_px + 4, int(min(patch_w, patch_h) * 0.08))
    inner = gray[inner_margin : patch_h - inner_margin, inner_margin : patch_w - inner_margin]
    if inner.size == 0:
        return None

    border_mean = float(cv2.mean(gray, mask=border_mask)[0])
    inner_mean = float(np.mean(inner))
    dark_limit = min(120, max(70, int(np.percentile(gray, 22)) + 16))
    border_dark_ratio = float(np.count_nonzero((gray < dark_limit) & (border_mask > 0))) / max(
        float(np.count_nonzero(border_mask)), 1.0
    )
    inner_white_ratio = float(np.count_nonzero(inner > 145)) / float(inner.size)
    if border_mean > 155 or inner_mean < 112 or border_dark_ratio < 0.16 or inner_white_ratio < 0.36:
        return None

    aspect_score = max(0.0, 1.0 - abs(aspect - expected_aspect) / 0.35)
    contrast_score = min(max(inner_mean - border_mean, 0.0) / 120.0, 1.3)
    return area * (0.45 + 0.30 * aspect_score + 0.25 * contrast_score) * (0.6 + border_dark_ratio)


def collect_bordered_quad_candidates(image: np.ndarray, mask: np.ndarray) -> list[tuple[float, np.ndarray]]:
    image_h, image_w = image.shape[:2]
    image_area = image_h * image_w
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, np.ndarray]] = []

    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if contour_area < image_area * 0.003 or contour_area > image_area * 0.90:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.025 * peri, True)
        quads: list[np.ndarray] = []
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quads.append(order_quad(approx))

        hull = cv2.convexHull(contour)
        hull_peri = cv2.arcLength(hull, True)
        hull_approx = cv2.approxPolyDP(hull, 0.035 * hull_peri, True)
        if len(hull_approx) == 4 and cv2.isContourConvex(hull_approx):
            quads.append(order_quad(hull_approx))

        rect = cv2.minAreaRect(contour)
        box_area = rect[1][0] * rect[1][1]
        if box_area > 0 and contour_area / box_area > 0.045:
            quads.append(order_quad(cv2.boxPoints(rect)))

        for quad in quads:
            quad_area = abs(cv2.contourArea(quad.astype(np.float32)))
            if quad_area < image_area * 0.015 or quad_area > image_area * 0.90:
                continue
            score = border_candidate_score(image, quad, quad_area)
            if score is not None:
                candidates.append((score, quad))

    return candidates


def find_bordered_paper_quad(image: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    dark = (blurred < max(95, int(np.percentile(blurred, 18)) - 18)).astype(np.uint8) * 255
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        81,
        8,
    )
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.bitwise_or(dark, cv2.bitwise_and(adaptive, otsu))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    edges = cv2.Canny(blurred, 35, 110)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    edge_mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    candidates: list[tuple[float, np.ndarray]] = []
    for candidate_mask in (mask, edge_mask, cv2.bitwise_or(mask, edge_mask)):
        candidates.extend(collect_bordered_quad_candidates(image, candidate_mask))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def rectify_paper(image: np.ndarray, quad: np.ndarray, width: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    rect_width, rect_height = rectified_dimensions_for_quad(quad, width)
    dst = np.array(
        [[0, 0], [rect_width - 1, 0], [rect_width - 1, rect_height - 1], [0, rect_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    rectified = cv2.warpPerspective(image, matrix, (rect_width, rect_height), flags=cv2.INTER_LINEAR)
    return rectified, matrix


def dark_stroke_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        61,
        12,
    )
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edges = cv2.Canny(gray, 45, 130)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.dilate(edges, edge_kernel, iterations=1)
    mask = cv2.bitwise_or(adaptive, otsu)
    mask = cv2.bitwise_or(mask, edges)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    return mask


def classify_contour(contour: np.ndarray) -> tuple[str, float, np.ndarray]:
    peri = max(cv2.arcLength(contour, True), 1.0)
    area = max(cv2.contourArea(contour), 1.0)
    approx = cv2.approxPolyDP(contour, 0.026 * peri, True)
    vertices = len(approx)
    circularity = float(4 * math.pi * area / (peri * peri))

    if vertices == 3:
        return "triangle", min(0.99, 0.72 + circularity), approx

    if vertices == 4 and cv2.isContourConvex(approx):
        rect = cv2.minAreaRect(contour)
        rect_area = max(rect[1][0] * rect[1][1], 1.0)
        rectangularity = min(float(area / rect_area), 1.0)
        return "rectangle", min(0.99, 0.70 + rectangularity * 0.25), approx

    if len(contour) >= 5:
        ellipse = cv2.fitEllipse(contour)
        major = max(ellipse[1])
        minor = min(ellipse[1])
        axis_ratio = minor / major if major else 0.0
        confidence = 0.58 + min(circularity, 1.0) * 0.25 + axis_ratio * 0.12
        return "circle", min(0.99, confidence), contour

    return "unknown", min(0.55, circularity), approx


def apply_shape_roi(mask: np.ndarray, restrict_to_center: bool) -> np.ndarray:
    height, width = mask.shape[:2]
    roi = np.zeros_like(mask)
    if restrict_to_center:
        margin_x = int(width * 0.10)
        margin_y = int(height * 0.13)
    else:
        margin_x = int(width * 0.02)
        margin_y = int(height * 0.02)
    roi[margin_y : height - margin_y, margin_x : width - margin_x] = 255
    return cv2.bitwise_and(mask, roi)


def is_page_like_contour(contour: np.ndarray, image_area: int, restrict_to_center: bool) -> bool:
    area = cv2.contourArea(contour)
    if restrict_to_center or area < image_area * 0.025:
        return False

    rect = cv2.minAreaRect(contour)
    rect_w, rect_h = rect[1]
    if rect_w <= 1 or rect_h <= 1:
        return False
    rect_area = rect_w * rect_h
    aspect = max(rect_w, rect_h) / min(rect_w, rect_h)
    rectangularity = area / rect_area
    return 1.15 <= aspect <= 1.85 and rectangularity > 0.62


def contour_center(contour: np.ndarray) -> tuple[float, float]:
    moments = cv2.moments(contour)
    if abs(moments["m00"]) > 1e-6:
        return float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"])
    x, y, w, h = cv2.boundingRect(contour)
    return float(x + w / 2.0), float(y + h / 2.0)


def expected_shape_contour(label: str, center: tuple[float, float], image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape[:2]
    px_per_mm = min(width, height) / A4_WIDTH_MM
    cx, cy = center

    if label == "circle":
        radius = max(6, int(round(60.0 * px_per_mm)))
        points = cv2.ellipse2Poly((int(round(cx)), int(round(cy))), (radius, radius), 0, 0, 360, 8)
    elif label == "rectangle":
        rect_w = 150.0 * px_per_mm
        rect_h = 100.0 * px_per_mm
        points = np.array(
            [
                [cx - rect_w / 2, cy - rect_h / 2],
                [cx + rect_w / 2, cy - rect_h / 2],
                [cx + rect_w / 2, cy + rect_h / 2],
                [cx - rect_w / 2, cy + rect_h / 2],
            ],
            dtype=np.float32,
        )
    elif label == "triangle":
        tri_h = 120.0 * px_per_mm
        tri_w = 2 * tri_h / math.sqrt(3)
        points = np.array(
            [
                [cx, cy - tri_h / 2],
                [cx - tri_w / 2, cy + tri_h / 2],
                [cx + tri_w / 2, cy + tri_h / 2],
            ],
            dtype=np.float32,
        )
    else:
        x, y = int(round(cx)), int(round(cy))
        points = np.array([[x - 8, y - 8], [x + 8, y - 8], [x + 8, y + 8], [x - 8, y + 8]], dtype=np.int32)

    return np.round(points).astype(np.int32).reshape(-1, 1, 2)


def yolo_box_shape_contour(hint: YoloShapeHint) -> np.ndarray:
    x1, y1, x2, y2 = hint.box
    cx, cy = hint.center
    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)

    if hint.label == "circle":
        radius_x = max(6, int(round(width / 2)))
        radius_y = max(6, int(round(height / 2)))
        points = cv2.ellipse2Poly((int(round(cx)), int(round(cy))), (radius_x, radius_y), 0, 0, 360, 8)
    elif hint.label == "triangle":
        points = np.array([[cx, y1], [x1, y2], [x2, y2]], dtype=np.float32)
    else:
        points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

    return np.round(points).astype(np.int32).reshape(-1, 1, 2)


def transform_yolo_hint(hint: YoloShapeHint | None, matrix: np.ndarray) -> YoloShapeHint | None:
    if hint is None:
        return None

    x1, y1, x2, y2 = hint.box
    cx, cy = hint.center
    points = np.array(
        [[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]], [[cx, cy]]],
        dtype=np.float32,
    )
    transformed = cv2.perspectiveTransform(points, matrix).reshape(-1, 2)
    box_points = transformed[:4]
    min_xy = box_points.min(axis=0)
    max_xy = box_points.max(axis=0)
    center = transformed[4]
    return YoloShapeHint(
        label=hint.label,
        confidence=hint.confidence,
        box=(float(min_xy[0]), float(min_xy[1]), float(max_xy[0]), float(max_xy[1])),
        center=(float(center[0]), float(center[1])),
    )


def target_shape_geometry_score(label: str, contour: np.ndarray, image_shape: tuple[int, int]) -> float | None:
    if label not in EXPECTED_SHAPE_BBOX_MM:
        return None

    height, width = image_shape[:2]
    paper_short_side = min(width, height)
    px_per_mm = paper_short_side / A4_WIDTH_MM
    x, y, box_w, box_h = cv2.boundingRect(contour)
    if box_w <= 0 or box_h <= 0:
        return None

    measured = sorted((box_w / px_per_mm, box_h / px_per_mm), reverse=True)
    expected = sorted(EXPECTED_SHAPE_BBOX_MM[label], reverse=True)
    long_error = abs(measured[0] - expected[0]) / expected[0]
    short_error = abs(measured[1] - expected[1]) / expected[1]
    if long_error > 0.34 or short_error > 0.34:
        return None

    contour_area = max(cv2.contourArea(contour), 1.0)
    hull_area = max(cv2.contourArea(cv2.convexHull(contour)), 1.0)
    solidity = contour_area / hull_area
    bbox_area = max(float(box_w * box_h), 1.0)
    extent = contour_area / bbox_area
    if solidity < 0.68:
        return None

    if label == "circle":
        aspect = min(box_w, box_h) / max(box_w, box_h)
        if aspect < 0.72:
            return None
    elif label == "rectangle":
        rect = cv2.minAreaRect(contour)
        rect_area = max(rect[1][0] * rect[1][1], 1.0)
        if contour_area / rect_area < 0.46:
            return None
    elif label == "triangle" and not 0.24 <= extent <= 0.72:
        return None

    size_score = max(0.0, 1.0 - (long_error + short_error) / 0.68)
    return 0.55 + 0.25 * size_score + 0.20 * min(solidity, 1.0)


def find_shape_contour(
    image: np.ndarray,
    restrict_to_center: bool = False,
    expected_center: tuple[float, float] | None = None,
    expected_label: str | None = None,
    center_radius_ratio: float = DEFAULT_YOLO_CENTER_RADIUS,
) -> tuple[str, np.ndarray, float] | None:
    mask = dark_stroke_mask(image)
    height, width = mask.shape[:2]
    mask = apply_shape_roi(mask, restrict_to_center)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = height * width
    center = np.array([width / 2, height / 2], dtype=np.float32)
    max_center_dist = float(np.linalg.norm(center))
    expected = np.array(expected_center, dtype=np.float32) if expected_center is not None else None
    max_expected_dist = max(8.0, min(width, height) * center_radius_ratio)
    scored: list[tuple[float, str, np.ndarray, float]] = []
    min_area_ratio = 0.00045 if not restrict_to_center else 0.0012
    max_area_ratio = 0.28 if restrict_to_center else 0.35

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * min_area_ratio or area > image_area * max_area_ratio:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < width * 0.035 or h < height * 0.035:
            continue
        if is_page_like_contour(contour, image_area, restrict_to_center):
            continue
        contour_center = np.array([x + w / 2, y + h / 2], dtype=np.float32)
        center_score = 1.0 - min(float(np.linalg.norm(contour_center - center) / max_center_dist), 1.0)
        hint_center_score = center_score
        if expected is not None:
            expected_distance = float(np.linalg.norm(contour_center - expected))
            if expected_distance > max_expected_dist:
                continue
            hint_center_score = 1.0 - expected_distance / max_expected_dist

        label, confidence, approx_or_contour = classify_contour(contour)
        if restrict_to_center:
            geometry_label = expected_label if expected_label in SHAPES else label
            geometry_score = target_shape_geometry_score(geometry_label, contour, (height, width))
            if geometry_score is None and geometry_label != label:
                geometry_score = target_shape_geometry_score(label, contour, (height, width))
            if geometry_score is None:
                continue
            confidence = min(confidence, geometry_score)
        label_score = 1.0
        if expected_label in SHAPES:
            label_score = 1.08 if label == expected_label else 0.82
        center_mix = 0.45 * center_score + 0.55 * hint_center_score if expected is not None else center_score
        size_score = 1.0 / (1.0 + max(0.0, area / image_area - 0.08) * 8.0)
        score = float(area) * (0.45 + 0.55 * center_mix) * confidence * size_score * label_score
        scored.append((score, label, approx_or_contour, confidence))

    if not scored:
        return None

    _, label, contour, confidence = max(scored, key=lambda item: item[0])
    return label, contour, confidence


def combine_yolo_confidence(contour_confidence: float, yolo_hint: YoloShapeHint | None) -> float:
    if yolo_hint is None:
        return contour_confidence
    return min(0.99, 0.42 * contour_confidence + 0.58 * yolo_hint.confidence)


def detect_shape(
    image: np.ndarray,
    paper_mode: str = "auto",
    yolo_detector: YoloShapeDetector | None = None,
    yolo_center_radius: float = DEFAULT_YOLO_CENTER_RADIUS,
) -> DetectionResult | None:
    if paper_mode not in PAPER_MODES:
        raise ValueError(f"paper_mode must be one of {', '.join(PAPER_MODES)}")

    paper_quad = None
    if paper_mode in ("auto", "bordered"):
        paper_quad = find_bordered_paper_quad(image)
    if paper_mode == "bordered" and paper_quad is None:
        return None
    if paper_quad is None and paper_mode in ("auto", "borderless"):
        paper_quad = find_paper_quad(image)
    if paper_quad is not None:
        rectified, matrix = rectify_paper(image, paper_quad)
        expected_center = (rectified.shape[1] / 2.0, rectified.shape[0] / 2.0)
        yolo_hint = (
            yolo_detector.predict(rectified, expected_center=expected_center, center_radius_ratio=yolo_center_radius)
            if yolo_detector is not None
            else None
        )
        found = find_shape_contour(
            rectified,
            restrict_to_center=True,
            expected_center=yolo_hint.center if yolo_hint is not None else None,
            expected_label=yolo_hint.label if yolo_hint is not None else None,
            center_radius_ratio=yolo_center_radius,
        )
        if found is None and yolo_hint is not None:
            found = (
                yolo_hint.label,
                expected_shape_contour(yolo_hint.label, yolo_hint.center, rectified.shape),
                yolo_hint.confidence,
            )
        if found is not None:
            label, rectified_contour, confidence = found
            if yolo_hint is not None:
                label = yolo_hint.label
                confidence = combine_yolo_confidence(confidence, yolo_hint)
            inverse = np.linalg.inv(matrix)
            contour = cv2.perspectiveTransform(rectified_contour.astype(np.float32), inverse).astype(np.int32)
            image_yolo_hint = transform_yolo_hint(yolo_hint, inverse)
            return DetectionResult(
                label=label,
                contour=contour,
                rectified_contour=rectified_contour,
                paper_quad=paper_quad,
                rectified=rectified,
                rectified_to_image=inverse,
                rectified_size=(rectified.shape[1], rectified.shape[0]),
                confidence=confidence,
                shape_center=image_yolo_hint.center if image_yolo_hint is not None else contour_center(contour),
                yolo_hint=image_yolo_hint,
            )

    if paper_mode == "bordered":
        return None

    yolo_hint = yolo_detector.predict(image, center_radius_ratio=yolo_center_radius) if yolo_detector is not None else None
    found = find_shape_contour(
        image,
        restrict_to_center=False,
        expected_center=yolo_hint.center if yolo_hint is not None else None,
        expected_label=yolo_hint.label if yolo_hint is not None else None,
        center_radius_ratio=yolo_center_radius,
    )
    if found is None and yolo_hint is not None:
        found = (yolo_hint.label, yolo_box_shape_contour(yolo_hint), yolo_hint.confidence)
    if found is None:
        return None
    label, contour, confidence = found
    if yolo_hint is not None:
        label = yolo_hint.label
        confidence = combine_yolo_confidence(confidence, yolo_hint)
    return DetectionResult(
        label=label,
        contour=contour,
        rectified_contour=None,
        paper_quad=None,
        rectified=None,
        rectified_to_image=None,
        rectified_size=None,
        confidence=confidence,
        shape_center=yolo_hint.center if yolo_hint is not None else contour_center(contour),
        yolo_hint=yolo_hint,
    )


def project_lower_a4_copy(
    result: DetectionResult,
    lower_gap_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    if result.rectified_to_image is None or result.rectified_contour is None or result.rectified_size is None:
        return None

    width, height = result.rectified_size
    y_offset = height * (1.0 + lower_gap_ratio)
    lower_page = np.array(
        [
            [[0, y_offset]],
            [[width - 1, y_offset]],
            [[width - 1, y_offset + height - 1]],
            [[0, y_offset + height - 1]],
        ],
        dtype=np.float32,
    )
    lower_contour = result.rectified_contour.astype(np.float32).copy()
    lower_contour[:, 0, 1] += y_offset

    page_quad = cv2.perspectiveTransform(lower_page, result.rectified_to_image)
    contour = cv2.perspectiveTransform(lower_contour, result.rectified_to_image)
    return page_quad, contour


def expand_canvas_for_points(
    image: np.ndarray,
    point_sets: Sequence[np.ndarray],
    margin: int = 32,
    max_side: int = 6000,
) -> tuple[np.ndarray, tuple[int, int]]:
    finite_points = []
    for points in point_sets:
        pts = points.reshape(-1, 2).astype(np.float32)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts):
            finite_points.append(pts)

    if not finite_points:
        return image, (0, 0)

    height, width = image.shape[:2]
    all_points = np.vstack(finite_points)
    min_x = min(0, int(math.floor(float(all_points[:, 0].min()))) - margin)
    min_y = min(0, int(math.floor(float(all_points[:, 1].min()))) - margin)
    max_x = max(width - 1, int(math.ceil(float(all_points[:, 0].max()))) + margin)
    max_y = max(height - 1, int(math.ceil(float(all_points[:, 1].max()))) + margin)
    new_width = max_x - min_x + 1
    new_height = max_y - min_y + 1

    if new_width <= width and new_height <= height:
        return image, (0, 0)
    if new_width > max_side or new_height > max_side:
        return image, (0, 0)

    canvas = np.full((new_height, new_width, 3), 230, dtype=image.dtype)
    offset_x = -min_x
    offset_y = -min_y
    canvas[offset_y : offset_y + height, offset_x : offset_x + width] = image
    return canvas, (offset_x, offset_y)


def offset_points(points: np.ndarray | None, offset: tuple[int, int]) -> np.ndarray | None:
    if points is None:
        return None
    offset_array = np.array(offset, dtype=np.float32)
    return (points.astype(np.float32) + offset_array).astype(np.int32)


def annotate_detection(
    image: np.ndarray,
    result: DetectionResult | None,
    draw_lower_copy: bool = True,
    expand_lower_canvas: bool = False,
    lower_gap_ratio: float = 0.0,
) -> np.ndarray:
    annotated = image.copy()
    if result is None:
        cv2.putText(annotated, "no target shape", (28, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        return annotated

    lower_copy = project_lower_a4_copy(result, lower_gap_ratio) if draw_lower_copy else None
    lower_page = lower_copy[0] if lower_copy is not None else None
    lower_contour = lower_copy[1] if lower_copy is not None else None

    if expand_lower_canvas and lower_page is not None and lower_contour is not None:
        annotated, offset = expand_canvas_for_points(annotated, [lower_page, lower_contour, result.contour])
    else:
        offset = (0, 0)

    paper_quad = offset_points(result.paper_quad, offset)
    contour = offset_points(result.contour, offset)
    lower_page = offset_points(lower_page, offset)
    lower_contour = offset_points(lower_contour, offset)

    if paper_quad is not None:
        cv2.polylines(annotated, [paper_quad], True, (255, 140, 0), 3, cv2.LINE_AA)

    if lower_page is not None and lower_contour is not None:
        cv2.polylines(annotated, [lower_page], True, (120, 120, 255), 3, cv2.LINE_AA)
        cv2.drawContours(annotated, [lower_contour], -1, (0, 0, 255), 4, cv2.LINE_AA)

    cv2.drawContours(annotated, [contour], -1, (0, 220, 0), 4, cv2.LINE_AA)
    if result.shape_center is not None:
        center = (
            int(round(result.shape_center[0] + offset[0])),
            int(round(result.shape_center[1] + offset[1])),
        )
        cv2.drawMarker(annotated, center, (255, 0, 255), cv2.MARKER_CROSS, 24, 3, cv2.LINE_AA)
        cv2.circle(annotated, center, 5, (255, 255, 255), -1, cv2.LINE_AA)
    x, y, _, _ = cv2.boundingRect(contour)
    text = f"{result.label} {result.confidence:.2f}"
    cv2.putText(annotated, text, (max(8, x), max(36, y - 12)), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 120, 0), 3)
    cv2.putText(annotated, text, (max(8, x), max(36, y - 12)), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (245, 255, 245), 1)
    return annotated


def save_rectified_debug(result: DetectionResult | None, output_path: Path | None) -> None:
    if output_path is None or result is None or result.rectified is None:
        return
    debug = result.rectified.copy()
    if result.rectified_contour is not None:
        cv2.drawContours(debug, [result.rectified_contour.astype(np.int32)], -1, (0, 220, 0), 4, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), debug)


def build_yolo_detector(args: argparse.Namespace) -> YoloShapeDetector | None:
    mode = getattr(args, "yolo_mode", "off")
    if mode == "off":
        return None

    weights: Path = args.yolo_weights
    if not weights.exists():
        if mode == "on":
            raise FileNotFoundError(weights)
        return None

    try:
        return YoloShapeDetector(
            weights,
            imgsz=args.yolo_imgsz,
            conf=args.yolo_conf,
            device=args.yolo_device,
        )
    except RuntimeError as exc:
        if mode == "on":
            raise
        print(f"YOLO disabled: {exc}", file=sys.stderr)
        return None


def print_detection(result: DetectionResult | None) -> None:
    if result is None:
        print("detected=none confidence=0.000")
        return

    print(f"detected={result.label} confidence={result.confidence:.3f}")
    if result.yolo_hint is not None:
        x, y = result.yolo_hint.center
        print(
            f"yolo={result.yolo_hint.label} "
            f"confidence={result.yolo_hint.confidence:.3f} center=({x:.1f},{y:.1f})"
        )


def command_make_targets(args: argparse.Namespace) -> int:
    written = generate_targets(args.out_dir, args.shapes, args.dpi, args.stroke_mm, args.border_mm)
    for path in written:
        print(path)
    return 0


def command_simulate(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = TargetSpec(shape=args.shape, stroke_mm=args.stroke_mm, border_mm=args.border_mm)
    clean = render_target_image(spec, args.dpi)
    yolo_detector = build_yolo_detector(args)

    if args.max_clean_width and clean.shape[1] > args.max_clean_width:
        scale = args.max_clean_width / clean.shape[1]
        clean = cv2.resize(clean, (args.max_clean_width, int(round(clean.shape[0] * scale))), interpolation=cv2.INTER_AREA)

    simulated, _ = simulate_camera_view(
        clean,
        seed=args.seed,
        canvas_size=(args.canvas_width, args.canvas_height),
        perspective=args.perspective,
        noise_sigma=args.noise_sigma,
        blur_sigma=args.blur_sigma,
    )
    result = detect_shape(
        simulated,
        paper_mode=args.paper_mode,
        yolo_detector=yolo_detector,
        yolo_center_radius=args.yolo_center_radius,
    )
    annotated = annotate_detection(
        simulated,
        result,
        draw_lower_copy=args.draw_lower_copy,
        expand_lower_canvas=args.expand_lower_canvas,
        lower_gap_ratio=args.lower_gap_ratio,
    )

    clean_path = out_dir / f"{args.shape}_clean.png"
    simulated_path = out_dir / f"{args.shape}_simulated.png"
    detected_path = out_dir / f"{args.shape}_detected.png"
    rectified_path = out_dir / f"{args.shape}_rectified_debug.png"
    cv2.imwrite(str(clean_path), clean)
    cv2.imwrite(str(simulated_path), simulated)
    cv2.imwrite(str(detected_path), annotated)
    save_rectified_debug(result, rectified_path)

    print(clean_path)
    print(simulated_path)
    print(detected_path)
    if result is not None:
        print_detection(result)
        if result.rectified is not None:
            print(rectified_path)
    else:
        print_detection(result)
        return 2
    return 0


def command_detect(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.input))
    if image is None:
        raise FileNotFoundError(args.input)

    yolo_detector = build_yolo_detector(args)
    result = detect_shape(
        image,
        paper_mode=args.paper_mode,
        yolo_detector=yolo_detector,
        yolo_center_radius=args.yolo_center_radius,
    )
    annotated = annotate_detection(
        image,
        result,
        draw_lower_copy=args.draw_lower_copy,
        expand_lower_canvas=args.expand_lower_canvas,
        lower_gap_ratio=args.lower_gap_ratio,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), annotated)
    save_rectified_debug(result, args.rectified_output)

    print(args.output)
    if result is None:
        print_detection(result)
        return 2
    print_detection(result)
    if args.rectified_output is not None and result.rectified is not None:
        print(args.rectified_output)
    return 0


def command_camera(args: argparse.Namespace) -> int:
    yolo_detector = build_yolo_detector(args)
    capture = cv2.VideoCapture(args.camera_index)
    if not capture.isOpened():
        print(f"failed to open camera index {args.camera_index}")
        return 2

    if args.width:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    last_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("failed to read camera frame")
                return 2

            if args.mirror:
                frame = cv2.flip(frame, 1)

            result = detect_shape(
                frame,
                paper_mode=args.paper_mode,
                yolo_detector=yolo_detector,
                yolo_center_radius=args.yolo_center_radius,
            )
            annotated = annotate_detection(
                frame,
                result,
                draw_lower_copy=args.draw_lower_copy,
                expand_lower_canvas=args.expand_lower_canvas,
                lower_gap_ratio=args.lower_gap_ratio,
            )

            now = time.perf_counter()
            dt = max(now - last_time, 1e-6)
            last_time = now
            fps = fps * 0.85 + (1.0 / dt) * 0.15 if fps else 1.0 / dt
            status = "q/Esc quit"
            if result is not None:
                status = f"{result.label} {result.confidence:.2f} | {status}"
            cv2.putText(annotated, f"FPS {fps:.1f}", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 3)
            cv2.putText(annotated, f"FPS {fps:.1f}", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 1)
            cv2.putText(annotated, status, (18, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 3)
            cv2.putText(annotated, status, (18, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1)

            cv2.imshow(args.window_name, annotated)
            key = cv2.waitKey(args.wait_ms) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        capture.release()
        cv2.destroyWindow(args.window_name)

    return 0


def add_overlay_arguments(parser: argparse.ArgumentParser, expand_default: bool) -> None:
    parser.add_argument(
        "--draw-lower-copy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="draw the same contour on a virtual A4 sheet below the detected A4 sheet",
    )
    parser.add_argument(
        "--expand-lower-canvas",
        action=argparse.BooleanOptionalAction,
        default=expand_default,
        help="expand image output so the virtual lower A4 sheet is visible if it falls outside the frame",
    )
    parser.add_argument(
        "--lower-gap-ratio",
        type=float,
        default=0.0,
        help="gap between upper and lower A4 sheets measured in A4 heights",
    )


def add_yolo_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--yolo-mode",
        choices=YOLO_MODES,
        default="auto",
        help="use YOLO center confirmation: auto uses weights if available, on requires it, off disables it",
    )
    parser.add_argument("--yolo-weights", type=Path, default=DEFAULT_YOLO_WEIGHTS)
    parser.add_argument("--yolo-imgsz", type=int, default=DEFAULT_YOLO_IMGSZ)
    parser.add_argument("--yolo-conf", type=float, default=DEFAULT_YOLO_CONF)
    parser.add_argument(
        "--yolo-center-radius",
        type=float,
        default=DEFAULT_YOLO_CENTER_RADIUS,
        help="maximum YOLO-center distance from the expected paper center, as a ratio of the short side",
    )
    parser.add_argument("--yolo-device", default=None, help="optional Ultralytics device, for example cpu, 0, or mps")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate and detect JLC target shapes.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    make_targets = subparsers.add_parser("make-targets", help="generate printable A4 target PDFs and PNG previews")
    make_targets.add_argument("--shape", type=shape_list, default=list(SHAPES), dest="shapes")
    make_targets.add_argument("--out-dir", type=Path, default=Path("generated/targets"))
    make_targets.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    make_targets.add_argument("--stroke-mm", type=float, default=DEFAULT_STROKE_MM)
    make_targets.add_argument(
        "--border-mm",
        type=float,
        default=0.0,
        help="draw a black border around the A4 sheet; use 15 for a 1.5cm border",
    )
    make_targets.set_defaults(func=command_make_targets)

    simulate = subparsers.add_parser("simulate", help="simulate perspective/noise and run contour detection")
    simulate.add_argument("--shape", choices=SHAPES, default="circle")
    simulate.add_argument("--out-dir", type=Path, default=Path("generated/sim"))
    simulate.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    simulate.add_argument("--stroke-mm", type=float, default=DEFAULT_STROKE_MM)
    simulate.add_argument("--border-mm", type=float, default=0.0)
    simulate.add_argument("--paper-mode", choices=PAPER_MODES, default="auto")
    simulate.add_argument("--seed", type=int, default=1)
    simulate.add_argument("--canvas-width", type=int, default=1600)
    simulate.add_argument("--canvas-height", type=int, default=1200)
    simulate.add_argument("--perspective", type=float, default=0.14)
    simulate.add_argument("--noise-sigma", type=float, default=10.0)
    simulate.add_argument("--blur-sigma", type=float, default=0.8)
    simulate.add_argument("--max-clean-width", type=int, default=900)
    add_overlay_arguments(simulate, expand_default=True)
    add_yolo_arguments(simulate)
    simulate.set_defaults(func=command_simulate)

    detect = subparsers.add_parser("detect", help="detect one target shape in an image and draw its contour")
    detect.add_argument("input", type=Path)
    detect.add_argument("--output", type=Path, required=True)
    detect.add_argument("--rectified-output", type=Path)
    detect.add_argument("--paper-mode", choices=PAPER_MODES, default="auto")
    add_overlay_arguments(detect, expand_default=True)
    add_yolo_arguments(detect)
    detect.set_defaults(func=command_detect)

    camera = subparsers.add_parser("camera", help="run real-time detection with a computer camera and OpenCV window")
    camera.add_argument("--camera-index", type=int, default=0)
    camera.add_argument("--width", type=int)
    camera.add_argument("--height", type=int)
    camera.add_argument("--mirror", action="store_true")
    camera.add_argument("--paper-mode", choices=PAPER_MODES, default="auto")
    camera.add_argument("--window-name", default="JLC Target Vision")
    camera.add_argument("--wait-ms", type=int, default=1)
    add_overlay_arguments(camera, expand_default=False)
    add_yolo_arguments(camera)
    camera.set_defaults(func=command_camera)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
