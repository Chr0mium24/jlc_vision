from __future__ import annotations

import argparse
import math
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
DEFAULT_DPI = 300
SHAPES = ("circle", "triangle", "rectangle")


@dataclass(frozen=True)
class TargetSpec:
    shape: str
    stroke_mm: float = DEFAULT_STROKE_MM
    circle_diameter_mm: float = 120.0
    triangle_height_mm: float = 120.0
    rectangle_width_mm: float = 150.0
    rectangle_height_mm: float = 100.0


@dataclass
class DetectionResult:
    label: str
    contour: np.ndarray
    rectified_contour: np.ndarray | None
    paper_quad: np.ndarray | None
    rectified: np.ndarray | None
    confidence: float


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


def render_target_image(spec: TargetSpec, dpi: int = DEFAULT_DPI) -> np.ndarray:
    width = mm_to_px(A4_WIDTH_MM, dpi)
    height = mm_to_px(A4_HEIGHT_MM, dpi)
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    center = (width // 2, height // 2)
    thickness = max(1, mm_to_px(spec.stroke_mm, dpi))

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


def generate_targets(out_dir: Path, shapes: Iterable[str], dpi: int, stroke_mm: float) -> list[Path]:
    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for shape in shapes:
        spec = TargetSpec(shape=shape, stroke_mm=stroke_mm)
        pdf_path = out_dir / f"target_{shape}_a4.pdf"
        png_path = out_dir / f"target_{shape}_a4_{dpi}dpi.png"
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


def find_paper_quad(image: np.ndarray) -> np.ndarray | None:
    image_h, image_w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    otsu_value, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, binary = cv2.threshold(blurred, max(210, int(otsu_value)), 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = image_h * image_w
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * 0.08 or area > image_area * 0.78:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 2 or y <= 2 or x + w >= image_w - 2 or y + h >= image_h - 2:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.025 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            rect = cv2.minAreaRect(contour)
            approx = cv2.boxPoints(rect).astype(np.float32).reshape(4, 1, 2)

        quad = order_quad(approx)
        top = np.linalg.norm(quad[1] - quad[0])
        right = np.linalg.norm(quad[2] - quad[1])
        bottom = np.linalg.norm(quad[2] - quad[3])
        left = np.linalg.norm(quad[3] - quad[0])
        width = max(top, bottom)
        height = max(left, right)
        if width < 1 or height < 1:
            continue
        aspect = max(width, height) / min(width, height)
        if not 1.20 <= aspect <= 1.65:
            continue
        candidates.append((area, quad))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def rectify_paper(image: np.ndarray, quad: np.ndarray, width: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    height = int(round(width * A4_HEIGHT_MM / A4_WIDTH_MM))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    rectified = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR)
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
    mask = cv2.bitwise_and(adaptive, otsu)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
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


def find_shape_contour(image: np.ndarray) -> tuple[str, np.ndarray, float] | None:
    mask = dark_stroke_mask(image)
    height, width = mask.shape[:2]
    margin_x = int(width * 0.04)
    margin_y = int(height * 0.04)
    mask[:margin_y, :] = 0
    mask[height - margin_y :, :] = 0
    mask[:, :margin_x] = 0
    mask[:, width - margin_x :] = 0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = height * width
    center = np.array([width / 2, height / 2], dtype=np.float32)
    max_center_dist = float(np.linalg.norm(center))
    scored: list[tuple[float, str, np.ndarray, float]] = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * 0.006 or area > image_area * 0.55:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < width * 0.12 or h < height * 0.08:
            continue
        contour_center = np.array([x + w / 2, y + h / 2], dtype=np.float32)
        center_score = 1.0 - min(float(np.linalg.norm(contour_center - center) / max_center_dist), 1.0)
        label, confidence, approx_or_contour = classify_contour(contour)
        score = float(area) * (0.55 + 0.45 * center_score) * confidence
        scored.append((score, label, approx_or_contour, confidence))

    if not scored:
        return None

    _, label, contour, confidence = max(scored, key=lambda item: item[0])
    return label, contour, confidence


def detect_shape(image: np.ndarray) -> DetectionResult | None:
    paper_quad = find_paper_quad(image)
    if paper_quad is not None:
        rectified, matrix = rectify_paper(image, paper_quad)
        found = find_shape_contour(rectified)
        if found is not None:
            label, rectified_contour, confidence = found
            inverse = np.linalg.inv(matrix)
            contour = cv2.perspectiveTransform(rectified_contour.astype(np.float32), inverse).astype(np.int32)
            return DetectionResult(
                label=label,
                contour=contour,
                rectified_contour=rectified_contour,
                paper_quad=paper_quad,
                rectified=rectified,
                confidence=confidence,
            )

    found = find_shape_contour(image)
    if found is None:
        return None
    label, contour, confidence = found
    return DetectionResult(
        label=label,
        contour=contour,
        rectified_contour=None,
        paper_quad=None,
        rectified=None,
        confidence=confidence,
    )


def annotate_detection(image: np.ndarray, result: DetectionResult | None) -> np.ndarray:
    annotated = image.copy()
    if result is None:
        cv2.putText(annotated, "no target shape", (28, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        return annotated

    if result.paper_quad is not None:
        cv2.polylines(annotated, [result.paper_quad.astype(np.int32)], True, (255, 140, 0), 3, cv2.LINE_AA)

    cv2.drawContours(annotated, [result.contour.astype(np.int32)], -1, (0, 220, 0), 4, cv2.LINE_AA)
    x, y, _, _ = cv2.boundingRect(result.contour.astype(np.int32))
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


def command_make_targets(args: argparse.Namespace) -> int:
    written = generate_targets(args.out_dir, args.shapes, args.dpi, args.stroke_mm)
    for path in written:
        print(path)
    return 0


def command_simulate(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = TargetSpec(shape=args.shape, stroke_mm=args.stroke_mm)
    clean = render_target_image(spec, args.dpi)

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
    result = detect_shape(simulated)
    annotated = annotate_detection(simulated, result)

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
        print(f"detected={result.label} confidence={result.confidence:.3f}")
        if result.rectified is not None:
            print(rectified_path)
    else:
        print("detected=none confidence=0.000")
        return 2
    return 0


def command_detect(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.input))
    if image is None:
        raise FileNotFoundError(args.input)

    result = detect_shape(image)
    annotated = annotate_detection(image, result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), annotated)
    save_rectified_debug(result, args.rectified_output)

    print(args.output)
    if result is None:
        print("detected=none confidence=0.000")
        return 2
    print(f"detected={result.label} confidence={result.confidence:.3f}")
    if args.rectified_output is not None and result.rectified is not None:
        print(args.rectified_output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate and detect JLC target shapes.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    make_targets = subparsers.add_parser("make-targets", help="generate printable A4 target PDFs and PNG previews")
    make_targets.add_argument("--shape", type=shape_list, default=list(SHAPES), dest="shapes")
    make_targets.add_argument("--out-dir", type=Path, default=Path("generated/targets"))
    make_targets.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    make_targets.add_argument("--stroke-mm", type=float, default=DEFAULT_STROKE_MM)
    make_targets.set_defaults(func=command_make_targets)

    simulate = subparsers.add_parser("simulate", help="simulate perspective/noise and run contour detection")
    simulate.add_argument("--shape", choices=SHAPES, default="circle")
    simulate.add_argument("--out-dir", type=Path, default=Path("generated/sim"))
    simulate.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    simulate.add_argument("--stroke-mm", type=float, default=DEFAULT_STROKE_MM)
    simulate.add_argument("--seed", type=int, default=1)
    simulate.add_argument("--canvas-width", type=int, default=1600)
    simulate.add_argument("--canvas-height", type=int, default=1200)
    simulate.add_argument("--perspective", type=float, default=0.14)
    simulate.add_argument("--noise-sigma", type=float, default=10.0)
    simulate.add_argument("--blur-sigma", type=float, default=0.8)
    simulate.add_argument("--max-clean-width", type=int, default=900)
    simulate.set_defaults(func=command_simulate)

    detect = subparsers.add_parser("detect", help="detect one target shape in an image and draw its contour")
    detect.add_argument("input", type=Path)
    detect.add_argument("--output", type=Path, required=True)
    detect.add_argument("--rectified-output", type=Path)
    detect.set_defaults(func=command_detect)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
