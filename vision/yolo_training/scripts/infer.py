from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from target_vision.cli import DetectionResult, annotate_detection, find_shape_contour


CLASS_NAMES = {0: "circle", 1: "triangle", 2: "rectangle"}
DRAW_COLORS = {
    "circle": (30, 130, 255),
    "triangle": (0, 170, 120),
    "rectangle": (220, 90, 40),
}


def camera_index(source: str) -> int | None:
    if source.isdigit():
        return int(source)
    if source.startswith("camera:") and source.removeprefix("camera:").isdigit():
        return int(source.removeprefix("camera:"))
    return None


def padded_box(box: np.ndarray, image_shape: tuple[int, int], ratio: float = 0.18) -> tuple[int, int, int, int]:
    height, width = image_shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    pad = max(x2 - x1, y2 - y1) * ratio
    return (
        max(0, int(math.floor(x1 - pad))),
        max(0, int(math.floor(y1 - pad))),
        min(width - 1, int(math.ceil(x2 + pad))),
        min(height - 1, int(math.ceil(y2 + pad))),
    )


def contour_from_box(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    return np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)


def best_hybrid_detection(result, frame: np.ndarray) -> DetectionResult | None:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    best_index = int(np.argmax(confs))
    yolo_label = CLASS_NAMES.get(int(classes[best_index]), str(result.names.get(int(classes[best_index]), "target")))
    yolo_conf = float(confs[best_index])
    box = xyxy[best_index]

    x1, y1, x2, y2 = padded_box(box, frame.shape)
    crop = frame[y1 : y2 + 1, x1 : x2 + 1]
    refined = find_shape_contour(crop, restrict_to_center=False) if crop.size else None
    if refined is not None:
        contour_label, local_contour, contour_conf = refined
        contour = local_contour.astype(np.int32).copy()
        contour[:, 0, 0] += x1
        contour[:, 0, 1] += y1
        label = yolo_label if contour_label != yolo_label and yolo_conf >= contour_conf else contour_label
        confidence = 0.58 * yolo_conf + 0.42 * contour_conf
    else:
        contour = contour_from_box(box)
        label = yolo_label
        confidence = yolo_conf

    return DetectionResult(
        label=label,
        contour=contour,
        rectified_contour=None,
        paper_quad=None,
        rectified=None,
        rectified_to_image=None,
        rectified_size=None,
        confidence=float(confidence),
    )


def draw_shape_preview(canvas: np.ndarray, label: str, box: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    thickness = max(3, min(width, height) // 18)
    if label == "circle":
        cv2.circle(canvas, (cx, cy), max(8, min(width, height) // 2), color, thickness, cv2.LINE_AA)
    elif label == "triangle":
        points = np.array(
            [[[cx, y1], [x1, y2], [x2, y2]]],
            dtype=np.int32,
        )
        cv2.polylines(canvas, points, True, color, thickness, cv2.LINE_AA)
    else:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)


def append_bottom_drawing(annotated: np.ndarray, detection: DetectionResult | None) -> np.ndarray:
    height, width = annotated.shape[:2]
    panel_h = max(170, min(320, height // 3))
    panel = np.full((panel_h, width, 3), 248, dtype=np.uint8)
    cv2.line(panel, (0, 0), (width, 0), (185, 195, 205), 2, cv2.LINE_AA)
    cv2.putText(panel, "draw below", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (70, 82, 94), 2, cv2.LINE_AA)

    if detection is None:
        cv2.putText(panel, "no shape", (24, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 0, 220), 3, cv2.LINE_AA)
        return np.vstack([annotated, panel])

    color = DRAW_COLORS.get(detection.label, (0, 110, 220))
    margin_x = max(52, width // 5)
    margin_y = 56
    box = (margin_x, margin_y, width - margin_x, panel_h - 28)
    draw_shape_preview(panel, detection.label, box, color)
    text = f"{detection.label} {detection.confidence:.2f}"
    cv2.putText(panel, text, (24, panel_h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (40, 48, 56), 2, cv2.LINE_AA)
    return np.vstack([annotated, panel])


def annotate_hybrid(result, frame: np.ndarray, *, bottom_drawing: bool) -> np.ndarray:
    detection = best_hybrid_detection(result, frame)
    annotated = annotate_detection(frame, detection, draw_lower_copy=False)
    if detection is not None and result.boxes is not None:
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy()
        best_index = int(np.argmax(confs))
        x1, y1, x2, y2 = [int(round(float(v))) for v in boxes[best_index]]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 190, 0), 2, cv2.LINE_AA)
    return append_bottom_drawing(annotated, detection) if bottom_drawing else annotated


def run_camera(
    model: YOLO,
    index: int,
    *,
    imgsz: int,
    conf: float,
    device: int | str,
    show: bool,
    save: bool,
    save_path: Path | None,
    hybrid: bool,
    bottom_drawing: bool,
) -> int:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}")

    window_name = "JLC YOLO Inference"
    if show:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    writer: cv2.VideoWriter | None = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = model.predict(frame, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
            annotated = annotate_hybrid(result, frame, bottom_drawing=bottom_drawing) if hybrid else result.plot()

            if save and writer is None:
                output_path = save_path or Path("runs/infer") / f"camera_{index}.mp4"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps <= 1 or fps > 120:
                    fps = 20.0
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                print(f"Saving camera prediction video to {output_path}")

            if writer is not None:
                writer.write(annotated)

            if show:
                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyWindow(window_name)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a trained YOLO model on an image, video, directory, or camera.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save-path", type=Path, default=None)
    parser.add_argument("--hybrid", action=argparse.BooleanOptionalAction, default=True, help="Use YOLO first, then refine the best box with OpenCV contours.")
    parser.add_argument("--bottom-drawing", action=argparse.BooleanOptionalAction, default=True, help="Append a lower panel with a clean redraw of the detected shape.")
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.weights))

    cam_index = camera_index(args.source)
    if cam_index is not None:
        return run_camera(
            model,
            cam_index,
            imgsz=args.imgsz,
            conf=args.conf,
            device=device,
            show=args.show,
            save=args.save,
            save_path=args.save_path,
            hybrid=args.hybrid,
            bottom_drawing=args.bottom_drawing,
        )

    source_path = Path(args.source)
    if args.hybrid and source_path.is_file() and source_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(source_path))
        if frame is None:
            raise FileNotFoundError(source_path)
        result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)[0]
        annotated = annotate_hybrid(result, frame, bottom_drawing=args.bottom_drawing)
        if args.save or not args.show:
            output_path = args.save_path or Path("runs/infer") / f"{source_path.stem}_hybrid{source_path.suffix}"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), annotated)
            print(output_path)
        if args.show:
            cv2.imshow("JLC YOLO + Contour Inference", annotated)
            cv2.waitKey(0)
            cv2.destroyWindow("JLC YOLO + Contour Inference")
        return 0

    if args.hybrid:
        print("Hybrid annotation currently handles camera and single image sources; falling back to Ultralytics output for this source.")

    for _ in model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=device,
        save=args.save,
        show=args.show,
        stream=True,
    ):
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
