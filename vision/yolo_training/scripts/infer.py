from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


def camera_index(source: str) -> int | None:
    if source.isdigit():
        return int(source)
    if source.startswith("camera:") and source.removeprefix("camera:").isdigit():
        return int(source.removeprefix("camera:"))
    return None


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

            result = model.predict(frame, imgsz=imgsz, conf=conf, device=device, retina_masks=True, verbose=False)[0]
            annotated = result.plot()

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
    parser = argparse.ArgumentParser(description="Run a trained YOLO segmentation model on an image, video, directory, or camera.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save-path", type=Path, default=None)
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
        )

    for _ in model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=device,
        retina_masks=True,
        save=args.save,
        show=args.show,
        stream=True,
    ):
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
