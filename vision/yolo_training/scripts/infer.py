from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a trained YOLO model on an image, video, directory, or camera.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.weights))
    model.predict(source=args.source, imgsz=args.imgsz, conf=args.conf, device=device, save=args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

