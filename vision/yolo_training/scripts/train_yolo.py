from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train YOLO segmentation on the JLC target contour dataset.")
    parser.add_argument("--data", type=Path, default=Path("dataset.yaml"))
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default="runs/jlc_shape_seg")
    parser.add_argument("--name", default="train")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cuda_available = torch.cuda.is_available()
    if not cuda_available and not args.allow_cpu:
        raise SystemExit("CUDA is not available. Run scripts/check_cuda.py or pass --allow-cpu for a slow CPU test.")

    device = 0 if cuda_available else "cpu"
    print(f"torch={torch.__version__} cuda_available={cuda_available} device={device}")
    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        project=args.project,
        name=args.name,
        amp=cuda_available,
        patience=30,
        exist_ok=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
