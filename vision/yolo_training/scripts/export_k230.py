from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import onnx
from ultralytics import YOLO

from yolo_classes import CLASSES

DEFAULT_WEIGHTS = Path("runs/jlc_shape_seg/train/weights/best.pt")
FALLBACK_WEIGHTS = Path("best.pt")
DEFAULT_DATASET_ORDER = (
    Path("mixed_dataset/images/train"),
    Path("dataset/images/train"),
    Path("manual_dataset/images/train"),
)


def find_default_calib_source() -> Path:
    for path in DEFAULT_DATASET_ORDER:
        if path.exists():
            return path
    return DEFAULT_DATASET_ORDER[0]


def resolve_weights(path: Path) -> Path:
    if path.exists():
        return path
    if path == DEFAULT_WEIGHTS and FALLBACK_WEIGHTS.exists():
        print(f"{path} not found; using {FALLBACK_WEIGHTS}")
        return FALLBACK_WEIGHTS
    raise SystemExit(f"weights not found: {path}")


def image_files(path: Path) -> list[Path]:
    suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in suffixes)


def prepare_calibration_images(source: Path, output: Path, count: int, imgsz: int) -> int:
    files = image_files(source)
    if not files:
        raise SystemExit(f"no calibration images found in {source}")

    output.mkdir(parents=True, exist_ok=True)
    selected = files[: max(1, int(count))]
    written = 0
    for index, path in enumerate(selected):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        resized = cv2.resize(image, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
        out_path = output / f"calib_{index:05d}.jpg"
        cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        written += 1
    if written == 0:
        raise SystemExit(f"could not read calibration images from {source}")
    return written


def write_labels(path: Path) -> None:
    path.write_text("\n".join(CLASSES) + "\n", encoding="utf-8")


def write_conversion_pyproject(path: Path) -> None:
    content = """[project]
name = "jlc-k230-kmodel-export"
version = "0.1.0"
requires-python = ">=3.10,<3.13"
dependencies = [
    "nncase",
    "nncase-kpu",
    "numpy<2",
    "onnx<1.19",
    "onnxruntime<1.24",
    "onnxsim",
    "pillow",
]
"""
    path.write_text(content, encoding="utf-8")


def write_kmodel_script(path: Path, onnx_name: str, calib_dir: str, imgsz: int, output_name: str, task: str) -> None:
    script = f"""#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required for the K230 conversion environment. Install uv first." >&2
  exit 1
fi

if ! command -v dotnet >/dev/null 2>&1; then
  echo "dotnet-sdk-7.0 is required by nncase." >&2
  echo "Install it with: sudo apt-get update && sudo apt-get install dotnet-sdk-7.0" >&2
  exit 1
fi

if [ -z "${{DOTNET_ROOT:-}}" ]; then
  DOTNET_REAL="$(readlink -f "$(command -v dotnet)" 2>/dev/null || true)"
  if [ -n "$DOTNET_REAL" ]; then
    export DOTNET_ROOT="$(dirname "$DOTNET_REAL")"
  fi
  if [ -d /usr/share/dotnet ]; then
    export DOTNET_ROOT=/usr/share/dotnet
  fi
fi

if [ -z "${{DOTNET_ROOT:-}}" ] || [ ! -d "$DOTNET_ROOT/host/fxr" ]; then
  echo "nncase could not find .NET hostfxr." >&2
  echo "Install dotnet-sdk-7.0, then run: export DOTNET_ROOT=/usr/share/dotnet" >&2
  exit 1
fi

YOLO_ZIP_URL="https://kendryte-download.canaan-creative.com/developer/k230/yolo_files/test_yolo11.zip"
TOOL_DIR="$ROOT/test_yolo11/{task}"

if [ ! -f "$TOOL_DIR/to_kmodel.py" ]; then
  echo "Downloading CanMV YOLO11 conversion tools..."
  curl --noproxy "*" -L "$YOLO_ZIP_URL" -o test_yolo11.zip
  rm -rf test_yolo11
  unzip -q test_yolo11.zip
fi

uv run python "$TOOL_DIR/to_kmodel.py" \\
  --target k230 \\
  --model "$ROOT/{onnx_name}" \\
  --dataset "$ROOT/{calib_dir}" \\
  --input_width {imgsz} \\
  --input_height {imgsz} \\
  --ptq_option 0

FOUND="$(find "$ROOT" -maxdepth 3 -name '*.kmodel' | head -n 1)"
if [ -n "$FOUND" ]; then
  cp "$FOUND" "$ROOT/{output_name}"
  echo "wrote $ROOT/{output_name}"
else
  echo "conversion finished, but no .kmodel was found under $ROOT" >&2
  exit 1
fi
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)


def validate_export_task(model: YOLO, task: str, onnx_path: Path) -> None:
    model_task = str(getattr(model, "task", "") or "")
    if model_task and model_task != task:
        raise SystemExit(
            f"weights task is {model_task!r}, but K230 export task is {task!r}. "
            "Use matching weights, for example a yolo11n-seg.pt-trained best.pt for --task segment."
        )

    output_count = len(onnx.load(str(onnx_path)).graph.output)
    if task == "segment" and output_count < 2:
        raise SystemExit(
            f"{onnx_path} has {output_count} ONNX output(s), but CanMV segment conversion needs detection + mask outputs. "
            "The selected best.pt is probably a detect model. Export weights trained from yolo11n-seg.pt."
        )
    if task == "detect" and output_count != 1:
        raise SystemExit(f"{onnx_path} has {output_count} ONNX output(s); detect export expects exactly 1 output.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export YOLO weights and K230 conversion assets.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", type=Path, default=Path("k230_export"))
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--opset", type=int, default=11)
    parser.add_argument("--calib-source", type=Path, default=None)
    parser.add_argument("--calib-count", type=int, default=200)
    parser.add_argument("--task", choices=("detect", "segment"), default="segment")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--no-simplify", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    weights = resolve_weights(args.weights)

    out_dir = args.out
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting ONNX from {weights} at imgsz={args.imgsz}")
    model = YOLO(str(weights))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=not args.no_simplify,
        )
    )
    onnx_path = out_dir / f"{weights.stem}_{args.imgsz}.onnx"
    shutil.copy2(exported, onnx_path)
    validate_export_task(model, args.task, onnx_path)

    calib_source = args.calib_source or find_default_calib_source()
    calib_out = out_dir / "calib"
    if calib_out.exists():
        shutil.rmtree(calib_out)
    calib_count = prepare_calibration_images(calib_source, calib_out, args.calib_count, args.imgsz)

    write_labels(out_dir / "labels.txt")
    write_conversion_pyproject(out_dir / "pyproject.toml")
    write_kmodel_script(out_dir / "to_kmodel.sh", onnx_path.name, calib_out.name, args.imgsz, "best.kmodel", args.task)

    print(f"wrote {onnx_path}")
    print(f"wrote {calib_count} calibration images to {calib_out}")
    print(f"wrote {out_dir / 'labels.txt'}")
    print(f"wrote {out_dir / 'pyproject.toml'}")
    print(f"wrote {out_dir / 'to_kmodel.sh'}")
    print()
    print("Next on Linux with CanMV/nncase conversion tools available:")
    print(f"  cd {out_dir}")
    print("  ./to_kmodel.sh")
    print("Then copy k230_export/best.kmodel to the K230 as /sdcard/best_320.kmodel")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
