from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from target_vision.cli import annotate_detection, detect_shape, save_rectified_debug


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect target shape on an A4 sheet with a 1.5cm black border.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rectified-output", type=Path)
    args = parser.parse_args()

    image = cv2.imread(str(args.input))
    if image is None:
        raise FileNotFoundError(args.input)

    result = detect_shape(image, paper_mode="bordered")
    annotated = annotate_detection(image, result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), annotated)
    save_rectified_debug(result, args.rectified_output)

    print(args.output)
    if result is None:
        print("detected=none confidence=0.000")
        return 2
    print(f"detected={result.label} confidence={result.confidence:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

