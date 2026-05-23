from __future__ import annotations

from pathlib import Path

from target_vision.cli import DEFAULT_BORDER_MM, DEFAULT_DPI, DEFAULT_STROKE_MM, SHAPES, generate_targets


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "targets"
    for path in generate_targets(out_dir, SHAPES, DEFAULT_DPI, DEFAULT_STROKE_MM, DEFAULT_BORDER_MM):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

