from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from yolo_classes import CLASSES, COLORS, write_dataset_yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Box:
    class_id: int
    x0: int
    y0: int
    x1: int
    y1: int

    @classmethod
    def from_yolo(cls, class_id: int, xc: float, yc: float, width: float, height: float, image_w: int, image_h: int) -> Box:
        x0 = int(round((xc - width / 2.0) * image_w))
        y0 = int(round((yc - height / 2.0) * image_h))
        x1 = int(round((xc + width / 2.0) * image_w))
        y1 = int(round((yc + height / 2.0) * image_h))
        return cls(class_id, x0, y0, x1, y1).clamped(image_w, image_h)

    def normalized(self, width: int, height: int) -> tuple[float, float, float, float]:
        box = self.clamped(width, height)
        x0, x1 = sorted((box.x0, box.x1))
        y0, y1 = sorted((box.y0, box.y1))
        box_w = max(1, x1 - x0)
        box_h = max(1, y1 - y0)
        return ((x0 + x1) / 2 / width, (y0 + y1) / 2 / height, box_w / width, box_h / height)

    def clamped(self, width: int, height: int) -> Box:
        x0, x1 = sorted((int(np.clip(self.x0, 0, width - 1)), int(np.clip(self.x1, 0, width - 1))))
        y0, y1 = sorted((int(np.clip(self.y0, 0, height - 1)), int(np.clip(self.y1, 0, height - 1))))
        return Box(self.class_id, x0, y0, x1, y1)

    def contains(self, x: int, y: int) -> bool:
        x0, x1 = sorted((self.x0, self.x1))
        y0, y1 = sorted((self.y0, self.y1))
        return x0 <= x <= x1 and y0 <= y <= y1

    def translated(self, dx: int, dy: int, width: int, height: int) -> Box:
        box_w = abs(self.x1 - self.x0)
        box_h = abs(self.y1 - self.y0)
        x0 = int(np.clip(min(self.x0, self.x1) + dx, 0, max(0, width - 1 - box_w)))
        y0 = int(np.clip(min(self.y0, self.y1) + dy, 0, max(0, height - 1 - box_h)))
        return Box(self.class_id, x0, y0, x0 + box_w, y0 + box_h)


class LabelReviewer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.window_name = args.window_name
        self.image_paths = self.find_images()
        self.index = 0
        self.image: np.ndarray | None = None
        self.boxes: list[Box] = []
        self.current_class = 0
        self.selected_box: int | None = None
        self.drag_start: tuple[int, int] | None = None
        self.drag_end: tuple[int, int] | None = None
        self.move_origin: tuple[int, int] | None = None
        self.move_box: Box | None = None
        self.dirty = False

    def find_images(self) -> list[Path]:
        image_dir = self.args.dataset / "images" / self.args.split
        if not image_dir.exists():
            raise SystemExit(f"image directory not found: {image_dir}")
        images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise SystemExit(f"no images found in {image_dir}")
        return images

    def label_path(self, image_path: Path | None = None) -> Path:
        image_path = image_path or self.image_paths[self.index]
        return self.args.dataset / "labels" / self.args.split / f"{image_path.stem}.txt"

    def load_current(self) -> None:
        image_path = self.image_paths[self.index]
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        self.image = image
        self.boxes = self.read_labels(self.label_path(), image.shape[1], image.shape[0])
        self.selected_box = 0 if self.boxes else None
        self.drag_start = None
        self.drag_end = None
        self.move_origin = None
        self.move_box = None
        self.dirty = False

    def read_labels(self, path: Path, image_w: int, image_h: int) -> list[Box]:
        if not path.exists():
            return []
        boxes: list[Box] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            if not 0 <= class_id < len(CLASSES):
                continue
            xc, yc, box_w, box_h = (float(value) for value in parts[1:])
            boxes.append(Box.from_yolo(class_id, xc, yc, box_w, box_h, image_w, image_h))
        return boxes

    def save_current(self) -> None:
        if self.image is None:
            return
        height, width = self.image.shape[:2]
        path = self.label_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for box in self.boxes:
                xc, yc, box_w, box_h = box.normalized(width, height)
                f.write(f"{box.class_id} {xc:.6f} {yc:.6f} {box_w:.6f} {box_h:.6f}\n")
        write_dataset_yaml(self.args.dataset.parent / self.args.data_name, self.args.dataset)
        self.dirty = False
        print(f"saved {path}")

    def goto(self, delta: int) -> None:
        if self.dirty and not self.args.no_autosave:
            self.save_current()
        self.index = (self.index + delta) % len(self.image_paths)
        self.load_current()

    def select_at(self, x: int, y: int) -> int | None:
        matches = [index for index, box in enumerate(self.boxes) if box.contains(x, y)]
        if not matches:
            return None
        return min(matches, key=lambda index: abs(self.boxes[index].x1 - self.boxes[index].x0) * abs(self.boxes[index].y1 - self.boxes[index].y0))

    def mouse_callback(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if self.image is None:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            hit = self.select_at(x, y)
            if hit is not None:
                self.selected_box = hit
                self.current_class = self.boxes[hit].class_id
                self.move_origin = (x, y)
                self.move_box = self.boxes[hit]
                return
            self.drag_start = (x, y)
            self.drag_end = (x, y)
            self.selected_box = None
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.move_origin is not None and self.move_box is not None and self.selected_box is not None:
                dx = x - self.move_origin[0]
                dy = y - self.move_origin[1]
                height, width = self.image.shape[:2]
                self.boxes[self.selected_box] = self.move_box.translated(dx, dy, width, height)
                self.dirty = True
            elif self.drag_start is not None:
                self.drag_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            if self.move_origin is not None:
                self.move_origin = None
                self.move_box = None
                return
            if self.drag_start is not None and self.drag_end is not None:
                x0, y0 = self.drag_start
                x1, y1 = self.drag_end
                if abs(x1 - x0) >= self.args.min_box_size and abs(y1 - y0) >= self.args.min_box_size:
                    height, width = self.image.shape[:2]
                    self.boxes.append(Box(self.current_class, x0, y0, x1, y1).clamped(width, height))
                    self.selected_box = len(self.boxes) - 1
                    self.dirty = True
                self.drag_start = None
                self.drag_end = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.selected_box = self.select_at(x, y)

    def draw(self) -> np.ndarray:
        assert self.image is not None
        output = self.image.copy()
        height, width = output.shape[:2]

        for index, box in enumerate(self.boxes):
            class_id = int(np.clip(box.class_id, 0, len(CLASSES) - 1))
            color = COLORS[class_id]
            thickness = 3 if index == self.selected_box else 2
            x0, x1 = sorted((box.x0, box.x1))
            y0, y1 = sorted((box.y0, box.y1))
            cv2.rectangle(output, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
            label = f"{index + 1}:{CLASSES[class_id]}"
            cv2.putText(output, label, (x0, max(22, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

        if self.drag_start is not None and self.drag_end is not None:
            cv2.rectangle(output, self.drag_start, self.drag_end, COLORS[self.current_class], 1, cv2.LINE_AA)

        image_path = self.image_paths[self.index]
        dirty = "*" if self.dirty else ""
        status = (
            f"{self.index + 1}/{len(self.image_paths)}{dirty} {image_path.name} | "
            f"class {self.current_class + 1}:{CLASSES[self.current_class]} | boxes {len(self.boxes)}"
        )
        help_text = (
            f"drag new/move, right-click select, 1-{len(CLASSES)} class, "
            "a/d or arrows prev/next, s save, x delete, c clear, q quit"
        )
        cv2.rectangle(output, (0, 0), (width, 72), (0, 0, 0), -1)
        cv2.putText(output, status, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(output, help_text, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return output

    def run(self) -> int:
        self.load_current()
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

        try:
            while True:
                cv2.imshow(self.window_name, self.draw())
                key = cv2.waitKeyEx(self.args.wait_ms)
                key_low = key & 0xFF
                if key_low in (27, ord("q")):
                    if self.dirty and not self.args.no_autosave:
                        self.save_current()
                    break
                if key_low in (ord("a"), ord("p")) or key == 2424832:
                    self.goto(-1)
                elif key_low in (ord("d"), ord("n")) or key == 2555904:
                    self.goto(1)
                elif ord("1") <= key_low <= ord(str(len(CLASSES))):
                    self.current_class = key_low - ord("1")
                    if self.selected_box is not None:
                        self.boxes[self.selected_box].class_id = self.current_class
                        self.dirty = True
                elif key_low == ord("s"):
                    self.save_current()
                elif key_low in (ord("x"), 8, 127) and self.selected_box is not None:
                    self.boxes.pop(self.selected_box)
                    self.selected_box = min(self.selected_box, len(self.boxes) - 1) if self.boxes else None
                    self.dirty = True
                elif key_low == ord("c"):
                    self.boxes.clear()
                    self.selected_box = None
                    self.dirty = True
        finally:
            cv2.destroyWindow(self.window_name)
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preview and edit an existing YOLO label dataset with an OpenCV GUI.")
    parser.add_argument("--dataset", type=Path, default=Path("manual_dataset"))
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--data-name", default="manual_dataset.yaml")
    parser.add_argument("--window-name", default="JLC YOLO Label Review")
    parser.add_argument("--wait-ms", type=int, default=20)
    parser.add_argument("--min-box-size", type=int, default=8)
    parser.add_argument("--no-autosave", action="store_true", help="do not save dirty labels when moving between images or quitting")
    return parser


def main() -> int:
    return LabelReviewer(build_parser().parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
