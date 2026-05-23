from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


CLASSES = ("circle", "triangle", "rectangle")
COLORS = ((70, 220, 70), (0, 180, 255), (255, 120, 60))


@dataclass
class Box:
    class_id: int
    x0: int
    y0: int
    x1: int
    y1: int

    def normalized(self, width: int, height: int) -> tuple[float, float, float, float]:
        x0, x1 = sorted((max(0, self.x0), min(width - 1, self.x1)))
        y0, y1 = sorted((max(0, self.y0), min(height - 1, self.y1)))
        box_w = max(1, x1 - x0)
        box_h = max(1, y1 - y0)
        return ((x0 + x1) / 2 / width, (y0 + y1) / 2 / height, box_w / width, box_h / height)


class CameraLabeler:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.window_name = args.window_name
        self.current_class = 0
        self.boxes: list[Box] = []
        self.frame: np.ndarray | None = None
        self.frozen = False
        self.drag_start: tuple[int, int] | None = None
        self.drag_end: tuple[int, int] | None = None
        self.saved_count = self.next_index()
        self.last_toggle_time = 0.0
        self.next_frame_time = 0.0

    def next_index(self) -> int:
        image_dir = self.args.out / "images" / self.args.split
        image_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(image_dir.glob("*.jpg"))
        if not existing:
            return 0
        indexes = []
        for path in existing:
            prefix = path.stem.split("_", 1)[0]
            if prefix.isdigit():
                indexes.append(int(prefix))
        return max(indexes, default=-1) + 1

    def setup_dirs(self) -> None:
        (self.args.out / "images" / self.args.split).mkdir(parents=True, exist_ok=True)
        (self.args.out / "labels" / self.args.split).mkdir(parents=True, exist_ok=True)
        data_path = self.args.out.parent / self.args.data_name
        if not data_path.exists():
            data = {
                "path": self.args.out.as_posix(),
                "train": "images/train",
                "val": "images/val",
                "names": {index: name for index, name in enumerate(CLASSES)},
            }
            with data_path.open("w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, sort_keys=False, allow_unicode=False)

    def mouse_callback(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if not self.frozen or self.frame is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
            self.drag_end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            self.drag_end = (x, y)
            x0, y0 = self.drag_start
            x1, y1 = self.drag_end
            if abs(x1 - x0) >= self.args.min_box_size and abs(y1 - y0) >= self.args.min_box_size:
                self.boxes.append(Box(self.current_class, x0, y0, x1, y1))
            self.drag_start = None
            self.drag_end = None

    def draw_overlay(self, frame: np.ndarray, fps: float) -> np.ndarray:
        output = frame.copy()
        height, width = output.shape[:2]

        for box in self.boxes:
            color = COLORS[box.class_id]
            x0, x1 = sorted((box.x0, box.x1))
            y0, y1 = sorted((box.y0, box.y1))
            cv2.rectangle(output, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
            cv2.putText(output, CLASSES[box.class_id], (x0, max(22, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if self.drag_start is not None and self.drag_end is not None:
            cv2.rectangle(output, self.drag_start, self.drag_end, COLORS[self.current_class], 1, cv2.LINE_AA)

        mode = "FROZEN" if self.frozen else "LIVE"
        status = (
            f"{mode} | class {self.current_class + 1}:{CLASSES[self.current_class]} | boxes {len(self.boxes)} | "
            "space freeze/live, drag box, 1/2/3 class, s save, n neg, u undo, c clear, q quit"
        )
        cv2.rectangle(output, (0, 0), (width, 74), (0, 0, 0), -1)
        cv2.putText(output, f"FPS {fps:.1f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1)
        cv2.putText(output, status, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
        cv2.putText(
            output,
            f"next {self.saved_count:06d}",
            (max(12, width - 150), max(32, height - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
        )
        return output

    def save_current(self, negative: bool = False) -> bool:
        if self.frame is None:
            return False
        if not negative and not self.boxes:
            print("no boxes to save; press n to save a negative sample")
            return False

        image_dir = self.args.out / "images" / self.args.split
        label_dir = self.args.out / "labels" / self.args.split
        stem = f"{self.saved_count:06d}_{'negative' if negative else 'manual'}"
        image_path = image_dir / f"{stem}.jpg"
        label_path = label_dir / f"{stem}.txt"

        cv2.imwrite(str(image_path), self.frame, [cv2.IMWRITE_JPEG_QUALITY, self.args.jpeg_quality])
        height, width = self.frame.shape[:2]
        with label_path.open("w", encoding="utf-8") as f:
            if not negative:
                for box in self.boxes:
                    xc, yc, box_w, box_h = box.normalized(width, height)
                    f.write(f"{box.class_id} {xc:.6f} {yc:.6f} {box_w:.6f} {box_h:.6f}\n")

        print(f"saved {image_path} {label_path}")
        self.saved_count += 1
        self.boxes.clear()
        self.frozen = False
        return True

    def read_latest_frame(self, capture: cv2.VideoCapture) -> tuple[bool, np.ndarray | None]:
        frame = None
        ok = False
        for _ in range(max(1, self.args.drop_stale_frames)):
            ok, frame = capture.read()
            if not ok:
                return False, None
        if self.args.mirror and frame is not None:
            frame = cv2.flip(frame, 1)
        return ok, frame

    def toggle_freeze(self, capture: cv2.VideoCapture) -> None:
        now = time.perf_counter()
        if now - self.last_toggle_time < self.args.toggle_debounce_ms / 1000.0:
            return
        self.last_toggle_time = now
        self.frozen = not self.frozen
        if not self.frozen:
            self.boxes.clear()
            self.drag_start = None
            self.drag_end = None
            self.read_latest_frame(capture)

    def run(self) -> int:
        self.setup_dirs()
        capture = cv2.VideoCapture(self.args.camera_index)
        if not capture.isOpened():
            print(f"failed to open camera index {self.args.camera_index}")
            return 2
        if self.args.width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
        if self.args.height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
        if self.args.camera_fps:
            capture.set(cv2.CAP_PROP_FPS, self.args.camera_fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        fps = 0.0
        last_time = time.perf_counter()

        try:
            while True:
                now = time.perf_counter()
                should_read_frame = not self.frozen and now >= self.next_frame_time
                if should_read_frame:
                    ok, frame = self.read_latest_frame(capture)
                    if not ok:
                        print("failed to read camera frame")
                        return 2
                    self.frame = frame
                    self.next_frame_time = now + 1.0 / max(self.args.max_fps, 1.0)

                dt = max(now - last_time, 1e-6)
                last_time = now
                fps = fps * 0.85 + (1.0 / dt) * 0.15 if fps else 1.0 / dt

                if self.frame is not None:
                    cv2.imshow(self.window_name, self.draw_overlay(self.frame, fps))

                key = cv2.waitKeyEx(self.args.wait_ms) & 0xFF
                if key in (27, ord("q")):
                    break
                if key in (ord(" "), ord("f"), 13):
                    self.toggle_freeze(capture)
                elif key in (ord("1"), ord("2"), ord("3")):
                    self.current_class = key - ord("1")
                elif key == ord("s"):
                    self.save_current(negative=False)
                elif key == ord("n"):
                    self.save_current(negative=True)
                elif key == ord("u") and self.boxes:
                    self.boxes.pop()
                elif key == ord("c"):
                    self.boxes.clear()

                if not should_read_frame and not self.frozen:
                    time.sleep(min(0.01, max(0.0, self.next_frame_time - time.perf_counter())))
        finally:
            capture.release()
            cv2.destroyWindow(self.window_name)
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect camera frames and label YOLO boxes with an OpenCV GUI.")
    parser.add_argument("--out", type=Path, default=Path("manual_dataset"))
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--data-name", default="manual_dataset.yaml")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--window-name", default="JLC YOLO Labeler")
    parser.add_argument("--wait-ms", type=int, default=1)
    parser.add_argument("--max-fps", type=float, default=15.0, help="maximum GUI capture/render FPS")
    parser.add_argument("--camera-fps", type=float, help="optional FPS request sent to the camera")
    parser.add_argument("--drop-stale-frames", type=int, default=2, help="read and discard extra camera frames to reduce lag")
    parser.add_argument("--toggle-debounce-ms", type=int, default=180)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--min-box-size", type=int, default=12)
    return parser


def main() -> int:
    return CameraLabeler(build_parser().parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
