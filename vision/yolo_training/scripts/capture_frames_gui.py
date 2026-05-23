from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from yolo_classes import write_dataset_yaml


class CameraCapture:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.window_name = args.window_name
        self.frame = None
        self.frozen = False
        self.saved_count = self.next_index()
        self.last_toggle_time = 0.0
        self.next_frame_time = 0.0

    def next_index(self) -> int:
        image_dir = self.args.out / "images" / self.args.split
        image_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(image_dir.glob("*.jpg"))
        indexes = []
        for path in existing:
            prefix = path.stem.split("_", 1)[0]
            if prefix.isdigit():
                indexes.append(int(prefix))
        return max(indexes, default=-1) + 1

    def setup_dirs(self) -> None:
        (self.args.out / "images" / self.args.split).mkdir(parents=True, exist_ok=True)
        (self.args.out / "labels" / self.args.split).mkdir(parents=True, exist_ok=True)
        write_dataset_yaml(self.args.out.parent / self.args.data_name, self.args.out)

    def read_latest_frame(self, capture: cv2.VideoCapture) -> tuple[bool, object | None]:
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
            self.read_latest_frame(capture)

    def save_frame(self, negative: bool = False) -> bool:
        if self.frame is None:
            return False

        image_dir = self.args.out / "images" / self.args.split
        label_dir = self.args.out / "labels" / self.args.split
        stem = f"{self.saved_count:06d}_{'negative' if negative else 'capture'}"
        image_path = image_dir / f"{stem}.jpg"
        label_path = label_dir / f"{stem}.txt"

        cv2.imwrite(str(image_path), self.frame, [cv2.IMWRITE_JPEG_QUALITY, self.args.jpeg_quality])
        label_path.write_text("", encoding="utf-8")
        print(f"saved {image_path} {label_path}")
        self.saved_count += 1
        if self.args.unfreeze_after_save:
            self.frozen = False
        return True

    def draw_overlay(self, fps: float) -> object:
        output = self.frame.copy()
        height, width = output.shape[:2]
        mode = "FROZEN" if self.frozen else "LIVE"
        status = f"{mode} | next {self.saved_count:06d} | space freeze/live, s save, n negative, q quit"
        cv2.rectangle(output, (0, 0), (width, 66), (0, 0, 0), -1)
        cv2.putText(output, f"FPS {fps:.1f}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 1)
        cv2.putText(output, status, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
        cv2.putText(
            output,
            "label later in segmentation_labeler.html",
            (12, max(28, height - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            1,
        )
        return output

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
                    cv2.imshow(self.window_name, self.draw_overlay(fps))

                key = cv2.waitKeyEx(self.args.wait_ms) & 0xFF
                if key in (27, ord("q")):
                    break
                if key in (ord(" "), ord("f"), 13):
                    self.toggle_freeze(capture)
                elif key == ord("s"):
                    self.save_frame(negative=False)
                elif key == ord("n"):
                    self.save_frame(negative=True)

                if not should_read_frame and not self.frozen:
                    time.sleep(min(0.01, max(0.0, self.next_frame_time - time.perf_counter())))
        finally:
            capture.release()
            cv2.destroyWindow(self.window_name)
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture camera frames for later YOLO segmentation labeling.")
    parser.add_argument("--out", type=Path, default=Path("manual_dataset"))
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--data-name", default="manual_dataset.yaml")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--window-name", default="JLC Frame Capture")
    parser.add_argument("--wait-ms", type=int, default=1)
    parser.add_argument("--max-fps", type=float, default=15.0, help="maximum GUI capture/render FPS")
    parser.add_argument("--camera-fps", type=float, help="optional FPS request sent to the camera")
    parser.add_argument("--drop-stale-frames", type=int, default=2, help="read and discard extra camera frames to reduce lag")
    parser.add_argument("--toggle-debounce-ms", type=int, default=180)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--unfreeze-after-save", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> int:
    return CameraCapture(build_parser().parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
