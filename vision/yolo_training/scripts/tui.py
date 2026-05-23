from __future__ import annotations

import argparse
import os
import select
import subprocess
import sys
import termios
import tty
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, FloatPrompt, IntPrompt, Prompt
from rich.table import Table

from target_vision.cli import PAPER_MODES


PROJECT_DIR = Path(__file__).resolve().parents[1]
KEY_UP = "\x1b[A"
KEY_DOWN = "\x1b[B"
KEY_RIGHT = "\x1b[C"
KEY_LEFT = "\x1b[D"
KEY_ENTER = {"\r", "\n"}
KEY_ESCAPE = "\x1b"


@dataclass(frozen=True)
class Defaults:
    synthetic_count: int = 5000
    val_count: int = 1000
    negative_ratio: float = 0.2
    bordered_text_negative_ratio: float = 0.5
    synthetic_out: str = "dataset"
    synthetic_width: int = 960
    synthetic_height: int = 720
    synthetic_dpi: int = 150
    synthetic_border_mm: float = 0.0
    synthetic_seed: int = 20260523
    synthetic_jpeg_quality: int = 92
    background_dir: str = ""
    manual_out: str = "manual_dataset"
    manual_split: str = "train"
    manual_data_name: str = "manual_dataset.yaml"
    camera_index: int = 0
    labeler_max_fps: float = 10.0
    labeler_camera_fps: float = 10.0
    labeler_drop_stale_frames: int = 2
    labeler_toggle_debounce_ms: int = 180
    labeler_jpeg_quality: int = 95
    mixed_out: str = "mixed_dataset"
    mixed_yaml: str = "mixed_dataset.yaml"
    manual_augments: int = 3
    max_perspective: float = 0.055
    merge_jpeg_quality: int = 95
    merge_seed: int = 20260523
    model: str = "yolo11n-seg.pt"
    train_data: str = "mixed_dataset.yaml"
    epochs: int = 120
    imgsz: int = 640
    batch: int = 32
    workers: int = 8
    train_project: str = "runs/jlc_shape_seg"
    train_name: str = "train"
    weights: str = "best.pt"
    infer_source: str = "0"
    infer_conf: float = 0.35
    infer_paper_mode: str = "auto"
    infer_box_padding: float = 0.30
    infer_lower_gap_ratio: float = 0.0
    k230_out: str = "k230_export"
    k230_imgsz: int = 320
    k230_opset: int = 11
    k230_calib_count: int = 200
    k230_convert_dir: str = "k230_export"


DEFAULTS = Defaults()


@dataclass
class FormField:
    key: str
    label: str
    value: Any
    kind: str = "text"
    choices: tuple[str, ...] = ()
    step: float = 1.0
    min_value: float | None = None
    max_value: float | None = None

    def display(self) -> str:
        if self.kind == "bool":
            return "yes" if bool(self.value) else "no"
        return str(self.value)

    def hint(self) -> str:
        if self.kind == "bool":
            return "left/right/space toggle"
        if self.kind == "choice":
            return "left/right cycle, e edit"
        if self.kind in ("int", "float"):
            return f"left/right +/- {self.step:g}, e edit"
        return "e edit"

    def adjust(self, direction: int) -> None:
        if self.kind == "bool":
            self.value = not bool(self.value)
            return

        if self.kind == "choice" and self.choices:
            index = self.choices.index(str(self.value)) if str(self.value) in self.choices else 0
            self.value = self.choices[(index + direction) % len(self.choices)]
            return

        if self.kind == "int":
            value = int(self.value) + int(self.step) * direction
            self.value = int(self._clamp(value))
            return

        if self.kind == "float":
            value = float(self.value) + self.step * direction
            self.value = round(float(self._clamp(value)), 6)

    def edit(self) -> None:
        if self.kind == "bool":
            self.value = not bool(self.value)
        elif self.kind == "choice" and self.choices:
            self.value = Prompt.ask(self.label, choices=list(self.choices), default=str(self.value))
        elif self.kind == "int":
            self.value = int(self._clamp(IntPrompt.ask(self.label, default=int(self.value))))
        elif self.kind == "float":
            self.value = float(self._clamp(FloatPrompt.ask(self.label, default=float(self.value))))
        else:
            self.value = Prompt.ask(self.label, default=str(self.value))

    def _clamp(self, value: float) -> float:
        if self.min_value is not None:
            value = max(value, self.min_value)
        if self.max_value is not None:
            value = min(value, self.max_value)
        return value


def read_key() -> str:
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        char = sys.stdin.read(1)
        if char == KEY_ESCAPE:
            suffix = ""
            while select.select([sys.stdin], [], [], 0.02)[0]:
                suffix += sys.stdin.read(1)
                if len(suffix) >= 2:
                    break
            return char + suffix
        return char
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def camera_index(source: str) -> int | None:
    if source.isdigit():
        return int(source)
    if source.startswith("camera:") and source.removeprefix("camera:").isdigit():
        return int(source.removeprefix("camera:"))
    return None


class App:
    def __init__(self, dry_run: bool = False) -> None:
        self.console = Console()
        self.dry_run = dry_run
        os.chdir(PROJECT_DIR)

    def run_command(self, args: list[str]) -> int:
        command = [sys.executable, *args]
        self.console.print(Panel.fit(" ".join(command), title="Command", border_style="cyan"))
        if self.dry_run:
            self.console.print("[yellow]dry-run: command not executed[/yellow]")
            return 0
        return subprocess.call(command)

    def show_header(self) -> None:
        self.console.print(
            Panel(
                "[bold]JLC YOLO Training TUI[/bold]\n"
                f"cwd: [cyan]{PROJECT_DIR}[/cyan]\n"
                "Defaults are tuned for segmentation contours, synthetic A4 paper masks, manual image capture, and mixed training.",
                border_style="green",
            )
        )

    def show_defaults(self) -> None:
        table = Table(title="Current Defaults", show_lines=False)
        table.add_column("Setting", style="cyan")
        table.add_column("Value", style="white")
        for key, value in DEFAULTS.__dict__.items():
            table.add_row(key, str(value))
        self.console.print(table)

    def menu(self) -> str:
        items = [
            ("1", "Check CUDA"),
            ("2", "Generate synthetic dataset"),
            ("3", "Capture camera frames"),
            ("4", "Open HTML segmentation labeler"),
            ("5", "Merge synthetic + manual datasets"),
            ("6", "Train YOLO"),
            ("7", "Run inference"),
            ("8", "Export K230 conversion package"),
            ("9", "Run K230 .kmodel conversion script"),
            ("10", "Full pipeline: generate -> merge -> train"),
            ("11", "Show defaults"),
            ("0", "Quit"),
        ]
        if not sys.stdin.isatty():
            table = Table(title="Menu")
            table.add_column("Key", style="cyan", no_wrap=True)
            table.add_column("Action")
            for key, label in items:
                table.add_row(key, label)
            self.console.print(table)
            return Prompt.ask("Select", choices=[key for key, _ in items], default="11")

        selected = 6
        while True:
            self.console.clear()
            self.show_header()
            table = Table(title="Menu")
            table.add_column("", style="cyan", no_wrap=True)
            table.add_column("Key", style="cyan", no_wrap=True)
            table.add_column("Action")
            for index, (key, label) in enumerate(items):
                style = "reverse" if index == selected else ""
                table.add_row(">" if index == selected else "", key, label, style=style)
            self.console.print(table)
            self.console.print("[dim]Use up/down, number keys, Enter to select, q to quit.[/dim]")

            key = read_key()
            if key == KEY_UP:
                selected = (selected - 1) % len(items)
            elif key == KEY_DOWN:
                selected = (selected + 1) % len(items)
            elif key in KEY_ENTER:
                return items[selected][0]
            elif key in ("q", KEY_ESCAPE):
                return "0"
            elif key.isdigit():
                digits = key
                while select.select([sys.stdin], [], [], 0.12)[0]:
                    next_key = read_key()
                    if not next_key.isdigit():
                        break
                    digits += next_key
                matching = [item_key for item_key, _ in items if item_key == digits]
                if matching:
                    return matching[0]

    def run_form(self, title: str, fields: list[FormField]) -> dict[str, Any] | None:
        if not sys.stdin.isatty():
            return {field.key: field.value for field in fields}

        selected = 0
        while True:
            self.console.clear()
            table = Table(title=title)
            table.add_column("", style="cyan", no_wrap=True)
            table.add_column("Parameter", style="cyan")
            table.add_column("Value", style="white")
            table.add_column("Adjust", style="dim")
            for index, field in enumerate(fields):
                style = "reverse" if index == selected else ""
                table.add_row(
                    ">" if index == selected else "",
                    field.label,
                    field.display(),
                    field.hint(),
                    style=style,
                )
            self.console.print(
                Panel(
                    table,
                    title="Parameters",
                    subtitle="up/down select | left/right adjust | e edit | space toggle | Enter run | q cancel",
                    border_style="cyan",
                )
            )

            key = read_key()
            if key == KEY_UP:
                selected = (selected - 1) % len(fields)
            elif key == KEY_DOWN:
                selected = (selected + 1) % len(fields)
            elif key == KEY_LEFT:
                fields[selected].adjust(-1)
            elif key == KEY_RIGHT:
                fields[selected].adjust(1)
            elif key == " ":
                fields[selected].adjust(1)
            elif key == "e":
                self.console.clear()
                fields[selected].edit()
            elif key in KEY_ENTER:
                return {field.key: field.value for field in fields}
            elif key in ("q", KEY_ESCAPE):
                return None

    def check_cuda(self) -> int:
        return self.run_command(["scripts/check_cuda.py"])

    def generate_dataset(self) -> int:
        values = self.run_form(
            "Generate synthetic segmentation dataset",
            [
                FormField("count", "train count", DEFAULTS.synthetic_count, "int", step=100, min_value=1),
                FormField("val_count", "val count", DEFAULTS.val_count, "int", step=50, min_value=1),
                FormField("negative_ratio", "negative ratio", DEFAULTS.negative_ratio, "float", step=0.05, min_value=0.0, max_value=1.0),
                FormField(
                    "bordered_ratio",
                    "paper-only negative ratio",
                    DEFAULTS.bordered_text_negative_ratio,
                    "float",
                    step=0.05,
                    min_value=0.0,
                    max_value=1.0,
                ),
                FormField("out", "output dataset", DEFAULTS.synthetic_out),
                FormField("background_dir", "background dir", DEFAULTS.background_dir),
                FormField("width", "canvas width", DEFAULTS.synthetic_width, "int", step=32, min_value=128),
                FormField("height", "canvas height", DEFAULTS.synthetic_height, "int", step=32, min_value=128),
                FormField("dpi", "target DPI", DEFAULTS.synthetic_dpi, "int", step=10, min_value=72),
                FormField("border_mm", "target border mm", DEFAULTS.synthetic_border_mm, "float", step=0.5, min_value=0.0),
                FormField("seed", "random seed", DEFAULTS.synthetic_seed, "int", step=1, min_value=0),
                FormField("jpeg_quality", "JPEG quality", DEFAULTS.synthetic_jpeg_quality, "int", step=1, min_value=1, max_value=100),
                FormField("clean", "clean output first", True, "bool"),
            ],
        )
        if values is None:
            return 0

        args = [
            "scripts/generate_dataset.py",
            "--out",
            str(values["out"]),
            "--count",
            str(values["count"]),
            "--val-count",
            str(values["val_count"]),
            "--width",
            str(values["width"]),
            "--height",
            str(values["height"]),
            "--dpi",
            str(values["dpi"]),
            "--border-mm",
            str(values["border_mm"]),
            "--seed",
            str(values["seed"]),
            "--jpeg-quality",
            str(values["jpeg_quality"]),
            "--negative-ratio",
            str(values["negative_ratio"]),
            "--bordered-text-negative-ratio",
            str(values["bordered_ratio"]),
        ]
        background_dir = str(values["background_dir"])
        if background_dir:
            args.extend(["--background-dir", background_dir])
        if bool(values["clean"]):
            args.append("--clean")
        return self.run_command(args)

    def capture_frames_gui(self) -> int:
        values = self.run_form(
            "Capture camera frames",
            [
                FormField("camera_index", "camera index", DEFAULTS.camera_index, "int", step=1, min_value=0),
                FormField("out", "manual dataset output", DEFAULTS.manual_out),
                FormField("split", "split", DEFAULTS.manual_split, "choice", choices=("train", "val")),
                FormField("data_name", "dataset yaml name", DEFAULTS.manual_data_name),
                FormField("width", "camera width", ""),
                FormField("height", "camera height", ""),
                FormField("max_fps", "GUI max FPS", DEFAULTS.labeler_max_fps, "float", step=1.0, min_value=1.0),
                FormField("camera_fps", "camera FPS request", DEFAULTS.labeler_camera_fps, "float", step=1.0, min_value=1.0),
                FormField("drop_stale", "drop stale frames", DEFAULTS.labeler_drop_stale_frames, "int", step=1, min_value=1),
                FormField("wait_ms", "OpenCV wait ms", 1, "int", step=1, min_value=1),
                FormField("debounce_ms", "freeze debounce ms", DEFAULTS.labeler_toggle_debounce_ms, "int", step=10, min_value=0),
                FormField("jpeg_quality", "JPEG quality", DEFAULTS.labeler_jpeg_quality, "int", step=1, min_value=1, max_value=100),
                FormField("window_name", "window name", "JLC Frame Capture"),
                FormField("mirror", "mirror camera", False, "bool"),
            ],
        )
        if values is None:
            return 0

        args = [
            "scripts/capture_frames_gui.py",
            "--camera-index",
            str(values["camera_index"]),
            "--out",
            str(values["out"]),
            "--split",
            str(values["split"]),
            "--data-name",
            str(values["data_name"]),
            "--max-fps",
            str(values["max_fps"]),
            "--camera-fps",
            str(values["camera_fps"]),
            "--drop-stale-frames",
            str(values["drop_stale"]),
            "--wait-ms",
            str(values["wait_ms"]),
            "--toggle-debounce-ms",
            str(values["debounce_ms"]),
            "--jpeg-quality",
            str(values["jpeg_quality"]),
            "--window-name",
            str(values["window_name"]),
        ]
        width = str(values["width"])
        height = str(values["height"])
        if width:
            args.extend(["--width", width])
        if height:
            args.extend(["--height", height])
        if bool(values["mirror"]):
            args.append("--mirror")
        return self.run_command(args)

    def open_segmentation_labeler(self) -> int:
        path = PROJECT_DIR / "segmentation_labeler.html"
        command = ["open", str(path)] if sys.platform == "darwin" else ["xdg-open", str(path)]
        self.console.print(Panel.fit(" ".join(command), title="Command", border_style="cyan"))
        if self.dry_run:
            self.console.print("[yellow]dry-run: command not executed[/yellow]")
            return 0
        return subprocess.call(command)

    def merge_datasets(self) -> int:
        values = self.run_form(
            "Merge segmentation datasets",
            [
                FormField("synthetic", "synthetic dataset", DEFAULTS.synthetic_out),
                FormField("manual", "manual dataset", DEFAULTS.manual_out),
                FormField("out", "mixed output", DEFAULTS.mixed_out),
                FormField("data", "mixed dataset yaml", DEFAULTS.mixed_yaml),
                FormField("augments", "manual augments/image", DEFAULTS.manual_augments, "int", step=1, min_value=0),
                FormField("max_perspective", "max perspective", DEFAULTS.max_perspective, "float", step=0.005, min_value=0.0),
                FormField("jpeg_quality", "JPEG quality", DEFAULTS.merge_jpeg_quality, "int", step=1, min_value=1, max_value=100),
                FormField("seed", "random seed", DEFAULTS.merge_seed, "int", step=1, min_value=0),
                FormField("augment_negatives", "augment negatives", False, "bool"),
                FormField("clean", "clean output first", True, "bool"),
            ],
        )
        if values is None:
            return 0

        args = [
            "scripts/merge_datasets.py",
            "--synthetic",
            str(values["synthetic"]),
            "--manual",
            str(values["manual"]),
            "--out",
            str(values["out"]),
            "--data",
            str(values["data"]),
            "--manual-augments",
            str(values["augments"]),
            "--max-perspective",
            str(values["max_perspective"]),
            "--jpeg-quality",
            str(values["jpeg_quality"]),
            "--seed",
            str(values["seed"]),
        ]
        if bool(values["augment_negatives"]):
            args.append("--augment-negatives")
        if bool(values["clean"]):
            args.append("--clean")
        return self.run_command(args)

    def train_yolo(self) -> int:
        values = self.run_form(
            "Train YOLO segmentation",
            [
                FormField("data", "dataset yaml", DEFAULTS.train_data),
                FormField("model", "model", DEFAULTS.model),
                FormField("epochs", "epochs", DEFAULTS.epochs, "int", step=10, min_value=1),
                FormField("imgsz", "image size", DEFAULTS.imgsz, "int", step=32, min_value=64),
                FormField("batch", "batch", DEFAULTS.batch, "int", step=1, min_value=1),
                FormField("workers", "workers", DEFAULTS.workers, "int", step=1, min_value=0),
                FormField("project", "project", DEFAULTS.train_project),
                FormField("name", "run name", DEFAULTS.train_name),
                FormField("allow_cpu", "allow CPU fallback", False, "bool"),
            ],
        )
        if values is None:
            return 0

        args = [
            "scripts/train_yolo.py",
            "--data",
            str(values["data"]),
            "--model",
            str(values["model"]),
            "--epochs",
            str(values["epochs"]),
            "--imgsz",
            str(values["imgsz"]),
            "--batch",
            str(values["batch"]),
            "--workers",
            str(values["workers"]),
            "--project",
            str(values["project"]),
            "--name",
            str(values["name"]),
        ]
        if bool(values["allow_cpu"]):
            args.append("--allow-cpu")
        return self.run_command(args)

    def infer(self) -> int:
        values = self.run_form(
            "Run inference",
            [
                FormField("weights", "weights", DEFAULTS.weights),
                FormField("source", "source", DEFAULTS.infer_source),
                FormField("imgsz", "image size", DEFAULTS.imgsz, "int", step=32, min_value=64),
                FormField("conf", "confidence", DEFAULTS.infer_conf, "float", step=0.05, min_value=0.01, max_value=0.99),
                FormField("show", "show window", True, "bool"),
                FormField("save", "save output", False, "bool"),
                FormField("save_path", "save path, blank for default", ""),
                FormField("hybrid", "target-vision hybrid", True, "bool"),
                FormField("paper_mode", "paper mode (hybrid)", DEFAULTS.infer_paper_mode, "choice", choices=tuple(PAPER_MODES)),
                FormField("draw_lower_copy", "draw lower copy (hybrid)", True, "bool"),
                FormField("expand_lower_canvas", "expand lower canvas (hybrid)", False, "bool"),
                FormField(
                    "lower_gap_ratio",
                    "lower gap ratio (hybrid)",
                    DEFAULTS.infer_lower_gap_ratio,
                    "float",
                    step=0.05,
                    min_value=0.0,
                ),
            ],
        )
        if values is None:
            return 0

        source = str(values["source"])
        weights = str(values["weights"])
        imgsz = int(values["imgsz"])
        conf = float(values["conf"])
        save_path = str(values["save_path"])

        if bool(values["hybrid"]):
            cam_index = camera_index(source)
            if cam_index is not None:
                if bool(values["save"]):
                    self.console.print("[yellow]target-vision camera mode displays live output; video saving is not supported here.[/yellow]")
                args = [
                    "-m",
                    "target_vision",
                    "camera",
                    "--camera-index",
                    str(cam_index),
                    "--paper-mode",
                    str(values["paper_mode"]),
                    "--yolo-mode",
                    "on",
                    "--yolo-weights",
                    weights,
                    "--yolo-imgsz",
                    str(imgsz),
                    "--yolo-conf",
                    str(conf),
                    "--lower-gap-ratio",
                    str(values["lower_gap_ratio"]),
                ]
                args.append("--draw-lower-copy" if bool(values["draw_lower_copy"]) else "--no-draw-lower-copy")
                args.append("--expand-lower-canvas" if bool(values["expand_lower_canvas"]) else "--no-expand-lower-canvas")
                return self.run_command(args)

            source_path = Path(source)
            if source_path.is_file():
                output_path = Path(save_path) if save_path else Path("runs/infer") / f"{source_path.stem}_target_vision{source_path.suffix}"
                args = [
                    "-m",
                    "target_vision",
                    "detect",
                    source,
                    "--output",
                    str(output_path),
                    "--paper-mode",
                    str(values["paper_mode"]),
                    "--yolo-mode",
                    "on",
                    "--yolo-weights",
                    weights,
                    "--yolo-imgsz",
                    str(imgsz),
                    "--yolo-conf",
                    str(conf),
                    "--lower-gap-ratio",
                    str(values["lower_gap_ratio"]),
                ]
                args.append("--draw-lower-copy" if bool(values["draw_lower_copy"]) else "--no-draw-lower-copy")
                args.append("--expand-lower-canvas" if bool(values["expand_lower_canvas"]) else "--no-expand-lower-canvas")
                return self.run_command(args)

            self.console.print("[yellow]Hybrid target-vision mode supports camera or one image file; falling back to YOLO-only infer.py.[/yellow]")

        args = [
            "scripts/infer.py",
            "--weights",
            weights,
            "--source",
            source,
            "--imgsz",
            str(imgsz),
            "--conf",
            str(conf),
        ]
        args.append("--show" if bool(values["show"]) else "--no-show")
        args.append("--save" if bool(values["save"]) else "--no-save")
        if save_path:
            args.extend(["--save-path", save_path])
        return self.run_command(args)

    def export_k230(self) -> int:
        values = self.run_form(
            "Export K230 package",
            [
                FormField("weights", "weights", DEFAULTS.weights),
                FormField("out", "K230 export output", DEFAULTS.k230_out),
                FormField("imgsz", "K230 input size", DEFAULTS.k230_imgsz, "int", step=32, min_value=32),
                FormField("opset", "ONNX opset", DEFAULTS.k230_opset, "int", step=1, min_value=9),
                FormField("calib_source", "calibration image dir", ""),
                FormField("calib_count", "calibration image count", DEFAULTS.k230_calib_count, "int", step=10, min_value=1),
                FormField("simplify", "simplify ONNX", True, "bool"),
                FormField("clean", "clean output first", True, "bool"),
            ],
        )
        if values is None:
            return 0

        args = [
            "scripts/export_k230.py",
            "--weights",
            str(values["weights"]),
            "--out",
            str(values["out"]),
            "--imgsz",
            str(values["imgsz"]),
            "--opset",
            str(values["opset"]),
            "--calib-count",
            str(values["calib_count"]),
        ]
        calib_source = str(values["calib_source"])
        if calib_source:
            args.extend(["--calib-source", calib_source])
        if bool(values["clean"]):
            args.append("--clean")
        if not bool(values["simplify"]):
            args.append("--no-simplify")
        return self.run_command(args)

    def convert_k230(self) -> int:
        convert_dir = Prompt.ask("K230 export directory", default=DEFAULTS.k230_convert_dir)
        script = Path(convert_dir) / "to_kmodel.sh"
        if not script.exists() and not self.dry_run:
            self.console.print(f"[red]missing conversion script: {script}[/red]")
            return 2
        command = ["bash", str(script)]
        self.console.print(Panel.fit(" ".join(command), title="Command", border_style="cyan"))
        if self.dry_run:
            self.console.print("[yellow]dry-run: command not executed[/yellow]")
            return 0
        return subprocess.call(command)

    def full_pipeline(self) -> int:
        self.console.print("[bold yellow]Full pipeline uses defaults:[/bold yellow]")
        self.show_defaults()
        if not Confirm.ask("Generate synthetic dataset, merge manual data, then train", default=True):
            return 0

        commands = [
            [
                "scripts/generate_dataset.py",
                "--count",
                str(DEFAULTS.synthetic_count),
                "--val-count",
                str(DEFAULTS.val_count),
                "--negative-ratio",
                str(DEFAULTS.negative_ratio),
                "--bordered-text-negative-ratio",
                str(DEFAULTS.bordered_text_negative_ratio),
                "--out",
                DEFAULTS.synthetic_out,
                "--clean",
            ],
            [
                "scripts/merge_datasets.py",
                "--synthetic",
                DEFAULTS.synthetic_out,
                "--manual",
                DEFAULTS.manual_out,
                "--out",
                DEFAULTS.mixed_out,
                "--data",
                DEFAULTS.mixed_yaml,
                "--manual-augments",
                str(DEFAULTS.manual_augments),
                "--clean",
            ],
            [
                "scripts/train_yolo.py",
                "--data",
                DEFAULTS.train_data,
                "--model",
                DEFAULTS.model,
                "--epochs",
                str(DEFAULTS.epochs),
                "--imgsz",
                str(DEFAULTS.imgsz),
                "--batch",
                str(DEFAULTS.batch),
            ],
        ]
        for command in commands:
            code = self.run_command(command)
            if code != 0:
                self.console.print(f"[red]stopped: command exited with {code}[/red]")
                return code
        return 0

    def run(self) -> int:
        while True:
            choice = self.menu()
            if choice == "0":
                return 0
            actions = {
                "1": self.check_cuda,
                "2": self.generate_dataset,
                "3": self.capture_frames_gui,
                "4": self.open_segmentation_labeler,
                "5": self.merge_datasets,
                "6": self.train_yolo,
                "7": self.infer,
                "8": self.export_k230,
                "9": self.convert_k230,
                "10": self.full_pipeline,
                "11": self.show_defaults,
            }
            result = actions[choice]()
            if isinstance(result, int) and result != 0:
                self.console.print(f"[red]action exited with {result}[/red]")
            self.console.print("\n[dim]Press any key to return to the menu...[/dim]")
            if sys.stdin.isatty():
                read_key()
            else:
                input()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rich TUI for JLC YOLO data generation, labeling, merging, training, and inference.")
    parser.add_argument("--dry-run", action="store_true", help="print commands without executing them")
    parser.add_argument("--show-defaults", action="store_true", help="print defaults and exit")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    app = App(dry_run=args.dry_run)
    if args.show_defaults:
        app.show_header()
        app.show_defaults()
        return 0
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
