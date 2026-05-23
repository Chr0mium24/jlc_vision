from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, FloatPrompt, IntPrompt, Prompt
from rich.table import Table

from target_vision.cli import PAPER_MODES


PROJECT_DIR = Path(__file__).resolve().parents[1]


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
    labeler_min_box_size: int = 12
    mixed_out: str = "mixed_dataset"
    mixed_yaml: str = "mixed_dataset.yaml"
    manual_augments: int = 3
    max_perspective: float = 0.055
    merge_jpeg_quality: int = 95
    merge_seed: int = 20260523
    model: str = "yolo11n.pt"
    train_data: str = "mixed_dataset.yaml"
    epochs: int = 120
    imgsz: int = 640
    batch: int = 32
    workers: int = 8
    train_project: str = "runs/jlc_shape_yolo"
    train_name: str = "train"
    weights: str = "runs/jlc_shape_yolo/train/weights/best.pt"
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
                "Defaults are tuned for synthetic borderless targets, bordered text negatives, manual data augmentation, and mixed training.",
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
        table = Table(title="Menu")
        table.add_column("Key", style="cyan", no_wrap=True)
        table.add_column("Action")
        table.add_row("1", "Check CUDA")
        table.add_row("2", "Generate synthetic dataset")
        table.add_row("3", "Camera label GUI")
        table.add_row("4", "Merge synthetic + manual datasets")
        table.add_row("5", "Train YOLO")
        table.add_row("6", "Run inference")
        table.add_row("7", "Export K230 conversion package")
        table.add_row("8", "Run K230 .kmodel conversion script")
        table.add_row("9", "Full pipeline: generate -> merge -> train")
        table.add_row("10", "Show defaults")
        table.add_row("0", "Quit")
        self.console.print(table)
        return Prompt.ask("Select", choices=[str(i) for i in range(0, 11)], default="10")

    def check_cuda(self) -> int:
        return self.run_command(["scripts/check_cuda.py"])

    def generate_dataset(self) -> int:
        count = IntPrompt.ask("train count", default=DEFAULTS.synthetic_count)
        val_count = IntPrompt.ask("val count", default=DEFAULTS.val_count)
        negative_ratio = FloatPrompt.ask("negative ratio", default=DEFAULTS.negative_ratio)
        bordered_ratio = FloatPrompt.ask("bordered text negative ratio", default=DEFAULTS.bordered_text_negative_ratio)
        out = Prompt.ask("output dataset", default=DEFAULTS.synthetic_out)
        background_dir = Prompt.ask("background dir, blank to skip", default=DEFAULTS.background_dir)
        width = IntPrompt.ask("canvas width", default=DEFAULTS.synthetic_width)
        height = IntPrompt.ask("canvas height", default=DEFAULTS.synthetic_height)
        dpi = IntPrompt.ask("target DPI", default=DEFAULTS.synthetic_dpi)
        border_mm = FloatPrompt.ask("optional target border mm", default=DEFAULTS.synthetic_border_mm)
        seed = IntPrompt.ask("random seed", default=DEFAULTS.synthetic_seed)
        jpeg_quality = IntPrompt.ask("JPEG quality", default=DEFAULTS.synthetic_jpeg_quality)
        clean = Confirm.ask("clean output first", default=True)

        args = [
            "scripts/generate_dataset.py",
            "--out",
            out,
            "--count",
            str(count),
            "--val-count",
            str(val_count),
            "--width",
            str(width),
            "--height",
            str(height),
            "--dpi",
            str(dpi),
            "--border-mm",
            str(border_mm),
            "--seed",
            str(seed),
            "--jpeg-quality",
            str(jpeg_quality),
            "--negative-ratio",
            str(negative_ratio),
            "--bordered-text-negative-ratio",
            str(bordered_ratio),
        ]
        if background_dir:
            args.extend(["--background-dir", background_dir])
        if clean:
            args.append("--clean")
        return self.run_command(args)

    def camera_label_gui(self) -> int:
        camera_index = IntPrompt.ask("camera index", default=DEFAULTS.camera_index)
        out = Prompt.ask("manual dataset output", default=DEFAULTS.manual_out)
        split = Prompt.ask("split", choices=["train", "val"], default=DEFAULTS.manual_split)
        data_name = Prompt.ask("dataset yaml name", default=DEFAULTS.manual_data_name)
        width = Prompt.ask("camera width, blank to keep default", default="")
        height = Prompt.ask("camera height, blank to keep default", default="")
        max_fps = FloatPrompt.ask("GUI max FPS", default=DEFAULTS.labeler_max_fps)
        camera_fps = FloatPrompt.ask("camera FPS request", default=DEFAULTS.labeler_camera_fps)
        drop_stale = IntPrompt.ask("drop stale frames", default=DEFAULTS.labeler_drop_stale_frames)
        wait_ms = IntPrompt.ask("OpenCV wait ms", default=1)
        debounce_ms = IntPrompt.ask("freeze toggle debounce ms", default=DEFAULTS.labeler_toggle_debounce_ms)
        jpeg_quality = IntPrompt.ask("JPEG quality", default=DEFAULTS.labeler_jpeg_quality)
        min_box_size = IntPrompt.ask("min box size", default=DEFAULTS.labeler_min_box_size)
        window_name = Prompt.ask("window name", default="JLC YOLO Labeler")
        mirror = Confirm.ask("mirror camera", default=False)

        args = [
            "scripts/camera_label_gui.py",
            "--camera-index",
            str(camera_index),
            "--out",
            out,
            "--split",
            split,
            "--data-name",
            data_name,
            "--max-fps",
            str(max_fps),
            "--camera-fps",
            str(camera_fps),
            "--drop-stale-frames",
            str(drop_stale),
            "--wait-ms",
            str(wait_ms),
            "--toggle-debounce-ms",
            str(debounce_ms),
            "--jpeg-quality",
            str(jpeg_quality),
            "--min-box-size",
            str(min_box_size),
            "--window-name",
            window_name,
        ]
        if width:
            args.extend(["--width", width])
        if height:
            args.extend(["--height", height])
        if mirror:
            args.append("--mirror")
        return self.run_command(args)

    def merge_datasets(self) -> int:
        synthetic = Prompt.ask("synthetic dataset", default=DEFAULTS.synthetic_out)
        manual = Prompt.ask("manual dataset", default=DEFAULTS.manual_out)
        out = Prompt.ask("mixed output", default=DEFAULTS.mixed_out)
        data = Prompt.ask("mixed dataset yaml", default=DEFAULTS.mixed_yaml)
        augments = IntPrompt.ask("manual augments per image", default=DEFAULTS.manual_augments)
        max_perspective = FloatPrompt.ask("max perspective", default=DEFAULTS.max_perspective)
        jpeg_quality = IntPrompt.ask("JPEG quality", default=DEFAULTS.merge_jpeg_quality)
        seed = IntPrompt.ask("random seed", default=DEFAULTS.merge_seed)
        augment_negatives = Confirm.ask("augment negative manual samples", default=False)
        clean = Confirm.ask("clean output first", default=True)

        args = [
            "scripts/merge_datasets.py",
            "--synthetic",
            synthetic,
            "--manual",
            manual,
            "--out",
            out,
            "--data",
            data,
            "--manual-augments",
            str(augments),
            "--max-perspective",
            str(max_perspective),
            "--jpeg-quality",
            str(jpeg_quality),
            "--seed",
            str(seed),
        ]
        if augment_negatives:
            args.append("--augment-negatives")
        if clean:
            args.append("--clean")
        return self.run_command(args)

    def train_yolo(self) -> int:
        data = Prompt.ask("dataset yaml", default=DEFAULTS.train_data)
        model = Prompt.ask("model", default=DEFAULTS.model)
        epochs = IntPrompt.ask("epochs", default=DEFAULTS.epochs)
        imgsz = IntPrompt.ask("image size", default=DEFAULTS.imgsz)
        batch = IntPrompt.ask("batch", default=DEFAULTS.batch)
        workers = IntPrompt.ask("workers", default=DEFAULTS.workers)
        project = Prompt.ask("project", default=DEFAULTS.train_project)
        name = Prompt.ask("run name", default=DEFAULTS.train_name)
        allow_cpu = Confirm.ask("allow CPU if CUDA is unavailable", default=False)

        args = [
            "scripts/train_yolo.py",
            "--data",
            data,
            "--model",
            model,
            "--epochs",
            str(epochs),
            "--imgsz",
            str(imgsz),
            "--batch",
            str(batch),
            "--workers",
            str(workers),
            "--project",
            project,
            "--name",
            name,
        ]
        if allow_cpu:
            args.append("--allow-cpu")
        return self.run_command(args)

    def infer(self) -> int:
        weights = Prompt.ask("weights", default=DEFAULTS.weights)
        source = Prompt.ask("source image/video/dir/camera", default=DEFAULTS.infer_source)
        imgsz = IntPrompt.ask("image size", default=DEFAULTS.imgsz)
        conf = FloatPrompt.ask("confidence", default=DEFAULTS.infer_conf)
        show = Confirm.ask("show window", default=True)
        save = Confirm.ask("save output", default=False)
        save_path = Prompt.ask("save path, blank for default", default="")
        hybrid = Confirm.ask("hybrid YOLO + contour refinement", default=True)
        paper_mode = Prompt.ask("paper mode", choices=list(PAPER_MODES), default=DEFAULTS.infer_paper_mode)
        box_padding = FloatPrompt.ask("YOLO box padding", default=DEFAULTS.infer_box_padding)
        draw_lower_copy = Confirm.ask("draw lower copied shape", default=True)
        expand_lower_canvas = Confirm.ask("expand lower canvas", default=True)
        lower_gap_ratio = FloatPrompt.ask("lower gap ratio", default=DEFAULTS.infer_lower_gap_ratio)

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
            "--paper-mode",
            paper_mode,
            "--box-padding",
            str(box_padding),
            "--lower-gap-ratio",
            str(lower_gap_ratio),
        ]
        args.append("--show" if show else "--no-show")
        args.append("--save" if save else "--no-save")
        args.append("--hybrid" if hybrid else "--no-hybrid")
        args.append("--draw-lower-copy" if draw_lower_copy else "--no-draw-lower-copy")
        args.append("--expand-lower-canvas" if expand_lower_canvas else "--no-expand-lower-canvas")
        if save_path:
            args.extend(["--save-path", save_path])
        return self.run_command(args)

    def export_k230(self) -> int:
        weights = Prompt.ask("weights", default=DEFAULTS.weights)
        out = Prompt.ask("K230 export output", default=DEFAULTS.k230_out)
        imgsz = IntPrompt.ask("K230 model input size", default=DEFAULTS.k230_imgsz)
        opset = IntPrompt.ask("ONNX opset", default=DEFAULTS.k230_opset)
        calib_source = Prompt.ask("calibration image dir, blank for mixed/dataset default", default="")
        calib_count = IntPrompt.ask("calibration image count", default=DEFAULTS.k230_calib_count)
        simplify = Confirm.ask("simplify ONNX", default=True)
        clean = Confirm.ask("clean output first", default=True)

        args = [
            "scripts/export_k230.py",
            "--weights",
            weights,
            "--out",
            out,
            "--imgsz",
            str(imgsz),
            "--opset",
            str(opset),
            "--calib-count",
            str(calib_count),
        ]
        if calib_source:
            args.extend(["--calib-source", calib_source])
        if clean:
            args.append("--clean")
        if not simplify:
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
        self.show_header()
        while True:
            choice = self.menu()
            if choice == "0":
                return 0
            actions = {
                "1": self.check_cuda,
                "2": self.generate_dataset,
                "3": self.camera_label_gui,
                "4": self.merge_datasets,
                "5": self.train_yolo,
                "6": self.infer,
                "7": self.export_k230,
                "8": self.convert_k230,
                "9": self.full_pipeline,
                "10": self.show_defaults,
            }
            result = actions[choice]()
            if isinstance(result, int) and result != 0:
                self.console.print(f"[red]action exited with {result}[/red]")
            if choice != "10":
                self.console.print()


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
