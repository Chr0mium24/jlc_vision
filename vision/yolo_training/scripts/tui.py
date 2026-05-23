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


PROJECT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Defaults:
    synthetic_count: int = 5000
    val_count: int = 1000
    negative_ratio: float = 0.2
    bordered_text_negative_ratio: float = 0.5
    synthetic_out: str = "dataset"
    background_dir: str = ""
    manual_out: str = "manual_dataset"
    manual_split: str = "train"
    camera_index: int = 0
    labeler_max_fps: float = 10.0
    labeler_camera_fps: float = 10.0
    mixed_out: str = "mixed_dataset"
    mixed_yaml: str = "mixed_dataset.yaml"
    manual_augments: int = 3
    model: str = "yolo11n.pt"
    train_data: str = "mixed_dataset.yaml"
    epochs: int = 120
    imgsz: int = 640
    batch: int = 32
    weights: str = "runs/jlc_shape_yolo/train/weights/best.pt"
    infer_source: str = "0"
    k230_out: str = "k230_export"
    k230_imgsz: int = 320
    k230_calib_count: int = 200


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
        table.add_row("8", "Full pipeline: generate -> merge -> train")
        table.add_row("9", "Show defaults")
        table.add_row("0", "Quit")
        self.console.print(table)
        return Prompt.ask("Select", choices=[str(i) for i in range(0, 10)], default="9")

    def check_cuda(self) -> int:
        return self.run_command(["scripts/check_cuda.py"])

    def generate_dataset(self) -> int:
        count = IntPrompt.ask("train count", default=DEFAULTS.synthetic_count)
        val_count = IntPrompt.ask("val count", default=DEFAULTS.val_count)
        negative_ratio = FloatPrompt.ask("negative ratio", default=DEFAULTS.negative_ratio)
        bordered_ratio = FloatPrompt.ask("bordered text negative ratio", default=DEFAULTS.bordered_text_negative_ratio)
        out = Prompt.ask("output dataset", default=DEFAULTS.synthetic_out)
        background_dir = Prompt.ask("background dir, blank to skip", default=DEFAULTS.background_dir)
        clean = Confirm.ask("clean output first", default=True)

        args = [
            "scripts/generate_dataset.py",
            "--count",
            str(count),
            "--val-count",
            str(val_count),
            "--negative-ratio",
            str(negative_ratio),
            "--bordered-text-negative-ratio",
            str(bordered_ratio),
            "--out",
            out,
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
        max_fps = FloatPrompt.ask("GUI max FPS", default=DEFAULTS.labeler_max_fps)
        camera_fps = FloatPrompt.ask("camera FPS request", default=DEFAULTS.labeler_camera_fps)
        mirror = Confirm.ask("mirror camera", default=False)

        args = [
            "scripts/camera_label_gui.py",
            "--camera-index",
            str(camera_index),
            "--out",
            out,
            "--split",
            split,
            "--max-fps",
            str(max_fps),
            "--camera-fps",
            str(camera_fps),
        ]
        if mirror:
            args.append("--mirror")
        return self.run_command(args)

    def merge_datasets(self) -> int:
        synthetic = Prompt.ask("synthetic dataset", default=DEFAULTS.synthetic_out)
        manual = Prompt.ask("manual dataset", default=DEFAULTS.manual_out)
        out = Prompt.ask("mixed output", default=DEFAULTS.mixed_out)
        data = Prompt.ask("mixed dataset yaml", default=DEFAULTS.mixed_yaml)
        augments = IntPrompt.ask("manual augments per image", default=DEFAULTS.manual_augments)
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
        ]
        if allow_cpu:
            args.append("--allow-cpu")
        return self.run_command(args)

    def infer(self) -> int:
        weights = Prompt.ask("weights", default=DEFAULTS.weights)
        source = Prompt.ask("source image/video/dir/camera", default=DEFAULTS.infer_source)
        conf = FloatPrompt.ask("confidence", default=0.35)
        return self.run_command(["scripts/infer.py", "--weights", weights, "--source", source, "--conf", str(conf)])

    def export_k230(self) -> int:
        weights = Prompt.ask("weights", default=DEFAULTS.weights)
        out = Prompt.ask("K230 export output", default=DEFAULTS.k230_out)
        imgsz = IntPrompt.ask("K230 model input size", default=DEFAULTS.k230_imgsz)
        calib_source = Prompt.ask("calibration image dir, blank for mixed/dataset default", default="")
        calib_count = IntPrompt.ask("calibration image count", default=DEFAULTS.k230_calib_count)
        clean = Confirm.ask("clean output first", default=True)

        args = [
            "scripts/export_k230.py",
            "--weights",
            weights,
            "--out",
            out,
            "--imgsz",
            str(imgsz),
            "--calib-count",
            str(calib_count),
        ]
        if calib_source:
            args.extend(["--calib-source", calib_source])
        if clean:
            args.append("--clean")
        return self.run_command(args)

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
                "8": self.full_pipeline,
                "9": self.show_defaults,
            }
            result = actions[choice]()
            if isinstance(result, int) and result != 0:
                self.console.print(f"[red]action exited with {result}[/red]")
            if choice != "9":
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
