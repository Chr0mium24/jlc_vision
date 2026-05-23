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
KEY_ENTER = {"\r", "\n"}
KEY_ESCAPE = "\x1b"
ESCAPE_SEQUENCE_TIMEOUT_S = 0.12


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
    synthetic_dynamic_shapes: bool = True
    synthetic_dynamic_shape_ratio: float = 0.25
    synthetic_paper_margin_ratio: float = 0.06
    synthetic_occlusion_ratio: float = 0.35
    synthetic_far_sample_ratio: float = 0.12
    synthetic_motion_blur_ratio: float = 0.08
    synthetic_white_field_background_ratio: float = 0.22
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
    labeler_backend_host: str = "127.0.0.1"
    labeler_backend_port: int = 8766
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
    infer_source_type: str = "camera"
    infer_source: str = "0"
    infer_path: str = ""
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
            return "是" if bool(self.value) else "否"
        return str(self.value)

    def hint(self) -> str:
        if self.kind == "bool":
            return "左右/空格切换"
        if self.kind == "choice":
            return "左右切换，e 编辑"
        if self.kind in ("int", "float"):
            return f"左右 +/- {self.step:g}，e 编辑"
        return "e 编辑"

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
        char = os.read(fd, 1).decode(errors="ignore")
        if char == KEY_ESCAPE:
            suffix = ""
            while select.select([sys.stdin], [], [], ESCAPE_SEQUENCE_TIMEOUT_S)[0]:
                suffix += os.read(fd, 1).decode(errors="ignore")
                if suffix.endswith(("A", "B", "C", "D")) or len(suffix) >= 8:
                    break
            return char + suffix
        return char
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def escape_final(key: str, final: str) -> bool:
    return key.endswith(final) and (key.startswith("\x1b[") or key.startswith("\x1bO"))


def is_up(key: str) -> bool:
    return escape_final(key, "A")


def is_down(key: str) -> bool:
    return escape_final(key, "B")


def is_right(key: str) -> bool:
    return escape_final(key, "C")


def is_left(key: str) -> bool:
    return escape_final(key, "D")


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
        self.console.print(Panel.fit(" ".join(command), title="命令", border_style="cyan"))
        if self.dry_run:
            self.console.print("[yellow]演练模式：命令未执行[/yellow]")
            return 0
        return subprocess.call(command)

    def show_header(self) -> None:
        self.console.print(
            Panel(
                "[bold]JLC YOLO 训练控制台[/bold]\n"
                f"当前目录：[cyan]{PROJECT_DIR}[/cyan]\n"
                "默认参数已针对分割轮廓、合成 A4 纸张掩码、手动采集和混合训练进行调整。",
                border_style="green",
            )
        )

    def show_defaults(self) -> None:
        table = Table(title="当前默认值", show_lines=False)
        table.add_column("配置项", style="cyan")
        table.add_column("值", style="white")
        for key, value in DEFAULTS.__dict__.items():
            table.add_row(key, str(value))
        self.console.print(table)

    def menu(self) -> str:
        items = [
            ("c", "检查 CUDA"),
            ("s", "生成合成数据集"),
            ("a", "采集摄像头图片"),
            ("l", "打开 HTML 分割标注器"),
            ("m", "合并合成和手动数据集"),
            ("t", "训练 YOLO"),
            ("r", "运行推理"),
            ("e", "导出 K230 转换包"),
            ("k", "运行 K230 .kmodel 转换脚本"),
            ("f", "完整流程：生成 -> 合并 -> 训练"),
            ("d", "显示默认值"),
            ("q", "退出"),
        ]
        if not sys.stdin.isatty():
            table = Table(title="菜单")
            table.add_column("按键", style="cyan", no_wrap=True)
            table.add_column("操作")
            for key, label in items:
                table.add_row(key, label)
            self.console.print(table)
            return Prompt.ask("请选择", choices=[key for key, _ in items], default="d")

        selected = 6
        while True:
            self.console.clear()
            self.show_header()
            table = Table(title="菜单")
            table.add_column("", style="cyan", no_wrap=True)
            table.add_column("按键", style="cyan", no_wrap=True)
            table.add_column("操作")
            for index, (key, label) in enumerate(items):
                style = "reverse" if index == selected else ""
                table.add_row(">" if index == selected else "", key, label, style=style)
            self.console.print(table)
            self.console.print("[dim]方向键上下移动，字母键快速选择，Enter 确认，q 退出。[/dim]")

            raw_key = read_key()
            key = raw_key.lower()
            if is_up(raw_key):
                selected = (selected - 1) % len(items)
            elif is_down(raw_key):
                selected = (selected + 1) % len(items)
            elif raw_key in KEY_ENTER:
                return items[selected][0]
            elif raw_key == KEY_ESCAPE:
                return "q"
            elif key in {item_key for item_key, _ in items}:
                return key

    def run_form(self, title: str, fields: list[FormField]) -> dict[str, Any] | None:
        if not sys.stdin.isatty():
            return {field.key: field.value for field in fields}

        selected = 0
        while True:
            self.console.clear()
            table = Table(title=title)
            table.add_column("", style="cyan", no_wrap=True)
            table.add_column("参数", style="cyan")
            table.add_column("值", style="white")
            table.add_column("调整", style="dim")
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
                    title="参数",
                    subtitle="上下选择 | 左右调整 | e 编辑 | 空格切换 | Enter 运行 | q 取消",
                    border_style="cyan",
                )
            )

            key = read_key()
            if is_up(key):
                selected = (selected - 1) % len(fields)
            elif is_down(key):
                selected = (selected + 1) % len(fields)
            elif is_left(key):
                fields[selected].adjust(-1)
            elif is_right(key):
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
            "生成合成分割数据集",
            [
                FormField("count", "训练集数量", DEFAULTS.synthetic_count, "int", step=100, min_value=1),
                FormField("val_count", "验证集数量", DEFAULTS.val_count, "int", step=50, min_value=1),
                FormField("negative_ratio", "负样本比例", DEFAULTS.negative_ratio, "float", step=0.05, min_value=0.0, max_value=1.0),
                FormField(
                    "bordered_ratio",
                    "仅纸张负样本比例",
                    DEFAULTS.bordered_text_negative_ratio,
                    "float",
                    step=0.05,
                    min_value=0.0,
                    max_value=1.0,
                ),
                FormField("out", "输出数据集目录", DEFAULTS.synthetic_out),
                FormField("background_dir", "背景图目录", DEFAULTS.background_dir),
                FormField("width", "画布宽度", DEFAULTS.synthetic_width, "int", step=32, min_value=128),
                FormField("height", "画布高度", DEFAULTS.synthetic_height, "int", step=32, min_value=128),
                FormField("dpi", "目标 DPI", DEFAULTS.synthetic_dpi, "int", step=10, min_value=72),
                FormField("border_mm", "目标边框毫米", DEFAULTS.synthetic_border_mm, "float", step=0.5, min_value=0.0),
                FormField("dynamic_shapes", "图形随机尺寸/旋转", DEFAULTS.synthetic_dynamic_shapes, "bool"),
                FormField(
                    "dynamic_shape_ratio",
                    "随机图形变体比例",
                    DEFAULTS.synthetic_dynamic_shape_ratio,
                    "float",
                    step=0.05,
                    min_value=0.0,
                    max_value=1.0,
                ),
                FormField(
                    "paper_margin_ratio",
                    "A4 安全边距比例",
                    DEFAULTS.synthetic_paper_margin_ratio,
                    "float",
                    step=0.01,
                    min_value=0.0,
                    max_value=0.25,
                ),
                FormField(
                    "occlusion_ratio",
                    "部分遮挡比例",
                    DEFAULTS.synthetic_occlusion_ratio,
                    "float",
                    step=0.05,
                    min_value=0.0,
                    max_value=1.0,
                ),
                FormField(
                    "far_sample_ratio",
                    "远距离小纸张比例（8%-22%）",
                    DEFAULTS.synthetic_far_sample_ratio,
                    "float",
                    step=0.02,
                    min_value=0.0,
                    max_value=1.0,
                ),
                FormField(
                    "motion_blur_ratio",
                    "较强动态模糊比例",
                    DEFAULTS.synthetic_motion_blur_ratio,
                    "float",
                    step=0.02,
                    min_value=0.0,
                    max_value=1.0,
                ),
                FormField(
                    "white_field_background_ratio",
                    "白色场地背景比例",
                    DEFAULTS.synthetic_white_field_background_ratio,
                    "float",
                    step=0.05,
                    min_value=0.0,
                    max_value=1.0,
                ),
                FormField("seed", "随机种子", DEFAULTS.synthetic_seed, "int", step=1, min_value=0),
                FormField("jpeg_quality", "JPEG 质量", DEFAULTS.synthetic_jpeg_quality, "int", step=1, min_value=1, max_value=100),
                FormField("clean", "先清理输出目录", True, "bool"),
            ],
        )
        if values is None:
            return 0

        args = [
            "scripts/generate_dataset.py",
            "--out",
            str(values["out"]),
            "--data",
            f"{values['out']}.yaml",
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
            "--dynamic-shapes" if bool(values["dynamic_shapes"]) else "--no-dynamic-shapes",
            "--dynamic-shape-ratio",
            str(values["dynamic_shape_ratio"]),
            "--paper-margin-ratio",
            str(values["paper_margin_ratio"]),
            "--occlusion-ratio",
            str(values["occlusion_ratio"]),
            "--far-sample-ratio",
            str(values["far_sample_ratio"]),
            "--motion-blur-ratio",
            str(values["motion_blur_ratio"]),
            "--white-field-background-ratio",
            str(values["white_field_background_ratio"]),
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
            "采集摄像头图片",
            [
                FormField("camera_index", "摄像头编号", DEFAULTS.camera_index, "int", step=1, min_value=0),
                FormField("out", "手动数据集输出目录", DEFAULTS.manual_out),
                FormField("split", "数据划分", DEFAULTS.manual_split, "choice", choices=("train", "val")),
                FormField("data_name", "数据集 YAML 名称", DEFAULTS.manual_data_name),
                FormField("width", "摄像头宽度", ""),
                FormField("height", "摄像头高度", ""),
                FormField("max_fps", "界面最大 FPS", DEFAULTS.labeler_max_fps, "float", step=1.0, min_value=1.0),
                FormField("camera_fps", "请求摄像头 FPS", DEFAULTS.labeler_camera_fps, "float", step=1.0, min_value=1.0),
                FormField("drop_stale", "丢弃过期帧数", DEFAULTS.labeler_drop_stale_frames, "int", step=1, min_value=1),
                FormField("wait_ms", "OpenCV 等待毫秒", 1, "int", step=1, min_value=1),
                FormField("debounce_ms", "冻结防抖毫秒", DEFAULTS.labeler_toggle_debounce_ms, "int", step=10, min_value=0),
                FormField("jpeg_quality", "JPEG 质量", DEFAULTS.labeler_jpeg_quality, "int", step=1, min_value=1, max_value=100),
                FormField("window_name", "窗口名称", "JLC 图片采集"),
                FormField("mirror", "镜像摄像头", False, "bool"),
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
        values = self.run_form(
            "打开 HTML 分割标注器",
            [
                FormField("mode", "数据来源", "fastapi", "choice", choices=("fastapi", "file-api")),
                FormField("dataset", "FastAPI 数据集目录", DEFAULTS.manual_out),
                FormField("host", "FastAPI Host", DEFAULTS.labeler_backend_host),
                FormField("port", "FastAPI Port", DEFAULTS.labeler_backend_port, "int", step=1, min_value=1),
                FormField("data_name", "数据集 YAML 名称", DEFAULTS.manual_data_name),
            ],
        )
        if values is None:
            return 0

        if values["mode"] == "fastapi":
            command = [
                "uv",
                "run",
                "scripts/labeler_server.py",
                "--dataset",
                str(values["dataset"]),
                "--host",
                str(values["host"]),
                "--port",
                str(values["port"]),
                "--data-name",
                str(values["data_name"]),
                "--open",
            ]
            self.console.print(Panel.fit(" ".join(command), title="命令", border_style="cyan"))
            if self.dry_run:
                self.console.print("[yellow]演练模式：命令未执行[/yellow]")
                return 0
            return subprocess.call(command)

        path = PROJECT_DIR / "segmentation_labeler.html"
        command = ["open", str(path)] if sys.platform == "darwin" else ["xdg-open", str(path)]
        self.console.print(Panel.fit(" ".join(command), title="命令", border_style="cyan"))
        if self.dry_run:
            self.console.print("[yellow]演练模式：命令未执行[/yellow]")
            return 0
        return subprocess.call(command)

    def merge_datasets(self) -> int:
        values = self.run_form(
            "合并分割数据集",
            [
                FormField("synthetic", "合成数据集目录", DEFAULTS.synthetic_out),
                FormField("manual", "手动数据集目录", DEFAULTS.manual_out),
                FormField("out", "混合输出目录", DEFAULTS.mixed_out),
                FormField("data", "混合数据集 YAML", DEFAULTS.mixed_yaml),
                FormField("augments", "每张手动图增强次数", DEFAULTS.manual_augments, "int", step=1, min_value=0),
                FormField("max_perspective", "最大透视变换", DEFAULTS.max_perspective, "float", step=0.005, min_value=0.0),
                FormField("jpeg_quality", "JPEG 质量", DEFAULTS.merge_jpeg_quality, "int", step=1, min_value=1, max_value=100),
                FormField("seed", "随机种子", DEFAULTS.merge_seed, "int", step=1, min_value=0),
                FormField("augment_negatives", "增强负样本", False, "bool"),
                FormField("clean", "先清理输出目录", True, "bool"),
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
            "训练 YOLO 分割模型",
            [
                FormField("data", "数据集 YAML", DEFAULTS.train_data),
                FormField("model", "模型", DEFAULTS.model),
                FormField("epochs", "训练轮数", DEFAULTS.epochs, "int", step=10, min_value=1),
                FormField("imgsz", "图片尺寸", DEFAULTS.imgsz, "int", step=32, min_value=64),
                FormField("batch", "批大小", DEFAULTS.batch, "int", step=1, min_value=1),
                FormField("workers", "数据加载线程数", DEFAULTS.workers, "int", step=1, min_value=0),
                FormField("project", "项目目录", DEFAULTS.train_project),
                FormField("name", "运行名称", DEFAULTS.train_name),
                FormField("allow_cpu", "允许回退到 CPU", False, "bool"),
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
            "运行推理",
            [
                FormField("weights", "权重文件", DEFAULTS.weights),
                FormField("source_type", "输入类型", DEFAULTS.infer_source_type, "choice", choices=("camera", "path")),
                FormField("camera_index", "摄像头编号", int(DEFAULTS.infer_source), "int", step=1, min_value=0),
                FormField("source_path", "图片/视频/目录路径", DEFAULTS.infer_path),
                FormField("imgsz", "图片尺寸", DEFAULTS.imgsz, "int", step=32, min_value=64),
                FormField("conf", "置信度阈值", DEFAULTS.infer_conf, "float", step=0.05, min_value=0.01, max_value=0.99),
                FormField("show", "显示窗口", True, "bool"),
                FormField("save", "保存输出", False, "bool"),
                FormField("save_path", "保存路径，留空使用默认", ""),
                FormField("hybrid", "target-vision 混合模式", True, "bool"),
                FormField("paper_mode", "纸张模式（混合）", DEFAULTS.infer_paper_mode, "choice", choices=tuple(PAPER_MODES)),
                FormField("draw_lower_copy", "绘制下方副本（混合）", True, "bool"),
                FormField("expand_lower_canvas", "扩展下方画布（混合）", False, "bool"),
                FormField(
                    "lower_gap_ratio",
                    "下方间距比例（混合）",
                    DEFAULTS.infer_lower_gap_ratio,
                    "float",
                    step=0.05,
                    min_value=0.0,
                ),
            ],
        )
        if values is None:
            return 0

        source = str(values["camera_index"]) if values["source_type"] == "camera" else str(values["source_path"])
        weights = str(values["weights"])
        imgsz = int(values["imgsz"])
        conf = float(values["conf"])
        save_path = str(values["save_path"])
        if not source:
            self.console.print("[red]请输入图片/视频/目录路径，或把输入类型切换为 camera。[/red]")
            return 2

        if bool(values["hybrid"]):
            cam_index = camera_index(source)
            if cam_index is not None:
                if bool(values["save"]):
                    self.console.print("[yellow]target-vision 摄像头模式会显示实时画面；这里不支持保存视频。[/yellow]")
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

            self.console.print("[yellow]target-vision 混合模式仅支持摄像头或单张图片；将回退到纯 YOLO infer.py。[/yellow]")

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
            "导出 K230 转换包",
            [
                FormField("weights", "权重文件", DEFAULTS.weights),
                FormField("out", "K230 导出目录", DEFAULTS.k230_out),
                FormField("imgsz", "K230 输入尺寸", DEFAULTS.k230_imgsz, "int", step=32, min_value=32),
                FormField("opset", "ONNX 算子集版本", DEFAULTS.k230_opset, "int", step=1, min_value=9),
                FormField("task", "K230 任务类型", "segment", "choice", choices=("segment", "detect")),
                FormField("calib_source", "校准图片目录", ""),
                FormField("calib_count", "校准图片数量", DEFAULTS.k230_calib_count, "int", step=10, min_value=1),
                FormField("simplify", "简化 ONNX", True, "bool"),
                FormField("clean", "先清理输出目录", True, "bool"),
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
            "--task",
            str(values["task"]),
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
        convert_dir = Prompt.ask("K230 导出目录", default=DEFAULTS.k230_convert_dir)
        script = Path(convert_dir) / "to_kmodel.sh"
        if not script.exists() and not self.dry_run:
            self.console.print(f"[red]缺少转换脚本：{script}[/red]")
            return 2
        command = ["bash", str(script)]
        self.console.print(Panel.fit(" ".join(command), title="命令", border_style="cyan"))
        if self.dry_run:
            self.console.print("[yellow]演练模式：命令未执行[/yellow]")
            return 0
        return subprocess.call(command)

    def full_pipeline(self) -> int:
        self.console.print("[bold yellow]完整流程将使用默认参数：[/bold yellow]")
        self.show_defaults()
        if not Confirm.ask("生成合成数据集、合并手动数据，然后开始训练", default=True):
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
                "--dynamic-shapes" if DEFAULTS.synthetic_dynamic_shapes else "--no-dynamic-shapes",
                "--dynamic-shape-ratio",
                str(DEFAULTS.synthetic_dynamic_shape_ratio),
                "--paper-margin-ratio",
                str(DEFAULTS.synthetic_paper_margin_ratio),
                "--occlusion-ratio",
                str(DEFAULTS.synthetic_occlusion_ratio),
                "--far-sample-ratio",
                str(DEFAULTS.synthetic_far_sample_ratio),
                "--motion-blur-ratio",
                str(DEFAULTS.synthetic_motion_blur_ratio),
                "--white-field-background-ratio",
                str(DEFAULTS.synthetic_white_field_background_ratio),
                "--out",
                DEFAULTS.synthetic_out,
                "--data",
                "dataset.yaml",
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
                self.console.print(f"[red]已停止：命令退出码为 {code}[/red]")
                return code
        return 0

    def run(self) -> int:
        while True:
            choice = self.menu()
            if choice == "q":
                return 0
            actions = {
                "c": self.check_cuda,
                "s": self.generate_dataset,
                "a": self.capture_frames_gui,
                "l": self.open_segmentation_labeler,
                "m": self.merge_datasets,
                "t": self.train_yolo,
                "r": self.infer,
                "e": self.export_k230,
                "k": self.convert_k230,
                "f": self.full_pipeline,
                "d": self.show_defaults,
            }
            result = actions[choice]()
            if isinstance(result, int) and result != 0:
                self.console.print(f"[red]操作退出码为 {result}[/red]")
            self.console.print("\n[dim]按任意键返回菜单...[/dim]")
            if sys.stdin.isatty():
                read_key()
            else:
                input()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="用于 JLC YOLO 数据生成、标注、合并、训练和推理的 Rich 控制台。")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不实际执行")
    parser.add_argument("--show-defaults", action="store_true", help="打印默认值后退出")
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
