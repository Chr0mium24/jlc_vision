from __future__ import annotations

import argparse
import os
import select
import shlex
import subprocess
import sys
import termios
import tty
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import FloatPrompt, IntPrompt, Prompt
from rich.table import Table


HOST_DIR = Path(__file__).resolve().parent
REPO_DIR = HOST_DIR.parents[1]
CLI_PATH = HOST_DIR / "gimbal_uart_cli.py"
KEY_ENTER = {"\r", "\n"}
KEY_ESCAPE = "\x1b"
ESCAPE_SEQUENCE_TIMEOUT_S = 0.12


@dataclass(frozen=True)
class Defaults:
    k230_port: str = ""
    repl_baudrate: int = 115200
    timeout: float = 60.0
    tx_pin: int = 32
    rx_pin: int = 33
    uart_port: str = "UART3"
    tx_function: str = "UART3_TXD"
    rx_function: str = "UART3_RXD"
    ti_baudrate: int = 115200
    local_kmodel: str = "../best.kmodel"
    board_kmodel: str = "/sdcard/best_320.kmodel"
    upload_chunk_size: int = 16384
    kpu_task_type: str = "segment"
    kpu_width: int = 640
    kpu_height: int = 360
    kpu_model_width: int = 320
    kpu_model_height: int = 320
    coord_width: int = 640
    coord_height: int = 480
    kpu_hz: float = 12.0
    kpu_conf: float = 0.2
    kpu_nms: float = 0.45
    kpu_mask_thresh: float = 0.5
    kpu_max_boxes: int = 10
    outline_points: int = 72
    calib_mode: str = "none"
    calib_src_points: str = "0,0;640,0;640,480;0,480"
    calib_dst_points: str = "0,0;640,0;640,480;0,480"
    display_mode: str = "lcd"
    draw_on_board: bool = False
    debug: bool = True
    red_hz: float = 5.0
    vision_width: int = 320
    vision_height: int = 240
    draw_duration: float = 20.0
    draw_cycles: int = 1
    snapshot_output: str = "generated/vision_debug.png"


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
        if self.value == "" and self.key == "port":
            return "自动检测"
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
            self.value = int(self._clamp(int(self.value) + int(self.step) * direction))
            return
        if self.kind == "float":
            self.value = round(float(self._clamp(float(self.value) + self.step * direction)), 6)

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


class App:
    def __init__(self, dry_run: bool = False) -> None:
        self.console = Console()
        self.dry_run = dry_run
        os.chdir(HOST_DIR)

    def show_header(self) -> None:
        self.console.print(
            Panel(
                "[bold]JLC K230 云台控制台[/bold]\n"
                f"Host 目录：[cyan]{HOST_DIR}[/cyan]\n"
                "用于连接 K230、上传模型、启动 KPU 推理、红色追踪、轮廓描边和 UART 测试。",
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

    def run_cli(self, args: list[str]) -> int:
        command = [sys.executable, str(CLI_PATH), *args]
        self.console.print(Panel.fit(shlex.join(command), title="命令", border_style="cyan"))
        if self.dry_run:
            self.console.print("[yellow]演练模式：命令未执行[/yellow]")
            return 0
        try:
            return subprocess.call(command)
        except KeyboardInterrupt:
            self.console.print("\n[yellow]已中断当前操作[/yellow]")
            return 130

    def menu(self) -> str:
        items = [
            ("l", "列出串口设备"),
            ("e", "检查 K230 环境"),
            ("u", "上传 KPU 模型"),
            ("g", "KPU 图形检测 GUI"),
            ("c", "KPU 持续瞄准中心"),
            ("o", "KPU 沿轮廓描边"),
            ("r", "红色目标追踪"),
            ("v", "传统视觉瞄准/描边"),
            ("s", "抓一张调试图"),
            ("p", "发送测试点/扫点"),
            ("x", "执行 K230 代码"),
            ("d", "显示默认值"),
            ("q", "退出"),
        ]
        keys = {key for key, _ in items}
        if not sys.stdin.isatty():
            table = Table(title="菜单")
            table.add_column("按键", style="cyan", no_wrap=True)
            table.add_column("操作")
            for key, label in items:
                table.add_row(key, label)
            self.console.print(table)
            return Prompt.ask("请选择", choices=[key for key, _ in items], default="d")

        selected = 4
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
            elif key in keys:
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

    def add_repl_args(self, args: list[str], values: dict[str, Any]) -> None:
        port = str(values.get("port", "")).strip()
        if port:
            args.extend(["--port", port])
        args.extend(["--baudrate", str(values.get("baudrate", DEFAULTS.repl_baudrate))])
        args.extend(["--timeout", str(values.get("timeout", DEFAULTS.timeout))])

    def add_uart_args(self, args: list[str], values: dict[str, Any]) -> None:
        args.extend(["--tx-pin", str(values["tx_pin"])])
        args.extend(["--rx-pin", str(values["rx_pin"])])
        args.extend(["--uart-port", str(values["uart_port"])])
        args.extend(["--tx-function", str(values["tx_function"])])
        args.extend(["--rx-function", str(values["rx_function"])])
        args.extend(["--ti-baudrate", str(values["ti_baudrate"])])

    def repl_fields(self, timeout: float | None = None) -> list[FormField]:
        return [
            FormField("port", "K230 USB 串口", DEFAULTS.k230_port),
            FormField("baudrate", "REPL 波特率", DEFAULTS.repl_baudrate, "int", step=9600, min_value=1),
            FormField("timeout", "超时秒数", DEFAULTS.timeout if timeout is None else timeout, "float", step=5.0, min_value=1.0),
        ]

    def uart_fields(self) -> list[FormField]:
        return [
            FormField("tx_pin", "K230 TX 引脚", DEFAULTS.tx_pin, "int", step=1, min_value=0),
            FormField("rx_pin", "K230 RX 引脚", DEFAULTS.rx_pin, "int", step=1, min_value=0),
            FormField("uart_port", "K230 UART", DEFAULTS.uart_port),
            FormField("tx_function", "FPIOA TX 功能", DEFAULTS.tx_function),
            FormField("rx_function", "FPIOA RX 功能", DEFAULTS.rx_function),
            FormField("ti_baudrate", "TI UART 波特率", DEFAULTS.ti_baudrate, "int", step=9600, min_value=1),
        ]

    def kpu_fields(self, title: str, aim_mode: str | None = None) -> dict[str, Any] | None:
        fields = [
            *self.repl_fields(timeout=24 * 60 * 60 if title.endswith("持续运行") else DEFAULTS.timeout),
            *self.uart_fields(),
            FormField("kmodel", "板端 kmodel 路径", DEFAULTS.board_kmodel),
            FormField("task_type", "任务类型", DEFAULTS.kpu_task_type, "choice", choices=("segment", "detect")),
            FormField("duration", "运行秒数（0 持续）", 0.0, "float", step=1.0, min_value=0.0),
            FormField("hz", "发送频率 Hz", DEFAULTS.kpu_hz, "float", step=1.0, min_value=1.0),
            FormField("conf", "置信度阈值", DEFAULTS.kpu_conf, "float", step=0.05, min_value=0.0, max_value=1.0),
            FormField("width", "摄像头宽", DEFAULTS.kpu_width, "int", step=32, min_value=64),
            FormField("height", "摄像头高", DEFAULTS.kpu_height, "int", step=32, min_value=64),
            FormField("model_width", "模型输入宽", DEFAULTS.kpu_model_width, "int", step=32, min_value=32),
            FormField("model_height", "模型输入高", DEFAULTS.kpu_model_height, "int", step=32, min_value=32),
            FormField("coord_width", "发送坐标宽", DEFAULTS.coord_width, "int", step=32, min_value=1),
            FormField("coord_height", "发送坐标高", DEFAULTS.coord_height, "int", step=32, min_value=1),
            FormField("nms", "NMS 阈值", DEFAULTS.kpu_nms, "float", step=0.05, min_value=0.0, max_value=1.0),
            FormField("mask_thresh", "Mask 阈值", DEFAULTS.kpu_mask_thresh, "float", step=0.05, min_value=0.0, max_value=1.0),
            FormField("max_boxes", "最多检测框", DEFAULTS.kpu_max_boxes, "int", step=1, min_value=1),
            FormField("calib_mode", "四点校准", DEFAULTS.calib_mode, "choice", choices=("none", "four-point")),
            FormField("calib_src_points", "源四角 TL/TR/BR/BL", DEFAULTS.calib_src_points),
            FormField("calib_dst_points", "校准后四角 TL/TR/BR/BL", DEFAULTS.calib_dst_points),
            FormField("display_mode", "板端显示模式", DEFAULTS.display_mode, "choice", choices=("lcd", "hdmi", "lt9611", "st7701", "hx8399")),
            FormField("draw_on_board", "板端画框", DEFAULTS.draw_on_board, "bool"),
            FormField("debug", "打印调试信息", DEFAULTS.debug, "bool"),
        ]
        if aim_mode is not None:
            fields.insert(8, FormField("aim_mode", "瞄准模式", aim_mode, "choice", choices=("center", "outline")))
            fields.insert(9, FormField("outline_points", "轮廓点数", DEFAULTS.outline_points, "int", step=8, min_value=3))
        return self.run_form(title, fields)

    def kpu_args(self, command: str, values: dict[str, Any]) -> list[str]:
        args = [command]
        self.add_repl_args(args, values)
        if command == "board-kpu-aim":
            self.add_uart_args(args, values)
        args.extend(["--kmodel", str(values["kmodel"])])
        args.extend(["--task-type", str(values["task_type"])])
        args.extend(["--duration", str(values["duration"])])
        args.extend(["--hz", str(values["hz"])])
        args.extend(["--conf", str(values["conf"])])
        args.extend(["--nms", str(values["nms"])])
        args.extend(["--mask-thresh", str(values["mask_thresh"])])
        args.extend(["--max-boxes", str(values["max_boxes"])])
        args.extend(["--width", str(values["width"])])
        args.extend(["--height", str(values["height"])])
        args.extend(["--model-width", str(values["model_width"])])
        args.extend(["--model-height", str(values["model_height"])])
        args.extend(["--coord-width", str(values["coord_width"])])
        args.extend(["--coord-height", str(values["coord_height"])])
        args.extend(["--display-mode", str(values["display_mode"])])
        if "aim_mode" in values:
            args.extend(["--aim-mode", str(values["aim_mode"])])
            args.extend(["--outline-points", str(values["outline_points"])])
        args.extend(["--calib-mode", str(values["calib_mode"])])
        if str(values["calib_src_points"]).strip():
            args.extend(["--calib-src-points", str(values["calib_src_points"])])
        if str(values["calib_dst_points"]).strip():
            args.extend(["--calib-dst-points", str(values["calib_dst_points"])])
        args.append("--draw-on-board" if bool(values["draw_on_board"]) else "--no-draw-on-board")
        if bool(values["debug"]):
            args.append("--debug")
        return args

    def list_ports(self) -> int:
        return self.run_cli(["list"])

    def board_env(self) -> int:
        values = self.run_form("检查 K230 环境", self.repl_fields(timeout=10.0))
        if values is None:
            return 0
        args = ["board-env"]
        self.add_repl_args(args, values)
        return self.run_cli(args)

    def upload_model(self) -> int:
        values = self.run_form(
            "上传 KPU 模型",
            [
                *self.repl_fields(timeout=120.0),
                FormField("source", "本地模型路径", DEFAULTS.local_kmodel),
                FormField("dest", "板端模型路径", DEFAULTS.board_kmodel),
                FormField("chunk_size", "上传分块字节", DEFAULTS.upload_chunk_size, "int", step=4096, min_value=1024),
            ],
        )
        if values is None:
            return 0
        args = ["board-upload"]
        self.add_repl_args(args, values)
        args.extend([str(values["source"]), str(values["dest"]), "--chunk-size", str(values["chunk_size"])])
        return self.run_cli(args)

    def kpu_gui(self) -> int:
        values = self.kpu_fields("KPU 图形检测 GUI")
        if values is None:
            return 0
        return self.run_cli(self.kpu_args("board-kpu-gui", values))

    def kpu_center(self) -> int:
        values = self.kpu_fields("KPU 持续瞄准中心 - 持续运行", aim_mode="center")
        if values is None:
            return 0
        values["aim_mode"] = "center"
        return self.run_cli(self.kpu_args("board-kpu-aim", values))

    def kpu_outline(self) -> int:
        values = self.kpu_fields("KPU 沿轮廓描边 - 持续运行", aim_mode="outline")
        if values is None:
            return 0
        values["aim_mode"] = "outline"
        return self.run_cli(self.kpu_args("board-kpu-aim", values))

    def red_tracking(self) -> int:
        values = self.run_form(
            "红色目标追踪",
            [
                *self.repl_fields(timeout=24 * 60 * 60),
                *self.uart_fields(),
                FormField("duration", "运行秒数（0 持续）", 0.0, "float", step=1.0, min_value=0.0),
                FormField("hz", "发送频率 Hz", DEFAULTS.red_hz, "float", step=1.0, min_value=1.0),
                FormField("width", "摄像头宽", DEFAULTS.vision_width, "int", step=32, min_value=64),
                FormField("height", "摄像头高", DEFAULTS.vision_height, "int", step=32, min_value=64),
                FormField("debug", "打印调试信息", True, "bool"),
            ],
        )
        if values is None:
            return 0
        args = ["board-vision"]
        self.add_repl_args(args, values)
        self.add_uart_args(args, values)
        args.extend(["--mode", "red", "--duration", str(values["duration"]), "--hz", str(values["hz"])])
        args.extend(["--width", str(values["width"]), "--height", str(values["height"])])
        if bool(values["debug"]):
            args.append("--debug")
        return self.run_cli(args)

    def board_vision(self) -> int:
        values = self.run_form(
            "传统视觉瞄准/描边",
            [
                *self.repl_fields(timeout=24 * 60 * 60),
                *self.uart_fields(),
                FormField("mode", "模式", "center", "choice", choices=("center", "draw")),
                FormField("shape", "目标形状", "auto", "choice", choices=("auto", "circle", "triangle", "rectangle")),
                FormField("duration", "运行秒数（0 持续）", 0.0, "float", step=1.0, min_value=0.0),
                FormField("hz", "发送频率 Hz", DEFAULTS.red_hz, "float", step=1.0, min_value=1.0),
                FormField("draw_duration", "单次描边秒数", DEFAULTS.draw_duration, "float", step=1.0, min_value=0.1),
                FormField("cycles", "描边循环数（0 持续）", DEFAULTS.draw_cycles, "int", step=1, min_value=0),
                FormField("width", "摄像头宽", DEFAULTS.vision_width, "int", step=32, min_value=64),
                FormField("height", "摄像头高", DEFAULTS.vision_height, "int", step=32, min_value=64),
                FormField("debug", "打印调试信息", True, "bool"),
            ],
        )
        if values is None:
            return 0
        args = ["board-vision"]
        self.add_repl_args(args, values)
        self.add_uart_args(args, values)
        args.extend(["--mode", str(values["mode"]), "--shape", str(values["shape"])])
        args.extend(["--duration", str(values["duration"]), "--hz", str(values["hz"])])
        args.extend(["--draw-duration", str(values["draw_duration"]), "--cycles", str(values["cycles"])])
        args.extend(["--width", str(values["width"]), "--height", str(values["height"])])
        if bool(values["debug"]):
            args.append("--debug")
        return self.run_cli(args)

    def snapshot(self) -> int:
        values = self.run_form(
            "抓一张调试图",
            [
                *self.repl_fields(timeout=45.0),
                FormField("mode", "模式", "center", "choice", choices=("center", "draw", "red")),
                FormField("shape", "目标形状", "auto", "choice", choices=("auto", "circle", "triangle", "rectangle")),
                FormField("output", "输出 PNG", DEFAULTS.snapshot_output),
                FormField("width", "摄像头宽", DEFAULTS.vision_width, "int", step=32, min_value=64),
                FormField("height", "摄像头高", DEFAULTS.vision_height, "int", step=32, min_value=64),
            ],
        )
        if values is None:
            return 0
        args = ["board-vision-snapshot"]
        self.add_repl_args(args, values)
        args.extend(["--mode", str(values["mode"]), "--shape", str(values["shape"])])
        args.extend(["--output", str(values["output"])])
        args.extend(["--width", str(values["width"]), "--height", str(values["height"])])
        return self.run_cli(args)

    def test_points(self) -> int:
        values = self.run_form(
            "发送测试点/扫点",
            [
                *self.repl_fields(timeout=30.0),
                *self.uart_fields(),
                FormField("mode", "测试模式", "point", "choice", choices=("point", "sweep", "square", "idle")),
                FormField("x", "X", 320, "int", step=10, min_value=0),
                FormField("y", "Y", 240, "int", step=10, min_value=0),
                FormField("duration", "持续秒数", 3.0, "float", step=1.0, min_value=0.0),
                FormField("hz", "发送频率 Hz", 25.0, "float", step=1.0, min_value=1.0),
            ],
        )
        if values is None:
            return 0
        mode = str(values["mode"])
        args = [f"board-{mode}"]
        self.add_repl_args(args, values)
        self.add_uart_args(args, values)
        args.extend(["--hz", str(values["hz"])])
        if mode == "point":
            args.extend(["--x", str(values["x"]), "--y", str(values["y"]), "--duration", str(values["duration"])])
        elif mode == "idle":
            args.extend(["--duration", str(values["duration"])])
        return self.run_cli(args)

    def board_exec(self) -> int:
        values = self.run_form(
            "执行 K230 代码",
            [
                *self.repl_fields(timeout=10.0),
                FormField("code", "MicroPython 代码", "print('hello from k230')"),
            ],
        )
        if values is None:
            return 0
        args = ["board-exec"]
        self.add_repl_args(args, values)
        args.append(str(values["code"]))
        return self.run_cli(args)

    def run(self) -> int:
        actions = {
            "l": self.list_ports,
            "e": self.board_env,
            "u": self.upload_model,
            "g": self.kpu_gui,
            "c": self.kpu_center,
            "o": self.kpu_outline,
            "r": self.red_tracking,
            "v": self.board_vision,
            "s": self.snapshot,
            "p": self.test_points,
            "x": self.board_exec,
            "d": self.show_defaults,
        }
        while True:
            choice = self.menu()
            if choice == "q":
                return 0
            action = actions.get(choice)
            if action is None:
                continue
            result = action()
            if isinstance(result, int) and result:
                self.console.print(f"[yellow]操作退出码为 {result}[/yellow]")
            if sys.stdin.isatty():
                self.console.print("\n[dim]按任意键返回菜单...[/dim]")
                read_key()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="K230 gimbal TUI.")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    args = parser.parse_args(argv)
    return App(dry_run=args.dry_run).run()


if __name__ == "__main__":
    raise SystemExit(main())
