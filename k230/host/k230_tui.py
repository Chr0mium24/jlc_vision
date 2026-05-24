from __future__ import annotations

import argparse
import json
import os
import signal
import select
import shlex
import subprocess
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import FloatPrompt, IntPrompt, Prompt
from rich.table import Table

from gimbal_uart_cli import K230RawRepl, RawReplError, find_canmv_port, read_board_kpu_payload, read_board_payload


HOST_DIR = Path(__file__).resolve().parent
REPO_DIR = HOST_DIR.parents[1]
CLI_PATH = HOST_DIR / "gimbal_uart_cli.py"
DEFAULT_CONFIG_PATH = HOST_DIR / "k230_config.json"
PROFILE_DIR = HOST_DIR / "profiles"
KEY_ENTER = {"\r", "\n"}
KEY_ESCAPE = "\x1b"
ESCAPE_SEQUENCE_TIMEOUT_S = 0.12


@dataclass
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
    outline_cycle_seconds: float = 0.0
    triangle_direction: str = "up"
    lower_gap_ratio: float = 0.0
    outline_open_loop: bool = False
    outline_lock_margin: int = 6
    outline_stable_frames: int = 3
    outline_max_jump: int = 60
    outline_missing_hold_frames: int = 12
    calib_mode: str = "none"
    calib_src_points: str = "0,0;640,0;640,480;0,480"
    calib_dst_points: str = "0,0;640,0;640,480;0,480"
    aim_offset_x: int = 0
    aim_offset_y: int = 0
    laser_enabled: bool = True
    laser_pin: int = 42
    laser_active_high: bool = True
    laser_cycle_only: bool = True
    wait_start_button: bool = True
    start_button_pin: int = 61
    start_button_active_low: bool = True
    start_button_debounce_ms: int = 30
    target_settle_ms: int = 3000
    search_while_unlocked: bool = True
    search_x: int = 400
    search_y: int = 240
    display_mode: str = "lcd"
    draw_on_board: bool = False
    debug: bool = True
    red_hz: float = 5.0
    vision_width: int = 320
    vision_height: int = 240
    draw_duration: float = 20.0
    draw_cycles: int = 1
    snapshot_output: str = "generated/vision_debug.png"
    kpu_snapshot_output: str = "generated/kpu_seg_debug.png"
    kpu_snapshot_max_output_width: int = 640
    kpu_snapshot_overlay: bool = True
    live_hold_ms: int = 220
    live_frame_hz: float = 25.0
    live_step: int = 5
    manual_x: int = 320
    manual_y: int = 240
    manual_step: int = 5
    save_logs: bool = True
    log_dir: str = "log"


FACTORY_DEFAULTS = Defaults()
DEFAULTS = Defaults()
DEFAULT_KEYS = set(FACTORY_DEFAULTS.__dict__)
CONFIG_VALUE_MAP = {
    "port": "k230_port",
    "baudrate": "repl_baudrate",
    "source": "local_kmodel",
    "dest": "board_kmodel",
    "chunk_size": "upload_chunk_size",
    "kmodel": "board_kmodel",
    "task_type": "kpu_task_type",
    "width": "kpu_width",
    "height": "kpu_height",
    "model_width": "kpu_model_width",
    "model_height": "kpu_model_height",
    "hz": "kpu_hz",
    "conf": "kpu_conf",
    "nms": "kpu_nms",
    "mask_thresh": "kpu_mask_thresh",
    "max_boxes": "kpu_max_boxes",
    "hold_ms": "live_hold_ms",
    "frame_hz": "live_frame_hz",
    "step": "live_step",
}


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


def read_key_timeout(timeout: float) -> str:
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        if not select.select([sys.stdin], [], [], max(0.0, float(timeout)))[0]:
            return ""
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


def parse_point_pair(text: str) -> tuple[float, float]:
    if "," in text:
        left, right = text.split(",", 1)
    else:
        left, right = text.split(None, 1)
    return float(left.strip()), float(right.strip())


def parse_quad_points(text: str, fallback: tuple[tuple[float, float], ...]) -> list[list[int]]:
    return parse_calib_points(text, fallback, 4)


def parse_calib_points(text: str, fallback: tuple[tuple[float, float], ...], count: int) -> list[list[int]]:
    try:
        parts = [part.strip() for part in str(text).replace("|", ";").split(";") if part.strip()]
        if len(parts) != int(count):
            raise ValueError("bad point count")
        return [[int(round(x)), int(round(y))] for x, y in (parse_point_pair(part) for part in parts)]
    except Exception:
        return [[int(round(x)), int(round(y))] for x, y in fallback]


def points_to_text(points: list[list[int]]) -> str:
    return ";".join("{},{}".format(int(point[0]), int(point[1])) for point in points)


def quad_to_text(points: list[list[int]]) -> str:
    return points_to_text(points)


def default_three_calib_points(coord_width: int, coord_height: int) -> tuple[tuple[float, float], ...]:
    return (
        (float(coord_width) * 0.5, float(coord_height) * 0.5),
        (float(coord_width) * 0.25, float(coord_height) * 0.75),
        (float(coord_width) * 0.75, float(coord_height) * 0.75),
    )


def clamp_int(value: int, low: int = 0, high: int = 65535) -> int:
    return max(low, min(int(value), high))


def parse_key_value_text(line: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for part in line.split()[1:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        values[key] = value
    return values


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {key: value for key, value in data.items() if key in DEFAULT_KEYS}


def save_config(path: Path, values: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def apply_config_to_defaults(config: dict[str, Any]) -> None:
    for key, value in config.items():
        if key in DEFAULT_KEYS:
            setattr(DEFAULTS, key, value)


def reset_defaults() -> None:
    DEFAULTS.__dict__.clear()
    DEFAULTS.__dict__.update(FACTORY_DEFAULTS.__dict__)


def defaults_dict() -> dict[str, Any]:
    return dict(DEFAULTS.__dict__)


def sanitize_log_slug(text: str) -> str:
    chars = []
    for char in str(text):
        if char.isalnum() or char in ("-", "_"):
            chars.append(char)
        else:
            chars.append("-")
    slug = "".join(chars).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or "command"


class App:
    def __init__(self, dry_run: bool = False, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        self.console = Console()
        self.dry_run = dry_run
        self.config_path = config_path
        self.base_config_path = config_path
        reset_defaults()
        self.config = load_config(config_path)
        apply_config_to_defaults(self.config)
        os.chdir(HOST_DIR)

    def show_header(self) -> None:
        self.console.print(
            Panel(
                "[bold]JLC K230 云台控制台[/bold]\n"
                f"Host 目录：[cyan]{HOST_DIR}[/cyan]\n"
                f"配置文件：[cyan]{self.config_path}[/cyan]\n"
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
        self.console.print(f"[dim]配置文件：{self.config_path}[/dim]")

    def update_config(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            if key in DEFAULT_KEYS:
                self.config[key] = value
                setattr(DEFAULTS, key, value)

    def remember_values(self, values: dict[str, Any], extra_map: dict[str, str] | None = None, save: bool = True) -> None:
        mapped: dict[str, Any] = {}
        combined_map = dict(CONFIG_VALUE_MAP)
        if extra_map:
            combined_map.update(extra_map)
        for key, value in values.items():
            target = combined_map.get(key, key)
            if target in DEFAULT_KEYS:
                mapped[target] = value
        self.update_config(mapped)
        if save and not self.dry_run:
            self.write_config()

    def write_config(self) -> None:
        merged = defaults_dict()
        merged.update(self.config)
        self.config = merged
        save_config(self.config_path, merged)

    def profile_candidates(self) -> list[tuple[str, Path]]:
        items = [("基础配置", self.base_config_path)]
        if PROFILE_DIR.exists():
            for path in sorted(PROFILE_DIR.glob("*.json")):
                if path.name.endswith(".example.json"):
                    continue
                items.append((path.stem, path))
        return items

    def select_profile_path(self) -> Path | None:
        items = self.profile_candidates()
        if not sys.stdin.isatty():
            choices = [str(index) for index in range(len(items))]
            default = choices[0]
            answer = Prompt.ask(
                "选择配置",
                choices=choices,
                default=default,
            )
            return items[int(answer)][1]

        selected = 0
        while True:
            self.console.clear()
            table = Table(title="打靶配置")
            table.add_column("", style="cyan", no_wrap=True)
            table.add_column("序号", style="cyan", no_wrap=True)
            table.add_column("名称", style="white")
            table.add_column("路径", style="dim")
            for index, (name, path) in enumerate(items):
                style = "reverse" if index == selected else ""
                table.add_row(">" if index == selected else "", str(index + 1), name, str(path), style=style)
            self.console.print(table)
            self.console.print("[dim]上下选择，Enter 启动，q 取消。把 JSON 放到 k230/host/profiles/ 可加入列表。[/dim]")
            key = read_key()
            if is_up(key):
                selected = (selected - 1) % len(items)
            elif is_down(key):
                selected = (selected + 1) % len(items)
            elif key in KEY_ENTER:
                return items[selected][1]
            elif key in ("q", KEY_ESCAPE):
                return None

    def apply_profile(self, path: Path) -> None:
        base_config = load_config(self.base_config_path)
        profile_config = load_config(path)
        merged = dict(base_config)
        if path != self.base_config_path:
            merged.update(profile_config)
        reset_defaults()
        apply_config_to_defaults(merged)
        self.config_path = path
        self.config = merged

    def kpu_default_values(self, aim_mode: str) -> dict[str, Any]:
        return {
            "port": DEFAULTS.k230_port,
            "baudrate": DEFAULTS.repl_baudrate,
            "timeout": 24 * 60 * 60,
            "tx_pin": DEFAULTS.tx_pin,
            "rx_pin": DEFAULTS.rx_pin,
            "uart_port": DEFAULTS.uart_port,
            "tx_function": DEFAULTS.tx_function,
            "rx_function": DEFAULTS.rx_function,
            "ti_baudrate": DEFAULTS.ti_baudrate,
            "kmodel": DEFAULTS.board_kmodel,
            "task_type": DEFAULTS.kpu_task_type,
            "duration": 0.0,
            "hz": DEFAULTS.kpu_hz,
            "conf": DEFAULTS.kpu_conf,
            "nms": DEFAULTS.kpu_nms,
            "mask_thresh": DEFAULTS.kpu_mask_thresh,
            "max_boxes": DEFAULTS.kpu_max_boxes,
            "width": DEFAULTS.kpu_width,
            "height": DEFAULTS.kpu_height,
            "model_width": DEFAULTS.kpu_model_width,
            "model_height": DEFAULTS.kpu_model_height,
            "coord_width": DEFAULTS.coord_width,
            "coord_height": DEFAULTS.coord_height,
            "aim_mode": aim_mode,
            "outline_points": DEFAULTS.outline_points,
            "outline_cycle_seconds": DEFAULTS.outline_cycle_seconds,
            "triangle_direction": DEFAULTS.triangle_direction,
            "lower_gap_ratio": DEFAULTS.lower_gap_ratio,
            "outline_open_loop": DEFAULTS.outline_open_loop,
            "outline_lock_margin": DEFAULTS.outline_lock_margin,
            "outline_stable_frames": DEFAULTS.outline_stable_frames,
            "outline_max_jump": DEFAULTS.outline_max_jump,
            "outline_missing_hold_frames": DEFAULTS.outline_missing_hold_frames,
            "calib_mode": DEFAULTS.calib_mode,
            "calib_src_points": DEFAULTS.calib_src_points,
            "calib_dst_points": DEFAULTS.calib_dst_points,
            "aim_offset_x": DEFAULTS.aim_offset_x,
            "aim_offset_y": DEFAULTS.aim_offset_y,
            "laser_enabled": DEFAULTS.laser_enabled,
            "laser_pin": DEFAULTS.laser_pin,
            "laser_active_high": DEFAULTS.laser_active_high,
            "laser_cycle_only": DEFAULTS.laser_cycle_only,
            "wait_start_button": DEFAULTS.wait_start_button,
            "start_button_pin": DEFAULTS.start_button_pin,
            "start_button_active_low": DEFAULTS.start_button_active_low,
            "start_button_debounce_ms": DEFAULTS.start_button_debounce_ms,
            "target_settle_ms": DEFAULTS.target_settle_ms,
            "search_while_unlocked": DEFAULTS.search_while_unlocked,
            "search_x": DEFAULTS.search_x,
            "search_y": DEFAULTS.search_y,
            "display_mode": DEFAULTS.display_mode,
            "draw_on_board": DEFAULTS.draw_on_board,
            "debug": DEFAULTS.debug,
            "save_logs": DEFAULTS.save_logs,
            "log_dir": DEFAULTS.log_dir,
        }

    def save_current_config(self) -> int:
        if self.dry_run:
            self.console.print("[yellow]演练模式：配置未写入[/yellow]")
            return 0
        self.write_config()
        self.console.print(f"[green]已保存配置：{self.config_path}[/green]")
        return 0

    def make_log_path(self, args: list[str]) -> Path:
        log_dir = Path(str(DEFAULTS.log_dir)).expanduser()
        if not log_dir.is_absolute():
            log_dir = REPO_DIR / log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        slug = sanitize_log_slug("-".join(args[:6]))[:96]
        return log_dir / f"{timestamp}_{slug}.log"

    def run_logged_command(self, command: list[str], log_path: Path) -> int:
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        with log_path.open("wb") as log_file:
            log_file.write(f"# started {started}\n$ {shlex.join(command)}\n\n".encode("utf-8"))
            log_file.flush()
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
            try:
                assert process.stdout is not None
                while True:
                    chunk = process.stdout.read(4096)
                    if not chunk:
                        break
                    if hasattr(sys.stdout, "buffer"):
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                    else:
                        sys.stdout.write(chunk.decode("utf-8", "replace"))
                        sys.stdout.flush()
                    log_file.write(chunk)
                    log_file.flush()
                return process.wait()
            except KeyboardInterrupt:
                if process.poll() is None:
                    try:
                        process.send_signal(signal.SIGINT)
                        process.wait(timeout=6.0)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        process.wait(timeout=3.0)
                raise
            finally:
                ended = time.strftime("%Y-%m-%d %H:%M:%S")
                code = process.poll()
                log_file.write(f"\n# ended {ended} exit={code}\n".encode("utf-8"))

    def run_cli(self, args: list[str]) -> int:
        command = [sys.executable, "-u", str(CLI_PATH), *args]
        self.console.print(Panel.fit(shlex.join(command), title="命令", border_style="cyan"))
        if self.dry_run:
            self.console.print("[yellow]演练模式：命令未执行[/yellow]")
            return 0
        log_path = self.make_log_path(args) if bool(DEFAULTS.save_logs) else None
        if log_path is not None:
            self.console.print(f"[dim]日志保存到：{log_path}[/dim]")
        try:
            if log_path is not None:
                return self.run_logged_command(command, log_path)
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
            ("k", "KPU 分割截图"),
            ("a", "KPU 瞄准 A4 中心"),
            ("c", "KPU 持续瞄准中心"),
            ("o", "KPU 沿轮廓描边"),
            ("n", "KPU 下方紫外纸描边"),
            ("t", "选择配置启动打靶"),
            ("z", "中心点偏移校准"),
            ("b", "三点中心校准"),
            ("m", "方向键手动控制"),
            ("r", "红色目标追踪"),
            ("v", "传统视觉瞄准/描边"),
            ("s", "抓一张调试图"),
            ("p", "发送测试点/扫点"),
            ("x", "执行 K230 代码"),
            ("d", "显示默认值"),
            ("w", "保存当前配置"),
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
            FormField("calib_mode", "校准模式", DEFAULTS.calib_mode, "choice", choices=("none", "three-point", "four-point")),
            FormField("calib_src_points", "源校准点", DEFAULTS.calib_src_points),
            FormField("calib_dst_points", "校准后点", DEFAULTS.calib_dst_points),
            FormField("aim_offset_x", "中心偏移 X", DEFAULTS.aim_offset_x, "int", step=1),
            FormField("aim_offset_y", "中心偏移 Y", DEFAULTS.aim_offset_y, "int", step=1),
            FormField("display_mode", "板端显示模式", DEFAULTS.display_mode, "choice", choices=("lcd", "hdmi", "lt9611", "st7701", "hx8399")),
            FormField("draw_on_board", "板端画框", DEFAULTS.draw_on_board, "bool"),
            FormField("debug", "打印调试信息", DEFAULTS.debug, "bool"),
            FormField("save_logs", "保存运行日志", DEFAULTS.save_logs, "bool"),
            FormField("log_dir", "日志目录", DEFAULTS.log_dir),
        ]
        if aim_mode is not None:
            open_loop_default = bool(DEFAULTS.outline_open_loop)
            fields.insert(8, FormField("aim_mode", "瞄准模式", aim_mode, "choice", choices=("center", "outline", "lower-outline", "corner")))
            fields.insert(9, FormField("outline_points", "轮廓点数", DEFAULTS.outline_points, "int", step=8, min_value=3))
            fields.insert(10, FormField("outline_cycle_seconds", "单圈秒数（0 用 Hz）", DEFAULTS.outline_cycle_seconds, "float", step=0.5, min_value=0.0))
            fields.insert(11, FormField("triangle_direction", "三角形方向", DEFAULTS.triangle_direction, "choice", choices=("up", "down", "left", "right")))
            fields.insert(12, FormField("lower_gap_ratio", "下方纸间距比例", DEFAULTS.lower_gap_ratio, "float", step=0.02, min_value=0.0))
            fields.insert(13, FormField("outline_open_loop", "首次锁定后开环", open_loop_default, "bool"))
            fields.insert(14, FormField("outline_lock_margin", "锁定边缘保护 px", DEFAULTS.outline_lock_margin, "int", step=1, min_value=0))
            fields.insert(15, FormField("outline_stable_frames", "新轮廓确认帧数", DEFAULTS.outline_stable_frames, "int", step=1, min_value=1))
            fields.insert(16, FormField("outline_max_jump", "最大允许跳变", DEFAULTS.outline_max_jump, "int", step=5, min_value=0))
            fields.insert(17, FormField("outline_missing_hold_frames", "丢目标保持帧数", DEFAULTS.outline_missing_hold_frames, "int", step=1, min_value=0))
            fields.insert(18, FormField("laser_enabled", "激光 GPIO 供电", DEFAULTS.laser_enabled, "bool"))
            fields.insert(19, FormField("laser_pin", "激光 GPIO 引脚", DEFAULTS.laser_pin, "int", step=1, min_value=0))
            fields.insert(20, FormField("laser_active_high", "激光高电平开启", DEFAULTS.laser_active_high, "bool"))
            fields.insert(21, FormField("laser_cycle_only", "一圈后断电", DEFAULTS.laser_cycle_only, "bool"))
            fields.insert(22, FormField("wait_start_button", "等待板载按键", DEFAULTS.wait_start_button, "bool"))
            fields.insert(23, FormField("start_button_pin", "板载按键 GPIO", DEFAULTS.start_button_pin, "int", step=1, min_value=0))
            fields.insert(24, FormField("start_button_active_low", "按键低电平按下", DEFAULTS.start_button_active_low, "bool"))
            fields.insert(25, FormField("start_button_debounce_ms", "按键消抖 ms", DEFAULTS.start_button_debounce_ms, "int", step=5, min_value=0))
            fields.insert(26, FormField("target_settle_ms", "锁定后稳定 ms", DEFAULTS.target_settle_ms, "int", step=100, min_value=0))
            fields.insert(27, FormField("search_while_unlocked", "未锁定发搜索点", DEFAULTS.search_while_unlocked, "bool"))
            fields.insert(28, FormField("search_x", "搜索点 X", DEFAULTS.search_x, "int", step=5, min_value=0))
            fields.insert(29, FormField("search_y", "搜索点 Y", DEFAULTS.search_y, "int", step=5, min_value=0))
        return self.run_form(title, fields)

    def kpu_args(self, command: str, values: dict[str, Any]) -> list[str]:
        args = [command]
        self.add_repl_args(args, values)
        if command in ("board-kpu-aim", "board-kpu-autostart"):
            self.add_uart_args(args, values)
            args.append("--laser-enabled" if bool(values.get("laser_enabled", DEFAULTS.laser_enabled)) else "--no-laser-enabled")
            args.extend(["--laser-pin", str(values.get("laser_pin", DEFAULTS.laser_pin))])
            args.append("--laser-active-high" if bool(values.get("laser_active_high", DEFAULTS.laser_active_high)) else "--no-laser-active-high")
            args.append("--laser-cycle-only" if bool(values.get("laser_cycle_only", DEFAULTS.laser_cycle_only)) else "--no-laser-cycle-only")
            args.append("--wait-start-button" if bool(values.get("wait_start_button", DEFAULTS.wait_start_button)) else "--no-wait-start-button")
            args.extend(["--start-button-pin", str(values.get("start_button_pin", DEFAULTS.start_button_pin))])
            args.append("--start-button-active-low" if bool(values.get("start_button_active_low", DEFAULTS.start_button_active_low)) else "--no-start-button-active-low")
            args.extend(["--start-button-debounce-ms", str(values.get("start_button_debounce_ms", DEFAULTS.start_button_debounce_ms))])
            args.extend(["--target-settle-ms", str(values.get("target_settle_ms", DEFAULTS.target_settle_ms))])
            args.append("--search-while-unlocked" if bool(values.get("search_while_unlocked", DEFAULTS.search_while_unlocked)) else "--no-search-while-unlocked")
            args.extend(["--search-x", str(values.get("search_x", DEFAULTS.search_x))])
            args.extend(["--search-y", str(values.get("search_y", DEFAULTS.search_y))])
        args.extend(["--kmodel", str(values["kmodel"])])
        args.extend(["--task-type", str(values["task_type"])])
        args.extend(["--duration", str(values["duration"])])
        hz = float(values["hz"])
        if str(values.get("aim_mode", "")) in ("outline", "lower-outline"):
            cycle_seconds = float(values.get("outline_cycle_seconds", 0.0))
            if cycle_seconds > 0.0:
                hz = max(1.0, float(values.get("outline_points", DEFAULTS.outline_points)) / cycle_seconds)
                values["hz"] = hz
        args.extend(["--hz", str(hz)])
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
            args.extend(["--triangle-direction", str(values["triangle_direction"])])
            args.extend(["--lower-gap-ratio", str(values["lower_gap_ratio"])])
            args.append("--outline-open-loop" if bool(values.get("outline_open_loop", False)) else "--no-outline-open-loop")
            args.extend(["--outline-lock-margin", str(values["outline_lock_margin"])])
            args.extend(["--outline-stable-frames", str(values["outline_stable_frames"])])
            args.extend(["--outline-max-jump", str(values["outline_max_jump"])])
            args.extend(["--outline-missing-hold-frames", str(values["outline_missing_hold_frames"])])
        if "target_labels" in values:
            target_labels = values["target_labels"]
            if isinstance(target_labels, str):
                target_labels = [part for part in target_labels.replace(",", " ").split() if part]
            args.append("--target-labels")
            args.extend(str(label) for label in target_labels)
        args.extend(["--calib-mode", str(values["calib_mode"])])
        if str(values["calib_src_points"]).strip():
            args.extend(["--calib-src-points", str(values["calib_src_points"])])
        if str(values["calib_dst_points"]).strip():
            args.extend(["--calib-dst-points", str(values["calib_dst_points"])])
        args.extend(["--aim-offset-x", str(values["aim_offset_x"])])
        args.extend(["--aim-offset-y", str(values["aim_offset_y"])])
        args.append("--draw-on-board" if bool(values["draw_on_board"]) else "--no-draw-on-board")
        if bool(values["debug"]):
            args.append("--debug")
        return args

    def live_kpu_offset_code(
        self,
        values: dict[str, Any],
        offset_x: int,
        offset_y: int,
        calib_mode: str = "none",
        calib_src_points: str = "",
        calib_dst_points: str = "",
        aim_mode: str = "center",
        target_labels: str = "circle,triangle,rectangle",
        corner_source: str = "auto",
    ) -> str:
        payload = read_board_kpu_payload()
        call = (
            "run_kpu_yolo("
            f"kmodel_path={str(values['kmodel'])!r}, "
            "labels='circle,triangle,rectangle,paper', "
            f"target_labels={str(target_labels)!r}, "
            "duration_ms=0, "
            f"frame_hz={float(values['hz'])!r}, "
            f"width={int(values['width'])!r}, "
            f"height={int(values['height'])!r}, "
            f"model_width={int(values['model_width'])!r}, "
            f"model_height={int(values['model_height'])!r}, "
            f"coord_width={int(values['coord_width'])!r}, "
            f"coord_height={int(values['coord_height'])!r}, "
            f"task_type={str(values['task_type'])!r}, "
            f"conf_thresh={float(values['conf'])!r}, "
            f"nms_thresh={float(values.get('nms', DEFAULTS.kpu_nms))!r}, "
            f"mask_thresh={float(values.get('mask_thresh', DEFAULTS.kpu_mask_thresh))!r}, "
            f"max_boxes={int(values.get('max_boxes', DEFAULTS.kpu_max_boxes))!r}, "
            f"display_mode={str(values['display_mode'])!r}, "
            f"draw_on_board={bool(values['draw_on_board'])!r}, "
            "aim_enabled=True, "
            f"aim_mode={str(aim_mode)!r}, "
            f"corner_source={str(corner_source)!r}, "
            f"triangle_direction={str(values.get('triangle_direction', DEFAULTS.triangle_direction))!r}, "
            f"lower_gap_ratio={float(values.get('lower_gap_ratio', DEFAULTS.lower_gap_ratio))!r}, "
            f"outline_stable_frames={int(values.get('outline_stable_frames', DEFAULTS.outline_stable_frames))!r}, "
            f"outline_max_jump={int(values.get('outline_max_jump', DEFAULTS.outline_max_jump))!r}, "
            f"outline_missing_hold_frames={int(values.get('outline_missing_hold_frames', DEFAULTS.outline_missing_hold_frames))!r}, "
            f"calib_mode={str(calib_mode)!r}, "
            f"calib_src_points={str(calib_src_points)!r}, "
            f"calib_dst_points={str(calib_dst_points)!r}, "
            f"aim_offset_x={int(offset_x)!r}, "
            f"aim_offset_y={int(offset_y)!r}, "
            "live_offset=True, "
            f"tx_pin={int(values['tx_pin'])!r}, "
            f"rx_pin={int(values['rx_pin'])!r}, "
            f"uart_port={str(values['uart_port'])!r}, "
            f"tx_function={str(values['tx_function'])!r}, "
            f"rx_function={str(values['rx_function'])!r}, "
            f"baudrate={int(values['ti_baudrate'])!r}, "
            "debug_mode=0)"
        )
        return payload + "\n" + call + "\n"

    def update_live_kpu_state(self, state: dict[str, str], line: str) -> None:
        if not line:
            return
        if line.startswith("JLC_CORNER_SELECT"):
            values = parse_key_value_text(line)
            state["corner"] = f"{values.get('index', '?')} {values.get('name', '?')}"
            state["status"] = line
            return
        if line.startswith("JLC_CORNER "):
            values = parse_key_value_text(line)
            state["corner"] = f"{values.get('index', '?')} {values.get('name', '?')}"
            if values.get("valid") == "1":
                source = values.get("source", "bbox")
                state["aim"] = (
                    f"{values.get('label', '?')} "
                    f"{source} {values.get('name', '?')}={values.get('x', '?')},{values.get('y', '?')} "
                    f"tx={values.get('tx', '?')},{values.get('ty', '?')}"
                )
            else:
                state["aim"] = f"未检测到角点 {values.get('name', '?')}"
            return
        if line.startswith("JLC_CALIB_LIVE"):
            state["calib"] = line
            state["status"] = line
            return
        if line.startswith("JLC_CALIB "):
            state["calib"] = line
            state["status"] = line
            return
        if line.startswith("JLC_OFFSET_LIVE"):
            values = parse_key_value_text(line)
            if values.get("ready") == "1":
                state["live_ready"] = "1"
            state["status"] = line
            return
        if line.startswith(("JLC_ERROR", "JLC_WARN")):
            state["status"] = line
            return
        if line.startswith("JLC_OFFSET "):
            values = parse_key_value_text(line)
            state["offset"] = f"{values.get('x', '?')},{values.get('y', '?')}"
            state["status"] = line
            return
        if line.startswith("JLC_KPU_START"):
            state["status"] = line
            return
        if line.startswith("JLC_KPU "):
            values = parse_key_value_text(line)
            state["frame"] = values.get("frame", state.get("frame", "-"))
            state["detections"] = values.get("count", state.get("detections", "0"))
            state["status"] = f"fps={values.get('fps', '?')} size={values.get('width', '?')}x{values.get('height', '?')}"
            return
        if line.startswith("JLC_AIM "):
            values = parse_key_value_text(line)
            if values.get("valid") == "1":
                state["aim"] = (
                    f"{values.get('label', '?')} "
                    f"cx={values.get('cx', '?')},{values.get('cy', '?')} "
                    f"tx={values.get('tx', '?')},{values.get('ty', '?')}"
                )
            else:
                state["aim"] = "未检测到目标"
            return
        if line.startswith("JLC_KPU_STOP"):
            state["status"] = line

    def list_ports(self) -> int:
        return self.run_cli(["list"])

    def board_env(self) -> int:
        values = self.run_form("检查 K230 环境", self.repl_fields(timeout=10.0))
        if values is None:
            return 0
        self.remember_values(values)
        args = ["board-env"]
        self.add_repl_args(args, values)
        return self.run_cli(args)

    def resolve_live_port(self, values: dict[str, Any]) -> str:
        port = str(values.get("port", "")).strip()
        if port:
            return port
        found = find_canmv_port()
        if found is None:
            raise RawReplError("CanMV serial port not found; pass K230 USB 串口 explicitly")
        return found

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
        self.remember_values(values)
        args = ["board-upload"]
        self.add_repl_args(args, values)
        args.extend([str(values["source"]), str(values["dest"]), "--chunk-size", str(values["chunk_size"])])
        return self.run_cli(args)

    def kpu_gui(self) -> int:
        values = self.kpu_fields("KPU 图形检测 GUI")
        if values is None:
            return 0
        self.remember_values(values)
        return self.run_cli(self.kpu_args("board-kpu-gui", values))

    def kpu_paper_center(self) -> int:
        values = self.kpu_fields("KPU 瞄准 A4 中心 - 持续运行", aim_mode="center")
        if values is None:
            return 0
        values["aim_mode"] = "center"
        values["target_labels"] = ["paper"]
        self.remember_values(values)
        return self.run_cli(self.kpu_args("board-kpu-aim", values))

    def kpu_snapshot(self) -> int:
        values = self.run_form(
            "KPU 分割截图",
            [
                *self.repl_fields(timeout=120.0),
                FormField("kmodel", "板端 kmodel 路径", DEFAULTS.board_kmodel),
                FormField("task_type", "任务类型", DEFAULTS.kpu_task_type, "choice", choices=("segment", "detect")),
                FormField("output", "输出 PNG", DEFAULTS.kpu_snapshot_output),
                FormField("max_output_width", "回传最大宽", DEFAULTS.kpu_snapshot_max_output_width, "int", step=32, min_value=64),
                FormField("overlay", "叠加检测结果", DEFAULTS.kpu_snapshot_overlay, "bool"),
                FormField("conf", "置信度阈值", DEFAULTS.kpu_conf, "float", step=0.05, min_value=0.0, max_value=1.0),
                FormField("width", "摄像头宽", DEFAULTS.kpu_width, "int", step=32, min_value=64),
                FormField("height", "摄像头高", DEFAULTS.kpu_height, "int", step=32, min_value=64),
                FormField("model_width", "模型输入宽", DEFAULTS.kpu_model_width, "int", step=32, min_value=32),
                FormField("model_height", "模型输入高", DEFAULTS.kpu_model_height, "int", step=32, min_value=32),
                FormField("nms", "NMS 阈值", DEFAULTS.kpu_nms, "float", step=0.05, min_value=0.0, max_value=1.0),
                FormField("mask_thresh", "Mask 阈值", DEFAULTS.kpu_mask_thresh, "float", step=0.05, min_value=0.0, max_value=1.0),
                FormField("max_boxes", "最多检测框", DEFAULTS.kpu_max_boxes, "int", step=1, min_value=1),
                FormField("display_mode", "板端显示模式", DEFAULTS.display_mode, "choice", choices=("lcd", "hdmi", "lt9611", "st7701", "hx8399")),
                FormField("debug", "打印调试信息", DEFAULTS.debug, "bool"),
            ],
        )
        if values is None:
            return 0
        self.remember_values(
            values,
            extra_map={
                "output": "kpu_snapshot_output",
                "max_output_width": "kpu_snapshot_max_output_width",
                "overlay": "kpu_snapshot_overlay",
            },
        )
        args = ["board-kpu-snapshot"]
        self.add_repl_args(args, values)
        args.extend(["--kmodel", str(values["kmodel"])])
        args.extend(["--task-type", str(values["task_type"])])
        args.extend(["--output", str(values["output"])])
        args.extend(["--max-output-width", str(values["max_output_width"])])
        args.append("--overlay" if bool(values["overlay"]) else "--no-overlay")
        args.extend(["--conf", str(values["conf"])])
        args.extend(["--nms", str(values["nms"])])
        args.extend(["--mask-thresh", str(values["mask_thresh"])])
        args.extend(["--max-boxes", str(values["max_boxes"])])
        args.extend(["--width", str(values["width"])])
        args.extend(["--height", str(values["height"])])
        args.extend(["--model-width", str(values["model_width"])])
        args.extend(["--model-height", str(values["model_height"])])
        args.extend(["--display-mode", str(values["display_mode"])])
        if bool(values["debug"]):
            args.append("--debug")
        return self.run_cli(args)

    def kpu_center(self) -> int:
        values = self.kpu_fields("KPU 持续瞄准中心 - 持续运行", aim_mode="center")
        if values is None:
            return 0
        values["aim_mode"] = "center"
        self.remember_values(values)
        return self.run_cli(self.kpu_args("board-kpu-aim", values))

    def kpu_outline(self) -> int:
        values = self.kpu_fields("KPU 沿轮廓描边 - 持续运行", aim_mode="outline")
        if values is None:
            return 0
        values["aim_mode"] = "outline"
        self.remember_values(values)
        return self.run_cli(self.kpu_args("board-kpu-aim", values))

    def kpu_lower_outline(self) -> int:
        values = self.kpu_fields("KPU 下方紫外纸描边 - 持续运行", aim_mode="lower-outline")
        if values is None:
            return 0
        values["aim_mode"] = "lower-outline"
        self.remember_values(values)
        return self.run_cli(self.kpu_args("board-kpu-aim", values))

    def target_from_profile(self) -> int:
        path = self.select_profile_path()
        if path is None:
            return 0
        self.apply_profile(path)
        values = self.kpu_default_values("lower-outline")
        self.console.print(f"[green]使用配置：{path}[/green]")
        return self.run_cli(self.kpu_args("board-kpu-aim", values))

    def live_calibration_setup_code(self, values: dict[str, Any]) -> str:
        return (
            read_board_payload()
            + "\n"
            + "_calib_uart = configure_uart("
            + f"tx_pin={int(values['tx_pin'])!r}, "
            + f"rx_pin={int(values['rx_pin'])!r}, "
            + f"uart_port={str(values['uart_port'])!r}, "
            + f"tx_function={str(values['tx_function'])!r}, "
            + f"rx_function={str(values['rx_function'])!r}, "
            + f"baudrate={int(values['ti_baudrate'])!r})\n"
            + "def _calib_send(valid=True, x=320, y=240, hold_ms=220, frame_hz=25):\n"
            + "    sent = send_point_for_ms(_calib_uart, valid, int(x), int(y), int(hold_ms), float(frame_hz))\n"
            + "    print('CALIB_SENT valid={} x={} y={} sent={}'.format(int(bool(valid)), int(x), int(y), int(sent)))\n"
            + "def _calib_idle():\n"
            + "    try:\n"
            + "        _calib_uart.write(build_target_frame(False, 0, 0))\n"
            + "    except Exception as exc:\n"
            + "        print('CALIB_IDLE_ERR', repr(exc))\n"
            + "def _calib_close():\n"
            + "    _calib_idle()\n"
            + "    try:\n"
            + "        _calib_uart.deinit()\n"
            + "        print('CALIB_CLOSED')\n"
            + "    except Exception as exc:\n"
            + "        print('CALIB_CLOSE_ERR', repr(exc))\n"
        )

    def live_calibration(self) -> int:
        values = self.run_form(
            "三点中心校准",
            [
                *self.repl_fields(timeout=30.0),
                *self.uart_fields(),
                FormField("coord_width", "发送坐标宽", DEFAULTS.coord_width, "int", step=32, min_value=1),
                FormField("coord_height", "发送坐标高", DEFAULTS.coord_height, "int", step=32, min_value=1),
                FormField("calib_src_points", "源三点 P1/P2/P3", DEFAULTS.calib_src_points),
                FormField("calib_dst_points", "发送三点 P1/P2/P3", DEFAULTS.calib_dst_points),
                FormField("step", "微调步长", DEFAULTS.live_step, "int", step=1, min_value=1),
                FormField("hold_ms", "每次发送毫秒", DEFAULTS.live_hold_ms, "int", step=20, min_value=20),
                FormField("frame_hz", "发送频率 Hz", DEFAULTS.live_frame_hz, "float", step=1.0, min_value=1.0),
            ],
        )
        if values is None:
            return 0

        fallback_points = default_three_calib_points(int(values["coord_width"]), int(values["coord_height"]))
        src_points = parse_calib_points(str(values["calib_src_points"]), fallback_points, 3)
        dst_points = parse_calib_points(str(values["calib_dst_points"]), fallback_points, 3)
        values["calib_src_points"] = points_to_text(src_points)
        values["calib_dst_points"] = points_to_text(dst_points)
        self.remember_values(
            values,
            extra_map={
                "step": "live_step",
                "hold_ms": "live_hold_ms",
                "frame_hz": "live_frame_hz",
            },
        )
        point_names = ("P1 中心", "P2 左下", "P3 右下")
        selected = 0
        step = int(values["step"])
        last_status = "准备连接 K230"
        cancelled = False

        if self.dry_run:
            self.console.print("[yellow]演练模式：三点中心校准不会连接 K230[/yellow]")
            self.console.print("calib-src-points:", points_to_text(src_points))
            self.console.print("calib-dst-points:", points_to_text(dst_points))
            return 0

        port = self.resolve_live_port(values)
        self.console.print(Panel.fit(f"连接 {port} 并初始化 K230 UART...", title="三点中心校准", border_style="cyan"))
        try:
            with K230RawRepl(port, baudrate=int(values["baudrate"])) as repl:
                stdout, _stderr = repl.exec(self.live_calibration_setup_code(values), timeout=float(values["timeout"]))
                if stdout.strip():
                    last_status = stdout.strip().splitlines()[-1]

                def send_selected(valid: bool = True) -> None:
                    nonlocal last_status
                    x, y = dst_points[selected]
                    code = (
                        "_calib_send("
                        f"{bool(valid)!r}, {int(x)}, {int(y)}, "
                        f"hold_ms={int(values['hold_ms'])}, "
                        f"frame_hz={float(values['frame_hz'])})\n"
                    )
                    stdout, _stderr = repl.exec(code, timeout=max(3.0, float(values["hold_ms"]) / 1000.0 + 1.5))
                    last_status = stdout.strip().splitlines()[-1] if stdout.strip() else f"sent x={x} y={y}"

                send_selected(True)
                while True:

                    self.console.clear()
                    self.console.print(
                        Panel(
                            "选择 P1/P2/P3 的源中心点，方向键微调实际发送坐标，直到激光打到对应中心。\n"
                            "1-3 选点；方向键调 X/Y；+/- 改步长；Enter 重发；i 发 idle；q 保存；Esc 取消。",
                            title="三点中心校准",
                            border_style="green",
                        )
                    )

                    table = Table(title="三点校准坐标")
                    table.add_column("", style="cyan", no_wrap=True)
                    table.add_column("点", style="cyan")
                    table.add_column("源坐标", style="white")
                    table.add_column("发送坐标", style="white")
                    table.add_column("偏移", style="white")
                    for index, name in enumerate(point_names):
                        style = "reverse" if index == selected else ""
                        dx = dst_points[index][0] - src_points[index][0]
                        dy = dst_points[index][1] - src_points[index][1]
                        table.add_row(
                            ">" if index == selected else "",
                            name,
                            "{},{}".format(src_points[index][0], src_points[index][1]),
                            "{},{}".format(dst_points[index][0], dst_points[index][1]),
                            "{:+d},{:+d}".format(dx, dy),
                            style=style,
                        )
                    self.console.print(table)
                    self.console.print(f"[cyan]step={step}[/cyan]  [dim]{last_status}[/dim]")
                    self.console.print(f"calib-src-points: [bold]{points_to_text(src_points)}[/bold]")
                    self.console.print(f"calib-dst-points: [bold]{points_to_text(dst_points)}[/bold]")

                    key = read_key()
                    if not key:
                        continue
                    changed = False
                    if is_up(key):
                        dst_points[selected][1] -= step
                        changed = True
                    elif is_down(key):
                        dst_points[selected][1] += step
                        changed = True
                    elif is_left(key):
                        dst_points[selected][0] -= step
                        changed = True
                    elif is_right(key):
                        dst_points[selected][0] += step
                        changed = True
                    elif key in ("+", "="):
                        step += 1
                    elif key in ("-", "_"):
                        step = max(1, step - 1)
                    elif key in ("1", "2", "3"):
                        selected = int(key) - 1
                        changed = True
                    elif key.lower() == "c":
                        dst_points[selected] = list(src_points[selected])
                        changed = True
                    elif key.lower() == "i":
                        send_selected(False)
                    elif key in KEY_ENTER:
                        changed = True
                    elif key == KEY_ESCAPE:
                        cancelled = True
                        break
                    elif key.lower() == "q":
                        break
                    if changed:
                        send_selected(True)

                try:
                    repl.exec("_calib_close()\n", timeout=3.0)
                except Exception:
                    pass
        except RawReplError as exc:
            self.console.print(f"[red]三点中心校准失败：{exc}[/red]")
            return 2

        if cancelled:
            self.console.print("[yellow]已取消三点中心校准，配置未保存[/yellow]")
            return 0

        final_src = points_to_text(src_points)
        final_dst = points_to_text(dst_points)
        self.update_config(
            {
                "calib_mode": "three-point",
                "calib_src_points": final_src,
                "calib_dst_points": final_dst,
                "coord_width": int(values["coord_width"]),
                "coord_height": int(values["coord_height"]),
                "live_step": step,
            }
        )
        self.write_config()
        self.console.print(Panel.fit(f"{final_src}\n{final_dst}", title="已保存三点中心校准", border_style="green"))
        self.console.print(f"[green]已保存配置：{self.config_path}[/green]")
        return 0

    def manual_control(self) -> int:
        values = self.run_form(
            "方向键手动控制",
            [
                *self.repl_fields(timeout=30.0),
                *self.uart_fields(),
                FormField("x", "初始 X", DEFAULTS.manual_x, "int", step=1, min_value=0, max_value=65535),
                FormField("y", "初始 Y", DEFAULTS.manual_y, "int", step=1, min_value=0, max_value=65535),
                FormField("step", "移动步长", DEFAULTS.manual_step, "int", step=1, min_value=1),
                FormField("hold_ms", "每次发送毫秒", DEFAULTS.live_hold_ms, "int", step=20, min_value=20),
                FormField("frame_hz", "发送频率 Hz", DEFAULTS.live_frame_hz, "float", step=1.0, min_value=1.0),
            ],
        )
        if values is None:
            return 0

        x = clamp_int(int(values["x"]))
        y = clamp_int(int(values["y"]))
        step = int(values["step"])
        last_status = "准备连接 K230"
        self.remember_values(
            values,
            extra_map={"x": "manual_x", "y": "manual_y", "step": "manual_step", "frame_hz": "live_frame_hz", "hold_ms": "live_hold_ms"},
        )

        if self.dry_run:
            self.console.print("[yellow]演练模式：方向键手动控制不会连接 K230[/yellow]")
            self.console.print(f"x={x} y={y} step={step}")
            return 0

        port = self.resolve_live_port(values)
        self.console.print(Panel.fit(f"连接 {port} 并初始化 K230 UART...", title="方向键手动控制", border_style="cyan"))
        try:
            with K230RawRepl(port, baudrate=int(values["baudrate"])) as repl:
                stdout, _stderr = repl.exec(self.live_calibration_setup_code(values), timeout=float(values["timeout"]))
                if stdout:
                    last_status = stdout.strip().splitlines()[-1]

                def send_point(valid: bool = True) -> None:
                    nonlocal last_status
                    code = (
                        "_calib_send("
                        f"{bool(valid)!r}, {int(x)}, {int(y)}, "
                        f"hold_ms={int(values['hold_ms'])}, "
                        f"frame_hz={float(values['frame_hz'])})\n"
                    )
                    stdout, _stderr = repl.exec(code, timeout=max(3.0, float(values["hold_ms"]) / 1000.0 + 1.5))
                    last_status = stdout.strip().splitlines()[-1] if stdout.strip() else f"sent x={x} y={y}"

                send_point(True)
                while True:
                    self.console.clear()
                    self.console.print(
                        Panel(
                            "方向键移动目标点并立即发送；+/- 改步长；c 回中心；i 发 idle；Enter 重发；q 保存并退出。\n"
                            "如果实际方向反了，先记下来，后面可以在 TI 侧或坐标映射里反向。",
                            title="方向键手动控制",
                            border_style="green",
                        )
                    )
                    table = Table(title="当前发送点")
                    table.add_column("X", style="cyan")
                    table.add_column("Y", style="cyan")
                    table.add_column("步长", style="white")
                    table.add_row(str(x), str(y), str(step))
                    self.console.print(table)
                    self.console.print(f"[dim]{last_status}[/dim]")

                    key = read_key()
                    changed = False
                    if is_left(key):
                        x = clamp_int(x - step)
                        changed = True
                    elif is_right(key):
                        x = clamp_int(x + step)
                        changed = True
                    elif is_up(key):
                        y = clamp_int(y - step)
                        changed = True
                    elif is_down(key):
                        y = clamp_int(y + step)
                        changed = True
                    elif key in ("+", "="):
                        step += 1
                    elif key in ("-", "_"):
                        step = max(1, step - 1)
                    elif key.lower() == "c":
                        x = int(DEFAULTS.coord_width) // 2
                        y = int(DEFAULTS.coord_height) // 2
                        changed = True
                    elif key.lower() == "i":
                        send_point(False)
                    elif key in KEY_ENTER:
                        changed = True
                    elif key in ("q", KEY_ESCAPE):
                        break
                    if changed:
                        send_point(True)

                try:
                    repl.exec("_calib_close()\n", timeout=3.0)
                except Exception:
                    pass
        except RawReplError as exc:
            self.console.print(f"[red]方向键手动控制失败：{exc}[/red]")
            return 2

        self.update_config({"manual_x": x, "manual_y": y, "manual_step": step})
        self.write_config()
        self.console.print(Panel.fit(f"x={x} y={y} step={step}", title="已保存手动控制点", border_style="green"))
        return 0

    def center_offset_calibration(self) -> int:
        values = self.run_form(
            "KPU 实时中心偏移校准",
            [
                *self.repl_fields(timeout=24 * 60 * 60),
                *self.uart_fields(),
                FormField("kmodel", "板端 kmodel 路径", DEFAULTS.board_kmodel),
                FormField("task_type", "任务类型", DEFAULTS.kpu_task_type, "choice", choices=("segment", "detect")),
                FormField("hz", "发送频率 Hz", DEFAULTS.kpu_hz, "float", step=1.0, min_value=1.0),
                FormField("conf", "置信度阈值", DEFAULTS.kpu_conf, "float", step=0.05, min_value=0.0, max_value=1.0),
                FormField("width", "摄像头宽", DEFAULTS.kpu_width, "int", step=32, min_value=64),
                FormField("height", "摄像头高", DEFAULTS.kpu_height, "int", step=32, min_value=64),
                FormField("model_width", "模型输入宽", DEFAULTS.kpu_model_width, "int", step=32, min_value=32),
                FormField("model_height", "模型输入高", DEFAULTS.kpu_model_height, "int", step=32, min_value=32),
                FormField("coord_width", "发送坐标宽", DEFAULTS.coord_width, "int", step=32, min_value=1),
                FormField("coord_height", "发送坐标高", DEFAULTS.coord_height, "int", step=32, min_value=1),
                FormField("aim_offset_x", "当前偏移 X", DEFAULTS.aim_offset_x, "int", step=1),
                FormField("aim_offset_y", "当前偏移 Y", DEFAULTS.aim_offset_y, "int", step=1),
                FormField("display_mode", "板端显示模式", DEFAULTS.display_mode, "choice", choices=("lcd", "hdmi", "lt9611", "st7701", "hx8399")),
                FormField("draw_on_board", "板端画框", DEFAULTS.draw_on_board, "bool"),
                FormField("step", "移动步长", DEFAULTS.live_step, "int", step=1, min_value=1),
            ],
        )
        if values is None:
            return 0

        offset_x = int(values["aim_offset_x"])
        offset_y = int(values["aim_offset_y"])
        step = int(values["step"])
        state = {
            "status": "准备连接 K230",
            "frame": "-",
            "aim": "等待 KPU 输出",
            "offset": f"{offset_x},{offset_y}",
            "detections": "0",
        }
        cancelled = False
        line_buffer = ""
        done = threading.Event()
        error: list[BaseException] = []
        self.remember_values(
            values,
            extra_map={
                "kmodel": "board_kmodel",
                "task_type": "kpu_task_type",
                "hz": "kpu_hz",
                "conf": "kpu_conf",
                "width": "kpu_width",
                "height": "kpu_height",
                "model_width": "kpu_model_width",
                "model_height": "kpu_model_height",
                "step": "live_step",
            },
        )

        code = self.live_kpu_offset_code(values, offset_x, offset_y)
        if self.dry_run:
            self.console.print("[yellow]演练模式：KPU 中心校准不会连接 K230[/yellow]")
            self.console.print(f"offset=({offset_x}, {offset_y})")
            return 0

        def feed_stdout(chunk: bytes) -> None:
            nonlocal line_buffer
            text = chunk.decode("utf-8", "replace")
            line_buffer += text
            while "\n" in line_buffer:
                line, line_buffer = line_buffer.split("\n", 1)
                self.update_live_kpu_state(state, line.strip())

        def send_offset_delta(repl: K230RawRepl, dx: int, dy: int) -> None:
            repl.write(f"D {int(dx)} {int(dy)}\n".encode())

        def send_offset_absolute(repl: K230RawRepl, x_value: int, y_value: int) -> None:
            repl.write(f"O {int(x_value)} {int(y_value)}\n".encode())

        port = self.resolve_live_port(values)
        self.console.print(Panel.fit(f"连接 {port} 并启动 KPU 中心跟踪...", title="KPU 实时中心偏移校准", border_style="cyan"))
        try:
            with K230RawRepl(port, baudrate=int(values["baudrate"])) as repl:
                def runner() -> None:
                    try:
                        repl.exec_stream_callback(code, timeout=float(values["timeout"]), on_stdout=feed_stdout)
                    except BaseException as exc:
                        error.append(exc)
                    finally:
                        done.set()

                worker = threading.Thread(target=runner, daemon=True)
                worker.start()
                time.sleep(0.4)
                while not done.is_set():
                    self.console.clear()
                    self.console.print(
                        Panel(
                            "这里跑的是真实 KPU 中心跟踪；方向键会实时修改发送前的 aim_offset_x/y。\n"
                            "+/- 改步长；c 清零偏移；q 保存偏移并停止；Esc 取消并停止。",
                            title="KPU 实时中心偏移校准",
                            border_style="green",
                        )
                    )
                    table = Table(title="实时状态")
                    table.add_column("帧", style="cyan")
                    table.add_column("检测", style="cyan")
                    table.add_column("目标/发送", style="white")
                    table.add_column("偏移", style="white")
                    table.add_column("步长", style="white")
                    table.add_row(str(state["frame"]), str(state["detections"]), str(state["aim"]), f"{offset_x},{offset_y}", str(step))
                    self.console.print(table)
                    self.console.print(f"[dim]{state['status']}[/dim]")

                    key = read_key_timeout(0.2)
                    if not key:
                        continue
                    if is_left(key):
                        offset_x -= step
                        send_offset_delta(repl, -step, 0)
                    elif is_right(key):
                        offset_x += step
                        send_offset_delta(repl, step, 0)
                    elif is_up(key):
                        offset_y -= step
                        send_offset_delta(repl, 0, -step)
                    elif is_down(key):
                        offset_y += step
                        send_offset_delta(repl, 0, step)
                    elif key in ("+", "="):
                        step += 1
                    elif key in ("-", "_"):
                        step = max(1, step - 1)
                    elif key.lower() == "c":
                        offset_x = 0
                        offset_y = 0
                        send_offset_absolute(repl, 0, 0)
                    elif key == KEY_ESCAPE:
                        cancelled = True
                        repl.write(b"Q\n")
                        break
                    elif key.lower() == "q":
                        repl.write(b"Q\n")
                        break
                if not done.wait(4.0):
                    repl.write(b"\x03")
                    done.wait(8.0)
                if error and not isinstance(error[0], KeyboardInterrupt):
                    raise error[0]
        except RawReplError as exc:
            self.console.print(f"[red]中心点校准失败：{exc}[/red]")
            return 2

        if cancelled:
            self.console.print("[yellow]已取消中心点校准，配置未保存[/yellow]")
            return 0

        self.update_config(
            {
                "coord_width": int(values["coord_width"]),
                "coord_height": int(values["coord_height"]),
                "aim_offset_x": offset_x,
                "aim_offset_y": offset_y,
                "live_step": step,
            }
        )
        self.write_config()
        self.console.print(Panel.fit(f"aim_offset_x={offset_x}\naim_offset_y={offset_y}", title="已保存中心偏移", border_style="green"))
        return 0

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
        self.remember_values(values, extra_map={"hz": "red_hz", "width": "vision_width", "height": "vision_height"})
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
        self.remember_values(
            values,
            extra_map={
                "hz": "red_hz",
                "width": "vision_width",
                "height": "vision_height",
                "draw_duration": "draw_duration",
                "cycles": "draw_cycles",
            },
        )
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
        self.remember_values(
            values,
            extra_map={"width": "vision_width", "height": "vision_height", "output": "snapshot_output"},
        )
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
        self.remember_values(values, extra_map={"hz": "live_frame_hz"})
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
        self.remember_values(values)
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
            "k": self.kpu_snapshot,
            "a": self.kpu_paper_center,
            "c": self.kpu_center,
            "o": self.kpu_outline,
            "n": self.kpu_lower_outline,
            "t": self.target_from_profile,
            "z": self.center_offset_calibration,
            "b": self.live_calibration,
            "m": self.manual_control,
            "r": self.red_tracking,
            "v": self.board_vision,
            "s": self.snapshot,
            "p": self.test_points,
            "x": self.board_exec,
            "d": self.show_defaults,
            "w": self.save_current_config,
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
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="JSON config path")
    args = parser.parse_args(argv)
    return App(dry_run=args.dry_run, config_path=args.config).run()


if __name__ == "__main__":
    raise SystemExit(main())
