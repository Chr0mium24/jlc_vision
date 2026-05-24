from __future__ import annotations

import argparse
import base64
import re
import struct
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import serial
from serial.tools import list_ports


DEFAULT_BAUDRATE = 115200
DEFAULT_HZ = 25.0
DEFAULT_CENTER_X = 320
DEFAULT_CENTER_Y = 240
DEFAULT_STEP_X = 120
DEFAULT_STEP_Y = 90
K230_PORT_CANDIDATE = "CanMV"
BOARD_PAYLOAD_PATH = Path(__file__).resolve().parent.parent / "board" / "gimbal_uart_payload.py"
BOARD_VISION_PAYLOAD_PATH = Path(__file__).resolve().parent.parent / "board" / "vision_gimbal_payload.py"
BOARD_KPU_PAYLOAD_PATH = Path(__file__).resolve().parent.parent / "board" / "kpu_yolo_payload.py"
KPU_LABELS = ("circle", "triangle", "rectangle", "paper")
KPU_TARGET_LABELS = ("circle", "triangle", "rectangle")


def crc16_ccitt_false(data: bytes | bytearray) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def clamp_u16(value: int) -> int:
    return max(0, min(int(value), 0xFFFF))


def hex_bytes(data: bytes | bytearray) -> str:
    return " ".join(f"{byte:02X}" for byte in data)


class RawReplError(RuntimeError):
    pass


def is_board_keyboard_interrupt(text: str) -> bool:
    return "KeyboardInterrupt" in str(text)


class K230RawRepl:
    def __init__(self, port: str, baudrate: int = DEFAULT_BAUDRATE, timeout: float = 0.05) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.uart: serial.Serial | None = None

    def __enter__(self) -> "K230RawRepl":
        self.uart = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.timeout,
            write_timeout=1,
        )
        self.enter_raw_repl()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        if self.uart is not None:
            try:
                if _exc_type is not None:
                    self.uart.write(b"\x03")
                    time.sleep(0.2)
                    self.uart.read(1024)
                self.uart.write(b"\x02")
            finally:
                self.uart.close()

    def write(self, data: bytes) -> None:
        if self.uart is None:
            raise RawReplError("serial port is not open")
        self.uart.write(data)

    def read_some(self, max_bytes: int = 512) -> bytes:
        if self.uart is None:
            raise RawReplError("serial port is not open")
        return self.uart.read(max_bytes)

    def read_until(self, marker: bytes, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        data = bytearray()
        while time.monotonic() < deadline:
            chunk = self.read_some()
            if chunk:
                data.extend(chunk)
                if marker in data:
                    return bytes(data)
            else:
                time.sleep(0.02)
        raise RawReplError(f"timeout waiting for {marker!r}; got {data!r}")

    def enter_raw_repl(self) -> None:
        if self.uart is None:
            raise RawReplError("serial port is not open")
        self.uart.reset_input_buffer()
        self.write(b"\x03\x03")
        time.sleep(0.25)
        self.uart.reset_input_buffer()
        self.write(b"\x01")
        banner = self.read_until(b">", timeout=2.0)
        if b"raw REPL" not in banner and not banner.rstrip().endswith(b">"):
            raise RawReplError(f"unexpected raw REPL banner: {banner!r}")

    def exec(self, code: str, timeout: float) -> tuple[str, str]:
        encoded = code.encode("utf-8")
        for start in range(0, len(encoded), 128):
            self.write(encoded[start : start + 128])
            time.sleep(0.01)
        self.write(b"\x04")
        response = self.read_until(b"\x04>", timeout=timeout)
        if response.startswith(b"OK"):
            response = response[2:]
        parts = response.split(b"\x04")
        stdout = parts[0].decode("utf-8", "replace") if parts else ""
        stderr = parts[1].decode("utf-8", "replace") if len(parts) > 1 else ""
        if stderr.strip():
            raise RawReplError(stderr.strip())
        return stdout, stderr

    def exec_stream(self, code: str, timeout: float) -> None:
        self.exec_stream_callback(code, timeout=timeout)

    def exec_stream_callback(
        self,
        code: str,
        timeout: float,
        on_stdout: Callable[[bytes], None] | None = None,
    ) -> None:
        encoded = code.encode("utf-8")
        for start in range(0, len(encoded), 128):
            self.write(encoded[start : start + 128])
            time.sleep(0.01)
        self.write(b"\x04")

        ack_deadline = time.monotonic() + min(max(timeout, 1.0), 10.0)
        data = bytearray()
        while time.monotonic() < ack_deadline:
            chunk = self.read_some()
            if chunk:
                data.extend(chunk)
                index = data.find(b"OK")
                if index >= 0:
                    remainder = bytes(data[index + 2 :])
                    self._stream_raw_repl_response(remainder, timeout=timeout, on_stdout=on_stdout)
                    return
            else:
                time.sleep(0.02)
        raise RawReplError(f"timeout waiting for raw REPL OK; got {bytes(data)!r}")

    def _stream_raw_repl_response(
        self,
        initial: bytes,
        timeout: float,
        on_stdout: Callable[[bytes], None] | None = None,
    ) -> None:
        deadline = time.monotonic() + timeout
        stderr = bytearray()
        stdout_buf = bytearray()
        phase = "stdout"
        done = False
        interrupted = False

        def flush_stdout() -> None:
            if not stdout_buf:
                return
            chunk = bytes(stdout_buf)
            if on_stdout is not None:
                on_stdout(chunk)
            elif hasattr(sys.stdout, "buffer"):
                sys.stdout.buffer.write(chunk)
            else:
                sys.stdout.write(chunk.decode("utf-8", "replace"))
            if on_stdout is None:
                sys.stdout.flush()
            stdout_buf.clear()

        def process(chunk: bytes) -> bool:
            nonlocal phase
            for byte in chunk:
                if phase == "stdout":
                    if byte == 0x04:
                        flush_stdout()
                        phase = "stderr"
                    else:
                        stdout_buf.append(byte)
                elif phase == "stderr":
                    if byte == 0x04:
                        phase = "prompt"
                    else:
                        stderr.append(byte)
                elif phase == "prompt" and byte == ord(">"):
                    return True
            flush_stdout()
            return False

        if initial:
            done = process(initial)
        while not done:
            try:
                if time.monotonic() >= deadline:
                    raise RawReplError(f"timeout waiting for streamed raw REPL result; stderr={bytes(stderr)!r}")
                chunk = self.read_some()
                if chunk:
                    done = process(chunk)
                else:
                    time.sleep(0.02)
            except KeyboardInterrupt:
                if interrupted:
                    raise
                interrupted = True
                print("\nstopping K230 board program...", file=sys.stderr)
                self.write(b"\x03")
                deadline = time.monotonic() + 10.0

        flush_stdout()
        text = stderr.decode("utf-8", "replace").strip()
        if text:
            if interrupted and is_board_keyboard_interrupt(text):
                return
            raise RawReplError(text)


@dataclass
class FrameBuilder:
    seq: int = 0

    def target_frame(self, valid: bool, x: int = 0, y: int = 0) -> bytes:
        x = clamp_u16(x)
        y = clamp_u16(y)
        frame = bytearray(8)
        frame[0] = 0xA5
        frame[1] = 0x5A
        frame[2] = self.seq & 0xFF
        frame[3] = 0x01 if valid else 0x00
        frame[4] = x & 0xFF
        frame[5] = (x >> 8) & 0xFF
        frame[6] = y & 0xFF
        frame[7] = (y >> 8) & 0xFF
        crc = crc16_ccitt_false(frame)
        frame.append(crc & 0xFF)
        frame.append((crc >> 8) & 0xFF)
        self.seq = (self.seq + 1) & 0xFF
        return bytes(frame)


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def open_uart(args: argparse.Namespace) -> serial.Serial:
    return serial.Serial(
        port=args.port,
        baudrate=args.baudrate,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=0,
        write_timeout=1,
    )


def send_for_duration(
    uart: serial.Serial,
    builder: FrameBuilder,
    valid: bool,
    x: int,
    y: int,
    duration: float,
    hz: float,
) -> int:
    interval = 1.0 / hz
    deadline = time.monotonic() + duration
    count = 0
    while time.monotonic() < deadline:
        uart.write(builder.target_frame(valid, x, y))
        count += 1
        time.sleep(interval)
    return count


def command_list(_args: argparse.Namespace) -> int:
    ports = list(list_ports.comports())
    if not ports:
        print("no serial ports found")
        return 1

    for port in ports:
        print(f"{port.device}\t{port.description}\t{port.hwid}")
    return 0


def find_canmv_port() -> str | None:
    for port in list_ports.comports():
        text = " ".join(str(part) for part in (port.device, port.description, port.hwid))
        if K230_PORT_CANDIDATE.lower() in text.lower():
            return port.device
    return None


def resolve_board_port(args: argparse.Namespace) -> str:
    if args.port:
        return args.port
    port = find_canmv_port()
    if port is None:
        raise RawReplError("CanMV serial port not found; pass --port explicitly")
    return port


def read_board_payload() -> str:
    if not BOARD_PAYLOAD_PATH.exists():
        raise RawReplError(f"board payload not found: {BOARD_PAYLOAD_PATH}")
    return BOARD_PAYLOAD_PATH.read_text(encoding="utf-8")


def read_board_vision_payload() -> str:
    if not BOARD_VISION_PAYLOAD_PATH.exists():
        raise RawReplError(f"board vision payload not found: {BOARD_VISION_PAYLOAD_PATH}")
    return BOARD_VISION_PAYLOAD_PATH.read_text(encoding="utf-8")


def read_board_kpu_payload() -> str:
    if not BOARD_KPU_PAYLOAD_PATH.exists():
        raise RawReplError(f"board KPU payload not found: {BOARD_KPU_PAYLOAD_PATH}")
    return BOARD_KPU_PAYLOAD_PATH.read_text(encoding="utf-8")


def run_board_code(args: argparse.Namespace, code: str, timeout: float) -> str:
    port = resolve_board_port(args)
    with K230RawRepl(port, baudrate=args.baudrate) as repl:
        stdout, _stderr = repl.exec(code, timeout=timeout)
    return stdout


def stream_board_code(args: argparse.Namespace, code: str, timeout: float) -> None:
    port = resolve_board_port(args)
    with K230RawRepl(port, baudrate=args.baudrate) as repl:
        repl.exec_stream(code, timeout=timeout)


def stream_board_code_callback(
    args: argparse.Namespace,
    code: str,
    timeout: float,
    on_stdout: Callable[[bytes], None],
) -> None:
    port = resolve_board_port(args)
    with K230RawRepl(port, baudrate=args.baudrate) as repl:
        repl.exec_stream_callback(code, timeout=timeout, on_stdout=on_stdout)


def upload_file_to_board(args: argparse.Namespace) -> None:
    source = args.source
    if not source.is_file():
        raise RawReplError(f"source file not found: {source}")

    total = source.stat().st_size
    chunk_size = max(1024, int(args.chunk_size))
    timeout = args.timeout or 30.0
    dest = args.dest
    port = resolve_board_port(args)

    print(f"upload {source} -> {dest} ({total} bytes) via {port}")
    with K230RawRepl(port, baudrate=args.baudrate) as repl:
        init_code = (
            "import os\n"
            f"path={dest!r}\n"
            "try:\n"
            "    os.remove(path)\n"
            "except Exception:\n"
            "    pass\n"
            "f=open(path,'wb')\n"
            "f.close()\n"
            "print('UPLOAD_START path={} size=0'.format(path))\n"
        )
        stdout, _stderr = repl.exec(init_code, timeout=timeout)
        print_board_stdout(stdout)

        sent = 0
        with source.open("rb") as f:
            for index, chunk in enumerate(iter(lambda: f.read(chunk_size), b"")):
                encoded = base64.b64encode(chunk).decode("ascii")
                code = (
                    "import ubinascii\n"
                    f"path={dest!r}\n"
                    f"data=ubinascii.a2b_base64({encoded!r})\n"
                    "f=open(path,'ab')\n"
                    "written=f.write(data)\n"
                    "f.close()\n"
                    f"print('UPLOAD_CHUNK index={index} bytes={{}}'.format(written))\n"
                )
                repl.exec(code, timeout=timeout)
                sent += len(chunk)
                print(f"\ruploaded {sent}/{total} bytes ({sent / max(total, 1):.1%})", end="", flush=True)
        print()

        done_code = (
            "import os\n"
            f"path={dest!r}\n"
            "size=os.stat(path)[6]\n"
            "print('UPLOAD_DONE path={} size={}'.format(path, size))\n"
        )
        stdout, _stderr = repl.exec(done_code, timeout=timeout)
        print_board_stdout(stdout)


def print_board_stdout(stdout: str) -> None:
    if stdout:
        print(stdout, end="" if stdout.endswith("\n") else "\n")


def board_run_call(args: argparse.Namespace, mode: str) -> str:
    payload = read_board_payload()
    call = (
        "run("
        f"mode={mode!r}, "
        f"x={getattr(args, 'x', DEFAULT_CENTER_X)!r}, "
        f"y={getattr(args, 'y', DEFAULT_CENTER_Y)!r}, "
        f"center_x={getattr(args, 'center_x', DEFAULT_CENTER_X)!r}, "
        f"center_y={getattr(args, 'center_y', DEFAULT_CENTER_Y)!r}, "
        f"step_x={getattr(args, 'step_x', DEFAULT_STEP_X)!r}, "
        f"step_y={getattr(args, 'step_y', DEFAULT_STEP_Y)!r}, "
        f"duration_ms={int(getattr(args, 'duration', 3.0) * 1000)!r}, "
        f"hold_ms={int(getattr(args, 'hold', 0.9) * 1000)!r}, "
        f"cycles={getattr(args, 'cycles', 3)!r}, "
        f"frame_hz={int(getattr(args, 'hz', DEFAULT_HZ))!r}, "
        f"idle_at_end={getattr(args, 'idle_at_end', True)!r}, "
        f"tx_pin={args.tx_pin!r}, "
        f"rx_pin={args.rx_pin!r}, "
        f"uart_port={args.uart_port!r}, "
        f"tx_function={args.tx_function!r}, "
        f"rx_function={args.rx_function!r}, "
        f"baudrate={args.ti_baudrate!r}"
        ")"
    )
    timeout = args.timeout
    if timeout is None:
        if mode in ("sweep", "square"):
            timeout = max(8.0, args.cycles * len(list(iter_sweep_points(args))) * args.hold + 5.0)
        else:
            timeout = max(8.0, getattr(args, "duration", 3.0) + 5.0)
    return run_board_code(args, payload + "\n" + call + "\n", timeout=timeout)


def build_board_vision_code(args: argparse.Namespace) -> str:
    payload = read_board_vision_payload()
    call = (
        "run_vision("
        f"mode={args.mode!r}, "
        f"shape={args.shape!r}, "
        f"duration_ms={int(args.duration * 1000)!r}, "
        f"draw_duration_ms={int(args.draw_duration * 1000)!r}, "
        f"cycles={args.cycles!r}, "
        f"frame_hz={args.hz!r}, "
        f"width={args.width!r}, "
        f"height={args.height!r}, "
        f"coord_width={args.coord_width!r}, "
        f"coord_height={args.coord_height!r}, "
        f"pixformat={args.pixformat!r}, "
        f"page_mode={args.page_mode!r}, "
        f"lower_gap_ratio={args.lower_gap_ratio!r}, "
        f"white_l_min={args.white_l_min!r}, "
        f"black_l_max={args.black_l_max!r}, "
        f"lab_ab_limit={args.lab_ab_limit!r}, "
        f"min_page_area_ratio={args.min_page_area_ratio!r}, "
        f"circle_points={args.circle_points!r}, "
        f"red_r_min={args.red_r_min!r}, "
        f"red_g_max={args.red_g_max!r}, "
        f"red_b_max={args.red_b_max!r}, "
        f"red_diff_min={args.red_diff_min!r}, "
        f"red_ratio_min={args.red_ratio_min!r}, "
        f"red_min_area_ratio={args.red_min_area_ratio!r}, "
        f"red_scan_step={args.red_scan_step!r}, "
        f"debug_interval_ms={int(args.debug_interval * 1000)!r}, "
        f"debug={args.debug!r}, "
        f"warmup_ms={int(args.warmup * 1000)!r}, "
        f"tx_pin={args.tx_pin!r}, "
        f"rx_pin={args.rx_pin!r}, "
        f"uart_port={args.uart_port!r}, "
        f"tx_function={args.tx_function!r}, "
        f"rx_function={args.rx_function!r}, "
        f"baudrate={args.ti_baudrate!r}"
        ")"
    )
    return payload + "\n" + call + "\n"


def board_vision_timeout(args: argparse.Namespace) -> float:
    timeout = args.timeout
    if timeout is None:
        runs_forever = args.duration == 0 and (args.mode in ("center", "red") or args.cycles == 0)
        if runs_forever:
            timeout = 24 * 60 * 60
        elif args.mode == "draw":
            expected = max(args.duration, 0.0) + max(args.cycles, 1) * args.draw_duration
            timeout = max(30.0, expected + 15.0)
        else:
            timeout = max(30.0, args.duration + 15.0)
    return timeout


def board_vision_run_call(args: argparse.Namespace) -> str:
    return run_board_code(args, build_board_vision_code(args), timeout=board_vision_timeout(args))


def board_vision_stream_call(args: argparse.Namespace) -> None:
    stream_board_code(args, build_board_vision_code(args), timeout=board_vision_timeout(args))


def board_vision_snapshot_call(args: argparse.Namespace) -> str:
    payload = read_board_vision_payload()
    call = (
        "capture_debug_snapshot("
        f"mode={args.mode!r}, "
        f"shape={args.shape!r}, "
        f"width={args.width!r}, "
        f"height={args.height!r}, "
        f"pixformat={args.pixformat!r}, "
        f"page_mode={args.page_mode!r}, "
        f"lower_gap_ratio={args.lower_gap_ratio!r}, "
        f"white_l_min={args.white_l_min!r}, "
        f"black_l_max={args.black_l_max!r}, "
        f"lab_ab_limit={args.lab_ab_limit!r}, "
        f"min_page_area_ratio={args.min_page_area_ratio!r}, "
        f"circle_points={args.circle_points!r}, "
        f"red_r_min={args.red_r_min!r}, "
        f"red_g_max={args.red_g_max!r}, "
        f"red_b_max={args.red_b_max!r}, "
        f"red_diff_min={args.red_diff_min!r}, "
        f"red_ratio_min={args.red_ratio_min!r}, "
        f"red_min_area_ratio={args.red_min_area_ratio!r}, "
        f"red_scan_step={args.red_scan_step!r}, "
        f"warmup_ms={int(args.warmup * 1000)!r}, "
        f"max_output_width={args.max_output_width!r}"
        ")"
    )
    timeout = args.timeout or max(45.0, args.width * args.height / 2500.0)
    return run_board_code(args, payload + "\n" + call + "\n", timeout=timeout)


def build_board_kpu_code(args: argparse.Namespace) -> str:
    payload = read_board_kpu_payload()
    return payload + "\n" + build_board_kpu_call(args) + "\n"


def build_board_kpu_call(args: argparse.Namespace) -> str:
    labels = ",".join(args.labels)
    target_labels = ",".join(getattr(args, "target_labels", KPU_TARGET_LABELS))
    return (
        "run_kpu_yolo("
        f"kmodel_path={args.kmodel!r}, "
        f"labels={labels!r}, "
        f"target_labels={target_labels!r}, "
        f"duration_ms={int(args.duration * 1000)!r}, "
        f"frame_hz={args.hz!r}, "
        f"width={args.width!r}, "
        f"height={args.height!r}, "
        f"model_width={args.model_width!r}, "
        f"model_height={args.model_height!r}, "
        f"coord_width={getattr(args, 'coord_width', DEFAULT_CENTER_X * 2)!r}, "
        f"coord_height={getattr(args, 'coord_height', DEFAULT_CENTER_Y * 2)!r}, "
        f"task_type={args.task_type!r}, "
        f"conf_thresh={args.conf!r}, "
        f"nms_thresh={args.nms!r}, "
        f"mask_thresh={args.mask_thresh!r}, "
        f"max_boxes={args.max_boxes!r}, "
        f"display_mode={args.display_mode!r}, "
        f"draw_on_board={args.draw_on_board!r}, "
        f"aim_enabled={getattr(args, 'aim', False)!r}, "
        f"aim_mode={getattr(args, 'aim_mode', 'center')!r}, "
        f"corner_source={getattr(args, 'corner_source', 'auto')!r}, "
        f"outline_points={getattr(args, 'outline_points', 72)!r}, "
        f"triangle_direction={getattr(args, 'triangle_direction', 'up')!r}, "
        f"lower_gap_ratio={getattr(args, 'lower_gap_ratio', 0.0)!r}, "
        f"outline_open_loop={getattr(args, 'outline_open_loop', False)!r}, "
        f"outline_lock_margin={getattr(args, 'outline_lock_margin', 6)!r}, "
        f"outline_stable_frames={getattr(args, 'outline_stable_frames', 3)!r}, "
        f"outline_max_jump={getattr(args, 'outline_max_jump', 60)!r}, "
        f"outline_missing_hold_frames={getattr(args, 'outline_missing_hold_frames', 12)!r}, "
        f"calib_mode={getattr(args, 'calib_mode', 'none')!r}, "
        f"calib_src_points={getattr(args, 'calib_src_points', '')!r}, "
        f"calib_dst_points={getattr(args, 'calib_dst_points', '')!r}, "
        f"aim_offset_x={getattr(args, 'aim_offset_x', 0)!r}, "
        f"aim_offset_y={getattr(args, 'aim_offset_y', 0)!r}, "
        f"live_offset={getattr(args, 'live_offset', False)!r}, "
        f"laser_enabled={getattr(args, 'laser_enabled', False)!r}, "
        f"laser_pin={getattr(args, 'laser_pin', 42)!r}, "
        f"laser_active_high={getattr(args, 'laser_active_high', True)!r}, "
        f"laser_cycle_only={getattr(args, 'laser_cycle_only', True)!r}, "
        f"wait_start_button={getattr(args, 'wait_start_button', False)!r}, "
        f"start_button_pin={getattr(args, 'start_button_pin', 61)!r}, "
        f"start_button_active_low={getattr(args, 'start_button_active_low', True)!r}, "
        f"start_button_debounce_ms={getattr(args, 'start_button_debounce_ms', 30)!r}, "
        f"target_settle_ms={getattr(args, 'target_settle_ms', 3000)!r}, "
        f"search_while_unlocked={getattr(args, 'search_while_unlocked', False)!r}, "
        f"search_x={getattr(args, 'search_x', 400)!r}, "
        f"search_y={getattr(args, 'search_y', 240)!r}, "
        f"idle_at_end={getattr(args, 'idle_at_end', True)!r}, "
        f"tx_pin={getattr(args, 'tx_pin', 32)!r}, "
        f"rx_pin={getattr(args, 'rx_pin', 33)!r}, "
        f"uart_port={getattr(args, 'uart_port', 'UART3')!r}, "
        f"tx_function={getattr(args, 'tx_function', 'UART3_TXD')!r}, "
        f"rx_function={getattr(args, 'rx_function', 'UART3_RXD')!r}, "
        f"baudrate={getattr(args, 'ti_baudrate', DEFAULT_BAUDRATE)!r}, "
        f"debug_mode={int(args.debug)!r}"
        ")"
    )


def build_board_kpu_autostart_code(args: argparse.Namespace) -> str:
    payload = read_board_kpu_payload()
    call = build_board_kpu_call(args)
    guard = (
        "\n"
        "# JLC auto-start guard. Send Ctrl-C during the wait window to skip this boot.\n"
        "def _jlc_autostart_skip(path):\n"
        "    try:\n"
        "        os.stat(path)\n"
        "        return True\n"
        "    except Exception:\n"
        "        return False\n"
        "\n"
        "def _jlc_autostart_wait(seconds):\n"
        "    seconds = max(0.0, float(seconds))\n"
        "    if seconds <= 0.0:\n"
        "        return\n"
        "    duration_ms = int(seconds * 1000)\n"
        "    start = ticks_ms()\n"
        "    last_left = -1\n"
        "    print('JLC_AUTOSTART_WAIT seconds={} ctrl_c=skip'.format(seconds))\n"
        "    while ticks_diff(ticks_ms(), start) < duration_ms:\n"
        "        exitpoint_poll()\n"
        "        elapsed = ticks_diff(ticks_ms(), start)\n"
        "        left = max(0, int((duration_ms - elapsed + 999) / 1000))\n"
        "        if left != last_left:\n"
        "            last_left = left\n"
        "            print('JLC_AUTOSTART_COUNTDOWN seconds_left={}'.format(left))\n"
        "        sleep_ms(100)\n"
        "\n"
        "try:\n"
        f"    if _jlc_autostart_skip({args.skip_file!r}):\n"
        f"        print('JLC_AUTOSTART_SKIP file={args.skip_file}')\n"
        "    else:\n"
        f"        _jlc_autostart_wait({float(args.boot_wait)!r})\n"
        "        print('JLC_AUTOSTART_RUN')\n"
        f"        {call}\n"
        "except KeyboardInterrupt:\n"
        "    print('JLC_AUTOSTART_ABORT')\n"
        "except Exception as exc:\n"
        "    print('JLC_AUTOSTART_ERROR {}'.format(repr(exc)))\n"
        "    raise\n"
    )
    return (
        "# Auto-generated by jlc-gimbal-uart board-kpu-autostart.\n"
        "# Remove this file or create the skip file to disable boot-time aiming.\n"
        + payload
        + guard
    )


def build_board_kpu_snapshot_code(args: argparse.Namespace) -> str:
    payload = read_board_kpu_payload()
    labels = ",".join(args.labels)
    call = (
        "capture_kpu_snapshot("
        f"kmodel_path={args.kmodel!r}, "
        f"labels={labels!r}, "
        f"width={args.width!r}, "
        f"height={args.height!r}, "
        f"model_width={args.model_width!r}, "
        f"model_height={args.model_height!r}, "
        f"task_type={args.task_type!r}, "
        f"conf_thresh={args.conf!r}, "
        f"nms_thresh={args.nms!r}, "
        f"mask_thresh={args.mask_thresh!r}, "
        f"max_boxes={args.max_boxes!r}, "
        f"display_mode={args.display_mode!r}, "
        f"max_output_width={args.max_output_width!r}, "
        f"debug_mode={int(args.debug)!r}"
        ")"
    )
    return payload + "\n" + call + "\n"


def board_kpu_timeout(args: argparse.Namespace) -> float:
    if args.timeout is not None:
        return args.timeout
    if args.duration <= 0:
        return 24 * 60 * 60
    return max(30.0, args.duration + 20.0)


def board_kpu_snapshot_timeout(args: argparse.Namespace) -> float:
    if args.timeout is not None:
        return args.timeout
    scale = max(1, int(np.ceil(args.width / max(1, args.max_output_width))))
    out_w = int((args.width + scale - 1) // scale)
    out_h = int((args.height + scale - 1) // scale)
    return max(120.0, (out_w * out_h * 3) / 3200.0 + 45.0)


def board_kpu_snapshot_call(args: argparse.Namespace) -> str:
    return run_board_code(args, build_board_kpu_snapshot_code(args), timeout=board_kpu_snapshot_timeout(args))


def parse_key_values(line: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for part in line.split()[1:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        values[key] = value
    return values


def extract_debug_image_payload(stdout: str) -> tuple[str, int, int, bytes, dict[str, str]]:
    info_lines: list[str] = []
    image_lines: list[str] = []
    metadata: dict[str, str] = {}
    width: int | None = None
    height: int | None = None
    in_image = False

    for line in stdout.splitlines():
        if line.startswith("DEBUG_IMAGE_BEGIN"):
            values = parse_key_values(line)
            width = int(values["width"])
            height = int(values["height"])
            metadata = values
            in_image = True
            continue
        if line.startswith("DEBUG_IMAGE_END"):
            in_image = False
            continue
        if in_image:
            image_lines.append(line.strip())
        else:
            info_lines.append(line)

    if width is None or height is None or not image_lines:
        raise RawReplError("debug image payload not found in board output")

    rgb = base64.b64decode("".join(image_lines))
    expected = width * height * 3
    if len(rgb) != expected:
        raise RawReplError(f"debug image size mismatch: got {len(rgb)} bytes, expected {expected}")
    return "\n".join(info_lines), width, height, rgb, metadata


def extract_debug_image(stdout: str) -> tuple[str, int, int, bytes]:
    info, width, height, rgb, _metadata = extract_debug_image_payload(stdout)
    return info, width, height, rgb


def png_chunk(name: bytes, data: bytes) -> bytes:
    chunk = name + data
    return struct.pack(">I", len(data)) + chunk + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)


def write_png_rgb(path: Path, width: int, height: int, rgb: bytes) -> None:
    rows = []
    stride = width * 3
    for y in range(height):
        start = y * stride
        rows.append(b"\x00" + rgb[start : start + stride])
    payload = zlib.compress(b"".join(rows), level=6)
    data = b"\x89PNG\r\n\x1a\n"
    data += png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    data += png_chunk(b"IDAT", payload)
    data += png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def parse_key_value_line(line: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for key, value in re.findall(r"(\w+)=([^ \r\n]+)", line):
        values[key] = value
    return values


@dataclass
class KpuDetection:
    frame: int
    cls: int
    label: str
    conf: float
    x0: int
    y0: int
    x1: int
    y1: int


def parse_kpu_detections(text: str) -> list[KpuDetection]:
    detections: list[KpuDetection] = []
    for line in text.splitlines():
        if not line.startswith("JLC_DET "):
            continue
        values = parse_key_value_line(line)
        try:
            detections.append(
                KpuDetection(
                    frame=int(values.get("frame", "0")),
                    cls=int(values.get("cls", "0")),
                    label=values.get("label", "?"),
                    conf=float(values.get("conf", "0")),
                    x0=int(values.get("x0", "0")),
                    y0=int(values.get("y0", "0")),
                    x1=int(values.get("x1", "0")),
                    y1=int(values.get("y1", "0")),
                )
            )
        except ValueError:
            continue
    return detections


def kpu_class_color(class_id: int) -> tuple[int, int, int]:
    colors = ((87, 240, 162), (255, 204, 102), (255, 103, 95), (98, 174, 255))
    return colors[class_id % len(colors)]


def overlay_kpu_detections(
    rgb: bytes,
    width: int,
    height: int,
    detections: list[KpuDetection],
    source_width: int,
    source_height: int,
) -> bytes:
    image = np.frombuffer(rgb, dtype=np.uint8).reshape((height, width, 3)).copy()
    scale_x = width / max(1, int(source_width))
    scale_y = height / max(1, int(source_height))

    for det in detections:
        color = kpu_class_color(det.cls)
        x0 = int(round(det.x0 * scale_x))
        y0 = int(round(det.y0 * scale_y))
        x1 = int(round(det.x1 * scale_x))
        y1 = int(round(det.y1 * scale_y))
        x0 = max(0, min(width - 1, x0))
        y0 = max(0, min(height - 1, y0))
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        cv2.rectangle(image, (x0, y0), (x1, y1), color, 2)

        cx = int(round((det.x0 + det.x1) * 0.5 * scale_x))
        cy = int(round((det.y0 + det.y1) * 0.5 * scale_y))
        cx = max(0, min(width - 1, cx))
        cy = max(0, min(height - 1, cy))
        cv2.line(image, (max(0, cx - 8), cy), (min(width - 1, cx + 8), cy), color, 2, cv2.LINE_AA)
        cv2.line(image, (cx, max(0, cy - 8)), (cx, min(height - 1, cy + 8)), color, 2, cv2.LINE_AA)

        label = f"{det.label} {det.conf:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        text_x = x0
        text_y = max(text_h + 8, y0 - 5)
        cv2.rectangle(
            image,
            (text_x, text_y - text_h - baseline - 5),
            (min(width - 1, text_x + text_w + 8), min(height - 1, text_y + baseline + 3)),
            color,
            -1,
        )
        cv2.putText(
            image,
            label,
            (text_x + 4, text_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (18, 18, 18),
            1,
            cv2.LINE_AA,
        )

    return image.tobytes()


class KpuSerialGui:
    def __init__(
        self,
        *,
        window_name: str,
        frame_width: int,
        frame_height: int,
        max_canvas_width: int,
        max_canvas_height: int,
        labels: Iterable[str],
        echo: bool,
    ) -> None:
        self.window_name = window_name
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.max_canvas_width = max_canvas_width
        self.max_canvas_height = max_canvas_height
        self.labels = list(labels)
        self.echo = echo
        self.buffer = ""
        self.frame_id = -1
        self.fps = 0.0
        self.expected_count = 0
        self.detections: list[KpuDetection] = []
        self.status = "waiting for K230 KPU output"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        self.render()

    def close(self) -> None:
        cv2.destroyWindow(self.window_name)

    def feed_bytes(self, chunk: bytes) -> None:
        text = chunk.decode("utf-8", "replace")
        if self.echo:
            print(text, end="")
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self.handle_line(line.strip())
        self.render()

    def handle_line(self, line: str) -> None:
        if not line:
            return
        if line.startswith("JLC_KPU_START"):
            self.status = line
            return
        if line.startswith("JLC_KPU_STOP"):
            self.status = line
            return
        if line.startswith("JLC_WARN"):
            self.status = line
            return
        if line.startswith("JLC_KPU "):
            values = parse_key_value_line(line)
            self.frame_id = int(values.get("frame", self.frame_id))
            self.frame_width = int(values.get("width", self.frame_width))
            self.frame_height = int(values.get("height", self.frame_height))
            self.fps = float(values.get("fps", self.fps))
            self.expected_count = int(values.get("count", "0"))
            self.detections = []
            self.status = "running"
            return
        if line.startswith("JLC_DET "):
            values = parse_key_value_line(line)
            frame = int(values.get("frame", self.frame_id))
            if frame != self.frame_id:
                return
            self.detections.append(
                KpuDetection(
                    frame=frame,
                    cls=int(values.get("cls", "0")),
                    label=values.get("label", "?"),
                    conf=float(values.get("conf", "0")),
                    x0=int(values.get("x0", "0")),
                    y0=int(values.get("y0", "0")),
                    x1=int(values.get("x1", "0")),
                    y1=int(values.get("y1", "0")),
                )
            )

    def color_for_class(self, class_id: int) -> tuple[int, int, int]:
        colors = ((70, 220, 70), (40, 170, 255), (255, 120, 80), (220, 80, 220))
        return colors[class_id % len(colors)]

    def render(self) -> None:
        frame_w = max(1, int(self.frame_width))
        frame_h = max(1, int(self.frame_height))
        scale = min(self.max_canvas_width / frame_w, self.max_canvas_height / frame_h)
        scale = max(0.2, min(scale, 3.0))
        canvas_w = max(320, int(frame_w * scale))
        canvas_h = max(240, int(frame_h * scale))
        header_h = 58
        canvas = np.full((canvas_h + header_h, canvas_w, 3), (28, 28, 28), dtype=np.uint8)
        cv2.rectangle(canvas, (0, header_h), (canvas_w - 1, canvas_h + header_h - 1), (238, 238, 238), -1)

        header = (
            f"frame {self.frame_id} | {frame_w}x{frame_h} | fps {self.fps:.1f} | "
            f"detections {len(self.detections)}/{self.expected_count}"
        )
        cv2.putText(canvas, header, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.putText(canvas, self.status[:120], (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 205, 230), 1, cv2.LINE_AA)

        for det in self.detections:
            color = self.color_for_class(det.cls)
            x0 = int(det.x0 * scale)
            y0 = int(det.y0 * scale) + header_h
            x1 = int(det.x1 * scale)
            y1 = int(det.y1 * scale) + header_h
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
            label = f"{det.label} {det.conf:.2f}"
            (text_w, text_h), _base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            y_text = max(header_h + text_h + 6, y0)
            cv2.rectangle(canvas, (x0, y_text - text_h - 8), (x0 + text_w + 8, y_text + 4), color, -1)
            cv2.putText(canvas, label, (x0 + 4, y_text - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv2.LINE_AA)

        cv2.imshow(self.window_name, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            raise KeyboardInterrupt


def command_board_env(args: argparse.Namespace) -> int:
    payload = read_board_payload()
    stdout = run_board_code(args, payload + "\nprint_env()\ncheck_frame()\n", timeout=args.timeout or 10.0)
    print_board_stdout(stdout)
    return 0


def command_board_exec(args: argparse.Namespace) -> int:
    code = args.code
    if code == "-":
        code = sys.stdin.read()
    stdout = run_board_code(args, code, timeout=args.timeout or 10.0)
    print_board_stdout(stdout)
    return 0


def command_board_upload(args: argparse.Namespace) -> int:
    upload_file_to_board(args)
    return 0


def command_board_point(args: argparse.Namespace) -> int:
    print_board_stdout(board_run_call(args, "point"))
    return 0


def command_board_sweep(args: argparse.Namespace) -> int:
    print_board_stdout(board_run_call(args, "sweep"))
    return 0


def command_board_square(args: argparse.Namespace) -> int:
    print_board_stdout(board_run_call(args, "square"))
    return 0


def command_board_idle(args: argparse.Namespace) -> int:
    print_board_stdout(board_run_call(args, "idle"))
    return 0


def command_board_vision(args: argparse.Namespace) -> int:
    board_vision_stream_call(args)
    return 0


def command_board_vision_snapshot(args: argparse.Namespace) -> int:
    stdout = board_vision_snapshot_call(args)
    info, width, height, rgb = extract_debug_image(stdout)
    write_png_rgb(args.output, width, height, rgb)
    print_board_stdout(info)
    print(f"wrote {args.output} ({width}x{height})")
    return 0


def command_board_kpu_gui(args: argparse.Namespace) -> int:
    code = build_board_kpu_code(args)
    gui = KpuSerialGui(
        window_name=args.window_name,
        frame_width=args.width,
        frame_height=args.height,
        max_canvas_width=args.canvas_width,
        max_canvas_height=args.canvas_height,
        labels=args.labels,
        echo=args.echo,
    )
    try:
        stream_board_code_callback(args, code, timeout=board_kpu_timeout(args), on_stdout=gui.feed_bytes)
    finally:
        gui.close()
    return 0


def command_board_kpu_snapshot(args: argparse.Namespace) -> int:
    stdout = board_kpu_snapshot_call(args)
    info, width, height, rgb, metadata = extract_debug_image_payload(stdout)
    if args.overlay:
        source_width = int(metadata.get("source_width", args.width))
        source_height = int(metadata.get("source_height", args.height))
        rgb = overlay_kpu_detections(
            rgb,
            width,
            height,
            parse_kpu_detections(info),
            source_width,
            source_height,
        )
    write_png_rgb(args.output, width, height, rgb)
    print_board_stdout(info)
    overlay_text = " with overlay" if args.overlay else ""
    print(f"wrote {args.output} ({width}x{height}){overlay_text}")
    return 0


def command_board_kpu_aim(args: argparse.Namespace) -> int:
    args.aim = True
    code = build_board_kpu_code(args)
    stream_board_code(args, code, timeout=board_kpu_timeout(args))
    return 0


def command_board_kpu_autostart(args: argparse.Namespace) -> int:
    args.aim = True
    code = build_board_kpu_autostart_code(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(code, encoding="utf-8")
    print(f"wrote {args.output} ({len(code.encode('utf-8'))} bytes)")
    if args.upload:
        upload_args = argparse.Namespace(**vars(args))
        upload_args.source = args.output
        upload_args.dest = args.dest
        upload_file_to_board(upload_args)
        if args.clear_skip_file:
            set_board_autostart_skip(args, enabled=False)
    return 0


def set_board_autostart_skip(args: argparse.Namespace, enabled: bool) -> None:
    if enabled:
        code = (
            f"path={args.skip_file!r}\n"
            "f=open(path,'w')\n"
            "f.write('skip next boots until removed\\n')\n"
            "f.close()\n"
            "print('JLC_AUTOSTART_SKIP_SET path={}'.format(path))\n"
        )
    else:
        code = (
            "import os\n"
            f"path={args.skip_file!r}\n"
            "try:\n"
            "    os.remove(path)\n"
            "    print('JLC_AUTOSTART_SKIP_CLEAR path={}'.format(path))\n"
            "except Exception as exc:\n"
            "    print('JLC_AUTOSTART_SKIP_CLEAR path={} status=missing error={}'.format(path, repr(exc)))\n"
        )
    stdout = run_board_code(args, code, timeout=args.timeout or 10.0)
    print_board_stdout(stdout)


def command_board_kpu_autostart_disable(args: argparse.Namespace) -> int:
    set_board_autostart_skip(args, enabled=True)
    return 0


def command_board_kpu_autostart_enable(args: argparse.Namespace) -> int:
    set_board_autostart_skip(args, enabled=False)
    return 0


def command_frame(args: argparse.Namespace) -> int:
    builder = FrameBuilder(seq=args.seq)
    print(hex_bytes(builder.target_frame(args.valid, args.x, args.y)))
    return 0


def command_point(args: argparse.Namespace) -> int:
    builder = FrameBuilder(seq=args.seq)
    with open_uart(args) as uart:
        print(f"send point port={args.port} x={args.x} y={args.y} hz={args.hz:g} duration={args.duration:g}s")
        sent = send_for_duration(uart, builder, True, args.x, args.y, args.duration, args.hz)
        if args.idle_at_end:
            uart.write(builder.target_frame(False, 0, 0))
        print(f"sent {sent} frames")
    return 0


def iter_sweep_points(args: argparse.Namespace) -> Iterable[tuple[str, int, int]]:
    cx = args.center_x
    cy = args.center_y
    sx = args.step_x
    sy = args.step_y
    yield "center", cx, cy
    yield "left", cx - sx, cy
    yield "center", cx, cy
    yield "right", cx + sx, cy
    yield "center", cx, cy
    yield "up", cx, cy - sy
    yield "center", cx, cy
    yield "down", cx, cy + sy


def iter_square_points(args: argparse.Namespace) -> Iterable[tuple[str, int, int]]:
    cx = args.center_x
    cy = args.center_y
    sx = args.step_x
    sy = args.step_y
    yield "top-left", cx - sx, cy - sy
    yield "top-right", cx + sx, cy - sy
    yield "bottom-right", cx + sx, cy + sy
    yield "bottom-left", cx - sx, cy + sy


def run_pattern(args: argparse.Namespace, points: Iterable[tuple[str, int, int]]) -> int:
    builder = FrameBuilder(seq=args.seq)
    pattern = list(points)
    cycles = args.cycles
    cycle_index = 0

    with open_uart(args) as uart:
        print(f"send pattern port={args.port} hz={args.hz:g} hold={args.hold:g}s cycles={cycles}")
        try:
            while cycles == 0 or cycle_index < cycles:
                cycle_index += 1
                for name, x, y in pattern:
                    print(f"{name}: x={x} y={y}")
                    send_for_duration(uart, builder, True, x, y, args.hold, args.hz)
        except KeyboardInterrupt:
            print("\ninterrupted")
        finally:
            if args.idle_at_end:
                uart.write(builder.target_frame(False, 0, 0))
    return 0


def command_sweep(args: argparse.Namespace) -> int:
    return run_pattern(args, iter_sweep_points(args))


def command_square(args: argparse.Namespace) -> int:
    return run_pattern(args, iter_square_points(args))


def command_idle(args: argparse.Namespace) -> int:
    builder = FrameBuilder(seq=args.seq)
    with open_uart(args) as uart:
        print(f"send idle port={args.port} hz={args.hz:g} duration={args.duration:g}s")
        sent = send_for_duration(uart, builder, False, 0, 0, args.duration, args.hz)
        print(f"sent {sent} frames")
    return 0


def add_serial_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--port", required=True, help="serial port, for example /dev/cu.usbserial-XXXX")
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE)
    parser.add_argument("--seq", type=int, default=0, help="initial frame sequence number")


def add_rate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hz", type=positive_float, default=DEFAULT_HZ)


def add_point_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--x", type=int, default=DEFAULT_CENTER_X)
    parser.add_argument("--y", type=int, default=DEFAULT_CENTER_Y)


def add_pattern_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--center-x", type=int, default=DEFAULT_CENTER_X)
    parser.add_argument("--center-y", type=int, default=DEFAULT_CENTER_Y)
    parser.add_argument("--step-x", type=int, default=DEFAULT_STEP_X)
    parser.add_argument("--step-y", type=int, default=DEFAULT_STEP_Y)
    parser.add_argument("--hold", type=positive_float, default=0.9, help="seconds to hold each point")
    parser.add_argument("--cycles", type=non_negative_int, default=3, help="0 means loop until Ctrl-C")
    parser.add_argument("--idle-at-end", action=argparse.BooleanOptionalAction, default=True)


def add_board_repl_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--port", help="K230 MicroPython USB serial port; auto-detects CanMV when omitted")
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE, help="K230 MicroPython REPL baudrate")
    parser.add_argument("--timeout", type=positive_float, default=None, help="raw REPL exec timeout in seconds")


def add_board_uart_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tx-pin", type=int, default=32)
    parser.add_argument("--rx-pin", type=int, default=33)
    parser.add_argument("--uart-port", default="UART3")
    parser.add_argument("--tx-function", default="UART3_TXD")
    parser.add_argument("--rx-function", default="UART3_RXD")
    parser.add_argument("--ti-baudrate", type=int, default=DEFAULT_BAUDRATE)


def add_laser_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--laser-enabled",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="control a K230 GPIO-powered laser during board-kpu-aim",
    )
    parser.add_argument(
        "--laser-pin",
        type=int,
        default=42,
        help="K230 GPIO pin used to power the laser",
    )
    parser.add_argument(
        "--laser-active-high",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="GPIO high means laser on; use --no-laser-active-high for active-low wiring",
    )
    parser.add_argument(
        "--laser-cycle-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="for outline modes, turn the laser off after one completed outline cycle",
    )


def add_aim_start_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--wait-start-button",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="wait for the K230 user button before starting board-side aiming",
    )
    parser.add_argument("--start-button-pin", type=int, default=61, help="K230 GPIO pin for the user start button")
    parser.add_argument(
        "--start-button-active-low",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="button reads low when pressed",
    )
    parser.add_argument(
        "--start-button-debounce-ms",
        type=non_negative_int,
        default=30,
        help="button debounce time in milliseconds",
    )
    parser.add_argument(
        "--target-settle-ms",
        type=non_negative_int,
        default=3000,
        help="wait this long after outline lock before enabling the laser",
    )
    parser.add_argument(
        "--search-while-unlocked",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="send a valid fallback point while target/outline is not locked",
    )
    parser.add_argument("--search-x", type=int, default=400, help="fallback X coordinate sent while unlocked")
    parser.add_argument("--search-y", type=int, default=240, help="fallback Y coordinate sent while unlocked")


def add_red_tracking_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--red-r-min", type=int, default=90, help="minimum red channel value for red tracking")
    parser.add_argument("--red-g-max", type=int, default=165, help="maximum green channel value for red tracking")
    parser.add_argument("--red-b-max", type=int, default=165, help="maximum blue channel value for red tracking")
    parser.add_argument("--red-diff-min", type=int, default=35, help="minimum red dominance over green and blue")
    parser.add_argument("--red-ratio-min", type=int, default=160, help="minimum red-to-green and red-to-blue ratio percent")
    parser.add_argument("--red-min-area-ratio", type=non_negative_float, default=0.0006)
    parser.add_argument("--red-scan-step", type=positive_int, default=16, help="pixel sampling stride for red tracking")


def add_kpu_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--kmodel", default="/sdcard/best_320.kmodel")
    parser.add_argument("--labels", nargs="+", default=list(KPU_LABELS))
    parser.add_argument("--target-labels", nargs="+", default=list(KPU_TARGET_LABELS))
    parser.add_argument("--duration", type=non_negative_float, default=0.0, help="seconds; 0 runs until q/Esc/Ctrl-C")
    parser.add_argument("--width", type=positive_int, default=640)
    parser.add_argument("--height", type=positive_int, default=360)
    parser.add_argument("--model-width", type=positive_int, default=320)
    parser.add_argument("--model-height", type=positive_int, default=320)
    parser.add_argument("--coord-width", type=positive_int, default=640, help="coordinate width sent to TI")
    parser.add_argument("--coord-height", type=positive_int, default=480, help="coordinate height sent to TI")
    parser.add_argument("--task-type", choices=("detect", "segment"), default="segment")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--mask-thresh", type=float, default=0.5)
    parser.add_argument("--max-boxes", type=positive_int, default=10)
    parser.add_argument("--aim-mode", choices=("center", "outline", "lower-outline", "corner"), default="center")
    parser.add_argument("--corner-source", choices=("auto", "bbox", "contour", "image-contour"), default="auto")
    parser.add_argument("--outline-points", type=positive_int, default=72)
    parser.add_argument(
        "--triangle-direction",
        choices=("up", "down", "left", "right"),
        default="up",
        help="triangle orientation used when drawing from bbox templates",
    )
    parser.add_argument(
        "--lower-gap-ratio",
        type=float,
        default=0.0,
        help="extra A4-height gap between upper paper and lower UV paper for lower-outline",
    )
    parser.add_argument(
        "--outline-open-loop",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="lock the first valid outline path, then send its points without recomputing from later detections",
    )
    parser.add_argument(
        "--outline-lock-margin",
        type=non_negative_int,
        default=6,
        help="reject open-loop outline lock when target or paper bbox is within this many pixels of the image edge",
    )
    parser.add_argument(
        "--outline-stable-frames",
        type=positive_int,
        default=3,
        help="require this many similar outline frames before accepting a new outline path",
    )
    parser.add_argument(
        "--outline-max-jump",
        type=non_negative_int,
        default=60,
        help="hold the previous outline path when the new output path jumps by more than this many coordinate pixels; 0 disables",
    )
    parser.add_argument(
        "--outline-missing-hold-frames",
        type=non_negative_int,
        default=12,
        help="keep sending the previous outline path for this many frames after a transient target/path loss",
    )
    parser.add_argument("--aim-offset-x", type=int, default=0, help="constant X offset applied before UART send")
    parser.add_argument("--aim-offset-y", type=int, default=0, help="constant Y offset applied before UART send")
    parser.add_argument("--live-offset", action="store_true", help="allow host-side live offset commands while KPU is running")
    parser.add_argument("--calib-mode", choices=("none", "three-point", "four-point"), default="none")
    parser.add_argument(
        "--calib-src-points",
        default="",
        help="three or four source points: x,y;x,y;x,y[;x,y]",
    )
    parser.add_argument(
        "--calib-dst-points",
        default="",
        help="three or four calibrated output points: x,y;x,y;x,y[;x,y]",
    )
    parser.add_argument(
        "--display-mode",
        choices=("lcd", "hdmi", "lt9611", "st7701", "hx8399"),
        default="lcd",
    )
    parser.add_argument("--draw-on-board", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--idle-at-end", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--debug", action="store_true")


def add_kpu_snapshot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--kmodel", default="/sdcard/best_320.kmodel")
    parser.add_argument("--labels", nargs="+", default=list(KPU_LABELS))
    parser.add_argument("--width", type=positive_int, default=640)
    parser.add_argument("--height", type=positive_int, default=360)
    parser.add_argument("--model-width", type=positive_int, default=320)
    parser.add_argument("--model-height", type=positive_int, default=320)
    parser.add_argument("--task-type", choices=("detect", "segment"), default="segment")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--mask-thresh", type=float, default=0.5)
    parser.add_argument("--max-boxes", type=positive_int, default=10)
    parser.add_argument(
        "--display-mode",
        choices=("lcd", "hdmi", "lt9611", "st7701", "hx8399"),
        default="lcd",
    )
    parser.add_argument("--output", type=Path, default=Path("generated/kpu_seg_debug.png"))
    parser.add_argument("--max-output-width", type=positive_int, default=640)
    parser.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--debug", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test TI/MSPM0 gimbal UART target frames.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="list host serial ports")
    list_parser.set_defaults(func=command_list)

    board_env_parser = subparsers.add_parser("board-env", help="inspect the K230 MicroPython environment over raw REPL")
    add_board_repl_args(board_env_parser)
    board_env_parser.set_defaults(func=command_board_env)

    board_exec_parser = subparsers.add_parser("board-exec", help="execute MicroPython code on the K230 raw REPL")
    add_board_repl_args(board_exec_parser)
    board_exec_parser.add_argument("code", help="code string to execute, or '-' to read stdin")
    board_exec_parser.set_defaults(func=command_board_exec)

    board_upload_parser = subparsers.add_parser("board-upload", help="upload a local file to the K230 filesystem")
    add_board_repl_args(board_upload_parser)
    board_upload_parser.add_argument("source", type=Path, help="local file to upload")
    board_upload_parser.add_argument("dest", help="K230 destination path, for example /sdcard/best_320.kmodel")
    board_upload_parser.add_argument("--chunk-size", type=positive_int, default=16384)
    board_upload_parser.set_defaults(func=command_board_upload)

    board_point_parser = subparsers.add_parser("board-point", help="ask K230 to send one TI target point")
    add_board_repl_args(board_point_parser)
    add_board_uart_args(board_point_parser)
    add_rate_args(board_point_parser)
    add_point_args(board_point_parser)
    board_point_parser.add_argument("--duration", type=positive_float, default=3.0)
    board_point_parser.add_argument("--idle-at-end", action=argparse.BooleanOptionalAction, default=True)
    board_point_parser.set_defaults(func=command_board_point)

    board_sweep_parser = subparsers.add_parser("board-sweep", help="ask K230 to send center/left/right/up/down to TI")
    add_board_repl_args(board_sweep_parser)
    add_board_uart_args(board_sweep_parser)
    add_rate_args(board_sweep_parser)
    add_pattern_args(board_sweep_parser)
    board_sweep_parser.set_defaults(func=command_board_sweep)

    board_square_parser = subparsers.add_parser("board-square", help="ask K230 to send four corner points to TI")
    add_board_repl_args(board_square_parser)
    add_board_uart_args(board_square_parser)
    add_rate_args(board_square_parser)
    add_pattern_args(board_square_parser)
    board_square_parser.set_defaults(func=command_board_square)

    board_idle_parser = subparsers.add_parser("board-idle", help="ask K230 to send valid=false frames to TI")
    add_board_repl_args(board_idle_parser)
    add_board_uart_args(board_idle_parser)
    add_rate_args(board_idle_parser)
    board_idle_parser.add_argument("--duration", type=non_negative_float, default=2.0)
    board_idle_parser.set_defaults(func=command_board_idle)

    board_vision_parser = subparsers.add_parser(
        "board-vision",
        help="start the K230 board-side camera vision loop and send TI target points",
    )
    add_board_repl_args(board_vision_parser)
    add_board_uart_args(board_vision_parser)
    add_rate_args(board_vision_parser)
    board_vision_parser.add_argument("--mode", choices=("center", "draw", "red"), default="center")
    board_vision_parser.add_argument("--shape", choices=("auto", "circle", "triangle", "rectangle"), default="auto")
    board_vision_parser.add_argument("--duration", type=non_negative_float, default=0.0, help="seconds; 0 runs until Ctrl-C")
    board_vision_parser.add_argument("--draw-duration", type=positive_float, default=20.0, help="seconds for one drawn contour")
    board_vision_parser.add_argument("--cycles", type=non_negative_int, default=1, help="draw cycles; 0 loops until Ctrl-C")
    board_vision_parser.add_argument("--width", type=positive_int, default=320)
    board_vision_parser.add_argument("--height", type=positive_int, default=240)
    board_vision_parser.add_argument("--coord-width", type=positive_int, default=640, help="coordinate width sent to TI")
    board_vision_parser.add_argument("--coord-height", type=positive_int, default=480, help="coordinate height sent to TI")
    board_vision_parser.add_argument(
        "--pixformat",
        choices=("grayscale", "rgb565"),
        default="grayscale",
        help="red mode switches to rgb565 automatically",
    )
    board_vision_parser.add_argument("--page-mode", choices=("frame", "auto"), default="frame")
    board_vision_parser.add_argument("--lower-gap-ratio", type=float, default=0.0)
    board_vision_parser.add_argument("--white-l-min", type=int, default=68, help="LAB L lower bound for white A4 paper")
    board_vision_parser.add_argument("--black-l-max", type=int, default=42, help="LAB L upper bound for black shape strokes")
    board_vision_parser.add_argument("--lab-ab-limit", type=int, default=28, help="absolute LAB a/b limit for neutral white/black")
    board_vision_parser.add_argument("--min-page-area-ratio", type=float, default=0.06)
    board_vision_parser.add_argument("--circle-points", type=positive_int, default=72)
    add_red_tracking_args(board_vision_parser)
    board_vision_parser.add_argument("--warmup", type=non_negative_float, default=0.5, help="camera warmup seconds")
    board_vision_parser.add_argument(
        "--debug-interval",
        type=non_negative_float,
        default=0.2,
        help="seconds between streamed debug coordinate lines; 0 prints every frame",
    )
    board_vision_parser.add_argument("--debug", action="store_true")
    board_vision_parser.set_defaults(func=command_board_vision)

    board_vision_snapshot_parser = subparsers.add_parser(
        "board-vision-snapshot",
        help="capture one K230 camera frame with detection overlay and save it as a local PNG",
    )
    add_board_repl_args(board_vision_snapshot_parser)
    board_vision_snapshot_parser.add_argument("--mode", choices=("center", "draw", "red"), default="center")
    board_vision_snapshot_parser.add_argument(
        "--shape",
        choices=("auto", "circle", "triangle", "rectangle"),
        default="auto",
    )
    board_vision_snapshot_parser.add_argument("--width", type=positive_int, default=320)
    board_vision_snapshot_parser.add_argument("--height", type=positive_int, default=240)
    board_vision_snapshot_parser.add_argument(
        "--pixformat",
        choices=("grayscale", "rgb565"),
        default="grayscale",
        help="red mode switches to rgb565 automatically",
    )
    board_vision_snapshot_parser.add_argument("--page-mode", choices=("frame", "auto"), default="frame")
    board_vision_snapshot_parser.add_argument("--max-output-width", type=positive_int, default=320)
    board_vision_snapshot_parser.add_argument("--output", type=Path, default=Path("generated/vision_debug.png"))
    board_vision_snapshot_parser.add_argument("--lower-gap-ratio", type=float, default=0.0)
    board_vision_snapshot_parser.add_argument("--white-l-min", type=int, default=68)
    board_vision_snapshot_parser.add_argument("--black-l-max", type=int, default=42)
    board_vision_snapshot_parser.add_argument("--lab-ab-limit", type=int, default=28)
    board_vision_snapshot_parser.add_argument("--min-page-area-ratio", type=float, default=0.06)
    board_vision_snapshot_parser.add_argument("--circle-points", type=positive_int, default=72)
    add_red_tracking_args(board_vision_snapshot_parser)
    board_vision_snapshot_parser.add_argument("--warmup", type=non_negative_float, default=0.5)
    board_vision_snapshot_parser.set_defaults(func=command_board_vision_snapshot)

    board_kpu_gui_parser = subparsers.add_parser(
        "board-kpu-gui",
        help="run K230 YOLO11 KPU inference and render serial detections in a local GUI",
    )
    add_board_repl_args(board_kpu_gui_parser)
    add_rate_args(board_kpu_gui_parser)
    add_kpu_args(board_kpu_gui_parser)
    board_kpu_gui_parser.add_argument("--window-name", default="JLC K230 KPU YOLO")
    board_kpu_gui_parser.add_argument("--canvas-width", type=positive_int, default=960)
    board_kpu_gui_parser.add_argument("--canvas-height", type=positive_int, default=540)
    board_kpu_gui_parser.add_argument("--echo", action="store_true", help="also print raw K230 KPU serial lines")
    board_kpu_gui_parser.set_defaults(aim=False)
    board_kpu_gui_parser.set_defaults(func=command_board_kpu_gui)

    board_kpu_snapshot_parser = subparsers.add_parser(
        "board-kpu-snapshot",
        help="capture one K230 YOLO11 KPU frame and save a local PNG with optional detection overlay",
    )
    add_board_repl_args(board_kpu_snapshot_parser)
    add_kpu_snapshot_args(board_kpu_snapshot_parser)
    board_kpu_snapshot_parser.set_defaults(func=command_board_kpu_snapshot)

    board_kpu_aim_parser = subparsers.add_parser(
        "board-kpu-aim",
        help="run K230 YOLO11 KPU segment inference and aim at the target center, outline, or lower UV copy",
    )
    add_board_repl_args(board_kpu_aim_parser)
    add_board_uart_args(board_kpu_aim_parser)
    add_rate_args(board_kpu_aim_parser)
    add_kpu_args(board_kpu_aim_parser)
    add_laser_args(board_kpu_aim_parser)
    add_aim_start_args(board_kpu_aim_parser)
    board_kpu_aim_parser.set_defaults(aim=True, func=command_board_kpu_aim)

    board_kpu_autostart_parser = subparsers.add_parser(
        "board-kpu-autostart",
        help="generate a K230 /sdcard/main.py auto-start script for KPU aiming",
    )
    add_board_repl_args(board_kpu_autostart_parser)
    add_board_uart_args(board_kpu_autostart_parser)
    add_rate_args(board_kpu_autostart_parser)
    add_kpu_args(board_kpu_autostart_parser)
    add_laser_args(board_kpu_autostart_parser)
    add_aim_start_args(board_kpu_autostart_parser)
    board_kpu_autostart_parser.add_argument("--output", type=Path, default=Path("generated/k230_main.py"))
    board_kpu_autostart_parser.add_argument("--upload", action="store_true", help="upload generated script to the K230")
    board_kpu_autostart_parser.add_argument("--dest", default="/sdcard/main.py", help="K230 destination for auto-start")
    board_kpu_autostart_parser.add_argument("--chunk-size", type=positive_int, default=16384)
    board_kpu_autostart_parser.add_argument("--boot-wait", type=non_negative_float, default=5.0)
    board_kpu_autostart_parser.add_argument("--skip-file", default="/sdcard/jlc_no_autostart")
    board_kpu_autostart_parser.add_argument(
        "--clear-skip-file",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="remove the skip flag after uploading so the next boot can auto-start",
    )
    board_kpu_autostart_parser.set_defaults(aim=True, func=command_board_kpu_autostart)

    board_kpu_autostart_disable_parser = subparsers.add_parser(
        "board-kpu-autostart-disable",
        help="create the K230 skip flag so /sdcard/main.py will not auto-start next boot",
    )
    add_board_repl_args(board_kpu_autostart_disable_parser)
    board_kpu_autostart_disable_parser.add_argument("--skip-file", default="/sdcard/jlc_no_autostart")
    board_kpu_autostart_disable_parser.set_defaults(func=command_board_kpu_autostart_disable)

    board_kpu_autostart_enable_parser = subparsers.add_parser(
        "board-kpu-autostart-enable",
        help="remove the K230 skip flag so /sdcard/main.py may auto-start next boot",
    )
    add_board_repl_args(board_kpu_autostart_enable_parser)
    board_kpu_autostart_enable_parser.add_argument("--skip-file", default="/sdcard/jlc_no_autostart")
    board_kpu_autostart_enable_parser.set_defaults(func=command_board_kpu_autostart_enable)

    frame_parser = subparsers.add_parser("frame", help="print one encoded 10-byte frame")
    frame_parser.add_argument("--seq", type=int, default=0)
    frame_parser.add_argument("--valid", action=argparse.BooleanOptionalAction, default=True)
    add_point_args(frame_parser)
    frame_parser.set_defaults(func=command_frame)

    point_parser = subparsers.add_parser("point", help="send one valid target point repeatedly")
    add_serial_args(point_parser)
    add_rate_args(point_parser)
    add_point_args(point_parser)
    point_parser.add_argument("--duration", type=positive_float, default=3.0)
    point_parser.add_argument("--idle-at-end", action=argparse.BooleanOptionalAction, default=True)
    point_parser.set_defaults(func=command_point)

    sweep_parser = subparsers.add_parser("sweep", help="send center/left/right/up/down points")
    add_serial_args(sweep_parser)
    add_rate_args(sweep_parser)
    add_pattern_args(sweep_parser)
    sweep_parser.set_defaults(func=command_sweep)

    square_parser = subparsers.add_parser("square", help="send four corner points")
    add_serial_args(square_parser)
    add_rate_args(square_parser)
    add_pattern_args(square_parser)
    square_parser.set_defaults(func=command_square)

    idle_parser = subparsers.add_parser("idle", help="send valid=false frames")
    add_serial_args(idle_parser)
    add_rate_args(idle_parser)
    idle_parser.add_argument("--duration", type=non_negative_float, default=2.0)
    idle_parser.set_defaults(func=command_idle)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (serial.SerialException, RawReplError) as exc:
        print(f"serial error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
