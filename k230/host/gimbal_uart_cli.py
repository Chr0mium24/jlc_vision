from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Iterable

import serial
from serial.tools import list_ports


DEFAULT_BAUDRATE = 115200
DEFAULT_HZ = 25.0
DEFAULT_CENTER_X = 320
DEFAULT_CENTER_Y = 240
DEFAULT_STEP_X = 120
DEFAULT_STEP_Y = 90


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test TI/MSPM0 gimbal UART target frames.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="list host serial ports")
    list_parser.set_defaults(func=command_list)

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
    except serial.SerialException as exc:
        print(f"serial error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
