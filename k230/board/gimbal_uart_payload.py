"""K230 MicroPython payload executed from the host CLI.

Do not copy this file to the board as main.py. The host CLI sends this
source to the K230 raw REPL and then calls run(...), so nothing here
starts automatically.
"""

from machine import FPIOA, UART
import time


DEFAULT_TX_PIN = 32
DEFAULT_RX_PIN = 33
DEFAULT_UART_PORT = "UART3"
DEFAULT_TX_FUNCTION = "UART3_TXD"
DEFAULT_RX_FUNCTION = "UART3_RXD"
DEFAULT_BAUDRATE = 115200
DEFAULT_FRAME_HZ = 25
DEFAULT_CENTER_X = 320
DEFAULT_CENTER_Y = 240
DEFAULT_STEP_X = 120
DEFAULT_STEP_Y = 90

_seq = 0


def sleep_ms(ms):
    if hasattr(time, "sleep_ms"):
        time.sleep_ms(ms)
    else:
        time.sleep(ms / 1000.0)


def crc16_ccitt_false(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def clamp_u16(value):
    value = int(value)
    if value < 0:
        return 0
    if value > 65535:
        return 65535
    return value


def build_target_frame(valid, x=0, y=0):
    global _seq

    x = clamp_u16(x)
    y = clamp_u16(y)
    frame = bytearray(8)
    frame[0] = 0xA5
    frame[1] = 0x5A
    frame[2] = _seq & 0xFF
    frame[3] = 0x01 if valid else 0x00
    frame[4] = x & 0xFF
    frame[5] = (x >> 8) & 0xFF
    frame[6] = y & 0xFF
    frame[7] = (y >> 8) & 0xFF

    crc = crc16_ccitt_false(frame)
    frame.append(crc & 0xFF)
    frame.append((crc >> 8) & 0xFF)
    _seq = (_seq + 1) & 0xFF
    return frame


def hex_bytes(data):
    return " ".join("{:02X}".format(b) for b in data)


def names_starting_with(owner, prefixes):
    try:
        names = dir(owner)
    except Exception:
        return ()
    found = []
    for name in names:
        for prefix in prefixes:
            if name.startswith(prefix):
                found.append(name)
                break
    return tuple(found)


def print_env():
    import sys

    print("sys.implementation=", sys.implementation)
    print("sys.version=", sys.version)
    try:
        import os

        print("os.uname=", os.uname())
    except Exception as exc:
        print("os.uname error=", repr(exc))
    print("UART candidates=", names_starting_with(UART, ("UART",)))
    print("FPIOA UART candidates=", names_starting_with(FPIOA, ("UART",)))


def resolve_attr(owner, name):
    if not hasattr(owner, name):
        raise RuntimeError("missing API constant: {}".format(name))
    return getattr(owner, name)


def configure_uart(
    tx_pin=DEFAULT_TX_PIN,
    rx_pin=DEFAULT_RX_PIN,
    uart_port=DEFAULT_UART_PORT,
    tx_function=DEFAULT_TX_FUNCTION,
    rx_function=DEFAULT_RX_FUNCTION,
    baudrate=DEFAULT_BAUDRATE,
):
    fpioa = FPIOA()
    tx_func = resolve_attr(FPIOA, tx_function)
    rx_func = resolve_attr(FPIOA, rx_function)
    uart_id = resolve_attr(UART, uart_port)

    print("configure FPIOA: IO{}={} IO{}={}".format(tx_pin, tx_function, rx_pin, rx_function))
    fpioa.set_function(tx_pin, tx_func)
    fpioa.set_function(rx_pin, rx_func)

    print("open {} baud={}".format(uart_port, baudrate))
    return UART(
        uart_id,
        baudrate=baudrate,
        bits=UART.EIGHTBITS,
        parity=UART.PARITY_NONE,
        stop=UART.STOPBITS_ONE,
    )


def send_point_for_ms(uart, valid, x, y, duration_ms, frame_hz=DEFAULT_FRAME_HZ):
    interval_ms = max(1, int(1000 / frame_hz))
    count = max(1, int(duration_ms / interval_ms))
    for _ in range(count):
        uart.write(build_target_frame(valid, x, y))
        sleep_ms(interval_ms)
    return count


def pattern_points(mode, center_x, center_y, step_x, step_y):
    if mode == "square":
        return (
            ("top-left", center_x - step_x, center_y - step_y),
            ("top-right", center_x + step_x, center_y - step_y),
            ("bottom-right", center_x + step_x, center_y + step_y),
            ("bottom-left", center_x - step_x, center_y + step_y),
        )
    return (
        ("center", center_x, center_y),
        ("left", center_x - step_x, center_y),
        ("center", center_x, center_y),
        ("right", center_x + step_x, center_y),
        ("center", center_x, center_y),
        ("up", center_x, center_y - step_y),
        ("center", center_x, center_y),
        ("down", center_x, center_y + step_y),
    )


def run(
    mode="sweep",
    x=DEFAULT_CENTER_X,
    y=DEFAULT_CENTER_Y,
    center_x=DEFAULT_CENTER_X,
    center_y=DEFAULT_CENTER_Y,
    step_x=DEFAULT_STEP_X,
    step_y=DEFAULT_STEP_Y,
    duration_ms=3000,
    hold_ms=900,
    cycles=3,
    frame_hz=DEFAULT_FRAME_HZ,
    idle_at_end=True,
    tx_pin=DEFAULT_TX_PIN,
    rx_pin=DEFAULT_RX_PIN,
    uart_port=DEFAULT_UART_PORT,
    tx_function=DEFAULT_TX_FUNCTION,
    rx_function=DEFAULT_RX_FUNCTION,
    baudrate=DEFAULT_BAUDRATE,
):
    uart = configure_uart(tx_pin, rx_pin, uart_port, tx_function, rx_function, baudrate)
    try:
        print("mode=", mode)
        print("first center frame=", hex_bytes(build_target_frame(True, center_x, center_y)))

        if mode == "idle":
            sent = send_point_for_ms(uart, False, 0, 0, duration_ms, frame_hz)
            print("sent idle frames=", sent)
            return

        if mode == "point":
            sent = send_point_for_ms(uart, True, x, y, duration_ms, frame_hz)
            print("sent point frames=", sent, "x=", x, "y=", y)
            if idle_at_end:
                uart.write(build_target_frame(False, 0, 0))
            return

        points = pattern_points(mode, center_x, center_y, step_x, step_y)
        for cycle in range(int(cycles)):
            print("cycle=", cycle + 1)
            for name, px, py in points:
                print("{} x={} y={}".format(name, px, py))
                send_point_for_ms(uart, True, px, py, hold_ms, frame_hz)

        if idle_at_end:
            uart.write(build_target_frame(False, 0, 0))
    finally:
        try:
            uart.deinit()
            print("uart deinit ok")
        except Exception as exc:
            print("uart deinit err=", repr(exc))


def check_frame():
    print(hex_bytes(build_target_frame(True, 320, 240)))
    print(hex_bytes(build_target_frame(False, 0, 0)))
