"""K230 -> TI/MSPM0 gimbal UART smoke test.

Copy this file to the K230 as main.py and run it from CanMV IDE.
It sends the same 10-byte vision target frame used by the TI firmware:

    A5 5A seq flags x_l x_h y_l y_h crc_l crc_h

Default behavior is a slow sweep around the image center so the gimbal
should visibly move if the UART and TI parser are working.
"""

from machine import FPIOA, UART
import time


# Match the current K230 <-> TI wiring.
# K230 TX -> TI RX, K230 RX <- TI TX.
TX_PIN = 43
RX_PIN = 42

# Change these four values on the board if your old working UART used a
# different K230 UART peripheral or FPIOA mapping.
UART_PORT = "UART1"
TX_FUNCTION = "UART1_TXD"
RX_FUNCTION = "UART1_RXD"

BAUDRATE = 115200
FRAME_HZ = 25
PRINT_API_CANDIDATES = True

# Camera-space test points. Keep these inside the image resolution used
# by the TI-side visual PID.
CENTER_X = 320
CENTER_Y = 240
STEP_X = 120
STEP_Y = 90

# Modes: "sweep", "square", "center", "idle".
DEMO_MODE = "sweep"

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


def build_target_frame(valid, x=0, y=0):
    global _seq

    if x < 0:
        x = 0
    if y < 0:
        y = 0
    if x > 65535:
        x = 65535
    if y > 65535:
        y = 65535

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


def resolve_attr(owner, name):
    if not hasattr(owner, name):
        raise RuntimeError("missing API constant: {}".format(name))
    return getattr(owner, name)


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


def print_api_candidates():
    uart_names = names_starting_with(UART, ("UART",))
    fpioa_names = names_starting_with(FPIOA, ("UART",))
    print("UART candidates:", uart_names if uart_names else "unavailable")
    print("FPIOA UART candidates:", fpioa_names if fpioa_names else "unavailable")


def configure_uart():
    fpioa = FPIOA()
    if PRINT_API_CANDIDATES:
        print_api_candidates()

    tx_func = resolve_attr(FPIOA, TX_FUNCTION)
    rx_func = resolve_attr(FPIOA, RX_FUNCTION)
    uart_id = resolve_attr(UART, UART_PORT)

    print("configure FPIOA: IO{}={} IO{}={}".format(TX_PIN, TX_FUNCTION, RX_PIN, RX_FUNCTION))
    fpioa.set_function(TX_PIN, tx_func)
    fpioa.set_function(RX_PIN, rx_func)

    print("open {} baud={}".format(UART_PORT, BAUDRATE))
    return UART(
        uart_id,
        baudrate=BAUDRATE,
        bits=UART.EIGHTBITS,
        parity=UART.PARITY_NONE,
        stop=UART.STOPBITS_ONE,
    )


def send_point_for_ms(uart, valid, x, y, duration_ms):
    interval_ms = max(1, int(1000 / FRAME_HZ))
    count = max(1, int(duration_ms / interval_ms))
    for _ in range(count):
        uart.write(build_target_frame(valid, x, y))
        sleep_ms(interval_ms)


def run_center(uart):
    print("mode=center x={} y={}".format(CENTER_X, CENTER_Y))
    while True:
        send_point_for_ms(uart, True, CENTER_X, CENTER_Y, 1000)


def run_idle(uart):
    print("mode=idle")
    while True:
        send_point_for_ms(uart, False, 0, 0, 1000)


def run_sweep(uart):
    points = (
        ("center", CENTER_X, CENTER_Y),
        ("left", CENTER_X - STEP_X, CENTER_Y),
        ("center", CENTER_X, CENTER_Y),
        ("right", CENTER_X + STEP_X, CENTER_Y),
        ("center", CENTER_X, CENTER_Y),
        ("up", CENTER_X, CENTER_Y - STEP_Y),
        ("center", CENTER_X, CENTER_Y),
        ("down", CENTER_X, CENTER_Y + STEP_Y),
    )
    print("mode=sweep")
    while True:
        for name, x, y in points:
            print("{} x={} y={}".format(name, x, y))
            send_point_for_ms(uart, True, x, y, 900)


def run_square(uart):
    points = (
        ("top-left", CENTER_X - STEP_X, CENTER_Y - STEP_Y),
        ("top-right", CENTER_X + STEP_X, CENTER_Y - STEP_Y),
        ("bottom-right", CENTER_X + STEP_X, CENTER_Y + STEP_Y),
        ("bottom-left", CENTER_X - STEP_X, CENTER_Y + STEP_Y),
    )
    print("mode=square")
    while True:
        for name, x, y in points:
            print("{} x={} y={}".format(name, x, y))
            send_point_for_ms(uart, True, x, y, 900)


def main():
    uart = configure_uart()
    print("first center frame:", " ".join("{:02X}".format(b) for b in build_target_frame(True, CENTER_X, CENTER_Y)))
    sleep_ms(300)

    if DEMO_MODE == "center":
        run_center(uart)
    elif DEMO_MODE == "idle":
        run_idle(uart)
    elif DEMO_MODE == "square":
        run_square(uart)
    else:
        run_sweep(uart)


main()
