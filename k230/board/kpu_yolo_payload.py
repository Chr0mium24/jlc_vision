"""K230 board-side YOLO11 KPU loop.

The host sends this file to the K230 MicroPython raw REPL and calls
run_kpu_yolo(...). The board runs camera + KPU inference locally, then prints
compact detection lines back over the USB serial console for the host GUI.
"""

import gc
import math
import os
import time
from machine import FPIOA, Pin, UART


DEFAULT_KMODEL_PATH = "/sdcard/best_320.kmodel"
DEFAULT_LABELS = ("circle", "triangle", "rectangle", "paper")
DEFAULT_TARGET_LABELS = ("circle", "triangle", "rectangle")
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 360
DEFAULT_MODEL_WIDTH = 320
DEFAULT_MODEL_HEIGHT = 320
DEFAULT_COORD_WIDTH = 640
DEFAULT_COORD_HEIGHT = 480
DEFAULT_CONF = 0.35
DEFAULT_NMS = 0.45
DEFAULT_MASK = 0.50
DEFAULT_MAX_BOXES = 10
DEFAULT_DISPLAY_MODE = "lcd"
DEFAULT_AIM_MODE = "center"
DEFAULT_CORNER_SOURCE = "auto"
DEFAULT_OUTLINE_POINTS = 72
DEFAULT_TRIANGLE_DIRECTION = "up"
DEFAULT_LOWER_GAP_RATIO = 0.0
DEFAULT_OUTLINE_OPEN_LOOP = False
DEFAULT_OUTLINE_LOCK_MARGIN = 6
DEFAULT_OUTLINE_STABLE_FRAMES = 3
DEFAULT_OUTLINE_MAX_JUMP = 60
DEFAULT_OUTLINE_MISSING_HOLD_FRAMES = 12
DEFAULT_CALIB_MODE = "none"
CALIB_MODES = ("none", "three-point", "four-point")
DEFAULT_AIM_OFFSET_X = 0
DEFAULT_AIM_OFFSET_Y = 0
DEFAULT_LIVE_OFFSET = False
DEFAULT_LASER_ENABLED = False
DEFAULT_LASER_PIN = 42
DEFAULT_LASER_ACTIVE_HIGH = True
DEFAULT_LASER_CYCLE_ONLY = True
DEFAULT_WAIT_START_BUTTON = False
DEFAULT_START_BUTTON_PIN = 61
DEFAULT_START_BUTTON_ACTIVE_LOW = True
DEFAULT_START_BUTTON_DEBOUNCE_MS = 30
DEFAULT_TARGET_SETTLE_MS = 3000
DEFAULT_SEARCH_WHILE_UNLOCKED = False
DEFAULT_SEARCH_X = 400
DEFAULT_SEARCH_Y = 240
DEFAULT_FRAME_HZ = 12
DEFAULT_TX_PIN = 32
DEFAULT_RX_PIN = 33
DEFAULT_UART_PORT = "UART3"
DEFAULT_TX_FUNCTION = "UART3_TXD"
DEFAULT_RX_FUNCTION = "UART3_RXD"
DEFAULT_BAUDRATE = 115200

_seq = 0


def sleep_ms(ms):
    if hasattr(time, "sleep_ms"):
        time.sleep_ms(int(ms))
    else:
        time.sleep(float(ms) / 1000.0)


def ticks_ms():
    if hasattr(time, "ticks_ms"):
        return time.ticks_ms()
    return int(time.time() * 1000)


def ticks_diff(newer, older):
    if hasattr(time, "ticks_diff"):
        return time.ticks_diff(newer, older)
    return newer - older


def should_continue(start_ms, duration_ms):
    if int(duration_ms) <= 0:
        return True
    return ticks_diff(ticks_ms(), start_ms) < int(duration_ms)


def exitpoint_enable():
    try:
        if hasattr(os, "exitpoint") and hasattr(os, "EXITPOINT_ENABLE"):
            os.exitpoint(os.EXITPOINT_ENABLE)
    except Exception:
        pass


def exitpoint_poll():
    try:
        if hasattr(os, "exitpoint"):
            os.exitpoint()
    except KeyboardInterrupt:
        raise
    except Exception:
        pass


def exitpoint_sleep_mode():
    try:
        if hasattr(os, "exitpoint") and hasattr(os, "EXITPOINT_ENABLE_SLEEP"):
            os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
            sleep_ms(100)
    except KeyboardInterrupt:
        raise
    except Exception:
        pass


def make_labels(labels):
    if labels is None:
        return list(DEFAULT_LABELS)
    if isinstance(labels, str):
        return [part.strip() for part in labels.split(",") if part.strip()]
    return list(labels)


def make_target_labels(labels):
    selected = make_labels(labels)
    if selected:
        return selected
    return list(DEFAULT_TARGET_LABELS)


def clamp(value, lo, hi):
    value = float(value)
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def clamp_u16(value):
    value = int(round(value))
    if value < 0:
        return 0
    if value > 65535:
        return 65535
    return value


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


def send_target(uart, valid, x=0, y=0, debug=False, frame_id=None):
    x = clamp_u16(x)
    y = clamp_u16(y)
    frame = build_target_frame(valid, x, y)
    if uart is not None:
        uart.write(frame)


def map_output_point(x, y, source_width, source_height, coord_width, coord_height):
    source_width = max(1, int(source_width))
    source_height = max(1, int(source_height))
    tx = float(x) * float(coord_width) / float(source_width)
    ty = float(y) * float(coord_height) / float(source_height)
    return tx, ty


def default_coord_quad(coord_width, coord_height):
    return (
        (0.0, 0.0),
        (float(coord_width), 0.0),
        (float(coord_width), float(coord_height)),
        (0.0, float(coord_height))
    )


def default_coord_three_points(coord_width, coord_height):
    return (
        (float(coord_width) * 0.5, float(coord_height) * 0.5),
        (float(coord_width) * 0.25, float(coord_height) * 0.75),
        (float(coord_width) * 0.75, float(coord_height) * 0.75)
    )


def parse_point_pair(text):
    text = str(text).strip()
    if not text:
        return None
    if "," in text:
        parts = text.split(",", 1)
    else:
        parts = text.split()
    if len(parts) < 2:
        return None
    return float(parts[0].strip()), float(parts[1].strip())


def parse_quad_points(value, fallback):
    return parse_calibration_points(value, fallback, 4)


def parse_calibration_points(value, fallback, count):
    if value is None:
        return tuple(fallback)

    if isinstance(value, (list, tuple)):
        if len(value) != int(count):
            return tuple(fallback)
        points = []
        try:
            for item in value:
                points.append((float(item[0]), float(item[1])))
            return tuple(points)
        except Exception:
            return tuple(fallback)

    text = str(value).strip()
    if not text:
        return tuple(fallback)
    text = text.replace("|", ";")
    parts = [part.strip() for part in text.split(";") if part.strip()]
    if len(parts) != int(count):
        return tuple(fallback)
    points = []
    try:
        for part in parts:
            point = parse_point_pair(part)
            if point is None:
                return tuple(fallback)
            points.append(point)
        return tuple(points)
    except Exception:
        return tuple(fallback)


def solve_linear_system(matrix, values):
    size = len(values)
    augmented = []
    for index in range(size):
        augmented.append([float(item) for item in matrix[index]] + [float(values[index])])

    for column in range(size):
        pivot = column
        pivot_abs = abs(augmented[pivot][column])
        for row in range(column + 1, size):
            candidate = abs(augmented[row][column])
            if candidate > pivot_abs:
                pivot = row
                pivot_abs = candidate
        if pivot_abs < 1e-9:
            return None
        if pivot != column:
            augmented[column], augmented[pivot] = augmented[pivot], augmented[column]

        pivot_value = augmented[column][column]
        for item in range(column, size + 1):
            augmented[column][item] = augmented[column][item] / pivot_value

        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0:
                continue
            for item in range(column, size + 1):
                augmented[row][item] = augmented[row][item] - factor * augmented[column][item]

    result = []
    for row in range(size):
        result.append(augmented[row][size])
    return result


def solve_homography(src_points, dst_points):
    matrix = []
    values = []
    for index in range(4):
        x, y = src_points[index]
        u, v = dst_points[index]
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        values.append(u)
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        values.append(v)
    solution = solve_linear_system(matrix, values)
    if solution is None:
        return None
    return tuple(solution + [1.0])


def solve_affine(src_points, dst_points):
    matrix = []
    values = []
    for index in range(3):
        x, y = src_points[index]
        u, v = dst_points[index]
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0])
        values.append(u)
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0])
        values.append(v)
    solution = solve_linear_system(matrix, values)
    if solution is None:
        return None
    a, b, c, d, e, f = solution
    return (a, b, c, d, e, f, 0.0, 0.0, 1.0)


def apply_homography(x, y, homography):
    den = homography[6] * float(x) + homography[7] * float(y) + homography[8]
    if abs(den) < 1e-9:
        return x, y
    tx = (homography[0] * float(x) + homography[1] * float(y) + homography[2]) / den
    ty = (homography[3] * float(x) + homography[4] * float(y) + homography[5]) / den
    return tx, ty


def format_points(points):
    items = []
    for x, y in points:
        items.append("{},{}".format(int(round(x)), int(round(y))))
    return ";".join(items)


def format_quad_points(points):
    return format_points(points)


def make_calibration_state(calib_mode, calib_src_points, calib_dst_points, coord_width, coord_height):
    mode = str(calib_mode or DEFAULT_CALIB_MODE)
    if mode not in CALIB_MODES:
        mode = DEFAULT_CALIB_MODE
    if mode == "none":
        print("JLC_CALIB mode=none")
        return None

    if mode == "three-point":
        fallback = default_coord_three_points(coord_width, coord_height)
        src = parse_calibration_points(calib_src_points, fallback, 3)
        dst = parse_calibration_points(calib_dst_points, fallback, 3)
        homography = solve_affine(src, dst)
    else:
        fallback = default_coord_quad(coord_width, coord_height)
        src = parse_quad_points(calib_src_points, fallback)
        dst = parse_quad_points(calib_dst_points, fallback)
        homography = solve_homography(src, dst)
    if homography is None:
        print("JLC_CALIB mode={} status=invalid using=none".format(mode))
        return None
    print("JLC_CALIB mode={} status=ok src={} dst={}".format(mode, src, dst))
    return {"mode": mode, "src": src, "dst": dst, "homography": homography}


def prepare_calibration(calib_mode, calib_src_points, calib_dst_points, coord_width, coord_height):
    state = make_calibration_state(calib_mode, calib_src_points, calib_dst_points, coord_width, coord_height)
    if state is None:
        return None
    return state["homography"]


def calibration_homography(calib_state):
    if calib_state is None:
        return None
    return calib_state["homography"]


def update_calibration_dst_point(calib_state, index, x, y, relative):
    if calib_state is None:
        print("JLC_CALIB_LIVE status=ignored reason=disabled")
        return calib_state
    try:
        index = int(index)
    except Exception:
        print("JLC_CALIB_LIVE status=ignored reason=bad_index")
        return calib_state
    dst_count = len(calib_state["dst"])
    if index < 0 or index >= dst_count:
        print("JLC_CALIB_LIVE status=ignored reason=bad_index index={}".format(int(index)))
        return calib_state

    dst = list(calib_state["dst"])
    old_x, old_y = dst[index]
    if relative:
        new_x = float(old_x) + float(x)
        new_y = float(old_y) + float(y)
    else:
        new_x = float(x)
        new_y = float(y)
    dst[index] = (new_x, new_y)
    dst = tuple(dst)

    if calib_state.get("mode") == "three-point":
        homography = solve_affine(calib_state["src"], dst)
    else:
        homography = solve_homography(calib_state["src"], dst)
    if homography is None:
        print("JLC_CALIB_LIVE status=invalid index={}".format(int(index)))
        return calib_state

    calib_state["dst"] = dst
    calib_state["homography"] = homography
    msg = "JLC_CALIB_LIVE status=ok mode={} index={} x={} y={} dst={}".format(
        calib_state.get("mode", "four-point"),
        int(index),
        int(round(new_x)),
        int(round(new_y)),
        format_points(dst)
    )
    print(msg)
    return calib_state


def calibrate_output_point(x, y, homography):
    if homography is None:
        return x, y
    return apply_homography(x, y, homography)


def adjust_output_point(x, y, homography, aim_offset_x, aim_offset_y):
    tx, ty = calibrate_output_point(x, y, homography)
    return float(tx) + float(aim_offset_x), float(ty) + float(aim_offset_y)


def make_live_offset_state(enabled):
    if not enabled:
        return None
    try:
        import sys
        try:
            import uselect as select_mod
        except Exception:
            import select as select_mod

        poller = select_mod.poll()
        poller.register(sys.stdin, select_mod.POLLIN)
        print("JLC_OFFSET_LIVE ready=1")
        return [poller, sys.stdin, ""]
    except Exception as exc:
        print("JLC_OFFSET_LIVE ready=0 error={}".format(repr(exc)))
        return None


def corner_name(index):
    names = ("TL", "TR", "BR", "BL")
    return names[int(index) % 4]


def calibration_point_name(index, count=4):
    if int(count) == 3:
        names = ("P1", "P2", "P3")
        return names[int(index) % 3]
    return corner_name(index)


def parse_live_offset_command(line, aim_offset_x, aim_offset_y, calib_state=None, corner_index=0):
    text = str(line).strip()
    if not text:
        return aim_offset_x, aim_offset_y, calib_state, corner_index, False
    parts = text.split()
    command = parts[0].upper()
    if command == "Q":
        print("JLC_OFFSET_STOP")
        return aim_offset_x, aim_offset_y, calib_state, corner_index, True
    if command == "CI":
        if len(parts) < 2:
            return aim_offset_x, aim_offset_y, calib_state, corner_index, False
        point_count = 4
        if calib_state is not None and "dst" in calib_state:
            point_count = max(1, len(calib_state["dst"]))
        try:
            corner_index = int(float(parts[1])) % int(point_count)
        except Exception:
            return aim_offset_x, aim_offset_y, calib_state, corner_index, False
        print("JLC_CORNER_SELECT index={} name={}".format(int(corner_index), calibration_point_name(corner_index, point_count)))
        return aim_offset_x, aim_offset_y, calib_state, corner_index, False
    if command in ("CD", "CS"):
        if len(parts) < 4:
            return aim_offset_x, aim_offset_y, calib_state, corner_index, False
        try:
            index = int(float(parts[1]))
            x_value = float(parts[2])
            y_value = float(parts[3])
        except Exception:
            return aim_offset_x, aim_offset_y, calib_state, corner_index, False
        calib_state = update_calibration_dst_point(calib_state, index, x_value, y_value, command == "CD")
        return aim_offset_x, aim_offset_y, calib_state, corner_index, False
    if len(parts) < 3:
        return aim_offset_x, aim_offset_y, calib_state, corner_index, False
    try:
        dx = int(float(parts[1]))
        dy = int(float(parts[2]))
    except Exception:
        return aim_offset_x, aim_offset_y, calib_state, corner_index, False
    if command == "D":
        aim_offset_x = int(aim_offset_x) + dx
        aim_offset_y = int(aim_offset_y) + dy
    elif command == "O":
        aim_offset_x = dx
        aim_offset_y = dy
    else:
        return aim_offset_x, aim_offset_y, calib_state, corner_index, False
    print("JLC_OFFSET x={} y={}".format(int(aim_offset_x), int(aim_offset_y)))
    return aim_offset_x, aim_offset_y, calib_state, corner_index, False


def poll_live_offset_state(state, aim_offset_x, aim_offset_y, calib_state=None, corner_index=0):
    if state is None:
        return aim_offset_x, aim_offset_y, calib_state, corner_index, False
    poller, stream, buffer = state
    should_stop = False
    try:
        for _index in range(32):
            events = poller.poll(0)
            if not events:
                break
            chunk = stream.read(1)
            if not chunk:
                continue
            if isinstance(chunk, bytes):
                chunk = chunk.decode()
            if chunk in ("\r", "\n"):
                aim_offset_x, aim_offset_y, calib_state, corner_index, should_stop = parse_live_offset_command(
                    buffer,
                    aim_offset_x,
                    aim_offset_y,
                    calib_state,
                    corner_index
                )
                buffer = ""
                if should_stop:
                    break
            else:
                buffer = (buffer + str(chunk))[-80:]
        state[2] = buffer
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print("JLC_WARN live_offset_error={}".format(repr(exc)))
    return aim_offset_x, aim_offset_y, calib_state, corner_index, should_stop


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
    baudrate=DEFAULT_BAUDRATE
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
        stop=UART.STOPBITS_ONE
    )


def make_laser_state(
    enabled=DEFAULT_LASER_ENABLED,
    pin=DEFAULT_LASER_PIN,
    active_high=DEFAULT_LASER_ACTIVE_HIGH,
    cycle_only=DEFAULT_LASER_CYCLE_ONLY
):
    if not bool(enabled):
        print("JLC_LASER enabled=0")
        return None
    try:
        pin = int(pin)
    except Exception:
        print("JLC_WARN laser_config_error=bad_pin pin={}".format(pin))
        return None
    if pin < 0:
        print("JLC_LASER enabled=0 reason=bad_pin pin={}".format(int(pin)))
        return None

    try:
        fpioa = FPIOA()
        gpio_name = "GPIO{}".format(int(pin))
        if hasattr(FPIOA, gpio_name):
            fpioa.set_function(int(pin), getattr(FPIOA, gpio_name), ie=0, oe=1)
        else:
            print("JLC_WARN laser_fpioa_missing func={}".format(gpio_name))

        pull_none = Pin.PULL_NONE if hasattr(Pin, "PULL_NONE") else None
        if pull_none is None:
            laser_pin = Pin(int(pin), Pin.OUT)
        else:
            laser_pin = Pin(int(pin), Pin.OUT, pull=pull_none, drive=7)
        state = {
            "pin": laser_pin,
            "pin_num": int(pin),
            "active_high": bool(active_high),
            "cycle_only": bool(cycle_only),
            "completed": False,
            "on": None,
        }
        set_laser_state(state, False, "init")
        print(
            "JLC_LASER enabled=1 pin={} active_high={} cycle_only={}".format(
                int(pin),
                int(bool(active_high)),
                int(bool(cycle_only)),
            )
        )
        return state
    except Exception as exc:
        print("JLC_WARN laser_config_error={}".format(repr(exc)))
        return None


def fpioa_gpio_func(pin):
    gpio_name = "GPIO{}".format(int(pin))
    if hasattr(FPIOA, gpio_name):
        return getattr(FPIOA, gpio_name)
    if hasattr(FPIOA, "GPIO0"):
        return getattr(FPIOA, "GPIO0") + int(pin)
    return None


def set_laser_state(state, enabled, reason=""):
    if state is None:
        return
    enabled = bool(enabled)
    if bool(state.get("cycle_only")) and bool(state.get("completed")) and enabled:
        return
    value = 1 if enabled == bool(state.get("active_high")) else 0
    try:
        state["pin"].value(value)
        if state.get("on") != enabled:
            state["on"] = enabled
            print(
                "JLC_LASER state={} pin={} reason={}".format(
                    int(enabled),
                    int(state.get("pin_num", -1)),
                    reason,
                )
            )
    except Exception as exc:
        print("JLC_WARN laser_set_error={}".format(repr(exc)))


def before_outline_point_laser(state, frame_id):
    if state is None:
        return
    if bool(state.get("cycle_only")) and bool(state.get("completed")):
        return
    set_laser_state(state, True, "outline_start")


def after_outline_point_laser(state, frame_id, next_index, point_count):
    if state is None:
        return
    if not bool(state.get("cycle_only")):
        return
    if bool(state.get("completed")):
        return
    if int(point_count) <= 0:
        return
    if int(next_index) >= int(point_count):
        state["completed"] = True
        set_laser_state(state, False, "outline_cycle_done")
        print(
            "JLC_LASER_CYCLE frame={} points={} state=done".format(
                int(frame_id),
                int(point_count),
            )
        )


def make_start_button_state(enabled, pin, active_low):
    if not bool(enabled):
        print("JLC_BUTTON enabled=0")
        return None
    try:
        pin = int(pin)
    except Exception:
        print("JLC_WARN button_config_error=bad_pin pin={}".format(pin))
        return None
    try:
        fpioa = FPIOA()
        gpio_func = fpioa_gpio_func(pin)
        if gpio_func is not None:
            fpioa.set_function(pin, gpio_func, ie=1, oe=0)
        else:
            print("JLC_WARN button_fpioa_missing pin={}".format(int(pin)))
        pull = Pin.PULL_UP if bool(active_low) else Pin.PULL_DOWN
        button = Pin(pin, Pin.IN, pull=pull, drive=7)
        print("JLC_BUTTON enabled=1 pin={} active_low={}".format(int(pin), int(bool(active_low))))
        return {"pin": button, "pin_num": int(pin), "active_low": bool(active_low)}
    except Exception as exc:
        print("JLC_WARN button_config_error={}".format(repr(exc)))
        return None


def start_button_pressed(state):
    if state is None:
        return True
    try:
        value = int(state["pin"].value())
    except Exception as exc:
        print("JLC_WARN button_read_error={}".format(repr(exc)))
        return True
    if bool(state.get("active_low")):
        return value == 0
    return value != 0


def wait_for_start_button(state, debounce_ms=DEFAULT_START_BUTTON_DEBOUNCE_MS, poll_ms=50):
    if state is None:
        return
    debounce_ms = max(0, int(debounce_ms))
    poll_ms = max(10, int(poll_ms))
    print("JLC_BUTTON_WAIT pin={}".format(int(state.get("pin_num", -1))))
    while True:
        exitpoint_poll()
        if start_button_pressed(state):
            if debounce_ms > 0:
                sleep_ms(debounce_ms)
            if start_button_pressed(state):
                print("JLC_BUTTON_START pin={}".format(int(state.get("pin_num", -1))))
                return
        sleep_ms(poll_ms)


def make_target_settle_state():
    return {"start_ms": -1, "armed": False, "last_second": -1}


def reset_target_settle_state(state, laser_state, frame_id, reason):
    if state is None:
        return
    if int(state.get("start_ms", -1)) >= 0 or bool(state.get("armed")):
        print("JLC_TARGET_SETTLE frame={} state=reset reason={}".format(int(frame_id), reason))
    state["start_ms"] = -1
    state["armed"] = False
    state["last_second"] = -1
    set_laser_state(laser_state, False, reason)


def select_laser_for_outline_point(state, laser_state, frame_id, settle_ms, outline_index):
    if laser_state is None:
        return None, int(outline_index)
    settle_ms = max(0, int(settle_ms))
    if settle_ms <= 0:
        state["armed"] = True
        return laser_state, int(outline_index)

    now = ticks_ms()
    if int(state.get("start_ms", -1)) < 0:
        state["start_ms"] = now
        state["armed"] = False
        state["last_second"] = -1
        set_laser_state(laser_state, False, "target_settle_start")
        print("JLC_TARGET_SETTLE frame={} state=start settle_ms={}".format(int(frame_id), int(settle_ms)))

    if not bool(state.get("armed")):
        elapsed_ms = ticks_diff(now, int(state.get("start_ms", now)))
        if int(elapsed_ms) >= settle_ms:
            state["armed"] = True
            outline_index = 0
            print("JLC_TARGET_SETTLE frame={} state=armed elapsed_ms={} reset_index=1".format(int(frame_id), int(elapsed_ms)))
            return laser_state, int(outline_index)

        second = int(elapsed_ms) // 1000
        if second != int(state.get("last_second", -1)):
            state["last_second"] = second
            print("JLC_TARGET_SETTLE frame={} state=wait elapsed_ms={} settle_ms={}".format(int(frame_id), int(elapsed_ms), int(settle_ms)))
        set_laser_state(laser_state, False, "target_settle_wait")
        return None, int(outline_index)

    return laser_state, int(outline_index)


def send_unlocked_search_or_idle(uart, frame_id, search_enabled, search_x, search_y, debug_mode, reason):
    if bool(search_enabled):
        send_target(uart, True, search_x, search_y, debug=bool(debug_mode), frame_id=frame_id)
        print(
            "JLC_SEARCH frame={} valid=1 x={} y={} reason={}".format(
                int(frame_id),
                int(search_x),
                int(search_y),
                reason,
            )
        )
        return
    send_target(uart, False, 0, 0, debug=bool(debug_mode), frame_id=frame_id)


def number_at(values, index, default=0.0):
    try:
        return float(values[index])
    except Exception:
        return float(default)


def box_values_to_xyxy(box, frame_w, frame_h):
    try:
        values = list(box)
        if len(values) < 4:
            return None
        x0 = float(values[0])
        y0 = float(values[1])
        x1 = float(values[2])
        y1 = float(values[3])
    except Exception:
        return None

    x0 = clamp(x0, 0, frame_w - 1)
    y0 = clamp(y0, 0, frame_h - 1)
    x1 = clamp(x1, 0, frame_w - 1)
    y1 = clamp(y1, 0, frame_h - 1)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


def box_xywh_to_xyxy(box, frame_w, frame_h):
    try:
        values = list(box)
        if len(values) < 4:
            return None
        x0 = float(values[0])
        y0 = float(values[1])
        x1 = x0 + max(0.0, float(values[2]))
        y1 = y0 + max(0.0, float(values[3]))
    except Exception:
        return None
    return box_values_to_xyxy((x0, y0, x1, y1), frame_w, frame_h)


def finish_detection(cls, score, x0, y0, x1, y1, labels):
    try:
        cls = int(cls)
        score = float(score)
    except Exception:
        return None

    if score < 0.0:
        score = 0.0
    if score > 1.0:
        score = score / 100.0 if score <= 100.0 else 1.0

    label = labels[cls] if 0 <= cls < len(labels) else str(cls)
    return cls, label, score, x0, y0, x1, y1


def normalize_detection(det, labels, frame_w, frame_h):
    """Return (class_id, label, score, x0, y0, x1, y1) or None.

    CanMV YOLO demo builds have returned detection tuples in slightly different
    orders across versions. This accepts the common dict {"box", "score",
    "class_id"}, [xywh_box, score, class], [x1,y1,x2,y2,score,class], and
    [class,score,x1,y1,x2,y2] forms.
    """
    if det is None:
        return None

    try:
        if isinstance(det, dict):
            cls = int(det.get("class_id", det.get("class", det.get("category", 0))))
            score = float(det.get("score", det.get("conf", det.get("confidence", 0.0))))
            if "box" in det:
                coords = box_values_to_xyxy(det.get("box"), frame_w, frame_h)
                if coords is None:
                    return None
                x0, y0, x1, y1 = coords
            else:
                x0 = float(det.get("x1", det.get("x0", 0.0)))
                y0 = float(det.get("y1", det.get("y0", 0.0)))
                x1 = float(det.get("x2", x0))
                y1 = float(det.get("y2", y0))
        else:
            values = list(det)
            if len(values) < 6:
                if len(values) >= 3:
                    coords = box_xywh_to_xyxy(values[0], frame_w, frame_h)
                    if coords is None:
                        return None
                    x0, y0, x1, y1 = coords
                    score = float(values[1])
                    cls = int(values[2])
                else:
                    return None
            else:
                first = number_at(values, 0)
                second = number_at(values, 1)
                fifth = number_at(values, 4)
                sixth = number_at(values, 5)
                if first <= len(labels) + 4 and 0.0 <= second <= 1.0 and fifth > 1.0 and sixth > 1.0:
                    cls = int(first)
                    score = float(second)
                    x0 = number_at(values, 2)
                    y0 = number_at(values, 3)
                    x1 = fifth
                    y1 = sixth
                else:
                    x0 = first
                    y0 = second
                    x1 = number_at(values, 2)
                    y1 = number_at(values, 3)
                    score = fifth
                    cls = int(sixth)
    except Exception:
        return None

    coords = box_values_to_xyxy((x0, y0, x1, y1), frame_w, frame_h)
    if coords is None:
        return None
    x0, y0, x1, y1 = coords
    return finish_detection(cls, score, x0, y0, x1, y1, labels)


def normalize_box(box, cls, score, labels, frame_w, frame_h):
    coords = box_xywh_to_xyxy(box, frame_w, frame_h)
    if coords is None:
        return None
    x0, y0, x1, y1 = coords
    return finish_detection(cls, score, x0, y0, x1, y1, labels)


def decode_yolo_result(raw, labels, frame_w, frame_h):
    if not raw or not isinstance(raw, (list, tuple)) or len(raw) < 3:
        return []

    boxes = raw[0]
    ids = raw[1]
    scores = raw[2]
    if not isinstance(boxes, (list, tuple)) or not isinstance(ids, (list, tuple)) or not isinstance(scores, (list, tuple)):
        return []

    detections = []
    count = min(len(boxes), len(ids), len(scores))
    for index in range(count):
        parsed = normalize_box(boxes[index], ids[index], scores[index], labels, frame_w, frame_h)
        if parsed is not None:
            detections.append(parsed)
    return detections


def looks_like_detection(item):
    if item is None:
        return False
    if isinstance(item, dict):
        return True
    if not isinstance(item, (list, tuple)) or len(item) < 6:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            return False
        try:
            list(item[0])
            float(item[1])
            int(item[2])
            return True
        except Exception:
            return False
    try:
        for index in range(6):
            float(item[index])
        return True
    except Exception:
        return False


def iter_detection_items(raw, depth=0):
    if raw is None:
        return []
    if looks_like_detection(raw):
        return [raw]
    if depth >= 3 or not isinstance(raw, (list, tuple)):
        return []

    detections = []
    for item in raw:
        if looks_like_detection(item):
            detections.append(item)
        elif isinstance(item, (list, tuple)):
            detections.extend(iter_detection_items(item, depth + 1))
    return detections


def choose_aim_detection(detections, target_labels):
    target_set = {}
    for label in target_labels:
        target_set[str(label)] = True

    best = None
    best_score = -1.0
    for det in detections:
        _cls, label, score, x0, y0, x1, y1 = det
        if str(label) not in target_set:
            continue
        area = max(1.0, (float(x1) - float(x0)) * (float(y1) - float(y0)))
        rank = float(score) * 1000000.0 + area
        if rank > best_score:
            best_score = rank
            best = det
    return best


def choose_paper_for_target(detections, target):
    if target is None:
        return choose_aim_detection(detections, ("paper",))
    _cls, _label, _score, tx0, ty0, tx1, ty1 = target
    tcx = (float(tx0) + float(tx1)) / 2.0
    tcy = (float(ty0) + float(ty1)) / 2.0
    best = None
    best_score = -1.0
    for det in detections:
        _paper_cls, label, score, x0, y0, x1, y1 = det
        if str(label) != "paper":
            continue
        x0 = float(x0)
        y0 = float(y0)
        x1 = float(x1)
        y1 = float(y1)
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        area = max(1.0, (x1 - x0) * (y1 - y0))
        contains = x0 <= tcx <= x1 and y0 <= tcy <= y1
        rank = float(score) * 1000000.0 + area
        if contains:
            rank += 1000000000.0
        if rank > best_score:
            best_score = rank
            best = det
    return best


def order_quad(points):
    pts = []
    for p in points:
        pts.append((float(p[0]), float(p[1])))
    if len(pts) < 4:
        return None

    tl = pts[0]
    tr = pts[0]
    br = pts[0]
    bl = pts[0]
    min_sum = pts[0][0] + pts[0][1]
    max_sum = min_sum
    min_diff = pts[0][0] - pts[0][1]
    max_diff = min_diff
    for p in pts:
        s = p[0] + p[1]
        d = p[0] - p[1]
        if s < min_sum:
            min_sum = s
            tl = p
        if s > max_sum:
            max_sum = s
            br = p
        if d < min_diff:
            min_diff = d
            bl = p
        if d > max_diff:
            max_diff = d
            tr = p
    return (tl, tr, br, bl)


def quad_area(quad):
    if quad is None or len(quad) < 4:
        return 0.0
    area = 0.0
    for index in range(4):
        x0, y0 = quad[index]
        x1, y1 = quad[(index + 1) % 4]
        area += float(x0) * float(y1) - float(x1) * float(y0)
    if area < 0:
        area = -area
    return area / 2.0


def normalize_contour_point(point, frame_w, frame_h):
    try:
        x = float(point[0])
        y = float(point[1])
    except Exception:
        return None
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        x = x * float(frame_w)
        y = y * float(frame_h)
    return (clamp(x, 0, frame_w - 1), clamp(y, 0, frame_h - 1))


def is_scalar(value):
    try:
        float(value)
        return True
    except Exception:
        return False


def looks_like_mask_matrix(value):
    try:
        shape = value.shape
        if len(shape) >= 2 and int(shape[-2]) >= 2 and int(shape[-1]) >= 2:
            return True
    except Exception:
        pass
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return False
    try:
        first = value[0]
        second = value[1]
        if not isinstance(first, (list, tuple)) or not isinstance(second, (list, tuple)):
            return False
        if len(first) < 4 or len(second) < 4:
            return False
        return is_scalar(first[0]) and is_scalar(first[1]) and is_scalar(second[0])
    except Exception:
        return False


def mask_dimensions(mask):
    try:
        shape = mask.shape
        return int(shape[-2]), int(shape[-1])
    except Exception:
        pass
    try:
        return len(mask), len(mask[0])
    except Exception:
        return 0, 0


def mask_value_at(mask, yy, xx):
    try:
        return float(mask[yy][xx])
    except Exception:
        pass
    try:
        return float(mask[yy, xx])
    except Exception:
        return None


def mask_matrix_to_quad(mask, frame_w, frame_h, mask_thresh):
    rows, cols = mask_dimensions(mask)
    if rows < 2 or cols < 2:
        return None

    step_y = max(1, int(rows / 120))
    step_x = max(1, int(cols / 120))
    points = []
    for yy in range(0, rows, step_y):
        for xx in range(0, cols, step_x):
            value = mask_value_at(mask, yy, xx)
            if value is None:
                continue
            if value < float(mask_thresh):
                continue
            px = float(xx) * float(frame_w - 1) / float(max(1, cols - 1))
            py = float(yy) * float(frame_h - 1) / float(max(1, rows - 1))
            points.append((px, py))
    quad = order_quad(points)
    if quad is None or quad_area(quad) < 4.0:
        return None
    return quad


def collect_contour_points(value, frame_w, frame_h, depth=0):
    if value is None or depth > 4:
        return []
    if isinstance(value, dict):
        points = []
        for key in ("quad", "corners", "points", "polygon", "contour", "segment", "segmentation"):
            if key in value:
                points.extend(collect_contour_points(value.get(key), frame_w, frame_h, depth + 1))
        return points
    if looks_like_mask_matrix(value):
        return []
    if not isinstance(value, (list, tuple)):
        return []
    if len(value) >= 2 and is_scalar(value[0]) and is_scalar(value[1]):
        if len(value) == 2:
            point = normalize_contour_point(value, frame_w, frame_h)
            return [point] if point is not None else []
        if len(value) >= 8:
            points = []
            index = 0
            while index + 1 < len(value):
                point = normalize_contour_point((value[index], value[index + 1]), frame_w, frame_h)
                if point is not None:
                    points.append(point)
                index += 2
            return points
        return []

    points = []
    for item in value:
        points.extend(collect_contour_points(item, frame_w, frame_h, depth + 1))
    return points


def value_to_contour_quad(value, frame_w, frame_h, mask_thresh):
    if looks_like_mask_matrix(value):
        return mask_matrix_to_quad(value, frame_w, frame_h, mask_thresh)
    points = collect_contour_points(value, frame_w, frame_h)
    quad = order_quad(points)
    if quad is None or quad_area(quad) < 4.0:
        return None
    return quad


def detection_matches(left, right):
    if left is None or right is None:
        return False
    try:
        if int(left[0]) != int(right[0]) or str(left[1]) != str(right[1]):
            return False
        diff = 0.0
        for index in range(3, 7):
            diff += abs(float(left[index]) - float(right[index]))
        return diff < 4.0
    except Exception:
        return False


def find_detection_index(detections, target):
    for index, det in enumerate(detections):
        if det is target or detection_matches(det, target):
            return index
    return None


def raw_index_value(raw, group_index, item_index):
    try:
        group = raw[group_index]
        if isinstance(group, (list, tuple)) and item_index is not None and item_index < len(group):
            return group[item_index]
        if item_index is not None and hasattr(group, "shape"):
            return group[item_index]
        return group
    except Exception:
        return None


def detection_contour_quad(raw, detections, target, labels, frame_w, frame_h, mask_thresh):
    item_index = find_detection_index(detections, target)
    if isinstance(raw, (list, tuple)):
        for group_index in range(3, len(raw)):
            quad = value_to_contour_quad(raw_index_value(raw, group_index, item_index), frame_w, frame_h, mask_thresh)
            if quad is not None:
                return quad
    for item in iter_detection_items(raw):
        det = normalize_detection(item, labels, frame_w, frame_h)
        if detection_matches(det, target):
            quad = value_to_contour_quad(item, frame_w, frame_h, mask_thresh)
            if quad is not None:
                return quad
    return None


def box_values(value):
    try:
        values = list(value)
        if len(values) >= 4:
            return float(values[0]), float(values[1]), float(values[2]), float(values[3])
    except Exception:
        pass
    return None


def raw_box_to_image_bounds(value, frame_w, frame_h, coord_w, coord_h):
    values = box_values(value)
    if values is None:
        return None
    x, y, w, h = values
    if w < 0:
        x = x + w
        w = -w
    if h < 0:
        y = y + h
        h = -h

    scale_x = float(frame_w) / max(1.0, float(coord_w))
    scale_y = float(frame_h) / max(1.0, float(coord_h))
    x0 = x * scale_x
    y0 = y * scale_y
    x1 = (x + w) * scale_x
    y1 = (y + h) * scale_y
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return clamp(x0, 0, frame_w - 1), clamp(y0, 0, frame_h - 1), clamp(x1, 0, frame_w - 1), clamp(y1, 0, frame_h - 1)


def detection_image_bounds(detection, frame_w, frame_h):
    if detection is None:
        return None
    _cls, _label, _score, x0, y0, x1, y1 = detection
    x0 = float(x0)
    y0 = float(y0)
    x1 = float(x1)
    y1 = float(y1)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return clamp(x0, 0, frame_w - 1), clamp(y0, 0, frame_h - 1), clamp(x1, 0, frame_w - 1), clamp(y1, 0, frame_h - 1)


def target_image_bounds(raw, detections, target, frame_w, frame_h, coord_w, coord_h):
    item_index = find_detection_index(detections, target)
    if item_index is not None:
        bounds = raw_box_to_image_bounds(raw_index_value(raw, 0, item_index), frame_w, frame_h, coord_w, coord_h)
        if bounds is not None:
            return bounds
    return detection_image_bounds(target, frame_w, frame_h)


def target_image_corner_point(raw, detections, target, index, frame_w, frame_h, coord_w, coord_h):
    bounds = target_image_bounds(raw, detections, target, frame_w, frame_h, coord_w, coord_h)
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    corners = (
        (x0, y0),
        (x1, y0),
        (x1, y1),
        (x0, y1)
    )
    x, y = corners[int(index) % 4]
    return clamp(x, 0, frame_w - 1), clamp(y, 0, frame_h - 1)


def chw_pixel(chw_img, x, y):
    try:
        return int(chw_img[0][y][x]), int(chw_img[1][y][x]), int(chw_img[2][y][x])
    except Exception:
        pass
    try:
        return int(chw_img[0, y, x]), int(chw_img[1, y, x]), int(chw_img[2, y, x])
    except Exception:
        return None


def image_paper_contour_quad(chw_img, raw, detections, target, frame_w, frame_h, coord_w, coord_h):
    bounds = target_image_bounds(raw, detections, target, frame_w, frame_h, coord_w, coord_h)
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    box_w = max(1.0, float(x1) - float(x0))
    box_h = max(1.0, float(y1) - float(y0))
    if box_w < 4.0 or box_h < 4.0:
        return None

    pad_x = max(3, int(box_w * 0.04))
    pad_y = max(8, int(box_h * 0.25))
    rx0 = int(clamp(float(x0) - pad_x, 0, frame_w - 1))
    ry0 = int(clamp(float(y0) - pad_y, 0, frame_h - 1))
    rx1 = int(clamp(float(x1) + pad_x, 0, frame_w - 1))
    ry1 = int(clamp(float(y1) + pad_y, 0, frame_h - 1))
    if rx1 <= rx0 or ry1 <= ry0:
        return None

    span = max(rx1 - rx0, ry1 - ry0)
    stat_step = max(8, int(span / 20))
    scan_step = max(5, int(span / 34))
    neutral_count = 0
    neutral_sum = 0.0
    for y in range(ry0, ry1 + 1, stat_step):
        for x in range(rx0, rx1 + 1, stat_step):
            pixel = chw_pixel(chw_img, x, y)
            if pixel is None:
                continue
            r, g, b = pixel
            bright = (float(r) + float(g) + float(b)) / 3.0
            spread = max(r, g, b) - min(r, g, b)
            if spread <= 90:
                neutral_count += 1
                neutral_sum += bright
    if neutral_count < 16:
        return None

    threshold = neutral_sum / float(neutral_count) + 18.0
    if threshold < 120.0:
        threshold = 120.0
    if threshold > 190.0:
        threshold = 190.0

    points = []
    for y in range(ry0, ry1 + 1, scan_step):
        for x in range(rx0, rx1 + 1, scan_step):
            pixel = chw_pixel(chw_img, x, y)
            if pixel is None:
                continue
            r, g, b = pixel
            bright = (float(r) + float(g) + float(b)) / 3.0
            spread = max(r, g, b) - min(r, g, b)
            if bright >= threshold and spread <= 95:
                points.append((x, y))
    if len(points) < 16:
        return None

    quad = order_quad(points)
    min_area = max(64.0, box_w * box_h * 0.08)
    if quad is None or quad_area(quad) < min_area:
        return None
    return quad


def append_path_point(points, x, y, frame_w=None, frame_h=None):
    if frame_w is not None and frame_h is not None:
        x = clamp(x, 0, frame_w - 1)
        y = clamp(y, 0, frame_h - 1)
    points.append((float(x), float(y)))


def append_path_line(points, ax, ay, bx, by, steps, frame_w=None, frame_h=None):
    steps = max(1, int(steps))
    for index in range(steps):
        t = float(index) / float(steps)
        append_path_point(
            points,
            float(ax) + (float(bx) - float(ax)) * t,
            float(ay) + (float(by) - float(ay)) * t,
            frame_w,
            frame_h
        )


def build_outline_path_from_bounds(label, x0, y0, x1, y1, outline_points, frame_w=None, frame_h=None):
    return build_outline_path_from_bounds_with_triangle_direction(
        label,
        x0,
        y0,
        x1,
        y1,
        outline_points,
        DEFAULT_TRIANGLE_DIRECTION,
        frame_w,
        frame_h
    )


def normalize_triangle_direction(direction):
    direction = str(direction or DEFAULT_TRIANGLE_DIRECTION)
    if direction not in ("up", "down", "left", "right"):
        return DEFAULT_TRIANGLE_DIRECTION
    return direction


def triangle_vertices_from_bounds(x0, y0, x1, y1, direction):
    cx = (float(x0) + float(x1)) / 2.0
    cy = (float(y0) + float(y1)) / 2.0
    direction = normalize_triangle_direction(direction)
    if direction == "down":
        return ((x0, y0), (x1, y0), (cx, y1))
    if direction == "left":
        return ((x1, y0), (x1, y1), (x0, cy))
    if direction == "right":
        return ((x0, y0), (x0, y1), (x1, cy))
    return ((cx, y0), (x0, y1), (x1, y1))


def build_outline_path_from_bounds_with_triangle_direction(
    label,
    x0,
    y0,
    x1,
    y1,
    outline_points,
    triangle_direction=DEFAULT_TRIANGLE_DIRECTION,
    frame_w=None,
    frame_h=None
):
    label = str(label)
    x0 = float(x0)
    y0 = float(y0)
    x1 = float(x1)
    y1 = float(y1)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    min_span = 2.0 if frame_w is not None and frame_h is not None else 0.002
    if x1 - x0 < min_span or y1 - y0 < min_span:
        return []

    count = max(12, int(outline_points))
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    min_radius = 1.0 if frame_w is not None and frame_h is not None else 0.001
    rx = max(min_radius, (x1 - x0) / 2.0)
    ry = max(min_radius, (y1 - y0) / 2.0)
    points = []

    if label == "circle":
        for index in range(count):
            angle = 2.0 * math.pi * float(index) / float(count)
            append_path_point(
                points,
                cx + math.cos(angle) * rx,
                cy + math.sin(angle) * ry,
                frame_w,
                frame_h
            )
        return points

    if label == "triangle":
        steps = max(4, int(count / 3))
        vertices = triangle_vertices_from_bounds(x0, y0, x1, y1, triangle_direction)
        for edge in range(3):
            ax, ay = vertices[edge]
            bx, by = vertices[(edge + 1) % 3]
            append_path_line(points, ax, ay, bx, by, steps, frame_w, frame_h)
        return points

    steps = max(4, int(count / 4))
    append_path_line(points, x0, y0, x1, y0, steps, frame_w, frame_h)
    append_path_line(points, x1, y0, x1, y1, steps, frame_w, frame_h)
    append_path_line(points, x1, y1, x0, y1, steps, frame_w, frame_h)
    append_path_line(points, x0, y1, x0, y0, steps, frame_w, frame_h)
    return points


def build_outline_path(detection, frame_w, frame_h, outline_points, triangle_direction=DEFAULT_TRIANGLE_DIRECTION):
    if detection is None:
        return []

    _cls, label, _score, x0, y0, x1, y1 = detection
    return build_outline_path_from_bounds_with_triangle_direction(
        label,
        x0,
        y0,
        x1,
        y1,
        outline_points,
        triangle_direction,
        frame_w,
        frame_h
    )


def bounds_to_quad(bounds):
    x0, y0, x1, y1 = bounds
    return (
        (float(x0), float(y0)),
        (float(x1), float(y0)),
        (float(x1), float(y1)),
        (float(x0), float(y1))
    )


def detection_image_quad(raw, detections, target, labels, frame_w, frame_h, coord_w, coord_h, mask_thresh):
    quad = detection_contour_quad(raw, detections, target, labels, frame_w, frame_h, mask_thresh)
    if quad is not None:
        return quad
    bounds = detection_image_bounds(target, frame_w, frame_h)
    if bounds is None:
        return None
    return bounds_to_quad(bounds)


def build_lower_outline_path(
    raw,
    detections,
    target,
    labels,
    frame_w,
    frame_h,
    coord_w,
    coord_h,
    outline_points,
    triangle_direction,
    lower_gap_ratio,
    mask_thresh
):
    if target is None:
        return []

    paper = choose_paper_for_target(detections, target)
    if paper is None:
        return []

    paper_quad = detection_image_quad(raw, detections, paper, labels, frame_w, frame_h, coord_w, coord_h, mask_thresh)
    if paper_quad is None:
        return []

    page_quad = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    page_to_image = solve_homography(page_quad, paper_quad)
    image_to_page = solve_homography(paper_quad, page_quad)
    if page_to_image is None or image_to_page is None:
        return []

    bounds = detection_image_bounds(target, frame_w, frame_h)
    if bounds is None:
        return []

    page_points = []
    for x, y in bounds_to_quad(bounds):
        page_points.append(apply_homography(x, y, image_to_page))
    u_values = [point[0] for point in page_points]
    v_values = [point[1] for point in page_points]
    u0 = clamp(min(u_values), 0.0, 1.0)
    u1 = clamp(max(u_values), 0.0, 1.0)
    v0 = clamp(min(v_values), 0.0, 1.0)
    v1 = clamp(max(v_values), 0.0, 1.0)
    if u1 - u0 < 0.002 or v1 - v0 < 0.002:
        return []

    _cls, label, _score, _x0, _y0, _x1, _y1 = target
    upper_path = build_outline_path_from_bounds_with_triangle_direction(
        label,
        u0,
        v0,
        u1,
        v1,
        outline_points,
        triangle_direction
    )
    offset_v = 1.0 + float(lower_gap_ratio)
    lower_path = []
    for u, v in upper_path:
        lower_path.append(apply_homography(u, v + offset_v, page_to_image))
    return lower_path


def path_bounds(path):
    if not path:
        return None
    min_x = path[0][0]
    max_x = path[0][0]
    min_y = path[0][1]
    max_y = path[0][1]
    for x, y in path:
        if x < min_x:
            min_x = x
        if x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        if y > max_y:
            max_y = y
    return min_x, min_y, max_x, max_y


def output_path_bounds(path, width, height, coord_width, coord_height, calib_state, aim_offset_x, aim_offset_y):
    if not path:
        return None
    homography = calibration_homography(calib_state)
    first_x, first_y = map_output_point(path[0][0], path[0][1], width, height, coord_width, coord_height)
    first_x, first_y = adjust_output_point(first_x, first_y, homography, aim_offset_x, aim_offset_y)
    min_x = first_x
    max_x = first_x
    min_y = first_y
    max_y = first_y
    for px, py in path[1:]:
        tx, ty = map_output_point(px, py, width, height, coord_width, coord_height)
        tx, ty = adjust_output_point(tx, ty, homography, aim_offset_x, aim_offset_y)
        if tx < min_x:
            min_x = tx
        if tx > max_x:
            max_x = tx
        if ty < min_y:
            min_y = ty
        if ty > max_y:
            max_y = ty
    return min_x, min_y, max_x, max_y


def make_outline_stability_state():
    return {
        "active_path": None,
        "active_detection": None,
        "active_frame": -1,
        "candidate_path": None,
        "candidate_detection": None,
        "candidate_count": 0,
        "missing_count": 0,
    }


def detection_label(detection):
    if detection is None:
        return ""
    try:
        return str(detection[1])
    except Exception:
        return ""


def outline_path_delta(left, right, width, height, coord_width, coord_height, calib_state, aim_offset_x, aim_offset_y):
    left_bounds = output_path_bounds(left, width, height, coord_width, coord_height, calib_state, aim_offset_x, aim_offset_y)
    right_bounds = output_path_bounds(right, width, height, coord_width, coord_height, calib_state, aim_offset_x, aim_offset_y)
    if left_bounds is None or right_bounds is None:
        return 999999.0

    l0, t0, l1, t1 = left_bounds
    r0, b0, r1, b1 = right_bounds
    left_cx = (float(l0) + float(l1)) / 2.0
    left_cy = (float(t0) + float(t1)) / 2.0
    right_cx = (float(r0) + float(r1)) / 2.0
    right_cy = (float(b0) + float(b1)) / 2.0
    left_w = abs(float(l1) - float(l0))
    left_h = abs(float(t1) - float(t0))
    right_w = abs(float(r1) - float(r0))
    right_h = abs(float(b1) - float(b0))
    return max(
        abs(right_cx - left_cx),
        abs(right_cy - left_cy),
        abs(right_w - left_w) / 2.0,
        abs(right_h - left_h) / 2.0
    )


def outline_paths_similar(
    left_detection,
    left_path,
    right_detection,
    right_path,
    width,
    height,
    coord_width,
    coord_height,
    calib_state,
    aim_offset_x,
    aim_offset_y,
    max_jump
):
    if left_path is None or right_path is None:
        return False
    if detection_label(left_detection) != detection_label(right_detection):
        return False
    max_jump = float(max_jump)
    if max_jump <= 0.0:
        return True
    delta = outline_path_delta(
        left_path,
        right_path,
        width,
        height,
        coord_width,
        coord_height,
        calib_state,
        aim_offset_x,
        aim_offset_y
    )
    return delta <= max_jump


def remember_outline_candidate(
    state,
    detection,
    path,
    width,
    height,
    coord_width,
    coord_height,
    calib_state,
    aim_offset_x,
    aim_offset_y,
    max_jump
):
    if outline_paths_similar(
        state.get("candidate_detection"),
        state.get("candidate_path"),
        detection,
        path,
        width,
        height,
        coord_width,
        coord_height,
        calib_state,
        aim_offset_x,
        aim_offset_y,
        max_jump
    ):
        state["candidate_count"] = int(state.get("candidate_count", 0)) + 1
    else:
        state["candidate_count"] = 1
    state["candidate_detection"] = detection
    state["candidate_path"] = path


def activate_outline_path(state, frame_id, detection, path):
    state["active_detection"] = detection
    state["active_path"] = path
    state["active_frame"] = int(frame_id)
    state["candidate_detection"] = None
    state["candidate_path"] = None
    state["candidate_count"] = 0
    state["missing_count"] = 0


def select_stable_outline_path(
    state,
    frame_id,
    detection,
    path,
    stable_frames,
    max_jump,
    missing_hold_frames,
    width,
    height,
    coord_width,
    coord_height,
    calib_state,
    aim_offset_x,
    aim_offset_y
):
    needed = max(1, int(stable_frames))
    hold_frames = max(0, int(missing_hold_frames))
    active_path = state.get("active_path")
    active_detection = state.get("active_detection")

    if path:
        state["missing_count"] = 0
        if active_path is not None:
            if outline_paths_similar(
                active_detection,
                active_path,
                detection,
                path,
                width,
                height,
                coord_width,
                coord_height,
                calib_state,
                aim_offset_x,
                aim_offset_y,
                max_jump
            ):
                activate_outline_path(state, frame_id, detection, path)
                return detection, path, False, int(frame_id), "active", 0

            remember_outline_candidate(
                state,
                detection,
                path,
                width,
                height,
                coord_width,
                coord_height,
                calib_state,
                aim_offset_x,
                aim_offset_y,
                max_jump
            )
            delta = outline_path_delta(
                active_path,
                path,
                width,
                height,
                coord_width,
                coord_height,
                calib_state,
                aim_offset_x,
                aim_offset_y
            )
            if int(state.get("candidate_count", 0)) >= needed and (float(max_jump) <= 0.0 or delta <= float(max_jump)):
                activate_outline_path(state, frame_id, detection, path)
                return detection, path, False, int(frame_id), "confirmed", 0
            return active_detection, active_path, True, int(state.get("active_frame", -1)), "hold_jump", int(delta)

        remember_outline_candidate(
            state,
            detection,
            path,
            width,
            height,
            coord_width,
            coord_height,
            calib_state,
            aim_offset_x,
            aim_offset_y,
            max_jump
        )
        if int(state.get("candidate_count", 0)) >= needed:
            activate_outline_path(state, frame_id, detection, path)
            return detection, path, False, int(frame_id), "confirmed", 0
        return None, None, False, -1, "pending", int(state.get("candidate_count", 0))

    state["candidate_detection"] = None
    state["candidate_path"] = None
    state["candidate_count"] = 0
    if active_path is not None and int(state.get("missing_count", 0)) < hold_frames:
        state["missing_count"] = int(state.get("missing_count", 0)) + 1
        return active_detection, active_path, True, int(state.get("active_frame", -1)), "hold_missing", int(state.get("missing_count", 0))

    state["active_detection"] = None
    state["active_path"] = None
    state["active_frame"] = -1
    state["missing_count"] = 0
    return None, None, False, -1, "missing", 0


def emit_outline_stability(frame_id, status, value=0, needed=0, active_frame=-1):
    print(
        "JLC_OUTLINE_STABLE frame={} status={} value={} needed={} active_frame={}".format(
            int(frame_id),
            status,
            int(value),
            int(needed),
            int(active_frame)
        )
    )


def detection_edge_state(detection, frame_w, frame_h, margin):
    bounds = detection_image_bounds(detection, frame_w, frame_h)
    if bounds is None:
        return "missing"
    x0, y0, x1, y1 = bounds
    margin = max(0, int(margin))
    if margin <= 0:
        return ""
    if x0 <= margin or y0 <= margin or x1 >= float(frame_w - 1 - margin) or y1 >= float(frame_h - 1 - margin):
        return "edge"
    return ""


def outline_lock_reject_reason(aim_mode, detections, target, paper, frame_w, frame_h, margin):
    target_state = detection_edge_state(target, frame_w, frame_h, margin)
    if target_state:
        return "target_" + target_state
    if aim_mode == "lower-outline":
        if paper is None:
            return "paper_missing"
        paper_state = detection_edge_state(paper, frame_w, frame_h, margin)
        if paper_state:
            return "paper_" + paper_state
    return ""


def emit_outline_lock_skip(frame_id, reason, target=None, paper=None):
    msg = "JLC_OUTLINE_LOCK_SKIP frame={} reason={}".format(int(frame_id), reason)
    if target is not None:
        _cls, label, score, x0, y0, x1, y1 = target
        msg += " target_label={} target_conf={:.3f} target_x0={} target_y0={} target_x1={} target_y1={}".format(
            label,
            float(score),
            int(x0),
            int(y0),
            int(x1),
            int(y1)
        )
    if paper is not None:
        _cls, label, score, x0, y0, x1, y1 = paper
        msg += " paper_label={} paper_conf={:.3f} paper_x0={} paper_y0={} paper_x1={} paper_y1={}".format(
            label,
            float(score),
            int(x0),
            int(y0),
            int(x1),
            int(y1)
        )
    print(msg)


def emit_outline_lock(frame_id, aim_mode, detection, paper, path, width, height, coord_width, coord_height, calib_state, aim_offset_x, aim_offset_y):
    if detection is None:
        return
    cls, label, score, x0, y0, x1, y1 = detection
    raw_bounds = path_bounds(path)
    out_bounds = output_path_bounds(path, width, height, coord_width, coord_height, calib_state, aim_offset_x, aim_offset_y)
    msg = "JLC_OUTLINE_LOCK frame={} mode={} points={} cls={} label={} conf={:.3f}".format(
        int(frame_id),
        aim_mode,
        len(path),
        int(cls),
        label,
        float(score)
    )
    msg += " target_x0={} target_y0={} target_x1={} target_y1={}".format(int(x0), int(y0), int(x1), int(y1))
    if paper is not None:
        _paper_cls, paper_label, paper_score, px0, py0, px1, py1 = paper
        msg += " paper_label={} paper_conf={:.3f} paper_x0={} paper_y0={} paper_x1={} paper_y1={}".format(
            paper_label,
            float(paper_score),
            int(px0),
            int(py0),
            int(px1),
            int(py1)
        )
    if raw_bounds is not None:
        rx0, ry0, rx1, ry1 = raw_bounds
        msg += " path_x0={} path_y0={} path_x1={} path_y1={}".format(int(rx0), int(ry0), int(rx1), int(ry1))
    if out_bounds is not None:
        tx0, ty0, tx1, ty1 = out_bounds
        msg += " tx0={} ty0={} tx1={} ty1={}".format(int(tx0), int(ty0), int(tx1), int(ty1))
    print(msg)


def send_outline_path_point(
    uart,
    frame_id,
    detection,
    path,
    outline_index,
    width,
    height,
    coord_width,
    coord_height,
    calib_state,
    aim_offset_x,
    aim_offset_y,
    debug_mode,
    locked=False,
    lock_frame=-1,
    laser_state=None
):
    before_outline_point_laser(laser_state, frame_id)
    path_index = int(outline_index) % len(path)
    px, py = path[path_index]
    tx, ty = map_output_point(px, py, width, height, coord_width, coord_height)
    tx, ty = adjust_output_point(tx, ty, calibration_homography(calib_state), aim_offset_x, aim_offset_y)
    send_target(uart, True, tx, ty, debug=bool(debug_mode), frame_id=frame_id)
    emit_outline(frame_id, detection, path_index, len(path), px, py, tx, ty, locked, lock_frame)
    next_index = int(outline_index) + 1
    after_outline_point_laser(laser_state, frame_id, next_index, len(path))
    return next_index


def detection_corner_point(detection, index, frame_w, frame_h):
    if detection is None:
        return None
    _cls, _label, _score, x0, y0, x1, y1 = detection
    x0 = float(x0)
    y0 = float(y0)
    x1 = float(x1)
    y1 = float(y1)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    corners = (
        (x0, y0),
        (x1, y0),
        (x1, y1),
        (x0, y1)
    )
    x, y = corners[int(index) % 4]
    return clamp(x, 0, frame_w - 1), clamp(y, 0, frame_h - 1)


def quad_corner_point(quad, index, frame_w, frame_h):
    if quad is None or len(quad) < 4:
        return None
    x, y = quad[int(index) % 4]
    return clamp(x, 0, frame_w - 1), clamp(y, 0, frame_h - 1)


def emit_frame(frame_id, width, height, fps, detections):
    msg = "JLC_KPU frame={} width={} height={} fps={:.1f} count={}".format(int(frame_id), int(width), int(height), float(fps), len(detections))
    print(msg)
    for cls, label, score, x0, y0, x1, y1 in detections:
        msg = "JLC_DET frame={} cls={} label={} conf={:.3f}".format(int(frame_id), int(cls), label, float(score))
        msg += " x0={} y0={} x1={} y1={}".format(int(x0), int(y0), int(x1), int(y1))
        print(msg)


def emit_chw_rgb_base64(chw_img, source_width, source_height, max_output_width):
    import sys
    import ubinascii

    source_width = max(1, int(source_width))
    source_height = max(1, int(source_height))
    shape = chw_img.shape
    if len(shape) != 3 or int(shape[0]) != 3 or int(shape[1]) != source_height or int(shape[2]) != source_width:
        raise RuntimeError("expected CHW RGB ndarray shape 3x{}x{}, got {}".format(source_height, source_width, shape))

    scale = max(1, int(math.ceil(source_width / float(max_output_width))))
    out_w = int((source_width + scale - 1) // scale)
    out_h = int((source_height + scale - 1) // scale)
    msg = "DEBUG_IMAGE_BEGIN width={} height={} scale={} source_width={} source_height={}".format(out_w, out_h, scale, source_width, source_height)
    print(msg)
    plane_r = chw_img[0]
    plane_g = chw_img[1]
    plane_b = chw_img[2]
    for y in range(0, source_height, scale):
        row = bytearray()
        for x in range(0, source_width, scale):
            row.append(int(plane_r[y][x]) & 0xFF)
            row.append(int(plane_g[y][x]) & 0xFF)
            row.append(int(plane_b[y][x]) & 0xFF)
        sys.stdout.write(ubinascii.b2a_base64(row).decode())
    print("DEBUG_IMAGE_END")


def emit_aim(frame_id, detection, tx=0, ty=0):
    if detection is None:
        print("JLC_AIM frame={} valid=0".format(int(frame_id)))
        return
    cls, label, score, x0, y0, x1, y1 = detection
    cx = (float(x0) + float(x1)) / 2.0
    cy = (float(y0) + float(y1)) / 2.0
    msg = "JLC_AIM frame={} valid=1 cls={} label={} conf={:.3f}".format(int(frame_id), int(cls), label, float(score))
    msg += " cx={} cy={} tx={} ty={}".format(int(cx), int(cy), int(tx), int(ty))
    print(msg)


def emit_outline(frame_id, detection, path_index=0, path_count=0, x=0, y=0, tx=0, ty=0, locked=False, lock_frame=-1, reason=""):
    if detection is None:
        msg = "JLC_OUTLINE frame={} valid=0".format(int(frame_id))
        if reason:
            msg += " reason={}".format(reason)
        print(msg)
        return
    cls, label, score, _x0, _y0, _x1, _y1 = detection
    msg = "JLC_OUTLINE frame={} valid=1 cls={} label={} conf={:.3f}".format(int(frame_id), int(cls), label, float(score))
    msg += " index={} points={} x={} y={} tx={} ty={}".format(int(path_index), int(path_count), int(x), int(y), int(tx), int(ty))
    msg += " locked={} lock_frame={}".format(int(bool(locked)), int(lock_frame))
    print(msg)


def emit_corner(frame_id, detection, corner_index=0, x=0, y=0, tx=0, ty=0, source="bbox"):
    if detection is None:
        print("JLC_CORNER frame={} valid=0 index={} name={}".format(int(frame_id), int(corner_index), corner_name(corner_index)))
        return
    cls, label, score, _x0, _y0, _x1, _y1 = detection
    msg = "JLC_CORNER frame={} valid=1 cls={} label={} conf={:.3f}".format(int(frame_id), int(cls), label, float(score))
    msg += " index={} name={} source={}".format(int(corner_index), corner_name(corner_index), source)
    msg += " x={} y={} tx={} ty={}".format(int(x), int(y), int(tx), int(ty))
    print(msg)


def run_kpu_yolo(
    kmodel_path=DEFAULT_KMODEL_PATH,
    labels=None,
    target_labels=None,
    duration_ms=0,
    frame_hz=DEFAULT_FRAME_HZ,
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    model_width=DEFAULT_MODEL_WIDTH,
    model_height=DEFAULT_MODEL_HEIGHT,
    coord_width=DEFAULT_COORD_WIDTH,
    coord_height=DEFAULT_COORD_HEIGHT,
    task_type="segment",
    conf_thresh=DEFAULT_CONF,
    nms_thresh=DEFAULT_NMS,
    mask_thresh=DEFAULT_MASK,
    max_boxes=DEFAULT_MAX_BOXES,
    display_mode=DEFAULT_DISPLAY_MODE,
    draw_on_board=True,
    aim_enabled=False,
    aim_mode=DEFAULT_AIM_MODE,
    corner_source=DEFAULT_CORNER_SOURCE,
    outline_points=DEFAULT_OUTLINE_POINTS,
    triangle_direction=DEFAULT_TRIANGLE_DIRECTION,
    lower_gap_ratio=DEFAULT_LOWER_GAP_RATIO,
    outline_open_loop=DEFAULT_OUTLINE_OPEN_LOOP,
    outline_lock_margin=DEFAULT_OUTLINE_LOCK_MARGIN,
    outline_stable_frames=DEFAULT_OUTLINE_STABLE_FRAMES,
    outline_max_jump=DEFAULT_OUTLINE_MAX_JUMP,
    outline_missing_hold_frames=DEFAULT_OUTLINE_MISSING_HOLD_FRAMES,
    calib_mode=DEFAULT_CALIB_MODE,
    calib_src_points="",
    calib_dst_points="",
    aim_offset_x=DEFAULT_AIM_OFFSET_X,
    aim_offset_y=DEFAULT_AIM_OFFSET_Y,
    live_offset=DEFAULT_LIVE_OFFSET,
    laser_enabled=DEFAULT_LASER_ENABLED,
    laser_pin=DEFAULT_LASER_PIN,
    laser_active_high=DEFAULT_LASER_ACTIVE_HIGH,
    laser_cycle_only=DEFAULT_LASER_CYCLE_ONLY,
    wait_start_button=DEFAULT_WAIT_START_BUTTON,
    start_button_pin=DEFAULT_START_BUTTON_PIN,
    start_button_active_low=DEFAULT_START_BUTTON_ACTIVE_LOW,
    start_button_debounce_ms=DEFAULT_START_BUTTON_DEBOUNCE_MS,
    target_settle_ms=DEFAULT_TARGET_SETTLE_MS,
    search_while_unlocked=DEFAULT_SEARCH_WHILE_UNLOCKED,
    search_x=DEFAULT_SEARCH_X,
    search_y=DEFAULT_SEARCH_Y,
    idle_at_end=True,
    tx_pin=DEFAULT_TX_PIN,
    rx_pin=DEFAULT_RX_PIN,
    uart_port=DEFAULT_UART_PORT,
    tx_function=DEFAULT_TX_FUNCTION,
    rx_function=DEFAULT_RX_FUNCTION,
    baudrate=DEFAULT_BAUDRATE,
    debug_mode=0
):
    from libs.PipeLine import PipeLine
    from libs.YOLO import YOLO11

    labels = make_labels(labels)
    target_labels = make_target_labels(target_labels)
    rgb888p_size = [int(width), int(height)]
    model_input_size = [int(model_width), int(model_height)]
    interval_ms = int(1000 / max(float(frame_hz), 1.0))
    aim_mode = str(aim_mode)
    if aim_mode not in ("center", "outline", "lower-outline", "corner"):
        aim_mode = DEFAULT_AIM_MODE
    corner_source = str(corner_source)
    if corner_source not in ("auto", "bbox", "contour", "image-contour"):
        corner_source = DEFAULT_CORNER_SOURCE
    triangle_direction = normalize_triangle_direction(triangle_direction)
    calib_state = make_calibration_state(calib_mode, calib_src_points, calib_dst_points, coord_width, coord_height)

    msg = "JLC_KPU_START kmodel={} task={} labels={} targets={}".format(kmodel_path, task_type, ",".join(labels), ",".join(target_labels))
    msg += " frame={}x{} model={}x{} coord={}x{}".format(int(width), int(height), int(model_width), int(model_height), int(coord_width), int(coord_height))
    msg += " conf={} nms={} mask={} hz={}".format(float(conf_thresh), float(nms_thresh), float(mask_thresh), float(frame_hz))
    msg += " aim={} aim_mode={} corner_source={} outline_points={} triangle_direction={} lower_gap={}".format(
        int(bool(aim_enabled)),
        aim_mode,
        corner_source,
        int(outline_points),
        triangle_direction,
        float(lower_gap_ratio)
    )
    msg += " outline_open_loop={} outline_lock_margin={}".format(int(bool(outline_open_loop)), int(outline_lock_margin))
    msg += " outline_stable_frames={} outline_max_jump={} outline_missing_hold_frames={}".format(
        int(outline_stable_frames),
        int(outline_max_jump),
        int(outline_missing_hold_frames)
    )
    msg += " calib={} offset=({}, {}) live_offset={}".format(calib_mode, int(aim_offset_x), int(aim_offset_y), int(bool(live_offset)))
    msg += " laser_enabled={} laser_pin={} laser_active_high={} laser_cycle_only={}".format(
        int(bool(laser_enabled)),
        int(laser_pin),
        int(bool(laser_active_high)),
        int(bool(laser_cycle_only)),
    )
    msg += " wait_button={} button_pin={} target_settle_ms={} search_unlocked={} search=({}, {})".format(
        int(bool(wait_start_button)),
        int(start_button_pin),
        int(target_settle_ms),
        int(bool(search_while_unlocked)),
        int(search_x),
        int(search_y),
    )
    print(msg)

    pl = None
    yolo = None
    uart = None
    laser_state = None
    button_state = None
    frame_id = 0
    outline_index = 0
    locked_outline_path = None
    locked_outline_detection = None
    locked_outline_frame = -1
    outline_stability = make_outline_stability_state()
    target_settle_state = make_target_settle_state()
    corner_index = 0
    live_offset_state = make_live_offset_state(live_offset)
    start_ms = ticks_ms()
    last_ms = start_ms
    try:
        exitpoint_enable()
        if aim_enabled:
            uart = configure_uart(tx_pin, rx_pin, uart_port, tx_function, rx_function, baudrate)
            laser_state = make_laser_state(laser_enabled, laser_pin, laser_active_high, laser_cycle_only)
            if laser_state is not None and not bool(laser_cycle_only) and aim_mode not in ("outline", "lower-outline"):
                set_laser_state(laser_state, True, "aim_start")
            button_state = make_start_button_state(wait_start_button, start_button_pin, start_button_active_low)
            wait_for_start_button(button_state, start_button_debounce_ms)
        pl = PipeLine(rgb888p_size=rgb888p_size, display_mode=display_mode)
        pl.create()
        display_size = pl.get_display_size()
        yolo_args = {
            "task_type": str(task_type),
            "mode": "video",
            "kmodel_path": kmodel_path,
            "labels": labels,
            "rgb888p_size": rgb888p_size,
            "model_input_size": model_input_size,
            "display_size": display_size,
            "conf_thresh": float(conf_thresh),
            "nms_thresh": float(nms_thresh),
            "max_boxes_num": int(max_boxes),
            "debug_mode": int(debug_mode),
        }
        if str(task_type) == "segment":
            yolo_args["mask_thresh"] = float(mask_thresh)
        yolo = YOLO11(**yolo_args)
        yolo.config_preprocess()

        while should_continue(start_ms, duration_ms):
            exitpoint_poll()
            loop_start = ticks_ms()
            img = pl.get_frame()
            try:
                raw = yolo.run(img)
            except Exception as exc:
                print("JLC_ERROR inference_error={}".format(repr(exc)))
                if str(task_type) == "segment":
                    print("JLC_ERROR segment task needs a kmodel converted with test_yolo11/segment/to_kmodel.py")
                break
            if int(debug_mode):
                print("JLC_RAW frame={} raw={}".format(int(frame_id), raw))

            detections = decode_yolo_result(raw, labels, int(width), int(height))
            if not detections:
                for item in iter_detection_items(raw):
                    parsed = normalize_detection(item, labels, int(width), int(height))
                    if parsed is not None:
                        detections.append(parsed)

            now = ticks_ms()
            elapsed = max(1, ticks_diff(now, last_ms))
            fps = 1000.0 / float(elapsed)
            last_ms = now
            emit_frame(frame_id, width, height, fps, detections)
            aim_offset_x, aim_offset_y, calib_state, corner_index, live_offset_stop = poll_live_offset_state(
                live_offset_state,
                aim_offset_x,
                aim_offset_y,
                calib_state,
                corner_index
            )
            if live_offset_stop:
                break
            if aim_enabled:
                outline_mode = aim_mode in ("outline", "lower-outline")
                if outline_mode and bool(outline_open_loop) and locked_outline_path:
                    point_laser_state, outline_index = select_laser_for_outline_point(
                        target_settle_state,
                        laser_state,
                        frame_id,
                        target_settle_ms,
                        outline_index
                    )
                    outline_index = send_outline_path_point(
                        uart,
                        frame_id,
                        locked_outline_detection,
                        locked_outline_path,
                        outline_index,
                        width,
                        height,
                        coord_width,
                        coord_height,
                        calib_state,
                        aim_offset_x,
                        aim_offset_y,
                        debug_mode,
                        True,
                        locked_outline_frame,
                        point_laser_state
                    )
                else:
                    target = choose_aim_detection(detections, target_labels)
                    if target is None:
                        if aim_mode in ("outline", "lower-outline"):
                            selected_detection, selected_path, path_held, selected_frame, stable_status, stable_value = select_stable_outline_path(
                                outline_stability,
                                frame_id,
                                None,
                                None,
                                outline_stable_frames,
                                outline_max_jump,
                                outline_missing_hold_frames,
                                width,
                                height,
                                coord_width,
                                coord_height,
                                calib_state,
                                aim_offset_x,
                                aim_offset_y
                            )
                            emit_outline_stability(
                                frame_id,
                                stable_status,
                                stable_value,
                                outline_stable_frames,
                                selected_frame
                            )
                            if selected_path:
                                point_laser_state, outline_index = select_laser_for_outline_point(
                                    target_settle_state,
                                    laser_state,
                                    frame_id,
                                    target_settle_ms,
                                    outline_index
                                )
                                outline_index = send_outline_path_point(
                                    uart,
                                    frame_id,
                                    selected_detection,
                                    selected_path,
                                    outline_index,
                                    width,
                                    height,
                                    coord_width,
                                    coord_height,
                                    calib_state,
                                    aim_offset_x,
                                    aim_offset_y,
                                    debug_mode,
                                    bool(path_held),
                                    selected_frame,
                                    point_laser_state
                                )
                            else:
                                reset_target_settle_state(target_settle_state, laser_state, frame_id, stable_status)
                                send_unlocked_search_or_idle(
                                    uart,
                                    frame_id,
                                    search_while_unlocked,
                                    search_x,
                                    search_y,
                                    debug_mode,
                                    stable_status
                                )
                                emit_outline(frame_id, None, reason=stable_status)
                                outline_index = 0
                        elif aim_mode == "corner":
                            send_unlocked_search_or_idle(
                                uart,
                                frame_id,
                                search_while_unlocked,
                                search_x,
                                search_y,
                                debug_mode,
                                "corner_missing"
                            )
                            emit_corner(frame_id, None, corner_index)
                        else:
                            send_unlocked_search_or_idle(
                                uart,
                                frame_id,
                                search_while_unlocked,
                                search_x,
                                search_y,
                                debug_mode,
                                "target_missing"
                            )
                            emit_aim(frame_id, None)
                    elif aim_mode in ("outline", "lower-outline"):
                        paper_for_lock = None
                        if aim_mode == "lower-outline":
                            paper_for_lock = choose_paper_for_target(detections, target)
                            path = build_lower_outline_path(
                                raw,
                                detections,
                                target,
                                labels,
                                int(width),
                                int(height),
                                int(coord_width),
                                int(coord_height),
                                outline_points,
                                triangle_direction,
                                lower_gap_ratio,
                                mask_thresh
                            )
                        else:
                            path = build_outline_path(target, int(width), int(height), outline_points, triangle_direction)
                        if path:
                            lock_reject_reason = ""
                            if bool(outline_open_loop) and locked_outline_path is None:
                                lock_reject_reason = outline_lock_reject_reason(
                                    aim_mode,
                                    detections,
                                    target,
                                    paper_for_lock,
                                    int(width),
                                    int(height),
                                    outline_lock_margin
                                )
                            if lock_reject_reason:
                                emit_outline_lock_skip(frame_id, lock_reject_reason, target, paper_for_lock)
                                reset_target_settle_state(target_settle_state, laser_state, frame_id, lock_reject_reason)
                                send_unlocked_search_or_idle(
                                    uart,
                                    frame_id,
                                    search_while_unlocked,
                                    search_x,
                                    search_y,
                                    debug_mode,
                                    lock_reject_reason
                                )
                                emit_outline(frame_id, None, reason=lock_reject_reason)
                                outline_index = 0
                            else:
                                selected_detection, selected_path, path_held, selected_frame, stable_status, stable_value = select_stable_outline_path(
                                    outline_stability,
                                    frame_id,
                                    target,
                                    path,
                                    outline_stable_frames,
                                    outline_max_jump,
                                    outline_missing_hold_frames,
                                    width,
                                    height,
                                    coord_width,
                                    coord_height,
                                    calib_state,
                                    aim_offset_x,
                                    aim_offset_y
                                )
                                if stable_status not in ("active", "confirmed"):
                                    emit_outline_stability(
                                        frame_id,
                                        stable_status,
                                        stable_value,
                                        outline_stable_frames,
                                        selected_frame
                                    )
                                if selected_path is None:
                                    reset_target_settle_state(target_settle_state, laser_state, frame_id, stable_status)
                                    send_unlocked_search_or_idle(
                                        uart,
                                        frame_id,
                                        search_while_unlocked,
                                        search_x,
                                        search_y,
                                        debug_mode,
                                        stable_status
                                    )
                                    emit_outline(frame_id, None, reason=stable_status)
                                    outline_index = 0
                                else:
                                    if bool(outline_open_loop) and locked_outline_path is None:
                                        locked_outline_path = selected_path
                                        locked_outline_detection = selected_detection
                                        locked_outline_frame = int(selected_frame)
                                        emit_outline_lock(
                                            frame_id,
                                            aim_mode,
                                            selected_detection,
                                            paper_for_lock,
                                            selected_path,
                                            width,
                                            height,
                                            coord_width,
                                            coord_height,
                                            calib_state,
                                            aim_offset_x,
                                            aim_offset_y
                                        )
                                    path_to_send = locked_outline_path if bool(outline_open_loop) and locked_outline_path else path
                                    detection_to_emit = locked_outline_detection if path_to_send is locked_outline_path else target
                                    path_locked = bool(outline_open_loop) and path_to_send is locked_outline_path
                                    if not bool(outline_open_loop):
                                        path_to_send = selected_path
                                        detection_to_emit = selected_detection
                                        path_locked = bool(path_held)
                                    emit_lock_frame = locked_outline_frame if bool(outline_open_loop) and path_locked else -1
                                    if path_locked and not bool(outline_open_loop):
                                        emit_lock_frame = selected_frame
                                    point_laser_state, outline_index = select_laser_for_outline_point(
                                        target_settle_state,
                                        laser_state,
                                        frame_id,
                                        target_settle_ms,
                                        outline_index
                                    )
                                    outline_index = send_outline_path_point(
                                        uart,
                                        frame_id,
                                        detection_to_emit,
                                        path_to_send,
                                        outline_index,
                                        width,
                                        height,
                                        coord_width,
                                        coord_height,
                                        calib_state,
                                        aim_offset_x,
                                        aim_offset_y,
                                        debug_mode,
                                        path_locked,
                                        emit_lock_frame,
                                        point_laser_state
                                    )
                        else:
                            selected_detection, selected_path, path_held, selected_frame, stable_status, stable_value = select_stable_outline_path(
                                outline_stability,
                                frame_id,
                                target,
                                None,
                                outline_stable_frames,
                                outline_max_jump,
                                outline_missing_hold_frames,
                                width,
                                height,
                                coord_width,
                                coord_height,
                                calib_state,
                                aim_offset_x,
                                aim_offset_y
                            )
                            emit_outline_stability(
                                frame_id,
                                stable_status,
                                stable_value,
                                outline_stable_frames,
                                selected_frame
                            )
                            if selected_path:
                                point_laser_state, outline_index = select_laser_for_outline_point(
                                    target_settle_state,
                                    laser_state,
                                    frame_id,
                                    target_settle_ms,
                                    outline_index
                                )
                                outline_index = send_outline_path_point(
                                    uart,
                                    frame_id,
                                    selected_detection,
                                    selected_path,
                                    outline_index,
                                    width,
                                    height,
                                    coord_width,
                                    coord_height,
                                    calib_state,
                                    aim_offset_x,
                                    aim_offset_y,
                                    debug_mode,
                                    bool(path_held),
                                    selected_frame,
                                    point_laser_state
                                )
                            else:
                                reset_target_settle_state(target_settle_state, laser_state, frame_id, stable_status)
                                send_unlocked_search_or_idle(
                                    uart,
                                    frame_id,
                                    search_while_unlocked,
                                    search_x,
                                    search_y,
                                    debug_mode,
                                    stable_status
                                )
                                emit_outline(frame_id, None, reason=stable_status)
                                outline_index = 0
                    elif aim_mode == "corner":
                        point = None
                        point_source = corner_source
                        if corner_source in ("auto", "contour"):
                            contour_quad = detection_contour_quad(raw, detections, target, labels, int(width), int(height), mask_thresh)
                            point_source = "contour"
                            point = quad_corner_point(contour_quad, corner_index, int(width), int(height))
                        if point is None and corner_source in ("auto", "image-contour"):
                            contour_quad = image_paper_contour_quad(
                                img,
                                raw,
                                detections,
                                target,
                                int(width),
                                int(height),
                                int(coord_width),
                                int(coord_height)
                            )
                            point_source = "image-contour"
                            point = quad_corner_point(contour_quad, corner_index, int(width), int(height))
                        if point is None and corner_source in ("auto", "bbox", "contour", "image-contour"):
                            point_source = "bbox"
                            point = target_image_corner_point(
                                raw,
                                detections,
                                target,
                                corner_index,
                                int(width),
                                int(height),
                                int(coord_width),
                                int(coord_height)
                            )
                        if point is None:
                            point = detection_corner_point(target, corner_index, int(width), int(height))
                        if point is None:
                            send_unlocked_search_or_idle(
                                uart,
                                frame_id,
                                search_while_unlocked,
                                search_x,
                                search_y,
                                debug_mode,
                                "corner_point_missing"
                            )
                            emit_corner(frame_id, None, corner_index)
                        else:
                            px, py = point
                            tx, ty = map_output_point(px, py, width, height, coord_width, coord_height)
                            tx, ty = adjust_output_point(tx, ty, calibration_homography(calib_state), aim_offset_x, aim_offset_y)
                            send_target(uart, True, tx, ty, debug=bool(debug_mode), frame_id=frame_id)
                            emit_corner(frame_id, target, corner_index, px, py, tx, ty, point_source)
                    else:
                        _cls, _label, _score, x0, y0, x1, y1 = target
                        cx = (float(x0) + float(x1)) / 2.0
                        cy = (float(y0) + float(y1)) / 2.0
                        tx, ty = map_output_point(cx, cy, width, height, coord_width, coord_height)
                        tx, ty = adjust_output_point(tx, ty, calibration_homography(calib_state), aim_offset_x, aim_offset_y)
                        send_target(uart, True, tx, ty, debug=bool(debug_mode), frame_id=frame_id)
                        emit_aim(frame_id, target, tx, ty)

            if draw_on_board:
                try:
                    yolo.draw_result(raw, pl.osd_img)
                    pl.show_image()
                except Exception as exc:
                    print("JLC_WARN draw_error={}".format(repr(exc)))

            gc.collect()
            frame_id += 1

            spent = ticks_diff(ticks_ms(), loop_start)
            rest = interval_ms - spent
            if rest > 0:
                sleep_ms(rest)
    finally:
        print("JLC_KPU_STOP frames={}".format(int(frame_id)))
        try:
            set_laser_state(laser_state, False, "stop")
        except Exception as exc:
            print("JLC_WARN laser_stop_error={}".format(repr(exc)))
        try:
            if uart is not None and idle_at_end:
                send_target(uart, False, 0, 0, debug=bool(debug_mode))
        except Exception as exc:
            print("JLC_WARN idle_send_error={}".format(repr(exc)))
        try:
            if uart is not None:
                uart.deinit()
                print("uart deinit ok")
        except Exception as exc:
            print("JLC_WARN uart_deinit_error={}".format(repr(exc)))
        try:
            if yolo is not None:
                yolo.deinit()
        except Exception as exc:
            print("JLC_WARN yolo_deinit_error={}".format(repr(exc)))
        try:
            if pl is not None:
                exitpoint_sleep_mode()
                pl.destroy()
        except Exception as exc:
            print("JLC_WARN pipeline_destroy_error={}".format(repr(exc)))
        gc.collect()


def capture_kpu_snapshot(
    kmodel_path=DEFAULT_KMODEL_PATH,
    labels=None,
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    model_width=DEFAULT_MODEL_WIDTH,
    model_height=DEFAULT_MODEL_HEIGHT,
    task_type="segment",
    conf_thresh=DEFAULT_CONF,
    nms_thresh=DEFAULT_NMS,
    mask_thresh=DEFAULT_MASK,
    max_boxes=DEFAULT_MAX_BOXES,
    display_mode=DEFAULT_DISPLAY_MODE,
    max_output_width=640,
    debug_mode=0
):
    from libs.PipeLine import PipeLine
    from libs.YOLO import YOLO11

    labels = make_labels(labels)
    rgb888p_size = [int(width), int(height)]
    model_input_size = [int(model_width), int(model_height)]

    msg = "JLC_KPU_SNAPSHOT_START kmodel={} task={} labels={}".format(kmodel_path, task_type, ",".join(labels))
    msg += " frame={}x{} model={}x{}".format(int(width), int(height), int(model_width), int(model_height))
    msg += " conf={} nms={} mask={} max_output_width={}".format(float(conf_thresh), float(nms_thresh), float(mask_thresh), int(max_output_width))
    print(msg)

    pl = None
    yolo = None
    try:
        exitpoint_enable()
        pl = PipeLine(rgb888p_size=rgb888p_size, display_mode=display_mode)
        pl.create()
        display_size = pl.get_display_size()
        yolo_args = {
            "task_type": str(task_type),
            "mode": "video",
            "kmodel_path": kmodel_path,
            "labels": labels,
            "rgb888p_size": rgb888p_size,
            "model_input_size": model_input_size,
            "display_size": display_size,
            "conf_thresh": float(conf_thresh),
            "nms_thresh": float(nms_thresh),
            "max_boxes_num": int(max_boxes),
            "debug_mode": int(debug_mode),
        }
        if str(task_type) == "segment":
            yolo_args["mask_thresh"] = float(mask_thresh)
        yolo = YOLO11(**yolo_args)
        yolo.config_preprocess()

        exitpoint_poll()
        img = pl.get_frame()
        raw = yolo.run(img)
        if int(debug_mode):
            print("JLC_RAW frame=0 raw={}".format(raw))

        detections = decode_yolo_result(raw, labels, int(width), int(height))
        if not detections:
            for item in iter_detection_items(raw):
                parsed = normalize_detection(item, labels, int(width), int(height))
                if parsed is not None:
                    detections.append(parsed)

        emit_frame(0, width, height, 0.0, detections)
        print("JLC_KPU_SNAPSHOT_RESULT found={}".format(len(detections)))
        emit_chw_rgb_base64(img, width, height, max_output_width)
    except Exception as exc:
        print("JLC_KPU_SNAPSHOT_ERROR error={}".format(repr(exc)))
        return
    finally:
        try:
            if yolo is not None:
                yolo.deinit()
        except Exception as exc:
            print("JLC_WARN yolo_deinit_error={}".format(repr(exc)))
        try:
            if pl is not None:
                exitpoint_sleep_mode()
                pl.destroy()
        except Exception as exc:
            print("JLC_WARN pipeline_destroy_error={}".format(repr(exc)))
        gc.collect()
