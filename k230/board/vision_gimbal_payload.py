"""K230 board-side vision loop for the TI/MSPM0 gimbal link.

The host CLI sends this file to the K230 MicroPython raw REPL and calls
run_vision(...). Do not save it as main.py or boot.py; nothing here starts
automatically after reset.
"""

from machine import FPIOA, UART
import math
import time


DEFAULT_TX_PIN = 32
DEFAULT_RX_PIN = 33
DEFAULT_UART_PORT = "UART3"
DEFAULT_TX_FUNCTION = "UART3_TXD"
DEFAULT_RX_FUNCTION = "UART3_RXD"
DEFAULT_BAUDRATE = 115200
DEFAULT_FRAME_HZ = 25
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_WHITE_L_MIN = 68
DEFAULT_BLACK_L_MAX = 42
DEFAULT_LAB_AB_LIMIT = 28
DEFAULT_MIN_PAGE_AREA_RATIO = 0.06
DEFAULT_DRAW_DURATION_MS = 20000
DEFAULT_CIRCLE_POINTS = 72

A4_ASPECT = 297.0 / 210.0

_seq = 0


def sleep_ms(ms):
    if hasattr(time, "sleep_ms"):
        time.sleep_ms(int(ms))
    else:
        time.sleep(int(ms) / 1000.0)


def ticks_ms():
    if hasattr(time, "ticks_ms"):
        return time.ticks_ms()
    return int(time.time() * 1000)


def ticks_diff(newer, older):
    if hasattr(time, "ticks_diff"):
        return time.ticks_diff(newer, older)
    return newer - older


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
    value = int(round(value))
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


def send_target(uart, valid, x=0, y=0):
    uart.write(build_target_frame(valid, x, y))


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


def configure_sensor(width, height, warmup_ms):
    from media.media import MediaManager
    from media.sensor import Sensor

    sensor = Sensor()
    sensor.reset()
    sensor.set_framesize(width=int(width), height=int(height))
    sensor.set_pixformat(Sensor.RGB565)
    MediaManager.init()
    sensor.run()
    sleep_ms(warmup_ms)
    print("camera ready {}x{}".format(width, height))
    return sensor, MediaManager


def safe_deinit_sensor(sensor, media_manager):
    try:
        if sensor is not None:
            sensor.stop()
    except Exception as exc:
        print("sensor stop err=", repr(exc))
    try:
        if sensor is not None:
            sensor.deinit()
    except Exception as exc:
        print("sensor deinit err=", repr(exc))
    try:
        if media_manager is not None:
            media_manager.deinit()
    except Exception as exc:
        print("media deinit err=", repr(exc))


def rect_from_obj(obj):
    if hasattr(obj, "rect"):
        return obj.rect()
    return (obj.x(), obj.y(), obj.w(), obj.h())


def obj_value(obj, name, default=0):
    if not hasattr(obj, name):
        return default
    attr = getattr(obj, name)
    if callable(attr):
        return attr()
    return attr


def make_thresholds(white_l_min, black_l_max, ab_limit):
    white = [(int(white_l_min), 100, -int(ab_limit), int(ab_limit), -int(ab_limit), int(ab_limit))]
    black = [(0, int(black_l_max), -int(ab_limit), int(ab_limit), -int(ab_limit), int(ab_limit))]
    return white, black


def clamp_roi(x, y, w, h, image_w, image_h):
    x = max(0, min(int(x), image_w - 1))
    y = max(0, min(int(y), image_h - 1))
    w = max(1, min(int(w), image_w - x))
    h = max(1, min(int(h), image_h - y))
    return (x, y, w, h)


def call_find_blobs(img, thresholds, roi, pixels_threshold, area_threshold, merge):
    if roi is None:
        return img.find_blobs(
            thresholds,
            pixels_threshold=int(pixels_threshold),
            area_threshold=int(area_threshold),
            merge=merge,
        )
    return img.find_blobs(
        thresholds,
        roi=roi,
        pixels_threshold=int(pixels_threshold),
        area_threshold=int(area_threshold),
        merge=merge,
    )


def rect_center(rect):
    x, y, w, h = rect
    return (x + w / 2.0, y + h / 2.0)


def rect_area(rect):
    return max(0, rect[2]) * max(0, rect[3])


def point_in_rect(px, py, rect, margin=0):
    x, y, w, h = rect
    return x - margin <= px <= x + w + margin and y - margin <= py <= y + h + margin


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


def quad_from_rect(rect):
    x, y, w, h = rect
    return (
        (float(x), float(y)),
        (float(x + w), float(y)),
        (float(x + w), float(y + h)),
        (float(x), float(y + h)),
    )


def quad_bounds(quad):
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    x0 = int(min(xs))
    y0 = int(min(ys))
    x1 = int(max(xs))
    y1 = int(max(ys))
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def page_to_image(page, u, v):
    quad = page["quad"]
    tl, tr, br, bl = quad
    top_x = tl[0] + (tr[0] - tl[0]) * u
    top_y = tl[1] + (tr[1] - tl[1]) * u
    bottom_x = bl[0] + (br[0] - bl[0]) * u
    bottom_y = bl[1] + (br[1] - bl[1]) * u
    x = top_x + (bottom_x - top_x) * v
    y = top_y + (bottom_y - top_y) * v
    return (x, y)


def image_to_page_approx(page, x, y):
    px, py, pw, ph = page["rect"]
    return ((float(x) - px) / max(float(pw), 1.0), (float(y) - py) / max(float(ph), 1.0))


def page_aspect_score(rect):
    w = max(float(rect[2]), 1.0)
    h = max(float(rect[3]), 1.0)
    aspect = max(w, h) / min(w, h)
    return 1.0 - min(abs(aspect - A4_ASPECT) / 0.8, 1.0)


def find_page(img, white_threshold, min_page_area_ratio, debug=False):
    image_w = img.width()
    image_h = img.height()
    image_area = float(image_w * image_h)
    min_area = image_area * float(min_page_area_ratio)
    max_area = image_area * 0.94
    candidates = []

    try:
        blobs = call_find_blobs(
            img,
            white_threshold,
            None,
            max(80, int(min_area * 0.02)),
            max(80, int(min_area * 0.02)),
            True,
        )
    except Exception as exc:
        if debug:
            print("white blob err=", repr(exc))
        blobs = []

    center_x = image_w / 2.0
    center_y = image_h / 2.0
    for blob in blobs:
        rect = rect_from_obj(blob)
        area = rect_area(rect)
        if area < min_area or area > max_area:
            continue
        cx, cy = rect_center(rect)
        center_dist = abs(cx - center_x) / max(center_x, 1.0) + abs(cy - center_y) / max(center_y, 1.0)
        score = float(area) * (0.55 + 0.45 * page_aspect_score(rect)) * (1.0 / (1.0 + center_dist))
        candidates.append((score, rect, quad_from_rect(rect), "blob"))

    try:
        rects = img.find_rects(threshold=22000)
    except Exception as exc:
        if debug:
            print("page rect err=", repr(exc))
        rects = []

    for item in rects:
        rect = rect_from_obj(item)
        area = rect_area(rect)
        if area < min_area or area > max_area:
            continue
        quad = order_quad(item.corners()) if hasattr(item, "corners") else quad_from_rect(rect)
        if quad is None:
            continue
        score = float(area) * (0.65 + 0.35 * page_aspect_score(rect))
        candidates.append((score, rect, quad, "rect"))

    if not candidates:
        return None

    score, rect, quad, source = max(candidates, key=lambda item: item[0])
    page = {"rect": rect, "quad": quad, "source": source, "score": score}
    if debug:
        print("page {} rect={} score={}".format(source, rect, int(score)))
    return page


def inner_page_roi(page, image_w, image_h):
    x, y, w, h = page["rect"]
    mx = int(w * 0.08)
    my = int(h * 0.10)
    return clamp_roi(x + mx, y + my, w - 2 * mx, h - 2 * my, image_w, image_h)


def find_dark_shape_blob(img, page, black_threshold, debug=False):
    roi = inner_page_roi(page, img.width(), img.height())
    page_area = float(rect_area(page["rect"]))
    min_area = max(20, int(page_area * 0.00025))
    max_area = max(min_area + 1, int(page_area * 0.28))

    try:
        blobs = call_find_blobs(img, black_threshold, roi, min_area, min_area, True)
    except Exception as exc:
        if debug:
            print("black blob err=", repr(exc))
        return None

    best = None
    best_score = 0.0
    page_cx, page_cy = rect_center(page["rect"])
    for blob in blobs:
        rect = rect_from_obj(blob)
        area = rect_area(rect)
        if area < min_area or area > max_area:
            continue
        if rect[2] < page["rect"][2] * 0.04 or rect[3] < page["rect"][3] * 0.04:
            continue
        cx = obj_value(blob, "cx", rect_center(rect)[0])
        cy = obj_value(blob, "cy", rect_center(rect)[1])
        center_dist = abs(cx - page_cx) / max(page["rect"][2], 1) + abs(cy - page_cy) / max(page["rect"][3], 1)
        pixels = obj_value(blob, "pixels", area)
        score = float(area) * 0.65 + float(pixels) * 0.35
        score *= 1.0 / (1.0 + center_dist * 2.5)
        if score > best_score:
            best_score = score
            best = {
                "rect": rect,
                "cx": float(cx),
                "cy": float(cy),
                "pixels": int(pixels),
                "score": score,
            }

    if debug and best is not None:
        print("shape blob rect={} cx={} cy={} score={}".format(best["rect"], int(best["cx"]), int(best["cy"]), int(best["score"])))
    return best


def find_circle_label(img, roi, shape_blob):
    rect = shape_blob["rect"]
    min_side = min(rect[2], rect[3])
    if min_side < 12:
        return None
    try:
        circles = img.find_circles(
            roi=roi,
            threshold=2400,
            x_margin=10,
            y_margin=10,
            r_margin=10,
            r_min=max(6, int(min_side * 0.22)),
            r_max=max(8, int(max(rect[2], rect[3]) * 0.85)),
            r_step=2,
        )
    except Exception:
        return None

    best = None
    best_score = 0.0
    for circle in circles:
        cx = obj_value(circle, "x", 0)
        cy = obj_value(circle, "y", 0)
        radius = obj_value(circle, "r", 0)
        if not point_in_rect(cx, cy, rect, max(8, int(radius * 0.35))):
            continue
        dist = abs(cx - shape_blob["cx"]) + abs(cy - shape_blob["cy"])
        score = float(obj_value(circle, "magnitude", 0)) - dist * 8.0
        if score > best_score:
            best_score = score
            best = circle
    return best


def find_rectangle_label(img, roi, shape_blob):
    rect = shape_blob["rect"]
    try:
        rects = img.find_rects(roi=roi, threshold=10000)
    except Exception:
        return None

    best = None
    best_score = 0.0
    for item in rects:
        candidate = rect_from_obj(item)
        area = rect_area(candidate)
        if area < rect_area(rect) * 0.25 or area > rect_area(rect) * 1.9:
            continue
        cx, cy = rect_center(candidate)
        if not point_in_rect(cx, cy, rect, 12):
            continue
        dist = abs(cx - shape_blob["cx"]) + abs(cy - shape_blob["cy"])
        score = float(obj_value(item, "magnitude", 0)) + area * 0.05 - dist * 8.0
        if score > best_score:
            best_score = score
            best = item
    return best


def classify_shape(img, page, shape_blob, shape_hint):
    if shape_hint != "auto":
        return shape_hint
    roi = inner_page_roi(page, img.width(), img.height())
    circle = find_circle_label(img, roi, shape_blob)
    if circle is not None:
        rect = shape_blob["rect"]
        ratio = min(rect[2], rect[3]) / max(rect[2], rect[3], 1)
        if ratio > 0.62:
            return "circle"
    rectangle = find_rectangle_label(img, roi, shape_blob)
    if rectangle is not None:
        return "rectangle"
    return "triangle"


def detect_target(img, shape_hint, white_threshold, black_threshold, min_page_area_ratio, debug=False):
    page = find_page(img, white_threshold, min_page_area_ratio, debug)
    if page is None:
        return None, None
    shape_blob = find_dark_shape_blob(img, page, black_threshold, debug)
    if shape_blob is None:
        return page, None
    label = classify_shape(img, page, shape_blob, shape_hint)
    shape_blob["label"] = label
    if debug:
        print("shape label={}".format(label))
    return page, shape_blob


def shape_bounds_in_page(page, shape):
    x, y, w, h = shape["rect"]
    u0, v0 = image_to_page_approx(page, x, y)
    u1, v1 = image_to_page_approx(page, x + w, y + h)
    u0 = max(0.02, min(0.98, u0))
    u1 = max(0.02, min(0.98, u1))
    v0 = max(0.02, min(0.98, v0))
    v1 = max(0.02, min(0.98, v1))
    if u1 < u0:
        u0, u1 = u1, u0
    if v1 < v0:
        v0, v1 = v1, v0
    return u0, v0, u1, v1


def append_point(points, u, v):
    points.append((float(u), float(v)))


def build_shape_path(page, shape, circle_points):
    label = shape["label"]
    u0, v0, u1, v1 = shape_bounds_in_page(page, shape)
    cx = (u0 + u1) / 2.0
    cy = (v0 + v1) / 2.0
    rx = max(0.01, (u1 - u0) / 2.0)
    ry = max(0.01, (v1 - v0) / 2.0)
    points = []

    if label == "circle":
        count = max(12, int(circle_points))
        for i in range(count):
            angle = 2.0 * math.pi * i / count
            append_point(points, cx + math.cos(angle) * rx, cy + math.sin(angle) * ry)
        return points

    if label == "rectangle":
        steps = 18
        for i in range(steps):
            t = i / float(steps)
            append_point(points, u0 + (u1 - u0) * t, v0)
        for i in range(steps):
            t = i / float(steps)
            append_point(points, u1, v0 + (v1 - v0) * t)
        for i in range(steps):
            t = i / float(steps)
            append_point(points, u1 - (u1 - u0) * t, v1)
        for i in range(steps):
            t = i / float(steps)
            append_point(points, u0, v1 - (v1 - v0) * t)
        return points

    triangle = ((cx, v0), (u0, v1), (u1, v1))
    steps = 24
    for edge in range(3):
        a = triangle[edge]
        b = triangle[(edge + 1) % 3]
        for i in range(steps):
            t = i / float(steps)
            append_point(points, a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    return points


def build_lower_image_path(page, shape, lower_gap_ratio, circle_points):
    upper_path = build_shape_path(page, shape, circle_points)
    lower_path = []
    offset_v = 1.0 + float(lower_gap_ratio)
    for u, v in upper_path:
        lower_path.append(page_to_image(page, u, v + offset_v))
    return lower_path


def should_continue(start_ms, duration_ms):
    if int(duration_ms) <= 0:
        return True
    return ticks_diff(ticks_ms(), start_ms) < int(duration_ms)


def print_debug_point(prefix, page, shape, x, y):
    if shape is None:
        print("{} no-shape".format(prefix))
        return
    print(
        "{} label={} page={} shape={} x={} y={}".format(
            prefix,
            shape["label"],
            page["rect"] if page is not None else None,
            shape["rect"],
            int(x),
            int(y),
        )
    )


def run_center_loop(
    sensor,
    uart,
    shape_hint,
    duration_ms,
    frame_hz,
    white_threshold,
    black_threshold,
    min_page_area_ratio,
    debug,
):
    interval_ms = max(1, int(1000 / frame_hz))
    start_ms = ticks_ms()
    last_debug = 0
    sent = 0
    lost = 0

    while should_continue(start_ms, duration_ms):
        img = sensor.snapshot()
        page, shape = detect_target(img, shape_hint, white_threshold, black_threshold, min_page_area_ratio, False)
        if shape is None:
            send_target(uart, False, 0, 0)
            lost += 1
            if debug and ticks_diff(ticks_ms(), last_debug) > 1000:
                print("center lost page={}".format(page["rect"] if page is not None else None))
                last_debug = ticks_ms()
        else:
            send_target(uart, True, shape["cx"], shape["cy"])
            if debug and ticks_diff(ticks_ms(), last_debug) > 1000:
                print_debug_point("center", page, shape, shape["cx"], shape["cy"])
                last_debug = ticks_ms()
        sent += 1
        sleep_ms(interval_ms)

    print("center loop done sent={} lost={}".format(sent, lost))


def wait_for_draw_target(
    sensor,
    uart,
    shape_hint,
    frame_hz,
    white_threshold,
    black_threshold,
    min_page_area_ratio,
    debug,
    overall_start_ms,
    overall_duration_ms,
):
    interval_ms = max(1, int(1000 / frame_hz))
    last_debug = 0
    while should_continue(overall_start_ms, overall_duration_ms):
        img = sensor.snapshot()
        page, shape = detect_target(img, shape_hint, white_threshold, black_threshold, min_page_area_ratio, debug)
        if page is not None and shape is not None:
            return page, shape
        send_target(uart, False, 0, 0)
        if debug and ticks_diff(ticks_ms(), last_debug) > 1000:
            print("draw waiting page={}".format(page["rect"] if page is not None else None))
            last_debug = ticks_ms()
        sleep_ms(interval_ms)
    return None, None


def send_draw_path(uart, path, draw_duration_ms, frame_hz, debug):
    interval_ms = max(1, int(1000 / frame_hz))
    frame_count = max(1, int(draw_duration_ms / interval_ms))
    path_count = max(1, len(path))
    for i in range(frame_count):
        index = int(i * path_count / frame_count)
        if index >= path_count:
            index = path_count - 1
        x, y = path[index]
        send_target(uart, True, x, y)
        if debug and (i == 0 or i == frame_count - 1 or i % max(1, int(frame_hz)) == 0):
            print("draw point {}/{} x={} y={}".format(i + 1, frame_count, int(x), int(y)))
        sleep_ms(interval_ms)
    return frame_count


def run_draw_loop(
    sensor,
    uart,
    shape_hint,
    duration_ms,
    draw_duration_ms,
    cycles,
    frame_hz,
    lower_gap_ratio,
    circle_points,
    white_threshold,
    black_threshold,
    min_page_area_ratio,
    debug,
):
    overall_start = ticks_ms()
    cycle = 0
    sent = 0
    lost = 0

    while int(cycles) == 0 or cycle < int(cycles):
        if not should_continue(overall_start, duration_ms):
            break
        cycle += 1
        print("draw cycle={}".format(cycle))
        page, shape = wait_for_draw_target(
            sensor,
            uart,
            shape_hint,
            frame_hz,
            white_threshold,
            black_threshold,
            min_page_area_ratio,
            debug,
            overall_start,
            duration_ms,
        )
        if page is None or shape is None:
            lost += 1
            break

        path = build_lower_image_path(page, shape, lower_gap_ratio, circle_points)
        if not path:
            send_target(uart, False, 0, 0)
            lost += 1
            continue
        print_debug_point("draw target", page, shape, path[0][0], path[0][1])
        sent += send_draw_path(uart, path, draw_duration_ms, frame_hz, debug)

    print("draw loop done sent={} lost={}".format(sent, lost))


def run_vision(
    mode="center",
    shape="auto",
    duration_ms=0,
    draw_duration_ms=DEFAULT_DRAW_DURATION_MS,
    cycles=1,
    frame_hz=DEFAULT_FRAME_HZ,
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    lower_gap_ratio=0.0,
    white_l_min=DEFAULT_WHITE_L_MIN,
    black_l_max=DEFAULT_BLACK_L_MAX,
    lab_ab_limit=DEFAULT_LAB_AB_LIMIT,
    min_page_area_ratio=DEFAULT_MIN_PAGE_AREA_RATIO,
    circle_points=DEFAULT_CIRCLE_POINTS,
    debug=False,
    warmup_ms=500,
    tx_pin=DEFAULT_TX_PIN,
    rx_pin=DEFAULT_RX_PIN,
    uart_port=DEFAULT_UART_PORT,
    tx_function=DEFAULT_TX_FUNCTION,
    rx_function=DEFAULT_RX_FUNCTION,
    baudrate=DEFAULT_BAUDRATE,
):
    uart = None
    sensor = None
    media_manager = None
    white_threshold, black_threshold = make_thresholds(white_l_min, black_l_max, lab_ab_limit)

    if mode not in ("center", "draw"):
        raise ValueError("mode must be center or draw")
    if shape not in ("auto", "circle", "triangle", "rectangle"):
        raise ValueError("shape must be auto/circle/triangle/rectangle")

    try:
        uart = configure_uart(tx_pin, rx_pin, uart_port, tx_function, rx_function, baudrate)
        sensor, media_manager = configure_sensor(width, height, warmup_ms)
        print("vision mode={} shape={} hz={} duration_ms={}".format(mode, shape, frame_hz, duration_ms))
        if mode == "center":
            run_center_loop(
                sensor,
                uart,
                shape,
                duration_ms,
                frame_hz,
                white_threshold,
                black_threshold,
                min_page_area_ratio,
                debug,
            )
        else:
            run_draw_loop(
                sensor,
                uart,
                shape,
                duration_ms,
                draw_duration_ms,
                cycles,
                frame_hz,
                lower_gap_ratio,
                circle_points,
                white_threshold,
                black_threshold,
                min_page_area_ratio,
                debug,
            )
    except KeyboardInterrupt:
        print("vision interrupted")
    finally:
        try:
            if uart is not None:
                send_target(uart, False, 0, 0)
        except Exception as exc:
            print("idle send err=", repr(exc))
        safe_deinit_sensor(sensor, media_manager)
        try:
            if uart is not None:
                uart.deinit()
                print("uart deinit ok")
        except Exception as exc:
            print("uart deinit err=", repr(exc))

