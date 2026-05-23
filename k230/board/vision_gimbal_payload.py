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
DEFAULT_WIDTH = 320
DEFAULT_HEIGHT = 240
DEFAULT_COORD_WIDTH = 640
DEFAULT_COORD_HEIGHT = 480
DEFAULT_OUTPUT_SPEED = 1.0
DEFAULT_PIXFORMAT = "grayscale"
DEFAULT_PAGE_MODE = "frame"
DEFAULT_WHITE_L_MIN = 68
DEFAULT_BLACK_L_MAX = 42
DEFAULT_LAB_AB_LIMIT = 28
DEFAULT_MIN_PAGE_AREA_RATIO = 0.06
DEFAULT_DRAW_DURATION_MS = 20000
DEFAULT_CIRCLE_POINTS = 72
DEFAULT_RED_R_MIN = 90
DEFAULT_RED_G_MAX = 165
DEFAULT_RED_B_MAX = 165
DEFAULT_RED_DIFF_MIN = 35
DEFAULT_RED_RATIO_MIN = 160
DEFAULT_RED_MIN_AREA_RATIO = 0.0006
DEFAULT_RED_SCAN_STEP = 16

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


def map_output_point(x, y, source_width, source_height, coord_width, coord_height, output_speed=DEFAULT_OUTPUT_SPEED):
    source_width = max(1, int(source_width))
    source_height = max(1, int(source_height))
    tx = float(x) * float(coord_width) / float(source_width)
    ty = float(y) * float(coord_height) / float(source_height)
    center_x = float(coord_width) / 2.0
    center_y = float(coord_height) / 2.0
    tx = center_x + (tx - center_x) * float(output_speed)
    ty = center_y + (ty - center_y) * float(output_speed)
    return tx, ty


def send_image_target(
    uart,
    img,
    valid,
    x=0,
    y=0,
    coord_width=DEFAULT_COORD_WIDTH,
    coord_height=DEFAULT_COORD_HEIGHT,
    output_speed=DEFAULT_OUTPUT_SPEED,
):
    if not valid:
        send_target(uart, False, 0, 0)
        return 0, 0
    tx, ty = map_output_point(x, y, img.width(), img.height(), coord_width, coord_height, output_speed)
    tx = clamp_u16(tx)
    ty = clamp_u16(ty)
    send_target(uart, True, tx, ty)
    return tx, ty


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


def configure_sensor(width, height, warmup_ms, pixformat=DEFAULT_PIXFORMAT):
    from media.media import MediaManager
    from media.sensor import Sensor

    sensor = Sensor()
    sensor.reset()
    sensor.set_framesize(width=int(width), height=int(height))
    if pixformat == "rgb565":
        sensor.set_pixformat(Sensor.RGB565)
    else:
        sensor.set_pixformat(Sensor.GRAYSCALE)
    MediaManager.init()
    sensor.run()
    sleep_ms(warmup_ms)
    print("camera ready {}x{} {}".format(width, height, pixformat))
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
        rect = (0, 0, image_w, image_h)
        if debug:
            print("page fallback rect={}".format(rect))
        return {"rect": rect, "quad": quad_from_rect(rect), "source": "frame", "score": 0}

    score, rect, quad, source = max(candidates, key=lambda item: item[0])
    page = {"rect": rect, "quad": quad, "source": source, "score": score}
    if debug:
        print("page {} rect={} score={}".format(source, rect, int(score)))
    return page


def frame_page(img, debug=False):
    rect = (0, 0, img.width(), img.height())
    if debug:
        print("page frame rect={}".format(rect))
    return {"rect": rect, "quad": quad_from_rect(rect), "source": "frame", "score": 0}


def detect_page(img, white_threshold, min_page_area_ratio, page_mode, debug=False):
    if page_mode == "frame":
        return frame_page(img, debug)
    return find_page(img, white_threshold, min_page_area_ratio, debug)


def inner_page_roi(page, image_w, image_h):
    x, y, w, h = page["rect"]
    if page.get("source") == "frame":
        mx = int(w * 0.16)
        my = int(h * 0.14)
    else:
        mx = int(w * 0.08)
        my = int(h * 0.10)
    return clamp_roi(x + mx, y + my, w - 2 * mx, h - 2 * my, image_w, image_h)


def find_dark_shape_blob(img, page, black_threshold, debug=False):
    roi = inner_page_roi(page, img.width(), img.height())
    page_area = float(rect_area(page["rect"]))
    min_area = max(20, int(page_area * 0.00025))
    return scan_dark_shape(img, page, roi, black_threshold, min_area, debug)


def dark_gray_limit(black_threshold):
    try:
        black_l_max = int(black_threshold[0][1])
    except Exception:
        black_l_max = DEFAULT_BLACK_L_MAX
    return max(45, min(170, int(black_l_max * 2.3)))


def pixel_gray(pixel):
    r, g, b = pixel_to_rgb(pixel)
    return (r * 30 + g * 59 + b * 11) // 100


def scan_dark_shape(img, page, roi, black_threshold, min_area, debug=False):
    x0, y0, w, h = roi
    gray_limit = dark_gray_limit(black_threshold)
    step = max(4, int(min(w, h) / 80))
    cols = max(1, int((w + step - 1) // step))
    rows = max(1, int((h + step - 1) // step))
    dark = bytearray(cols * rows)
    visited = bytearray(cols * rows)

    for gy in range(rows):
        y = min(y0 + gy * step, y0 + h - 1)
        for gx in range(cols):
            x = min(x0 + gx * step, x0 + w - 1)
            if pixel_gray(img.get_pixel(x, y)) <= gray_limit:
                dark[gy * cols + gx] = 1

    page_cx, page_cy = rect_center(page["rect"])
    best = None
    best_score = 0.0
    dark_count = 0

    for start in range(cols * rows):
        if not dark[start] or visited[start]:
            continue

        stack = [start]
        visited[start] = 1
        count = 0
        min_gx = cols
        max_gx = 0
        min_gy = rows
        max_gy = 0

        while stack:
            idx = stack.pop()
            dark_count += 1
            count += 1
            gx = idx % cols
            gy = idx // cols
            if gx < min_gx:
                min_gx = gx
            if gx > max_gx:
                max_gx = gx
            if gy < min_gy:
                min_gy = gy
            if gy > max_gy:
                max_gy = gy

            for ny in range(gy - 1, gy + 2):
                if ny < 0 or ny >= rows:
                    continue
                for nx in range(gx - 1, gx + 2):
                    if nx < 0 or nx >= cols or (nx == gx and ny == gy):
                        continue
                    nidx = ny * cols + nx
                    if dark[nidx] and not visited[nidx]:
                        visited[nidx] = 1
                        stack.append(nidx)

        if count < 4:
            continue
        if page.get("source") == "frame" and count < 80:
            continue

        rx = max(0, x0 + min_gx * step - step)
        ry = max(0, y0 + min_gy * step - step)
        rw = min(img.width() - rx, (max_gx - min_gx + 3) * step)
        rh = min(img.height() - ry, (max_gy - min_gy + 3) * step)
        rect = (rx, ry, rw, rh)
        area = rect_area(rect)
        if area < min_area:
            continue
        if rect[2] < page["rect"][2] * 0.04 or rect[3] < page["rect"][3] * 0.04:
            continue
        if page.get("source") == "frame" and (
            rect[2] < page["rect"][2] * 0.12 or rect[3] < page["rect"][3] * 0.12
        ):
            continue

        cx, cy = rect_center(rect)
        if page.get("source") == "frame":
            rel_x = (cx - page["rect"][0]) / max(page["rect"][2], 1)
            rel_y = (cy - page["rect"][1]) / max(page["rect"][3], 1)
            if rel_x < 0.30 or rel_x > 0.70 or rel_y < 0.22 or rel_y > 0.82:
                continue
        center_dist = abs(cx - page_cx) / max(page["rect"][2], 1) + abs(cy - page_cy) / max(page["rect"][3], 1)
        score = float(count) * (1.0 / (1.0 + center_dist * 3.0))
        if score > best_score:
            best_score = score
            best = {
                "rect": rect,
                "cx": float(cx),
                "cy": float(cy),
                "pixels": int(count * step * step),
                "score": score,
            }

    if best is None:
        if debug:
            print("shape scan none dark_count={} gray_limit={}".format(dark_count, gray_limit))
        return None

    if debug:
        print(
            "shape scan rect={} cx={} cy={} dark_count={} gray_limit={} step={}".format(
                best["rect"],
                int(best["cx"]),
                int(best["cy"]),
                dark_count,
                gray_limit,
                step,
            )
        )
    return best


def is_red_pixel(pixel, red_r_min, red_g_max, red_b_max, red_diff_min, red_ratio_min):
    r, g, b = pixel_to_rgb(pixel)
    return (
        r >= int(red_r_min)
        and g <= int(red_g_max)
        and b <= int(red_b_max)
        and r - g >= int(red_diff_min)
        and r - b >= int(red_diff_min)
        and r * 100 >= max(g, 1) * int(red_ratio_min)
        and r * 100 >= max(b, 1) * int(red_ratio_min)
    )


def scan_red_target(
    img,
    red_r_min=DEFAULT_RED_R_MIN,
    red_g_max=DEFAULT_RED_G_MAX,
    red_b_max=DEFAULT_RED_B_MAX,
    red_diff_min=DEFAULT_RED_DIFF_MIN,
    red_ratio_min=DEFAULT_RED_RATIO_MIN,
    red_min_area_ratio=DEFAULT_RED_MIN_AREA_RATIO,
    red_scan_step=DEFAULT_RED_SCAN_STEP,
    debug=False,
):
    image_w = img.width()
    image_h = img.height()
    step = max(1, int(red_scan_step))
    cols = max(1, int((image_w + step - 1) // step))
    rows = max(1, int((image_h + step - 1) // step))
    red = bytearray(cols * rows)
    visited = bytearray(cols * rows)
    red_count = 0

    for gy in range(rows):
        y = min(gy * step, image_h - 1)
        for gx in range(cols):
            x = min(gx * step, image_w - 1)
            if is_red_pixel(img.get_pixel(x, y), red_r_min, red_g_max, red_b_max, red_diff_min, red_ratio_min):
                red[gy * cols + gx] = 1
                red_count += 1

    min_count = max(3, int((image_w * image_h * float(red_min_area_ratio)) / float(step * step)))
    center_x = image_w / 2.0
    center_y = image_h / 2.0
    best = None
    best_score = 0.0

    for start in range(cols * rows):
        if not red[start] or visited[start]:
            continue

        stack = [start]
        visited[start] = 1
        count = 0
        sum_x = 0
        sum_y = 0
        min_gx = cols
        max_gx = 0
        min_gy = rows
        max_gy = 0

        while stack:
            idx = stack.pop()
            count += 1
            gx = idx % cols
            gy = idx // cols
            x = min(gx * step, image_w - 1)
            y = min(gy * step, image_h - 1)
            sum_x += x
            sum_y += y
            if gx < min_gx:
                min_gx = gx
            if gx > max_gx:
                max_gx = gx
            if gy < min_gy:
                min_gy = gy
            if gy > max_gy:
                max_gy = gy

            for ny in range(gy - 1, gy + 2):
                if ny < 0 or ny >= rows:
                    continue
                for nx in range(gx - 1, gx + 2):
                    if nx < 0 or nx >= cols or (nx == gx and ny == gy):
                        continue
                    nidx = ny * cols + nx
                    if red[nidx] and not visited[nidx]:
                        visited[nidx] = 1
                        stack.append(nidx)

        if count < min_count:
            continue

        rx = max(0, min_gx * step - step)
        ry = max(0, min_gy * step - step)
        rw = min(image_w - rx, (max_gx - min_gx + 3) * step)
        rh = min(image_h - ry, (max_gy - min_gy + 3) * step)
        cx = float(sum_x) / float(count)
        cy = float(sum_y) / float(count)
        center_dist = abs(cx - center_x) / max(center_x, 1.0) + abs(cy - center_y) / max(center_y, 1.0)
        score = float(count) * (1.0 / (1.0 + center_dist * 0.35))
        if score > best_score:
            best_score = score
            best = {
                "rect": (rx, ry, rw, rh),
                "cx": cx,
                "cy": cy,
                "pixels": int(count * step * step),
                "score": score,
                "label": "red",
            }

    if best is None:
        if debug:
            print(
                "red scan none red_count={} min_count={} step={} r_min={} g_max={} b_max={} diff_min={} ratio_min={}".format(
                    red_count,
                    min_count,
                    step,
                    red_r_min,
                    red_g_max,
                    red_b_max,
                    red_diff_min,
                    red_ratio_min,
                )
            )
        return None

    if debug:
        print(
            "red scan rect={} cx={} cy={} pixels={} red_count={} step={}".format(
                best["rect"],
                int(best["cx"]),
                int(best["cy"]),
                best["pixels"],
                red_count,
                step,
            )
        )
    return best


def detect_red_target(
    img,
    red_r_min=DEFAULT_RED_R_MIN,
    red_g_max=DEFAULT_RED_G_MAX,
    red_b_max=DEFAULT_RED_B_MAX,
    red_diff_min=DEFAULT_RED_DIFF_MIN,
    red_ratio_min=DEFAULT_RED_RATIO_MIN,
    red_min_area_ratio=DEFAULT_RED_MIN_AREA_RATIO,
    red_scan_step=DEFAULT_RED_SCAN_STEP,
    debug=False,
):
    page = frame_page(img, debug)
    page["image_w"] = img.width()
    page["image_h"] = img.height()
    target = scan_red_target(
        img,
        red_r_min,
        red_g_max,
        red_b_max,
        red_diff_min,
        red_ratio_min,
        red_min_area_ratio,
        red_scan_step,
        debug,
    )
    return page, target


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
    rect = shape_blob["rect"]
    ratio = min(rect[2], rect[3]) / max(rect[2], rect[3], 1)
    if ratio > 0.68:
        return "circle"
    if ratio < 0.58:
        return "rectangle"
    return "triangle"


def detect_target(img, shape_hint, white_threshold, black_threshold, min_page_area_ratio, page_mode, debug=False):
    page = detect_page(img, white_threshold, min_page_area_ratio, page_mode, debug)
    if page is None:
        return None, None
    page["image_w"] = img.width()
    page["image_h"] = img.height()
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


def debug_due(last_debug, debug_interval_ms):
    if int(debug_interval_ms) <= 0:
        return True
    return ticks_diff(ticks_ms(), last_debug) >= int(debug_interval_ms)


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


def draw_rect(img, rect, color, thickness=2):
    try:
        img.draw_rectangle(
            int(rect[0]),
            int(rect[1]),
            int(rect[2]),
            int(rect[3]),
            color=draw_color(img, color),
            thickness=int(thickness),
        )
    except Exception as exc:
        print("draw rect err=", repr(exc))


def draw_cross(img, x, y, color, size=12, thickness=2):
    try:
        img.draw_cross(int(x), int(y), color=draw_color(img, color), size=int(size), thickness=int(thickness))
    except Exception as exc:
        print("draw cross err=", repr(exc))


def draw_line(img, x0, y0, x1, y1, color, thickness=2):
    try:
        img.draw_line(int(x0), int(y0), int(x1), int(y1), color=draw_color(img, color), thickness=int(thickness))
    except Exception:
        pass


def point_in_image(img, x, y):
    return 0 <= int(x) < img.width() and 0 <= int(y) < img.height()


def is_rgb_image(img):
    try:
        import image

        return img.format() in (image.RGB565, image.RGB888, image.RGBP888)
    except Exception:
        return True


def draw_color(img, color):
    if isinstance(color, tuple) and not is_rgb_image(img):
        return pixel_gray(color)
    return color


def draw_detection_overlay(img, page, shape, mode, lower_gap_ratio, circle_points):
    if page is not None:
        draw_rect(img, page["rect"], (0, 128, 255), 2)
        quad = page["quad"]
        for i in range(4):
            x0, y0 = quad[i]
            x1, y1 = quad[(i + 1) % 4]
            draw_line(img, x0, y0, x1, y1, (255, 128, 0), 2)

    if shape is None:
        return

    draw_rect(img, shape["rect"], (0, 255, 0), 2)
    draw_cross(img, shape["cx"], shape["cy"], (255, 0, 0), 12, 2)

    if mode != "draw" or page is None:
        return

    path = build_lower_image_path(page, shape, lower_gap_ratio, circle_points)
    last = None
    drawn = 0
    for index, point in enumerate(path):
        if index % 2 != 0:
            continue
        x, y = point
        if point_in_image(img, x, y):
            draw_cross(img, x, y, (255, 0, 255), 5, 1)
            drawn += 1
            if last is not None and point_in_image(img, last[0], last[1]):
                draw_line(img, last[0], last[1], x, y, (255, 0, 255), 1)
        last = point
    if drawn == 0 and path:
        print("draw path outside frame first=({}, {})".format(int(path[0][0]), int(path[0][1])))


def pixel_to_rgb(pixel):
    if isinstance(pixel, tuple):
        return int(pixel[0]) & 0xFF, int(pixel[1]) & 0xFF, int(pixel[2]) & 0xFF
    value = int(pixel) & 0xFF
    return value, value, value


def emit_rgb_base64(img, max_output_width):
    import sys
    import ubinascii

    src_w = img.width()
    src_h = img.height()
    scale = max(1, int(math.ceil(src_w / float(max_output_width))))
    out_w = int((src_w + scale - 1) // scale)
    out_h = int((src_h + scale - 1) // scale)
    print("DEBUG_IMAGE_BEGIN width={} height={} scale={}".format(out_w, out_h, scale))
    for y in range(0, src_h, scale):
        row = bytearray()
        for x in range(0, src_w, scale):
            r, g, b = pixel_to_rgb(img.get_pixel(x, y))
            row.append(r)
            row.append(g)
            row.append(b)
        sys.stdout.write(ubinascii.b2a_base64(row).decode())
    print("DEBUG_IMAGE_END")


def capture_debug_snapshot(
    mode="center",
    shape="auto",
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    pixformat=DEFAULT_PIXFORMAT,
    page_mode=DEFAULT_PAGE_MODE,
    lower_gap_ratio=0.0,
    white_l_min=DEFAULT_WHITE_L_MIN,
    black_l_max=DEFAULT_BLACK_L_MAX,
    lab_ab_limit=DEFAULT_LAB_AB_LIMIT,
    min_page_area_ratio=DEFAULT_MIN_PAGE_AREA_RATIO,
    circle_points=DEFAULT_CIRCLE_POINTS,
    red_r_min=DEFAULT_RED_R_MIN,
    red_g_max=DEFAULT_RED_G_MAX,
    red_b_max=DEFAULT_RED_B_MAX,
    red_diff_min=DEFAULT_RED_DIFF_MIN,
    red_ratio_min=DEFAULT_RED_RATIO_MIN,
    red_min_area_ratio=DEFAULT_RED_MIN_AREA_RATIO,
    red_scan_step=DEFAULT_RED_SCAN_STEP,
    warmup_ms=500,
    max_output_width=320,
):
    sensor = None
    media_manager = None
    white_threshold, black_threshold = make_thresholds(white_l_min, black_l_max, lab_ab_limit)
    try:
        if mode == "red" and pixformat != "rgb565":
            print("red tracking forces pixformat=rgb565")
            pixformat = "rgb565"
        sensor, media_manager = configure_sensor(width, height, warmup_ms, pixformat)
        img = sensor.snapshot()
        if mode == "red":
            page, detected_shape = detect_red_target(
                img,
                red_r_min,
                red_g_max,
                red_b_max,
                red_diff_min,
                red_ratio_min,
                red_min_area_ratio,
                red_scan_step,
                True,
            )
        else:
            page, detected_shape = detect_target(
                img,
                shape,
                white_threshold,
                black_threshold,
                min_page_area_ratio,
                page_mode,
                True,
            )
        if detected_shape is None:
            if mode == "red":
                print(
                    "SNAPSHOT_RESULT found=0 target=red r_min={} g_max={} b_max={} diff_min={} ratio_min={}".format(
                        red_r_min,
                        red_g_max,
                        red_b_max,
                        red_diff_min,
                        red_ratio_min,
                    )
                )
            else:
                print(
                    "SNAPSHOT_RESULT found=0 page={} white_l_min={} black_l_max={} lab_ab_limit={}".format(
                        page["rect"] if page is not None else None,
                        white_l_min,
                        black_l_max,
                        lab_ab_limit,
                    )
                )
        else:
            print(
                "SNAPSHOT_RESULT found=1 label={} page={} shape={} center=({}, {})".format(
                    detected_shape["label"],
                    page["rect"] if page is not None else None,
                    detected_shape["rect"],
                    int(detected_shape["cx"]),
                    int(detected_shape["cy"]),
                )
            )
            if mode == "draw":
                path = build_lower_image_path(page, detected_shape, lower_gap_ratio, circle_points)
                if path:
                    print("SNAPSHOT_DRAW first=({}, {}) points={}".format(int(path[0][0]), int(path[0][1]), len(path)))
        draw_detection_overlay(img, page, detected_shape, mode, lower_gap_ratio, circle_points)
        emit_rgb_base64(img, max_output_width)
    finally:
        safe_deinit_sensor(sensor, media_manager)


def run_center_loop(
    sensor,
    uart,
    shape_hint,
    duration_ms,
    frame_hz,
    white_threshold,
    black_threshold,
    min_page_area_ratio,
    page_mode,
    coord_width,
    coord_height,
    output_speed,
    debug_interval_ms,
    debug,
):
    interval_ms = max(1, int(1000 / frame_hz))
    start_ms = ticks_ms()
    last_debug = 0
    sent = 0
    lost = 0

    while should_continue(start_ms, duration_ms):
        img = sensor.snapshot()
        page, shape = detect_target(
            img,
            shape_hint,
            white_threshold,
            black_threshold,
            min_page_area_ratio,
            page_mode,
            False,
        )
        if shape is None:
            send_image_target(uart, img, False, 0, 0, coord_width, coord_height, output_speed)
            lost += 1
            if debug and debug_due(last_debug, debug_interval_ms):
                print("center lost page={}".format(page["rect"] if page is not None else None))
                last_debug = ticks_ms()
        else:
            tx, ty = send_image_target(
                uart,
                img,
                True,
                shape["cx"],
                shape["cy"],
                coord_width,
                coord_height,
                output_speed,
            )
            if debug and debug_due(last_debug, debug_interval_ms):
                print(
                    "center label={} page={} shape={} raw=({}, {}) tx=({}, {}) speed={}".format(
                        shape["label"],
                        page["rect"] if page is not None else None,
                        shape["rect"],
                        int(shape["cx"]),
                        int(shape["cy"]),
                        int(tx),
                        int(ty),
                        output_speed,
                    )
                )
                last_debug = ticks_ms()
        sent += 1
        sleep_ms(interval_ms)

    print("center loop done sent={} lost={}".format(sent, lost))


def run_red_loop(
    sensor,
    uart,
    duration_ms,
    frame_hz,
    red_r_min,
    red_g_max,
    red_b_max,
    red_diff_min,
    red_ratio_min,
    red_min_area_ratio,
    red_scan_step,
    coord_width,
    coord_height,
    output_speed,
    debug_interval_ms,
    debug,
):
    interval_ms = max(1, int(1000 / frame_hz))
    start_ms = ticks_ms()
    last_debug = 0
    sent = 0
    lost = 0

    while should_continue(start_ms, duration_ms):
        img = sensor.snapshot()
        page, target = detect_red_target(
            img,
            red_r_min,
            red_g_max,
            red_b_max,
            red_diff_min,
            red_ratio_min,
            red_min_area_ratio,
            red_scan_step,
            False,
        )
        if target is None:
            send_image_target(uart, img, False, 0, 0, coord_width, coord_height, output_speed)
            lost += 1
            if debug and debug_due(last_debug, debug_interval_ms):
                print("red lost")
                last_debug = ticks_ms()
        else:
            tx, ty = send_image_target(
                uart,
                img,
                True,
                target["cx"],
                target["cy"],
                coord_width,
                coord_height,
                output_speed,
            )
            if debug and debug_due(last_debug, debug_interval_ms):
                print(
                    "red target rect={} raw=({}, {}) tx=({}, {}) speed={} pixels={}".format(
                        target["rect"],
                        int(target["cx"]),
                        int(target["cy"]),
                        int(tx),
                        int(ty),
                        output_speed,
                        target["pixels"],
                    )
                )
                last_debug = ticks_ms()
        sent += 1
        sleep_ms(interval_ms)

    print("red loop done sent={} lost={}".format(sent, lost))


def wait_for_draw_target(
    sensor,
    uart,
    shape_hint,
    frame_hz,
    white_threshold,
    black_threshold,
    min_page_area_ratio,
    page_mode,
    debug,
    overall_start_ms,
    overall_duration_ms,
):
    interval_ms = max(1, int(1000 / frame_hz))
    last_debug = 0
    while should_continue(overall_start_ms, overall_duration_ms):
        img = sensor.snapshot()
        page, shape = detect_target(
            img,
            shape_hint,
            white_threshold,
            black_threshold,
            min_page_area_ratio,
            page_mode,
            debug,
        )
        if page is not None and shape is not None:
            return page, shape
        send_target(uart, False, 0, 0)
        if debug and ticks_diff(ticks_ms(), last_debug) > 1000:
            print("draw waiting page={}".format(page["rect"] if page is not None else None))
            last_debug = ticks_ms()
        sleep_ms(interval_ms)
    return None, None


def send_draw_path(
    uart,
    path,
    draw_duration_ms,
    frame_hz,
    source_width,
    source_height,
    coord_width,
    coord_height,
    output_speed,
    debug,
):
    interval_ms = max(1, int(1000 / frame_hz))
    frame_count = max(1, int(draw_duration_ms / interval_ms))
    path_count = max(1, len(path))
    for i in range(frame_count):
        index = int(i * path_count / frame_count)
        if index >= path_count:
            index = path_count - 1
        x, y = path[index]
        tx, ty = map_output_point(x, y, source_width, source_height, coord_width, coord_height, output_speed)
        tx = clamp_u16(tx)
        ty = clamp_u16(ty)
        send_target(uart, True, tx, ty)
        if debug and (i == 0 or i == frame_count - 1 or i % max(1, int(frame_hz)) == 0):
            print(
                "draw point {}/{} raw=({}, {}) tx=({}, {}) speed={}".format(
                    i + 1,
                    frame_count,
                    int(x),
                    int(y),
                    int(tx),
                    int(ty),
                    output_speed,
                )
            )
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
    page_mode,
    coord_width,
    coord_height,
    output_speed,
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
            page_mode,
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
        sent += send_draw_path(
            uart,
            path,
            draw_duration_ms,
            frame_hz,
            page.get("image_w", DEFAULT_WIDTH),
            page.get("image_h", DEFAULT_HEIGHT),
            coord_width,
            coord_height,
            output_speed,
            debug,
        )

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
    coord_width=DEFAULT_COORD_WIDTH,
    coord_height=DEFAULT_COORD_HEIGHT,
    output_speed=DEFAULT_OUTPUT_SPEED,
    pixformat=DEFAULT_PIXFORMAT,
    page_mode=DEFAULT_PAGE_MODE,
    lower_gap_ratio=0.0,
    white_l_min=DEFAULT_WHITE_L_MIN,
    black_l_max=DEFAULT_BLACK_L_MAX,
    lab_ab_limit=DEFAULT_LAB_AB_LIMIT,
    min_page_area_ratio=DEFAULT_MIN_PAGE_AREA_RATIO,
    circle_points=DEFAULT_CIRCLE_POINTS,
    red_r_min=DEFAULT_RED_R_MIN,
    red_g_max=DEFAULT_RED_G_MAX,
    red_b_max=DEFAULT_RED_B_MAX,
    red_diff_min=DEFAULT_RED_DIFF_MIN,
    red_ratio_min=DEFAULT_RED_RATIO_MIN,
    red_min_area_ratio=DEFAULT_RED_MIN_AREA_RATIO,
    red_scan_step=DEFAULT_RED_SCAN_STEP,
    debug_interval_ms=200,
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

    if mode not in ("center", "draw", "red"):
        raise ValueError("mode must be center, draw, or red")
    if shape not in ("auto", "circle", "triangle", "rectangle"):
        raise ValueError("shape must be auto/circle/triangle/rectangle")
    if pixformat not in ("grayscale", "rgb565"):
        raise ValueError("pixformat must be grayscale or rgb565")
    if page_mode not in ("frame", "auto"):
        raise ValueError("page_mode must be frame or auto")
    if mode == "red" and pixformat != "rgb565":
        print("red tracking forces pixformat=rgb565")
        pixformat = "rgb565"

    try:
        uart = configure_uart(tx_pin, rx_pin, uart_port, tx_function, rx_function, baudrate)
        sensor, media_manager = configure_sensor(width, height, warmup_ms, pixformat)
        print(
            "vision mode={} shape={} hz={} duration_ms={} page_mode={} coord={}x{} speed={}".format(
                mode,
                shape,
                frame_hz,
                duration_ms,
                page_mode,
                coord_width,
                coord_height,
                output_speed,
            )
        )
        if mode == "red":
            run_red_loop(
                sensor,
                uart,
                duration_ms,
                frame_hz,
                red_r_min,
                red_g_max,
                red_b_max,
                red_diff_min,
                red_ratio_min,
                red_min_area_ratio,
                red_scan_step,
                coord_width,
                coord_height,
                output_speed,
                debug_interval_ms,
                debug,
            )
        elif mode == "center":
            run_center_loop(
                sensor,
                uart,
                shape,
                duration_ms,
                frame_hz,
                white_threshold,
                black_threshold,
                min_page_area_ratio,
                page_mode,
                coord_width,
                coord_height,
                output_speed,
                debug_interval_ms,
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
                page_mode,
                coord_width,
                coord_height,
                output_speed,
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
