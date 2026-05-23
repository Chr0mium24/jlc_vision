"""K230 board-side YOLO11 KPU loop.

The host sends this file to the K230 MicroPython raw REPL and calls
run_kpu_yolo(...). The board runs camera + KPU inference locally, then prints
compact detection lines back over the USB serial console for the host GUI.
"""

import gc
import time


DEFAULT_KMODEL_PATH = "/sdcard/best.kmodel"
DEFAULT_LABELS = ("circle", "triangle", "rectangle")
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 360
DEFAULT_MODEL_WIDTH = 320
DEFAULT_MODEL_HEIGHT = 320
DEFAULT_CONF = 0.35
DEFAULT_NMS = 0.45
DEFAULT_MAX_BOXES = 10
DEFAULT_DISPLAY_MODE = "lcd"
DEFAULT_FRAME_HZ = 12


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


def make_labels(labels):
    if labels is None:
        return list(DEFAULT_LABELS)
    if isinstance(labels, str):
        return [part.strip() for part in labels.split(",") if part.strip()]
    return list(labels)


def clamp(value, lo, hi):
    value = float(value)
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def number_at(values, index, default=0.0):
    try:
        return float(values[index])
    except Exception:
        return float(default)


def normalize_detection(det, labels, frame_w, frame_h):
    """Return (class_id, label, score, x0, y0, x1, y1) or None.

    CanMV YOLO demo builds have returned detection tuples in slightly different
    orders across versions. This accepts the common [x1,y1,x2,y2,score,class]
    and [class,score,x1,y1,x2,y2] forms.
    """
    if det is None:
        return None

    try:
        if isinstance(det, dict):
            cls = int(det.get("class_id", det.get("class", det.get("category", 0))))
            score = float(det.get("score", det.get("conf", det.get("confidence", 0.0))))
            x0 = float(det.get("x1", det.get("x0", 0.0)))
            y0 = float(det.get("y1", det.get("y0", 0.0)))
            x1 = float(det.get("x2", x0))
            y1 = float(det.get("y2", y0))
        else:
            values = list(det)
            if len(values) < 6:
                return None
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

    if score < 0.0:
        score = 0.0
    if score > 1.0:
        score = score / 100.0 if score <= 100.0 else 1.0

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

    label = labels[cls] if 0 <= cls < len(labels) else str(cls)
    return cls, label, score, x0, y0, x1, y1


def emit_frame(frame_id, width, height, fps, detections):
    print(
        "JLC_KPU frame={} width={} height={} fps={:.1f} count={}".format(
            int(frame_id),
            int(width),
            int(height),
            float(fps),
            len(detections),
        )
    )
    for cls, label, score, x0, y0, x1, y1 in detections:
        print(
            "JLC_DET frame={} cls={} label={} conf={:.3f} x0={} y0={} x1={} y1={}".format(
                int(frame_id),
                int(cls),
                label,
                float(score),
                int(x0),
                int(y0),
                int(x1),
                int(y1),
            )
        )


def run_kpu_yolo(
    kmodel_path=DEFAULT_KMODEL_PATH,
    labels=None,
    duration_ms=0,
    frame_hz=DEFAULT_FRAME_HZ,
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    model_width=DEFAULT_MODEL_WIDTH,
    model_height=DEFAULT_MODEL_HEIGHT,
    conf_thresh=DEFAULT_CONF,
    nms_thresh=DEFAULT_NMS,
    max_boxes=DEFAULT_MAX_BOXES,
    display_mode=DEFAULT_DISPLAY_MODE,
    draw_on_board=True,
    debug_mode=0,
):
    from libs.PipeLine import PipeLine
    from libs.YOLO import YOLO11

    labels = make_labels(labels)
    rgb888p_size = [int(width), int(height)]
    model_input_size = [int(model_width), int(model_height)]
    interval_ms = int(1000 / max(float(frame_hz), 1.0))

    print(
        "JLC_KPU_START kmodel={} labels={} frame={}x{} model={}x{} conf={} nms={} hz={}".format(
            kmodel_path,
            ",".join(labels),
            int(width),
            int(height),
            int(model_width),
            int(model_height),
            float(conf_thresh),
            float(nms_thresh),
            float(frame_hz),
        )
    )

    pl = None
    yolo = None
    frame_id = 0
    start_ms = ticks_ms()
    last_ms = start_ms
    try:
        pl = PipeLine(rgb888p_size=rgb888p_size, display_mode=display_mode)
        pl.create()
        display_size = pl.get_display_size()
        yolo = YOLO11(
            task_type="detect",
            mode="video",
            kmodel_path=kmodel_path,
            labels=labels,
            rgb888p_size=rgb888p_size,
            model_input_size=model_input_size,
            display_size=display_size,
            conf_thresh=float(conf_thresh),
            nms_thresh=float(nms_thresh),
            max_boxes_num=int(max_boxes),
            debug_mode=int(debug_mode),
        )
        yolo.config_preprocess()

        while should_continue(start_ms, duration_ms):
            loop_start = ticks_ms()
            img = pl.get_frame()
            raw = yolo.run(img)
            if int(debug_mode):
                print("JLC_RAW frame={} raw={}".format(int(frame_id), raw))

            detections = []
            for item in raw:
                parsed = normalize_detection(item, labels, int(width), int(height))
                if parsed is not None:
                    detections.append(parsed)

            now = ticks_ms()
            elapsed = max(1, ticks_diff(now, last_ms))
            fps = 1000.0 / float(elapsed)
            last_ms = now
            emit_frame(frame_id, width, height, fps, detections)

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
            if yolo is not None:
                yolo.deinit()
        except Exception as exc:
            print("JLC_WARN yolo_deinit_error={}".format(repr(exc)))
        try:
            if pl is not None:
                pl.destroy()
        except Exception as exc:
            print("JLC_WARN pipeline_destroy_error={}".format(repr(exc)))
        gc.collect()
