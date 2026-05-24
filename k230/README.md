# K230 gimbal UART tools

This directory contains the K230 raw-REPL payload and host-side UART test
CLI for the TI/MSPM0 gimbal vision protocol.

## Board payload

Do not copy anything in `board/` directly to the K230 as `main.py`; those files
are payload modules. For boot-time startup, use `board-kpu-autostart` so the
generated `main.py` includes the right run call and safety wait.

The host CLI reads `board/gimbal_uart_payload.py`, sends it to the K230
MicroPython raw REPL, and then executes a selected function. By default
the payload configures:

- `TX_PIN = 32`
- `RX_PIN = 33`
- `UART_PORT = "UART3"`
- `TX_FUNCTION = "UART3_TXD"`
- `RX_FUNCTION = "UART3_RXD"`
- `BAUDRATE = 115200`

On the tested `k230_canmv_yahboom` board, IO32/IO33 are a complete
`UART3_TXD/RXD` pair. IO42/IO43 are only `UART1_RTS/CTS`, IO34 is
`UART3_RTS`, and IO26 has no UART data function.

If the old working connection uses a different K230 UART/FPIOA mapping,
pass the matching options to the host CLI, for example
`--uart-port UART4 --tx-function UART4_TXD --rx-function UART4_RXD`.

`board-env` prints available `UART.*` and `FPIOA.UART*` candidates from
the K230 itself.

`board/vision_gimbal_payload.py` is the board-side camera vision loop. It is
also sent by the host over raw REPL, so the computer only starts the program;
the K230 does camera capture, target detection, coordinate conversion, and
UART transmission to TI.

## Host UART CLI

Use the `board-*` commands when the computer is connected to the K230
MicroPython USB serial port. The CLI auto-detects the CanMV port when
`--port` is omitted.

For an interactive menu like the YOLO training TUI, run:

```bash
cd /Users/cr/Codes/jlc_vision/k230/host
uv run jlc-k230-tui
```

For match day, use the simplified panel:

```bash
cd /Users/cr/Codes/jlc_vision/k230/host
uv run jlc-match-tui
```

It only keeps the operations needed before and during the contest: choose a
profile, quick-edit target parameters, run three-point calibration, open the
KPU detection GUI, preview the exact command, and start `lower-outline` target
drawing.

The TUI loads and saves local settings from `k230_config.json` in the same
directory. This file is intentionally ignored by git because it contains
machine-specific serial ports and calibration values. To start from the example:

```bash
cp k230_config.example.json k230_config.json
uv run jlc-k230-tui
```

The TUI wraps the common commands below: K230 environment checks, model upload,
KPU GUI, center aiming, outline tracing, red tracking, snapshots, UART test
points, and profile-based target runs. It also includes a three-point center
calibration screen: select P1/P2/P3, adjust X/Y, and the TUI immediately asks
the K230 to move the laser to the new command point. When you exit the
calibration screen, `calib_mode=three-point` and the final `calib_dst_points`
are written back to the active config.
The center-offset calibration screen runs the real KPU center tracking loop,
then lets you jog `aim_offset_x` and `aim_offset_y` with the arrow keys while
the detected target center is being sent to TI. This is the preferred quick
zero-point calibration before outline tracing.
The manual direction-control screen keeps one point active: arrow keys move it
left/right/up/down and each key press immediately sends the new target to the
TI.

```bash
cd /Users/cr/Codes/jlc_vision/k230/host
uv run jlc-gimbal-uart list
uv run jlc-gimbal-uart board-env
uv run jlc-gimbal-uart board-exec "print('hello from k230')"
uv run jlc-gimbal-uart board-point --x 320 --y 240 --duration 3
uv run jlc-gimbal-uart board-sweep --cycles 2
uv run jlc-gimbal-uart board-idle --duration 2
```

Run the K230 board-side vision loop:

```bash
uv run jlc-gimbal-uart board-vision --mode center --duration 0
uv run jlc-gimbal-uart board-vision --mode draw --shape auto --draw-duration 20 --cycles 1
uv run jlc-gimbal-uart board-vision --mode red --duration 0 --debug
```

Run the K230 KPU YOLO11 loop and render detections on the computer:

```bash
uv run jlc-gimbal-uart board-kpu-gui --kmodel /sdcard/best_320.kmodel --task-type segment --width 640 --height 360 --model-width 320 --model-height 320 --hz 12
```

Capture one real K230 camera frame, run KPU segment once, and save a PNG on the
computer with boxes, labels, and center crosses overlaid:

```bash
uv run jlc-gimbal-uart board-kpu-snapshot --kmodel /sdcard/best_320.kmodel --task-type segment --output generated/kpu_seg_debug.png --conf 0.2
```

Run the K230 KPU YOLO11 loop and continuously aim the TI gimbal at the
detected shape center:

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --width 640 --height 360 --model-width 320 --model-height 320 --hz 12
```

To aim at the detected A4 paper center instead of the shape center, target only
the `paper` label:

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --target-labels paper --aim-mode center --hz 5 --conf 0.2 --no-draw-on-board --debug
```

To trace the outline of the detected shape on the A4 page, switch the aim mode
from the center point to outline points:

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --aim-mode outline --outline-points 72 --width 640 --height 360 --model-width 320 --model-height 320 --hz 12 --debug
```

To copy the detected upper shape onto the lower UV paper required by the
contest task, use `lower-outline`. This mode needs both the shape label and the
`paper` label in the KPU detections:

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --aim-mode lower-outline --outline-points 72 --lower-gap-ratio 0 --width 640 --height 360 --model-width 320 --model-height 320 --hz 12 --debug
```

For match-day laser power control, connect the laser to an unused K230 GPIO
instead of IO32/IO33, which are used here for UART3 TX/RX. The default TUI
setting uses GPIO42. In outline modes, `--laser-cycle-only` turns the GPIO on
when the first outline point is sent and turns it off after one completed
outline cycle:

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --aim-mode lower-outline --laser-enabled --laser-pin 42 --laser-cycle-only --outline-points 72 --hz 12 --debug
```

For contest starts, `board-kpu-aim` can wait on the Yahboom user button before
the K230 begins aiming. The Yahboom button example uses GPIO61 and active-low
logic. The match TUI enables this by default, sends the fallback point
`400,240` while no outline is locked, then waits 3 seconds after lock before
allowing the laser to turn on:

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --aim-mode lower-outline --wait-start-button --start-button-pin 61 --search-while-unlocked --search-x 400 --search-y 240 --target-settle-ms 3000 --laser-enabled --laser-pin 42 --laser-cycle-only --outline-points 72 --hz 12 --debug
```

For board-only startup, install an auto-generated `/sdcard/main.py`. The script
waits 5 seconds on boot; connect the computer serial console and send `Ctrl+C`
during that window to skip this boot. It also respects the skip flag
`/sdcard/jlc_no_autostart`:

```bash
uv run jlc-gimbal-uart board-kpu-autostart --upload --kmodel /sdcard/best_320.kmodel --task-type segment --aim-mode lower-outline --wait-start-button --start-button-pin 61 --search-while-unlocked --search-x 400 --search-y 240 --target-settle-ms 3000 --laser-enabled --laser-pin 42 --laser-cycle-only --outline-points 72 --hz 12 --debug
uv run jlc-gimbal-uart board-kpu-autostart-disable
uv run jlc-gimbal-uart board-kpu-autostart-enable
```

The simplified match TUI has an `i 安装自启` action that installs the same
`main.py` from the currently selected profile.

When drawing triangles from bbox templates, pass `--triangle-direction up`,
`down`, `left`, or `right`. A bbox alone cannot determine triangle orientation,
so the TUI exposes this as a per-profile setting.

In `uv run jlc-k230-tui`, outline modes also expose `单圈秒数（0 用 Hz）`.
When this is greater than zero, the TUI computes `--hz` as
`outline_points / 单圈秒数`; for example 72 points over 6 seconds sends at
12 Hz.

For laser calibration, `board-kpu-aim` can apply either a three-point affine
mapping or a four-point homography before it sends coordinates to the TI. The
recommended contest workflow is three center points:

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --aim-mode lower-outline --calib-mode three-point --calib-src-points "320,240;160,360;480,360" --calib-dst-points "318,238;152,365;489,358" --hz 12 --debug
```

The older four-point mode is still available when a perspective correction is
needed:

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --aim-mode outline --calib-mode four-point --calib-src-points "0,0;640,0;640,480;0,480" --calib-dst-points "12,8;650,6;642,488;9,481" --hz 12 --debug
```

Use identical source and destination points for no correction. A pure offset is
just a destination rectangle shifted by the same amount at all four corners.
The three-point calibration screen in `uv run jlc-k230-tui` is the easiest way
to find the destination points interactively.

Profile runs are stored as JSON files under `k230/host/profiles/`. The TUI `t`
menu lists those profiles, merges the selected profile over `k230_config.json`,
and starts `lower-outline` directly. Actual `profiles/*.json` files are ignored
by git; copy `profiles/fixed-1.example.json` to create a local profile.

In `--debug` mode the board also prints `JLC_UART` lines with the actual
10-byte target frame sent to the TI UART.
For a quick single-point correction, add `--aim-offset-x` and `--aim-offset-y`
to the KPU aiming command, or use the TUI center-offset calibration screen.
The TUI live calibration uses `--live-offset` internally so each arrow-key
adjustment affects the next KPU tracking frame.

The KPU command uploads `board/kpu_yolo_payload.py` over raw REPL, starts
camera + YOLO11 inference on the K230, then reads compact `JLC_KPU` /
`JLC_DET` serial lines from the K230 USB console. The host opens a local
`JLC K230 KPU YOLO` OpenCV window and renders the returned boxes, labels, and
confidence. Press `q` or `Esc` in the GUI to stop the board program.

Before running it, copy the trained K230 `kmodel` to the board, for example:

```text
/sdcard/best_320.kmodel
```

You can upload it from the host CLI:

```bash
uv run jlc-gimbal-uart board-upload ../best_320.kmodel /sdcard/best_320.kmodel
```

The default labels are `circle triangle rectangle paper`, matching
`vision/yolo_training/dataset.yaml`; `board-kpu-aim` targets only
`circle triangle rectangle` by default and ignores `paper`. If your export uses
a different input size or path, pass `--model-width`, `--model-height`, or
`--kmodel`.

`best.pt` cannot run on the K230 directly; prepare `best.kmodel` from the
training project:

```bash
cd /Users/cr/Codes/jlc_vision/vision/yolo_training
uv run python scripts/export_k230.py --weights best.pt --out k230_export --imgsz 320 --task segment --calib-count 200 --clean
cd k230_export
./to_kmodel.sh
```

`center` keeps aiming at the detected upper A4 shape center. `draw` converts
the detected upper shape into a point path on the lower UV paper and sends
those points to TI. `red` is a temporary closed-loop bring-up mode: the K230
tracks the largest red region in the frame and sends its center to TI. Pass
`--debug` to print the detected page, shape, red blob, and draw-point
coordinates. If lighting changes, tune `--white-l-min` for the A4 paper,
`--black-l-max` for the black stroke, or `--red-r-min` / `--red-diff-min` for
the red target. `board-vision` streams K230 stdout while it is running, so
`--debug` prints live target coordinates; use `--debug-interval 0` to print
every frame or a larger value to print less often. If warm skin or wood is
falsely detected as red, raise `--red-ratio-min`. If the red target is small
and gets missed, lower `--red-scan-step`; the default favors faster gimbal
bring-up over fine detail.

The board vision defaults are intentionally light for MicroPython:
`320x240`, `grayscale`, and `--page-mode frame`. Before sending target points
to TI, the board maps those camera pixels into the old `640x480` coordinate
space, so the frame center is still transmitted near `(320, 240)`. This avoids
the heavier OpenMV/CanMV blob/rectangle APIs that can exhaust the K230 fast
frame-buffer pool. Use `--page-mode auto` only when the A4 sheet is fully
visible and you specifically want page detection.

For tuning, capture one annotated K230 camera frame without moving the gimbal:

```bash
uv run jlc-gimbal-uart board-vision-snapshot --output generated/vision_debug.png
uv run jlc-gimbal-uart board-vision-snapshot --mode draw --output generated/vision_draw_debug.png
uv run jlc-gimbal-uart board-vision-snapshot --mode red --output generated/red_debug.png
```

The snapshot command runs the same detection code as `board-vision`, draws the
detected page, shape, center, and draw-path samples, then transfers a PNG back
to the host. It is intentionally non-real-time so serial output does not slow
the tracking loop.

The older direct UART commands are still available for a USB-to-UART
adapter connected directly to the TI/MSPM0 UART:

```bash
uv run jlc-gimbal-uart frame --seq 0 --x 320 --y 240
uv run jlc-gimbal-uart point --port /dev/cu.usbserial-XXXX --x 320 --y 240 --duration 3
uv run jlc-gimbal-uart sweep --port /dev/cu.usbserial-XXXX
uv run jlc-gimbal-uart idle --port /dev/cu.usbserial-XXXX --duration 2
```

The `frame` command should print this known-good example:

```text
A5 5A 00 01 40 01 F0 00 8C 06
```
