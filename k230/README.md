# K230 gimbal UART tools

This directory contains the K230 raw-REPL payload and host-side UART test
CLI for the TI/MSPM0 gimbal vision protocol.

## Board payload

Do not copy anything in `board/` to the K230 as `main.py`; there is no
boot-time auto-start path here.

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

Use `--speed` to amplify the output error sent to TI without moving the center
point. For example, `--speed 2` keeps `(320, 240)` unchanged but sends a target
that is twice as far from center when the red blob is off-center.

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
