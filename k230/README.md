# K230 gimbal UART tools

This directory contains the K230 board-side script and host-side UART
test CLI for the TI/MSPM0 gimbal vision protocol.

## Board smoke test

Copy `board/main.py` to the K230 as `main.py`, then run it from CanMV
IDE. By default it configures:

- `TX_PIN = 43`
- `RX_PIN = 42`
- `UART_PORT = "UART1"`
- `TX_FUNCTION = "UART1_TXD"`
- `RX_FUNCTION = "UART1_RXD"`
- `BAUDRATE = 115200`

If the old working connection uses a different K230 UART/FPIOA mapping,
edit only these constants at the top of `board/main.py`.

The script prints available `UART.*` and `FPIOA.UART*` candidates at
startup. If the board reports `missing API constant`, use that printed
list to update `UART_PORT`, `TX_FUNCTION`, and `RX_FUNCTION`.

The default `DEMO_MODE = "sweep"` repeatedly sends center, left, right,
up, and down target points. If TI is receiving the frame and feeding the
visual PID, the gimbal should move.

## Host UART CLI

Use the host CLI when the TI board is connected to the computer through
a USB-to-UART adapter.

```bash
cd /Users/cr/Codes/jlc_vision/k230/host
uv run jlc-gimbal-uart list
uv run jlc-gimbal-uart frame --seq 0 --x 320 --y 240
uv run jlc-gimbal-uart point --port /dev/cu.usbserial-XXXX --x 320 --y 240 --duration 3
uv run jlc-gimbal-uart sweep --port /dev/cu.usbserial-XXXX
uv run jlc-gimbal-uart idle --port /dev/cu.usbserial-XXXX --duration 2
```

The `frame` command should print this known-good example:

```text
A5 5A 00 01 40 01 F0 00 8C 06
```
