# K230 连接与板载代码上传说明

本文记录本项目当前使用的 K230 连接方式，以及需要把代码保存到板子时的推荐做法。

## 1. 连接关系

电脑到 K230：

- 用 USB 线连接 K230 的 CanMV MicroPython 调试串口。
- macOS 上当前识别到的端口是 `/dev/cu.usbmodem0010000001`。
- USB 设备信息显示为 `CanMV / Kendryte`。

K230 到 TI/MSPM0：

- `K230 IO32 -> MSPM0 PA24`，也就是 K230 TX 接 TI RX。
- `K230 IO33 -> MSPM0 PA23`，也就是 K230 RX 接 TI TX。
- 两边必须共地。
- 串口参数：`115200, 8N1`。

注意：这块 `k230_canmv_yahboom` 的 IO32/IO33 是完整的 `UART3_TXD/RXD`。IO42/IO43 只能复用为 `UART1_RTS/CTS`，IO34 是 `UART3_RTS`，IO26 没有 UART 数据功能。

## 2. 确认电脑已连上 K230

在本机执行：

```bash
cd /Users/cr/Codes/jlc_vision/k230/host
uv run jlc-gimbal-uart list
```

正常会看到类似：

```text
/dev/cu.usbmodem0010000001    CanMV    USB VID:PID=1209:ABD1 ...
```

继续读取 K230 MicroPython 环境：

```bash
uv run jlc-gimbal-uart board-env
```

当前板子的关键信息是：

```text
k230_canmv_yahboom
CanMV v1.3.5
UART candidates= ('UART1', 'UART2', 'UART3', 'UART4')
FPIOA UART candidates= (... 'UART1_RXD', 'UART1_TXD', ... 'UART4_RXD', 'UART4_TXD')
```

`board-env` 还会在板子上计算并打印两条协议测试帧：

```text
A5 5A 00 01 40 01 F0 00 8C 06
A5 5A 01 00 00 00 00 00 10 A3
```

这两条与通信协议文档一致，说明 CRC 和字节序正确。

## 3. 当前推荐方式：电脑 exec，不上传文件

目前推荐不要把测试脚本写成 `/sdcard/main.py`，也不要做开机自启。

本项目的 host CLI 会读取本机文件：

```text
/Users/cr/Codes/jlc_vision/k230/board/gimbal_uart_payload.py
```

然后通过 K230 的 raw REPL 临时执行。这样板子断电重启后不会自动跑云台测试代码。

测试电脑到 K230 的 exec：

```bash
uv run jlc-gimbal-uart board-exec "print('hello from k230')"
```

让 K230 通过 IO32/IO33 给 TI 发送一个固定点：

```bash
uv run jlc-gimbal-uart board-point --x 320 --y 240 --duration 3
```

让 K230 给 TI 发送中心、左、右、上、下扫动点：

```bash
uv run jlc-gimbal-uart board-sweep --cycles 2
```

启动 K230 板端视觉循环：

```bash
uv run jlc-gimbal-uart board-vision --mode center --duration 0
uv run jlc-gimbal-uart board-vision --mode red --duration 0 --debug
```

这个命令只是让电脑通过 raw REPL 启动板端程序。启动后由 K230 自己完成摄像头抓图、识别 A4 和图形、坐标转换，并通过 IO32/IO33 UART3 给 TI 持续发坐标。

`--mode red` 是先跑通云台闭环用的临时模式：板端自动切到 RGB565，扫描画面里最大的红色区域，把红色区域中心作为目标点持续发给 TI。可以先拿红色胶带/红纸放到画面里测试追踪。

`board-vision` 会把 K230 的 stdout 实时转发到电脑终端，所以加 `--debug` 时会边运行边看到中心点坐标。默认 `--debug-interval 0.2` 每 0.2 秒打印一次；想看每帧可以加 `--debug-interval 0`。

如果云台反应慢，可以加 `--speed` 放大发给 TI 的中心偏差，例如 `--speed 1.5` 或 `--speed 2`。它不是直接乘绝对坐标，而是按 `(320,240)` 这个中心点放大误差，所以目标在中心时仍然发中心坐标。

复描下方紫外感光纸上的同形状轨迹：

```bash
uv run jlc-gimbal-uart board-vision --mode draw --shape auto --draw-duration 20 --cycles 1
```

调试时可加 `--debug` 查看识别到的 A4 区域、图形区域和发给 TI 的坐标。如果现场光照导致识别不稳，可先调：

```bash
uv run jlc-gimbal-uart board-vision --mode center --duration 5 --debug \
  --white-l-min 65 \
  --black-l-max 45
```

更推荐先用拍照调试看 K230 实际看到的画面。这个命令不会给 TI 发运动坐标，只抓一帧、跑同一套识别、画上 A4/图形/中心标记，然后把 PNG 传回电脑：

```bash
uv run jlc-gimbal-uart board-vision-snapshot --output generated/vision_debug.png
uv run jlc-gimbal-uart board-vision-snapshot --mode draw --output generated/vision_draw_debug.png
uv run jlc-gimbal-uart board-vision-snapshot --mode red --output generated/red_debug.png
```

板端视觉默认使用 `320x240` 灰度图和 `--page-mode frame`，计算压力比直接搬 OpenCV/OpenMV 的轮廓/矩形检测小很多。发给 TI 前会默认映射到旧瞄准中心使用的 `640x480` 坐标系，所以画面中心仍会发到 `(320, 240)` 附近。先把靶纸放到画面中间，让绿色框锁住黑色图形；确认能锁住后再运行 `board-vision --mode center --duration 0`。

如果输出里是 `SNAPSHOT_RESULT found=0`，说明当前阈值或画面构图还没锁到目标。先根据图片调整靶纸位置、补光，再调 `--white-l-min` 和 `--black-l-max`。

红色追踪调参时优先看 `generated/red_debug.png`。如果红色目标没被框住，可以降低 `--red-r-min` 或 `--red-diff-min`；如果肤色、木板、暖色背景误触发，可以提高 `--red-ratio-min` / `--red-diff-min`，或降低 `--red-g-max` / `--red-b-max`。

默认 `--red-scan-step 16` 是为了先让云台闭环跑起来；如果红色目标很小或者跳动明显，可以降到 `12`、`8` 甚至更低，代价是板端帧率会下降。

如果旧接线用的不是 `UART1`，可以指定板端 UART/FPIOA：

```bash
uv run jlc-gimbal-uart board-sweep \
  --uart-port UART4 \
  --tx-function UART4_TXD \
  --rx-function UART4_RXD
```

## 4. 如果确实要上传板载代码

只有在需要脱离电脑运行时，才建议把代码保存到 K230 的 `/sdcard`。

注意：

- 不要覆盖 `/sdcard/main.py`。
- 不要覆盖 `/sdcard/boot.py`。
- 推荐保存为 `/sdcard/gimbal_uart_payload.py`。
- 视觉循环文件可保存为 `/sdcard/vision_gimbal_payload.py`。
- 当前板子的 `sys.path` 包含 `/sdcard`，所以保存后可以直接 import。

### 使用 CanMV IDE 上传

1. 打开 CanMV IDE。
2. 连接 K230 的 USB MicroPython 串口。
3. 打开本机文件：

   ```text
   /Users/cr/Codes/jlc_vision/k230/board/gimbal_uart_payload.py
   ```

4. 另存或上传到板子：

   ```text
   /sdcard/gimbal_uart_payload.py
   ```

5. 在 CanMV IDE 的 REPL 中手动执行：

   ```python
   import gimbal_uart_payload as g
   g.print_env()
   g.run(mode="point", x=320, y=240, duration_ms=3000)
   ```

6. 扫动测试：

   ```python
   import gimbal_uart_payload as g
   g.run(mode="sweep", cycles=2)
   ```

7. 视觉循环测试：

   ```python
   import vision_gimbal_payload as v
   v.run_vision(mode="center", duration_ms=5000, debug=True)
   v.run_vision(mode="draw", shape="auto", draw_duration_ms=20000, cycles=1, debug=True)
   ```

### 已上传文件后的手动执行

如果文件已经在 `/sdcard/gimbal_uart_payload.py`，电脑也可以只 exec 一小段命令：

```bash
uv run jlc-gimbal-uart board-exec \
  "import gimbal_uart_payload as g; g.run(mode='sweep', cycles=2)"
```

这仍然不是开机自启，只是电脑手动发命令让板子执行。

视觉循环文件已上传时，也可以这样手动启动：

```bash
uv run jlc-gimbal-uart board-exec \
  "import vision_gimbal_payload as v; v.run_vision(mode='center', duration_ms=5000, debug=True)"
```

## 5. 常见问题

没有找到 CanMV 串口：

```bash
uv run jlc-gimbal-uart list
```

如果端口名不是自动识别到的 CanMV，可以手动指定：

```bash
uv run jlc-gimbal-uart board-env --port /dev/cu.usbmodem0010000001
```

云台不动：

- 先确认 `board-env` 能正常输出。
- 确认 K230 与 TI 共地。
- 确认 `IO32 -> TI RX`，`IO33 -> TI TX`。
- 确认 TI 侧正在运行接收 K230 视觉帧的固件。
- 确认 TI 侧协议仍是固定 10 字节帧，帧头 `A5 5A`，CRC16/CCITT-FALSE。

担心误触发开机自启：

- 不要把测试代码命名为 `main.py`。
- 不要改 `/sdcard/boot.py`。
- 当前 repo 中 `board/gimbal_uart_payload.py` 本身不会自动执行 `run()`。
