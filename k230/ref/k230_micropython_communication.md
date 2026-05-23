# K230 -> MSPM0 云台视觉通信核心说明

## 用途

K230 识别目标后，通过 UART 向 MSPM0 云台板发送目标中心坐标。MSPM0 只接收视觉结果，不接收电机控制命令。

电机控制、限位、PID、安全策略都在 MSPM0 侧完成。

## UART 参数

- 波特率：115200
- 数据格式：8N1
- MSPM0 串口：`BSP_UART_K230`
- MSPM0 引脚：
  - `PA23 = MSPM0 TX`
  - `PA24 = MSPM0 RX`
- 接线：
  - `K230 IO32 -> MSPM0 PA24`
  - `K230 IO33 -> MSPM0 PA23`
  - 两端 GND 共地

注意：在当前测试的 `k230_canmv_yahboom` 板卡上，IO32/IO33 是完整的
`UART3_TXD/RXD`。IO42/IO43 只能复用为 `UART1_RTS/CTS`，IO34 是
`UART3_RTS`，IO26 没有 UART 数据功能。

建议 K230 以 `20..50 Hz` 持续发送数据。即使没有识别到目标，也建议持续发送无目标帧。

## 数据帧格式

固定 10 字节，小端序。

| Byte | 字段  | 含义                      |
| ---- | ----- | ------------------------- |
| 0    | sof0  | 固定 `0xA5`             |
| 1    | sof1  | 固定 `0x5A`             |
| 2    | seq   | 帧序号，`0..255` 循环   |
| 3    | flags | `bit0 = 1` 表示目标有效 |
| 4    | x_l   | 目标中心 x 坐标低字节     |
| 5    | x_h   | 目标中心 x 坐标高字节     |
| 6    | y_l   | 目标中心 y 坐标低字节     |
| 7    | y_h   | 目标中心 y 坐标高字节     |
| 8    | crc_l | CRC16 低字节              |
| 9    | crc_h | CRC16 高字节              |

`flags bit0 = 1` 表示目标有效，`x/y` 填目标中心像素坐标。

`flags bit0 = 0` 表示无目标，`x/y` 建议填 0。

## CRC 算法

使用 `CRC-16/CCITT-FALSE`：

```text
poly   = 0x1021
init   = 0xFFFF
xorout = 0x0000
refin  = false
refout = false
```

CRC 计算范围是 byte `0..7`，也就是前 8 个字节。

发送时 CRC 低字节在前，高字节在后。

## MicroPython 参考代码

```python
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


_seq = 0


def build_target_frame(valid, x=0, y=0):
    global _seq

    flags = 0x01 if valid else 0x00

    frame = bytearray(8)
    frame[0] = 0xA5
    frame[1] = 0x5A
    frame[2] = _seq & 0xFF
    frame[3] = flags
    frame[4] = x & 0xFF
    frame[5] = (x >> 8) & 0xFF
    frame[6] = y & 0xFF
    frame[7] = (y >> 8) & 0xFF

    crc = crc16_ccitt_false(frame)
    frame.append(crc & 0xFF)
    frame.append((crc >> 8) & 0xFF)

    _seq = (_seq + 1) & 0xFF
    return frame
```

## 示例帧

目标有效，坐标 `(320, 240)`，`seq = 0`：

```text
A5 5A 00 01 40 01 F0 00 8C 06
```

无目标，`seq = 1`：

```text
A5 5A 01 00 00 00 00 00 10 A3
```

目标有效，坐标 `(32, 240)`，`seq = 2`：

```text
A5 5A 02 01 20 00 F0 00 2E E3
```

## MSPM0 侧处理规则

- 帧头不匹配时，MSPM0 会逐字节重新找帧头。
- CRC 错误时，MSPM0 丢弃整帧并计数。
- `flags bit0 = 1` 且 CRC 正确时，`x/y` 进入视觉 PID。
- `flags bit0 = 0` 或长时间没有新帧时，云台认为目标丢失，pitch 进入扫描逻辑。
- K230 不需要关心电机限位、速度限制或控制细节。
