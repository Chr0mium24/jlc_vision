# 打靶小车视觉靶面与识别工具

本目录按 `B题-打靶小车.pdf` 的靶面要求生成可打印 A4 靶纸，并提供透视、光照、噪声干扰仿真和通用几何轮廓识别。

题目约束采用：

- A4 白纸：`210mm x 297mm`
- 图形位于纸面几何中心
- 圆：直径 `120mm`
- 三角形：高度 `120mm`
- 矩形：`150mm x 100mm`
- 线宽：`4mm`，满足不超过 `5mm`

## 使用

```bash
cd /Users/cr/Codes/jlc_vision/vision
uv run jlc-vision make-targets --out-dir bordered/targets --border-mm 15
uv run jlc-vision make-targets --out-dir borderless/targets
uv run jlc-vision simulate --shape circle --border-mm 15 --paper-mode bordered --out-dir /tmp/jlc_vision_sim --seed 1
uv run jlc-vision detect /tmp/jlc_vision_sim/circle_simulated.png --output /tmp/jlc_vision_sim/circle_detected.png
uv run jlc-vision camera --camera-index 0
```

打印 PDF 时请选择“实际大小”或“100%”，不要启用“适合页面”。

## 命令

```bash
uv run jlc-vision make-targets
```

生成 `circle`、`triangle`、`rectangle` 三种 A4 PDF 和 300DPI PNG 预览。

如需生成白纸周围 `1.5cm` 黑色外框版本：

```bash
uv run jlc-vision make-targets --out-dir bordered/targets --border-mm 15
```

本仓库也提供了两个分目录入口：

- `bordered/`：1.5cm 黑色外框靶纸与强制外框识别脚本
- `borderless/`：原始无外框靶纸与白纸识别脚本

```bash
uv run jlc-vision simulate --shape triangle
```

生成干净靶面、带透视和噪声的相机模拟图，以及自动识别描边图。

```bash
uv run jlc-vision detect INPUT --output OUTPUT
```

对真实相机图或模拟图做识别。算法会先寻找白色 A4 纸面并做透视矫正，再从纸面中心区域提取黑色闭合轮廓；如果纸面未能可靠找到，会直接在原图上寻找候选轮廓。

有黑色外框时可指定：

```bash
uv run jlc-vision detect INPUT --output OUTPUT --paper-mode bordered
```

`--paper-mode auto` 会先尝试 1.5cm 黑色外框定位，再回退到无边框白纸定位。

CLI 会在 `auto` 模式下尝试使用 `yolo_training/best.pt` 辅助确认纸面中心图形。YOLO 只负责给出形状类别和中心点，A4 纸四点定位、透视矫正、轮廓和下方 A4 投影仍由 OpenCV 完成。由于 YOLO 依赖在训练环境里，推荐这样运行：

```bash
cd /Users/cr/Codes/jlc_vision/vision/yolo_training
uv run jlc-vision detect INPUT --output OUTPUT --paper-mode bordered --yolo-mode on --yolo-weights best.pt
```

如果只想使用传统 OpenCV 轮廓检测：

```bash
uv run jlc-vision detect INPUT --output OUTPUT --yolo-mode off
```

识别到上方 A4 后，输出图默认会额外绘制：

- 蓝线：识别到的上方 A4 纸面
- 绿线：上方 A4 上识别出的原图形
- 紫色十字：确认后的形状中心
- 粉线：按同一透视外推出来的下方 A4 纸面
- 红线：把原图形下移一个 A4 高度后投影到下方 A4 的位置

如果希望保持原图尺寸、不扩展画布，可加：

```bash
uv run jlc-vision detect INPUT --output OUTPUT --no-expand-lower-canvas
```

如果两张 A4 中间有空隙，可用 `--lower-gap-ratio`，例如 `0.1` 表示两张 A4 之间留出 `0.1` 个 A4 高度。

```bash
uv run jlc-vision camera --camera-index 0
```

打开电脑摄像头实时识别，用 OpenCV 窗口展示标注结果。按 `q` 或 `Esc` 退出。若摄像头画面是镜像需求，可加 `--mirror`；若希望实时窗口也自动扩展画布显示虚拟下方 A4，可加 `--expand-lower-canvas`。
