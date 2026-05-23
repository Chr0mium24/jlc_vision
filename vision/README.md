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
uv run jlc-vision make-targets --out-dir generated/targets
uv run jlc-vision simulate --shape circle --out-dir generated/sim --seed 1
uv run jlc-vision detect generated/sim/circle_simulated.png --output generated/sim/circle_detected.png
```

打印 PDF 时请选择“实际大小”或“100%”，不要启用“适合页面”。

## 命令

```bash
uv run jlc-vision make-targets
```

生成 `circle`、`triangle`、`rectangle` 三种 A4 PDF 和 300DPI PNG 预览。

```bash
uv run jlc-vision simulate --shape triangle
```

生成干净靶面、带透视和噪声的相机模拟图，以及自动识别描边图。

```bash
uv run jlc-vision detect INPUT --output OUTPUT
```

对真实相机图或模拟图做识别。算法会先寻找白色 A4 纸面并做透视矫正，再从纸面中心区域提取黑色闭合轮廓；如果纸面未能可靠找到，会直接在原图上寻找候选轮廓。

