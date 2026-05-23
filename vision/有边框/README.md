# 有边框靶纸

本目录用于 1.5cm 黑色外框版本。外框用于相机先定位 A4 纸面，中心区域再识别圆、三角形、矩形。

```bash
cd /Users/cr/Codes/jlc_vision/vision
uv run python 有边框/make_targets.py
uv run python 有边框/detect.py INPUT.png OUTPUT.png
```

