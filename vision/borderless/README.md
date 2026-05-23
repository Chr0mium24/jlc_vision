# Borderless Targets

本目录用于原始无外框版本。识别时先按白色 A4 纸面定位，再识别中心图形。

```bash
cd /Users/cr/Codes/jlc_vision/vision
uv run python borderless/make_targets.py
uv run python borderless/detect.py INPUT.png OUTPUT.png
```
