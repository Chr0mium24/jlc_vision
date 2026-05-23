# YOLO Training

本目录用于在 Linux CUDA 电脑上训练一个小 YOLO 模型，识别黑框 A4 中间的 `circle`、`triangle`、`rectangle`，以及整张 A4 纸外框 `paper`。

## Linux CUDA 环境

```bash
cd vision/yolo_training
uv sync
uv run python scripts/check_cuda.py
```

也可以直接打开集成菜单：

```bash
uv run python scripts/tui.py
```

默认配置在 Linux 使用 PyTorch `cu128` wheel。如果你的 NVIDIA 驱动不支持 CUDA 12.8，把 `pyproject.toml` 里的 `pytorch-cu128` 改成 `pytorch-cu126`，URL 改成：

```toml
url = "https://download.pytorch.org/whl/cu126"
```

## 生成训练集

```bash
uv run python scripts/generate_dataset.py --count 5000 --val-count 1000 --negative-ratio 0.2 --bordered-text-negative-ratio 0.5 --out dataset --clean
```

TUI 里的当前默认值是 `5000` 张训练合成图、`1000` 张验证合成图、`20%` 负样本、负样本中 `50%` 有黑框文字/场地图干扰。

如果有真实地图/场地/教室背景照片，放到一个目录里再加：

```bash
uv run python scripts/generate_dataset.py --count 8000 --val-count 1200 --background-dir backgrounds --clean
```

输出结构是标准 YOLO detection 数据集：

```text
dataset/
  images/train/*.jpg
  images/val/*.jpg
  labels/train/*.txt
  labels/val/*.txt
```

大部分图片包含一张无边框 A4 靶纸，标签框会同时标注中间目标形状和整张 A4 纸外框 `paper`。默认还会生成空标签背景样本，用来降低地图线、文字、背景杂线造成的误检。其中一部分形状负样本会放入带黑框但内部是文字/场地图线的 A4 纸，这类图片只标 `paper`，不标目标形状。如果需要合成有黑框目标版本，可额外加 `--border-mm 15`。

## 训练

```bash
uv run python scripts/train_yolo.py --data dataset.yaml --model yolo11n.pt --epochs 120 --imgsz 640 --batch 32
```

训练结果默认输出到：

```text
runs/jlc_shape_yolo/train/weights/best.pt
```

## 摄像头采集和标注

建议用这个 OpenCV GUI，而不是网页。它能直接保存图片和 YOLO 标签文件，不需要浏览器下载权限。

```bash
uv run python scripts/camera_label_gui.py --camera-index 0 --out manual_dataset --split train
uv run python scripts/camera_label_gui.py --camera-index 0 --out manual_dataset --split val
```

如果窗口卡顿，可以降低刷新率：

```bash
uv run python scripts/camera_label_gui.py --camera-index 0 --out manual_dataset --split train --max-fps 10 --camera-fps 10
```

窗口按键：

- `Space` / `f` / `Enter`：冻结/恢复实时画面
- 鼠标左键拖拽：在冻结画面上框选目标形状
- `1` / `2` / `3` / `4`：选择 `circle` / `triangle` / `rectangle` / `paper`
- `s`：保存当前图片和标签
- `n`：保存负样本空标签图片
- `u`：撤销最后一个框
- `c`：清空当前框
- `q` 或 `Esc`：退出

手工数据会生成：

```text
manual_dataset/
  images/train/*.jpg
  labels/train/*.txt
manual_dataset.yaml
```

已有标注预览和修改：

```bash
uv run python scripts/review_labels_gui.py --dataset manual_dataset --split train
```

窗口按键：

- 鼠标左键拖拽空白区域：新增框
- 鼠标左键拖拽已有框：移动框
- 鼠标右键：选择已有框
- `1` / `2` / `3` / `4`：给当前框或新框选择类别
- `a` / `d` 或左右方向键：上一张/下一张
- `s`：保存当前标签
- `x` / `Backspace`：删除选中框
- `c`：清空当前图片所有框
- `q` 或 `Esc`：退出

默认在切换图片或退出时自动保存修改；如果不想自动保存，加 `--no-autosave`。

## 合并合成数据和手工数据

`generate_dataset.py` 和 `camera_label_gui.py` 生成的是两个独立数据集，不会自动合并。合并并增强手工数据：

```bash
uv run python scripts/merge_datasets.py --synthetic dataset --manual manual_dataset --out mixed_dataset --data mixed_dataset.yaml --manual-augments 3 --clean
```

`--manual-augments 3` 表示每张手工图片额外生成 3 张增强图。增强包含轻微透视、旋转/缩放、亮度、噪声、模糊，并会同步变换 YOLO 标注框。负样本默认只复制不增强；如果也要增强负样本，加 `--augment-negatives`。

合并后训练：

```bash
uv run python scripts/train_yolo.py --data mixed_dataset.yaml --model yolo11n.pt --epochs 120 --imgsz 640 --batch 32
```

TUI 的一键流程会按当前默认值依次执行：

```text
generate dataset -> merge manual_dataset -> train yolo11n
```

## 验证和预测

```bash
uv run python scripts/check_cuda.py
uv run python scripts/infer.py --weights runs/jlc_shape_yolo/train/weights/best.pt --source path/to/image_or_video
```

实时摄像头预测：

```bash
uv run python scripts/infer.py --weights runs/jlc_shape_yolo/train/weights/best.pt --source 0
```

如果你训练好的权重已经复制成当前目录的 `best.pt`，并且摄像头是 1：

```bash
uv run python scripts/infer.py --weights best.pt --source 1
```

摄像头预测会打开 `JLC YOLO Inference` 窗口，按 `q` 或 `Esc` 退出。默认只显示窗口，不保存结果；需要保存视频时加 `--save`，默认写到 `runs/infer/camera_1.mp4`，也可以用 `--save-path output.mp4` 指定位置。

## 导出 K230 KPU 模型

`best.pt` 不是板子能直接运行的模型。训练完成后需要转换：

```text
best.pt -> best_320.onnx -> best.kmodel
```

先在训练环境里导出 K230 转换包：

```bash
uv run python scripts/export_k230.py --weights runs/jlc_shape_yolo/train/weights/best.pt --out k230_export --imgsz 320 --calib-count 200 --clean
```

这个命令会生成：

```text
k230_export/
  best_320.onnx
  calib/*.jpg
  labels.txt
  pyproject.toml
  to_kmodel.sh
```

然后在 Linux 上执行：

```bash
cd k230_export
./to_kmodel.sh
```

脚本会用 `uv` 创建转换环境，安装 `nncase` / `nncase-kpu`，下载 CanMV 官方 YOLO11 转换工具，并用 `calib/` 里的图片做 PTQ 量化，输出：

```text
k230_export/best.kmodel
```

最后把它复制到 K230：

```text
/sdcard/best.kmodel
```

再运行电脑端串口 GUI：

```bash
cd /Users/cr/Codes/jlc_vision/k230/host
uv run jlc-gimbal-uart board-kpu-gui --kmodel /sdcard/best.kmodel --width 640 --height 360 --model-width 320 --model-height 320 --hz 12
```

训练建议：

- 先用 `yolo11n.pt`，速度快，够这个任务用。
- 如果误检地图背景，增加 `--count` 到 `8000` 以上，并用 `--background-dir` 加入真实背景照片。
- 训练好后，可以把 YOLO 只用于判断中间形状，A4 黑框四点仍由 OpenCV 做定位。
