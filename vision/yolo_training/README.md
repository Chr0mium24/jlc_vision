# YOLO Training

本目录用于训练 YOLO segmentation 模型，按轮廓识别 `circle`、`triangle`、`rectangle`，以及整张 A4 纸外框 `paper`。

旧的 box detection 工作流已经归档到 `detection_backup/`，后续活跃脚本默认都按 segmentation 数据集格式工作。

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
uv run python scripts/generate_dataset.py --count 5000 --val-count 1000 --negative-ratio 0.2 --bordered-text-negative-ratio 0.5 --dynamic-shapes --dynamic-shape-ratio 0.25 --paper-margin-ratio 0.06 --occlusion-ratio 0.35 --far-sample-ratio 0.12 --motion-blur-ratio 0.08 --white-field-background-ratio 0.22 --out dataset --data dataset.yaml --clean
```

TUI 里的当前默认值是 `5000` 张训练合成图、`1000` 张验证合成图、`20%` 负样本、负样本中 `50%` 有黑框文字/场地图干扰、开启图形随机尺寸/旋转、随机图形变体比例 `0.25`、A4 安全边距 `0.06`、部分遮挡比例 `0.35`、远距离小纸张比例 `0.12`、动态模糊比例 `0.08`、白色场地背景比例 `0.22`。

如果有真实地图/场地/教室背景照片，放到一个目录里再加：

```bash
uv run python scripts/generate_dataset.py --count 8000 --val-count 1200 --background-dir backgrounds --clean
```

输出结构是标准 YOLO segmentation 数据集：

```text
dataset/
  images/train/*.jpg
  images/val/*.jpg
  labels/train/*.txt
  labels/val/*.txt
```

大部分图片包含一张 A4 靶纸，标签会同时写入中间目标形状轮廓和整张 A4 纸外框 `paper` 轮廓。圆会按尺寸自适应使用 24-72 点近似椭圆，多边形目标直接写角点，A4 纸始终按完整 4 点轮廓标注。`--dynamic-shapes --dynamic-shape-ratio 0.25` 会让约 25% 正样本按题目上限随机生成纸内图形：圆直径 4.5-12cm、三角形高度 4.5-12cm、矩形长 6.5-15cm/宽 3.5-10cm，并随机三角形和矩形在 A4 内的朝向；其余约 75% 保持原来的三种标准最大图案。如果需要全部固定最大图形，可加 `--no-dynamic-shapes`。`--paper-margin-ratio 0.06` 会让合成 A4 纸和图像边缘至少保持短边 6% 的安全距离，避免纸张贴边或被裁掉；`--occlusion-ratio 0.35` 会让一部分正样本出现边缘遮挡，但标签仍保留完整 A4 四点；`--far-sample-ratio 0.12` 会少量生成远距离小 A4，远样本 A4 宽度约为图像短边的 8%-22%；`--motion-blur-ratio 0.08` 会少量加入更明显的方向性动态模糊；`--white-field-background-ratio 0.22` 会生成类似白色场地/白色桌面的大面积白底样本，并带有折痕、反光、黑色场地图框和文字干扰。默认还会生成空标签背景样本，用来降低地图线、文字、背景杂线造成的误检。其中一部分形状负样本会放入带黑框但内部是文字/场地图线的 A4 纸，这类图片只标 `paper`，不标目标形状。如果需要合成有黑框目标版本，可额外加 `--border-mm 15`。

合成数据内置增强包括：真实或随机背景、白色场地/桌面背景、纸内图形随机尺寸/朝向、A4 缩放/旋转/透视、远距离小目标、纸面位置随机但不贴边、亮度变化、噪声、轻微模糊、动态模糊、边缘遮挡、纯背景负样本、以及带 A4 纸但无目标形状的文字/场地图干扰负样本。

## 训练

```bash
uv run python scripts/train_yolo.py --data dataset.yaml --model yolo11n-seg.pt --epochs 120 --imgsz 640 --batch 32
```

训练结果默认输出到：

```text
runs/jlc_shape_seg/train/weights/best.pt
```

## 摄像头采集

OpenCV 程序只负责采集图片，并生成空 label 文件；轮廓标注在后面的 HTML 工具里完成。

```bash
uv run python scripts/capture_frames_gui.py --camera-index 0 --out manual_dataset --split train
uv run python scripts/capture_frames_gui.py --camera-index 0 --out manual_dataset --split val
```

如果窗口卡顿，可以降低刷新率：

```bash
uv run python scripts/capture_frames_gui.py --camera-index 0 --out manual_dataset --split train --max-fps 10 --camera-fps 10
```

窗口按键：

- `Space` / `f` / `Enter`：冻结/恢复实时画面
- `s`：保存当前图片和空标签文件
- `n`：保存负样本空标签图片
- `q` 或 `Esc`：退出

手工数据会生成：

```text
manual_dataset/
  images/train/*.jpg
  labels/train/*.txt
manual_dataset.yaml
```

## HTML 轮廓标注

推荐用 FastAPI 后端打开，浏览器负责编辑，后端负责传图片和直接写回标签：

```bash
uv run scripts/labeler_server.py --dataset manual_dataset --open
```

也可以直接打开 `segmentation_labeler.html`，或在 TUI 里选择 `Open HTML segmentation labeler` 后选择 `file-api`。

标注器页面依赖同目录下的 `labeler/` 资源目录；移动或拷贝时保持 `segmentation_labeler.html` 和 `labeler/` 在一起。

标注器支持：

- 可选 `FastAPI 后端` 或 `浏览器 File API` 两种数据来源，自动扫描 `images/train`、`images/val`、`labels/train`、`labels/val`
- 已有标签会自动载入，可以按文件列表逐张切换、修改并保存回对应 `.txt`
- `多边形` 工具：逐点标三角形、矩形、A4 纸等多边形轮廓；画到第三个点后把光标移回起点，起点变色后点击即可闭合
- `椭圆` 工具：拖拽生成圆/椭圆轮廓，保存时按尺寸自适应输出 24-72 点 segmentation 多边形
- `五点椭圆` 工具：沿椭圆边界点击 5 个点后自动拟合；拟合后的 5 个点可继续拖动重拟合，也可以拖动椭圆内部整体移动
- `选择` 工具：选择已有轮廓后可拖动整体；多边形可拖动每个顶点；椭圆可拖动外框控制点缩放，也可拖动旋转柄旋转；小面积轮廓会自动缩小锚点，避免遮挡细小目标
- `剔除`：把不适合训练的当前图片移出数据集；FastAPI/可写文件夹模式会移动到 `rejected/`，兼容上传模式只从当前列表移除
- 快捷键：`↑/↓` 或 `A/D` 切换图片，`1-4` 选择类别，`Q/E/F/V` 切换工具，`Z` 撤销多边形点或五点椭圆点，`X` 剔除当前图片，`Esc` 取消正在画的轮廓或删除选中轮廓，`S` 保存当前，`Shift+S` 保存全部

FastAPI 模式会直接写回数据集里的 `.txt`；File API 模式下，如果浏览器支持 File System Access API，点击 `打开 manual_dataset 文件夹` 后也可以直接写回标签文件；否则使用兼容模式选择整个文件夹，保存时会下载 `.txt`。

YOLO segmentation 每行格式为：

```text
class_id x1 y1 x2 y2 x3 y3 ...
```

## 合并合成数据和手工数据

`generate_dataset.py` 和手工采集/标注数据是两个独立数据集，不会自动合并。合并并增强手工数据：

```bash
uv run python scripts/merge_datasets.py --synthetic dataset --manual manual_dataset --out mixed_dataset --data mixed_dataset.yaml --manual-augments 3 --clean
```

`--manual-augments 3` 表示每张手工图片额外生成 3 张增强图。增强包含轻微透视、旋转/缩放、亮度、噪声、模糊，并会同步变换 segmentation 轮廓点。负样本默认只复制不增强；如果也要增强负样本，加 `--augment-negatives`。

合并后训练：

```bash
uv run python scripts/train_yolo.py --data mixed_dataset.yaml --model yolo11n-seg.pt --epochs 120 --imgsz 640 --batch 32
```

TUI 的一键流程会按当前默认值依次执行：

```text
generate dataset -> merge manual_dataset -> train yolo11n-seg
```

## 验证和预测

```bash
uv run python scripts/check_cuda.py
uv run python scripts/infer.py --weights runs/jlc_shape_seg/train/weights/best.pt --source path/to/image_or_video
```

实时摄像头预测：

```bash
uv run python scripts/infer.py --weights runs/jlc_shape_seg/train/weights/best.pt --source 0
```

如果你训练好的权重已经复制成当前目录的 `best.pt`，并且摄像头是 1：

```bash
uv run python scripts/infer.py --weights best.pt --source 1
```

摄像头预测会打开 `JLC YOLO Inference` 窗口，按 `q` 或 `Esc` 退出。默认只显示窗口，不保存结果；需要保存视频时加 `--save`，默认写到 `runs/infer/camera_1.mp4`，也可以用 `--save-path output.mp4` 指定位置。

## 导出 K230 KPU 模型

`export_k230.py` 会导出 ONNX、校准图片和标签文件。K230 端可以运行 YOLO11 segment kmodel，并用返回的检测框做中心瞄准或按类别近似描边；如果后续需要像素级精确轮廓，再继续适配 segmentation mask 输出。

`best.pt` 不是板子能直接运行的模型。训练完成后需要转换：

```text
best.pt -> best_320.onnx -> best.kmodel
```

先在训练环境里导出 K230 转换包：

```bash
uv run python scripts/export_k230.py --weights runs/jlc_shape_seg/train/weights/best.pt --out k230_export --imgsz 320 --task segment --calib-count 200 --clean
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
sudo apt-get update
sudo apt-get install dotnet-sdk-7.0
export DOTNET_ROOT=/usr/share/dotnet
cd k230_export
./to_kmodel.sh
```

脚本会用 `uv` 创建转换环境，安装 `nncase` / `nncase-kpu`，下载 CanMV 官方 YOLO11 转换工具，并用 `calib/` 里的图片做 PTQ 量化。`nncase` 依赖 .NET 7 的 `hostfxr`，缺少时会报 `Failed to get hostfxr path`；转换环境会把 `onnxruntime` 限制在 `<1.24`，以兼容 Python 3.10。转换成功后输出：

```text
k230_export/best.kmodel
```

最后把它复制到 K230：

```text
/sdcard/best_320.kmodel
```

再运行电脑端串口 GUI：

```bash
cd /Users/cr/Codes/jlc_vision/k230/host
uv run jlc-gimbal-uart board-kpu-gui --kmodel /sdcard/best_320.kmodel --task-type segment --width 640 --height 360 --model-width 320 --model-height 320 --hz 12
```

连续瞄准图形中心：

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --duration 0 --hz 12
```

沿图形轮廓描边时使用 `--aim-mode outline`；`--debug` 会显示实际发给 TI 的 UART 帧：

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --aim-mode outline --outline-points 72 --duration 0 --hz 12 --debug
```

按题目要求把上半部分图形复制到下方紫外感光纸时，使用 `--aim-mode lower-outline`。该模式会用检测到的 `paper` 作为上方 A4 坐标系，再把图形轮廓下移一张 A4 的高度。圆形会用 YOLO 框中心和单一半径生成真圆，并且每 72 点锁定一圈，避免云台运动时每帧重算路径；日志中的 `JLC_REFINE` 和 `JLC_OUTLINE_CYCLE_LOCK` 会显示路径来源和锁定范围。

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --aim-mode lower-outline --outline-points 72 --lower-gap-ratio 0 --duration 0 --hz 12 --debug
```

激光和相机存在视差时，不要只靠一个中心偏移。K230 端支持四点校正；矩形标定板不需要知道真实尺寸，只要四个角按“左上、右上、右下、左下”对应即可：

```bash
uv run jlc-gimbal-uart board-kpu-aim --kmodel /sdcard/best_320.kmodel --task-type segment --aim-mode outline --calib-mode four-point --calib-src-points "0,0;640,0;640,480;0,480" --calib-dst-points "12,8;650,6;642,488;9,481" --duration 0 --hz 12 --debug
```

训练建议：

- 先用 `yolo11n-seg.pt`，速度快，够这个任务用。
- 如果误检地图背景，增加 `--count` 到 `8000` 以上，并用 `--background-dir` 加入真实背景照片。
- 训练好后，可以把 YOLO 只用于判断中间形状，A4 黑框四点仍由 OpenCV 做定位。
